#!/usr/bin/env python3
"""Lightweight zero-dependency TLS 1.2/1.3 + API Key streaming reverse proxy for StrixFold.

Listens on 0.0.0.0:8443 (HTTPS) and forwards authenticated requests to 127.0.0.1:18080
with zero SSE buffering, chunked transfer support, large multimodal payload support,
and constant-time Bearer / x-api-key validation.
"""
from __future__ import annotations

import argparse
import asyncio
import hmac
import json
import os
import signal
import ssl
import sys
from pathlib import Path

CHUNK_SIZE = 16384
MAX_HEADER_BYTES = 128 * 1024
UPSTREAM_TIMEOUT = 1800.0  # allow long 524K prefill waits


def load_api_keys(key_file: str) -> list[str]:
    p = Path(key_file)
    if not p.is_file():
        raise FileNotFoundError(f"API key file not found: {key_file}")
    keys = [line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip() and not line.strip().startswith("#")]
    if not keys:
        raise ValueError(f"API key file is empty: {key_file}")
    return keys


def check_auth(headers: dict[str, str], valid_keys: list[str]) -> bool:
    cand = ""
    auth = headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        cand = auth[7:].strip()
    elif "x-api-key" in headers:
        cand = headers["x-api-key"].strip()
    if not cand:
        return False
    return any(hmac.compare_digest(cand, k) for k in valid_keys)


async def send_json(writer: asyncio.StreamWriter, status: int, reason: str, payload: dict) -> None:
    body = json.dumps(payload).encode("utf-8")
    resp = (
        f"HTTP/1.1 {status} {reason}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Access-Control-Allow-Origin: *\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("ascii") + body
    writer.write(resp)
    await writer.drain()


async def read_http_head(reader: asyncio.StreamReader) -> tuple[str, list[tuple[str, str]], dict[str, str]] | None:
    raw = bytearray()
    while True:
        line = await reader.readline()
        if not line:
            return None
        raw.extend(line)
        if len(raw) > MAX_HEADER_BYTES:
            raise ValueError("HTTP header too large")
        if line in (b"\r\n", b"\n"):
            break
    lines = raw.decode("iso-8859-1").splitlines()
    if not lines:
        return None
    req_line = lines[0]
    raw_headers: list[tuple[str, str]] = []
    hdr_map: dict[str, str] = {}
    for ln in lines[1:]:
        if not ln or ":" not in ln:
            continue
        k, v = ln.split(":", 1)
        k_s, v_s = k.strip(), v.strip()
        raw_headers.append((k_s, v_s))
        hdr_map[k_s.lower()] = v_s
    return req_line, raw_headers, hdr_map


async def relay_chunked_body(reader: asyncio.StreamReader, up_writer: asyncio.StreamWriter) -> None:
    while True:
        size_line = await reader.readline()
        if not size_line:
            break
        up_writer.write(size_line)
        chunk_hex = size_line.split(b";", 1)[0].strip()
        chunk_len = int(chunk_hex, 16)
        if chunk_len == 0:
            while True:
                trailer = await reader.readline()
                up_writer.write(trailer)
                if trailer in (b"\r\n", b"\n", b""):
                    break
            await up_writer.drain()
            break
        rem = chunk_len + 2  # payload + CRLF
        while rem > 0:
            data = await reader.read(min(CHUNK_SIZE, rem))
            if not data:
                raise EOFError("Truncated chunked request body")
            up_writer.write(data)
            rem -= len(data)
        await up_writer.drain()


async def relay_fixed_body(reader: asyncio.StreamReader, up_writer: asyncio.StreamWriter, length: int) -> None:
    rem = length
    while rem > 0:
        data = await reader.read(min(CHUNK_SIZE, rem))
        if not data:
            raise EOFError("Truncated request body")
        up_writer.write(data)
        rem -= len(data)
    await up_writer.drain()


class ProxyServer:
    def __init__(self, upstream_host: str, upstream_port: int, valid_keys: list[str]):
        self.upstream_host = upstream_host
        self.upstream_port = upstream_port
        self.valid_keys = valid_keys

    async def handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        up_writer: asyncio.StreamWriter | None = None
        try:
            head = await asyncio.wait_for(read_http_head(reader), timeout=30.0)
            if head is None:
                return
            req_line, raw_headers, hdr_map = head
            parts = req_line.split(" ", 2)
            if len(parts) < 3:
                await send_json(writer, 400, "Bad Request", {"error": {"message": "Malformed HTTP request line"}})
                return
            method, target, version = parts
            path_only = target.split("?", 1)[0]

            # CORS preflight
            if method == "OPTIONS":
                writer.write(
                    b"HTTP/1.1 204 No Content\r\n"
                    b"Access-Control-Allow-Origin: *\r\n"
                    b"Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n"
                    b"Access-Control-Allow-Headers: Authorization, Content-Type, x-api-key, anthropic-version\r\n"
                    b"Content-Length: 0\r\n"
                    b"Connection: close\r\n\r\n"
                )
                await writer.drain()
                return

            # /health stays open for lightweight liveness checks (proxies status only)
            if path_only == "/health" and method == "GET":
                try:
                    ur, uw = await asyncio.wait_for(
                        asyncio.open_connection(self.upstream_host, self.upstream_port), timeout=3.0
                    )
                    uw.write(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
                    await uw.drain()
                    status_line = await asyncio.wait_for(ur.readline(), timeout=3.0)
                    uw.close()
                    if b" 200 " in status_line:
                        await send_json(writer, 200, "OK", {"status": "ok", "tls": True})
                    else:
                        await send_json(writer, 503, "Service Unavailable", {"status": "backend_not_ready", "tls": True})
                except Exception:
                    await send_json(writer, 503, "Service Unavailable", {"status": "backend_offline", "tls": True})
                return

            # Enforce API key on all other endpoints (/v1/*, /messages*, /responses*, /metrics, etc.)
            if not check_auth(hdr_map, self.valid_keys):
                await send_json(
                    writer,
                    401,
                    "Unauthorized",
                    {"error": {"message": "Invalid or missing API key", "type": "authentication_error"}},
                )
                return

            # Connect to local StrixFold server
            try:
                up_reader, up_writer = await asyncio.wait_for(
                    asyncio.open_connection(self.upstream_host, self.upstream_port), timeout=10.0
                )
            except Exception as e:
                await send_json(
                    writer,
                    502,
                    "Bad Gateway",
                    {"error": {"message": f"StrixFold backend offline on {self.upstream_host}:{self.upstream_port} ({e})", "type": "server_error"}},
                )
                return

            # Forward request head (strip hop-by-hop connection & auth headers so backend sees clean local request)
            out_lines = [f"{method} {target} HTTP/1.1"]
            for k, v in raw_headers:
                kl = k.lower()
                if kl in ("connection", "keep-alive", "proxy-connection", "authorization", "x-api-key"):
                    continue
                out_lines.append(f"{k}: {v}")
            out_lines.append("Connection: close")
            up_writer.write(("\r\n".join(out_lines) + "\r\n\r\n").encode("iso-8859-1"))
            await up_writer.drain()

            # Stream request body (if any)
            te = hdr_map.get("transfer-encoding", "").lower()
            cl = hdr_map.get("content-length")
            if "chunked" in te:
                await relay_chunked_body(reader, up_writer)
            elif cl is not None and int(cl) > 0:
                await relay_fixed_body(reader, up_writer, int(cl))

            # Forward response headers with Connection: close so pooled clients (Node undici/fetch) never hit stale-socket races
            up_head = await asyncio.wait_for(read_http_head(up_reader), timeout=UPSTREAM_TIMEOUT)
            if up_head is None:
                await send_json(writer, 502, "Bad Gateway", {"error": {"message": "Empty response from backend"}})
                return
            resp_line, resp_headers, _ = up_head
            out_resp = [resp_line]
            has_cors = False
            for k, v in resp_headers:
                kl = k.lower()
                if kl in ("connection", "keep-alive"):
                    continue
                if kl == "access-control-allow-origin":
                    has_cors = True
                out_resp.append(f"{k}: {v}")
            if not has_cors:
                out_resp.append("Access-Control-Allow-Origin: *")
            out_resp.append("Connection: close")
            writer.write(("\r\n".join(out_resp) + "\r\n\r\n").encode("iso-8859-1"))
            await writer.drain()

            # Stream upstream response body back to TLS client immediately (zero buffering for SSE)
            while True:
                data = await asyncio.wait_for(up_reader.read(CHUNK_SIZE), timeout=UPSTREAM_TIMEOUT)
                if not data:
                    break
                writer.write(data)
                await writer.drain()
        except (ConnectionResetError, BrokenPipeError, asyncio.IncompleteReadError, EOFError):
            pass
        except asyncio.TimeoutError:
            try:
                await send_json(writer, 504, "Gateway Timeout", {"error": {"message": "Upstream timeout"}})
            except Exception:
                pass
        except Exception as e:
            print(f"[https-proxy] error: {e}", file=sys.stderr, flush=True)
        finally:
            if up_writer is not None:
                try:
                    up_writer.close()
                    await up_writer.wait_closed()
                except Exception:
                    pass
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass


async def run_server(args: argparse.Namespace) -> None:
    valid_keys = load_api_keys(args.api_key_file)
    ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ssl_ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ssl_ctx.load_cert_chain(certfile=args.cert, keyfile=args.key)

    proxy = ProxyServer(args.upstream_host, args.upstream_port, valid_keys)
    servers = [
        await asyncio.start_server(
            proxy.handle_client,
            host=args.listen_host,
            port=args.listen_port,
            ssl=ssl_ctx,
            limit=1024 * 1024,
            backlog=128,
        )
    ]
    if args.http_port > 0:
        servers.append(
            await asyncio.start_server(
                proxy.handle_client,
                host=args.listen_host,
                port=args.http_port,
                limit=1024 * 1024,
                backlog=128,
            )
        )
    http_note = f" + http://{args.listen_host}:{args.http_port}" if args.http_port > 0 else ""
    print(
        f"[https-proxy] listening on https://{args.listen_host}:{args.listen_port}{http_note} -> "
        f"http://{args.upstream_host}:{args.upstream_port} (keys={len(valid_keys)})",
        flush=True,
    )
    stop_evt = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop_evt.set)
    try:
        await stop_evt.wait()
    finally:
        for s in servers:
            s.close()
        for s in servers:
            await s.wait_closed()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--listen-host", default="0.0.0.0")
    ap.add_argument("--listen-port", type=int, default=8443)
    ap.add_argument("--http-port", type=int, default=0, help="Optional LAN HTTP+API-Key port (e.g. 8080; 0=off)")
    ap.add_argument("--upstream-host", default="127.0.0.1")
    ap.add_argument("--upstream-port", type=int, default=18080)
    ap.add_argument("--cert", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--api-key-file", required=True)
    args = ap.parse_args()
    asyncio.run(run_server(args))


if __name__ == "__main__":
    main()
