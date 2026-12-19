#!/usr/bin/env python3
"""StrixFold Standalone HTTPS Relay, API Gateway & Family Web Chat Server.

Zero external dependencies (Python 3.10+ standard library only).
Runs cleanly on Windows (alongside IIS or behind IIS ARR) and Linux.

Two upstream modes (selected by UPSTREAM_URL in .env / environment):
  1) Direct intranet mode (e.g. UPSTREAM_URL=http://192.168.1.157:8080):
     Connects straight to StrixFold over your local LAN. Zero daemon needed on node0.
  2) Outbound reverse-tunnel mode (UPSTREAM_URL=tunnel):
     Accepts an outbound WSS/WS connection from tunnel_client.py on /_tunnel.
     Zero inbound ports required on your home router when hosted on an external VPS.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import hmac
import ipaddress
import json
import logging
import os
import secrets
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from http import HTTPStatus
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from protocol import (
    BodyTooLargeError,
    DEFAULT_MAX_BODY_BYTES,
    MSG_CANCEL,
    MSG_REQ_BODY,
    MSG_REQ_END,
    MSG_REQ_START,
    MSG_RESP_BODY,
    MSG_RESP_END,
    MSG_RESP_START,
    MSG_STREAM_ERR,
    OP_BINARY,
    OP_CLOSE,
    OP_PING,
    OP_PONG,
    ProtocolError,
    STREAM_CHUNK_SIZE,
    encode_http_chunk,
    iter_http_body,
    load_dotenv,
    pack_tunnel_msg,
    read_http_head,
    strip_hop_headers,
    unpack_tunnel_msg,
    ws_accept_key,
    ws_read_message,
    ws_send,
)

HERE = Path(__file__).resolve().parent
CHAT_HTML_PATH = HERE / "chat.html"

SESSION_COOKIE = "strix_session"
SESSION_TTL_S = 90 * 24 * 3600  # 90 days for hassle-free family login
LOGIN_MAX_FAILS = 5
LOGIN_WINDOW_S = 300
UPSTREAM_TIMEOUT_S = 1800.0     # allow long 524K/1M prefill waits
TUNNEL_PING_INTERVAL_S = 15.0
TUNNEL_PONG_TIMEOUT_S = 45.0

log = logging.getLogger("strixfold.relay")


ICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">
  <defs>
    <linearGradient id="g" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#2563eb"/>
      <stop offset="100%" stop-color="#0ea5e9"/>
    </linearGradient>
  </defs>
  <rect width="512" height="512" rx="112" fill="url(#g)"/>
  <path d="M128 164c0-26 21-46 46-46h164c26 0 46 20 46 46v126c0 26-20 46-46 46H228l-66 54c-7 6-18 1-18-8v-46h-16c-25 0-46-20-46-46V164z" fill="#fff" opacity="0.96"/>
  <circle cx="204" cy="227" r="18" fill="#2563eb"/>
  <circle cx="256" cy="227" r="18" fill="#2563eb"/>
  <circle cx="308" cy="227" r="18" fill="#2563eb"/>
</svg>
""".encode("utf-8")


@dataclass
class RelayConfig:
    listen_host: str = "0.0.0.0"
    listen_port: int = 8443
    upstream_url: str = "http://127.0.0.1:8080"
    upstream_api_key: str = ""
    upstream_insecure_tls: bool = False
    api_keys: list[str] = field(default_factory=list)
    tunnel_secret: str = ""
    chat_password: str = ""
    session_secret: str = ""
    app_title: str = "가족 AI 비서"
    tls_cert: str = ""
    tls_key: str = ""
    tls_reload_s: float = 60.0
    trust_proxy: bool = False
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES
    enable_chat_ui: bool = True

    @property
    def mode(self) -> str:
        return "tunnel" if self.upstream_url.strip().lower() == "tunnel" else "direct"

    @property
    def tls_enabled(self) -> bool:
        return bool(self.tls_cert and self.tls_key)

    @classmethod
    def from_env(cls) -> "RelayConfig":
        raw_keys = os.environ.get("API_KEYS", "")
        api_keys = [k.strip() for k in raw_keys.split(",") if k.strip()]
        session_secret = os.environ.get("SESSION_SECRET", "").strip()
        if not session_secret:
            session_secret = secrets.token_hex(32)
            log.warning("SESSION_SECRET is unset; generated ephemeral secret (logins reset on restart)")
        max_body_mb = float(os.environ.get("MAX_BODY_MIB", "36"))
        return cls(
            listen_host=os.environ.get("LISTEN_HOST", "0.0.0.0").strip(),
            listen_port=int(os.environ.get("LISTEN_PORT", "8443")),
            upstream_url=os.environ.get("UPSTREAM_URL", "http://127.0.0.1:8080").strip(),
            upstream_api_key=os.environ.get("UPSTREAM_API_KEY", "").strip(),
            upstream_insecure_tls=os.environ.get("UPSTREAM_INSECURE_TLS", "0").strip() in ("1", "true", "yes"),
            api_keys=api_keys,
            tunnel_secret=os.environ.get("TUNNEL_SECRET", "").strip(),
            chat_password=os.environ.get("CHAT_PASSWORD", "").strip(),
            session_secret=session_secret,
            app_title=os.environ.get("APP_TITLE", "가족 AI 비서").strip() or "가족 AI 비서",
            tls_cert=os.environ.get("TLS_CERT", "").strip(),
            tls_key=os.environ.get("TLS_KEY", "").strip(),
            tls_reload_s=float(os.environ.get("TLS_RELOAD_S", "60")),
            trust_proxy=os.environ.get("TRUST_PROXY", "0").strip() in ("1", "true", "yes"),
            max_body_bytes=int(max_body_mb * 1024 * 1024),
            enable_chat_ui=os.environ.get("ENABLE_CHAT_UI", "1").strip() not in ("0", "false", "no"),
        )


class TlsContextManager:
    """Manages TLS 1.2/1.3 SSLContext with automatic PEM hot-reload (for win-acme / certbot)."""

    def __init__(self, cert_path: str, key_path: str, reload_interval_s: float = 60.0) -> None:
        self.cert_path = Path(cert_path)
        self.key_path = Path(key_path)
        self.reload_interval_s = reload_interval_s
        self._mtime: tuple[int, int] = (0, 0)
        self.base_ctx = self._build_ctx()
        self.current_ctx = self.base_ctx
        self.base_ctx.sni_callback = self._on_sni
        self._mtime = self._stat()

    def _stat(self) -> tuple[int, int]:
        return (self.cert_path.stat().st_mtime_ns, self.key_path.stat().st_mtime_ns)

    def _build_ctx(self) -> ssl.SSLContext:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.load_cert_chain(str(self.cert_path), str(self.key_path))
        return ctx

    def _on_sni(self, ssl_sock: ssl.SSLObject, _server_name: str | None, _ctx: ssl.SSLContext) -> None:
        if self.current_ctx is not self.base_ctx:
            ssl_sock.context = self.current_ctx

    def check_reload(self) -> bool:
        try:
            st = self._stat()
        except OSError as exc:
            log.warning("TLS cert stat failed: %s", exc)
            return False
        if st == self._mtime:
            return False
        try:
            fresh = self._build_ctx()
            self.base_ctx.load_cert_chain(str(self.cert_path), str(self.key_path))
            self.current_ctx = fresh
            self._mtime = st
            log.info("Hot-reloaded TLS certificate from %s", self.cert_path)
            return True
        except Exception as exc:
            log.error("TLS certificate hot-reload failed (keeping previous cert): %s", exc)
            return False

    async def watch_loop(self) -> None:
        while True:
            await asyncio.sleep(self.reload_interval_s)
            self.check_reload()


class LoginRateLimiter:
    """In-memory per-IP login failure rate limiter."""

    def __init__(self, max_fails: int = LOGIN_MAX_FAILS, window_s: int = LOGIN_WINDOW_S) -> None:
        self.max_fails = max_fails
        self.window_s = window_s
        self._fails: dict[str, deque[float]] = {}

    def _prune(self, ip: str, now: float) -> deque[float]:
        q = self._fails.setdefault(ip, deque())
        cutoff = now - self.window_s
        while q and q[0] < cutoff:
            q.popleft()
        return q

    def is_blocked(self, ip: str) -> bool:
        return len(self._prune(ip, time.monotonic())) >= self.max_fails

    def record_failure(self, ip: str) -> None:
        q = self._prune(ip, time.monotonic())
        q.append(time.monotonic())

    def reset(self, ip: str) -> None:
        self._fails.pop(ip, None)


class TunnelSession:
    """Active outbound WebSocket tunnel session from home node0."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, peer: str) -> None:
        self.reader = reader
        self.writer = writer
        self.peer = peer
        self.send_lock = asyncio.Lock()
        self.streams: dict[int, asyncio.Queue[tuple[int, bytes] | None]] = {}
        self._next_id = 1
        self.closed = asyncio.Event()
        self.last_rx = time.monotonic()

    def alloc_stream(self) -> tuple[int, asyncio.Queue[tuple[int, bytes] | None]]:
        sid = self._next_id
        self._next_id = (self._next_id + 1) & 0xFFFFFFFF
        if self._next_id == 0:
            self._next_id = 1
        q: asyncio.Queue[tuple[int, bytes] | None] = asyncio.Queue(maxsize=256)
        self.streams[sid] = q
        return sid, q

    def release_stream(self, sid: int) -> None:
        self.streams.pop(sid, None)

    async def send_msg(self, msg_type: int, stream_id: int, payload: bytes = b"") -> None:
        if self.closed.is_set():
            raise ConnectionError("Tunnel session closed")
        await ws_send(self.writer, self.send_lock, OP_BINARY, pack_tunnel_msg(msg_type, stream_id, payload), mask=False)

    async def close(self, reason: str = "closing") -> None:
        if self.closed.is_set():
            return
        self.closed.set()
        for q in list(self.streams.values()):
            try:
                q.put_nowait(None)
            except asyncio.QueueFull:
                pass
        try:
            await ws_send(self.writer, self.send_lock, OP_CLOSE, b"", mask=False)
        except Exception:
            pass
        try:
            self.writer.close()
            await self.writer.wait_closed()
        except Exception:
            pass
        log.info("Tunnel session closed (%s): %s", self.peer, reason)

    async def run(self) -> None:
        ping_task = asyncio.create_task(self._ping_loop())
        try:
            while not self.closed.is_set():
                msg = await ws_read_message(self.reader, expect_masked=True)
                if msg is None:
                    break
                self.last_rx = time.monotonic()
                opcode, payload = msg
                if opcode == OP_PING:
                    await ws_send(self.writer, self.send_lock, OP_PONG, payload, mask=False)
                elif opcode == OP_PONG:
                    continue
                elif opcode == OP_CLOSE:
                    break
                elif opcode == OP_BINARY:
                    mtype, sid, data = unpack_tunnel_msg(payload)
                    q = self.streams.get(sid)
                    if q is not None:
                        await q.put((mtype, data))
        except (asyncio.CancelledError, ConnectionError, ProtocolError, OSError) as exc:
            log.warning("Tunnel session %s ended: %s", self.peer, exc)
        finally:
            ping_task.cancel()
            await self.close("reader exited")

    async def _ping_loop(self) -> None:
        try:
            while not self.closed.is_set():
                await asyncio.sleep(TUNNEL_PING_INTERVAL_S)
                if time.monotonic() - self.last_rx > TUNNEL_PONG_TIMEOUT_S:
                    log.warning("Tunnel session %s heartbeat timed out", self.peer)
                    await self.close("heartbeat timeout")
                    return
                await ws_send(self.writer, self.send_lock, OP_PING, b"ping", mask=False)
        except asyncio.CancelledError:
            return
        except Exception as exc:
            log.warning("Tunnel ping failed (%s): %s", self.peer, exc)
            await self.close("ping failed")


class RelayServer:
    """Standalone HTTPS Relay + Family Web Chat + OpenAI/Anthropic API Gateway."""

    def __init__(self, cfg: RelayConfig) -> None:
        self.cfg = cfg
        self.rate_limiter = LoginRateLimiter()
        self.tunnel: TunnelSession | None = None
        self.tls_mgr: TlsContextManager | None = None
        self._direct_health_cache: tuple[float, bool] = (0.0, False)
        self._chat_html: bytes = self._load_chat_html()

        if self.cfg.mode == "direct":
            parts = urlsplit(self.cfg.upstream_url)
            if parts.scheme not in ("http", "https") or not parts.hostname:
                raise ValueError(f"Invalid UPSTREAM_URL: {self.cfg.upstream_url!r}")
            self._up_scheme = parts.scheme
            self._up_host = parts.hostname
            self._up_port = parts.port or (443 if parts.scheme == "https" else 80)
            self._up_prefix = parts.path.rstrip("/")
        else:
            if not self.cfg.tunnel_secret:
                raise ValueError("UPSTREAM_URL=tunnel requires TUNNEL_SECRET to be set")
            self._up_scheme = ""
            self._up_host = ""
            self._up_port = 0
            self._up_prefix = ""

        if self.cfg.tls_enabled:
            self.tls_mgr = TlsContextManager(self.cfg.tls_cert, self.cfg.tls_key, self.cfg.tls_reload_s)

    def _load_chat_html(self) -> bytes:
        if CHAT_HTML_PATH.is_file():
            return CHAT_HTML_PATH.read_bytes()
        return b"<!doctype html><html><body><h1>chat.html missing</h1></body></html>"

    # ---- Auth & Cookies ----

    def _client_ip(self, writer: asyncio.StreamWriter, hdr_map: dict[str, str]) -> str:
        if self.cfg.trust_proxy:
            xff = hdr_map.get("x-forwarded-for", "")
            if xff:
                return xff.split(",", 1)[0].strip()
        peer = writer.get_extra_info("peername")
        return str(peer[0]) if peer else "unknown"

    def _is_secure_request(self, hdr_map: dict[str, str]) -> bool:
        if self.cfg.tls_enabled:
            return True
        if self.cfg.trust_proxy and hdr_map.get("x-forwarded-proto", "").lower() == "https":
            return True
        return False

    def _sign_session(self, exp: int) -> str:
        msg = f"strix-v1:{exp}".encode("ascii")
        sig = hmac.new(self.cfg.session_secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()
        return f"{exp}.{sig}"

    def _verify_session_cookie(self, hdr_map: dict[str, str]) -> bool:
        if not self.cfg.chat_password:
            return True
        raw_cookie = hdr_map.get("cookie", "")
        token = ""
        for part in raw_cookie.split(";"):
            part = part.strip()
            if part.startswith(SESSION_COOKIE + "="):
                token = part[len(SESSION_COOKIE) + 1:].strip()
                break
        if not token or "." not in token:
            return False
        exp_s, sig = token.split(".", 1)
        try:
            exp = int(exp_s)
        except ValueError:
            return False
        if exp < int(time.time()):
            return False
        expected = self._sign_session(exp).split(".", 1)[1]
        return hmac.compare_digest(sig, expected)

    def _check_api_key(self, hdr_map: dict[str, str]) -> bool:
        if not self.cfg.api_keys:
            return False
        cand = ""
        auth = hdr_map.get("authorization", "")
        if auth.lower().startswith("bearer "):
            cand = auth[7:].strip()
        elif "x-api-key" in hdr_map:
            cand = hdr_map["x-api-key"].strip()
        if not cand:
            return False
        return any(hmac.compare_digest(cand, k) for k in self.cfg.api_keys)

    def _check_tunnel_token(self, hdr_map: dict[str, str]) -> bool:
        if not self.cfg.tunnel_secret:
            return False
        cand = hdr_map.get("x-tunnel-token", "").strip()
        if not cand:
            auth = hdr_map.get("authorization", "")
            if auth.lower().startswith("bearer "):
                cand = auth[7:].strip()
        if not cand:
            return False
        return hmac.compare_digest(cand, self.cfg.tunnel_secret)

    # ---- Upstream health probe ----

    async def upstream_online(self) -> bool:
        if self.cfg.mode == "tunnel":
            return self.tunnel is not None and not self.tunnel.closed.is_set()
        now = time.monotonic()
        ts, cached = self._direct_health_cache
        if now - ts < 3.0:
            return cached
        ok = False
        try:
            ssl_ctx = self._direct_ssl_ctx()
            r, w = await asyncio.wait_for(
                asyncio.open_connection(self._up_host, self._up_port, ssl=ssl_ctx),
                timeout=2.0,
            )
            try:
                req = (
                    f"GET {self._up_prefix}/health HTTP/1.1\r\n"
                    f"Host: {self._up_host}:{self._up_port}\r\n"
                    f"Connection: close\r\n\r\n"
                ).encode("ascii")
                w.write(req)
                await w.drain()
                line = await asyncio.wait_for(r.readline(), timeout=2.0)
                ok = b" 200 " in line
            finally:
                w.close()
                await w.wait_closed()
        except Exception:
            ok = False
        self._direct_health_cache = (now, ok)
        return ok

    def _direct_ssl_ctx(self) -> ssl.SSLContext | None:
        if self._up_scheme != "https":
            return None
        ctx = ssl.create_default_context()
        if self.cfg.upstream_insecure_tls:
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
        return ctx

    # ---- HTTP response writers ----

    async def _send_response(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        body: bytes,
        *,
        content_type: str = "application/json; charset=utf-8",
        extra_headers: list[tuple[str, str]] | None = None,
        cors: bool = False,
    ) -> None:
        try:
            reason = HTTPStatus(status).phrase
        except ValueError:
            reason = "OK"
        hdrs = [
            ("Content-Type", content_type),
            ("Content-Length", str(len(body))),
            ("X-Content-Type-Options", "nosniff"),
            ("Referrer-Policy", "no-referrer"),
            ("Connection", "close"),
        ]
        if cors:
            hdrs.append(("Access-Control-Allow-Origin", "*"))
        if extra_headers:
            hdrs.extend(extra_headers)
        head = f"HTTP/1.1 {status} {reason}\r\n" + "".join(f"{k}: {v}\r\n" for k, v in hdrs) + "\r\n"
        writer.write(head.encode("iso-8859-1") + body)
        await writer.drain()

    async def _send_json(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        payload: dict[str, Any],
        *,
        extra_headers: list[tuple[str, str]] | None = None,
        cors: bool = False,
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        await self._send_response(writer, status, body, extra_headers=extra_headers, cors=cors)

    # ---- Upstream Forwarding (Direct & Tunnel) ----

    def _prepare_forward_headers(
        self,
        raw_headers: list[tuple[str, str]],
        *,
        target_path: str,
    ) -> list[tuple[str, str]]:
        cleaned = strip_hop_headers(raw_headers)
        out: list[tuple[str, str]] = []
        for k, v in cleaned:
            lk = k.lower()
            if lk in ("cookie", "authorization", "x-api-key", "content-length", "accept-encoding"):
                continue
            out.append((k, v))
        # Avoid compressed upstream responses so SSE chunks flush cleanly
        out.append(("Accept-Encoding", "identity"))
        if self.cfg.upstream_api_key:
            out.append(("Authorization", f"Bearer {self.cfg.upstream_api_key}"))
            if target_path.startswith("/v1/messages"):
                out.append(("x-api-key", self.cfg.upstream_api_key))
        return out

    async def _forward_direct(
        self,
        method: str,
        target_path: str,
        raw_headers: list[tuple[str, str]],
        hdr_map: dict[str, str],
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        *,
        cors: bool,
    ) -> None:
        fwd_headers = self._prepare_forward_headers(raw_headers, target_path=target_path)
        cl = hdr_map.get("content-length")
        te = hdr_map.get("transfer-encoding", "").lower()
        use_chunked_req = "chunked" in te
        has_fixed_req = (not use_chunked_req) and (cl is not None)

        if has_fixed_req:
            fwd_headers.append(("Content-Length", cl))
        elif use_chunked_req:
            fwd_headers.append(("Transfer-Encoding", "chunked"))

        try:
            up_r, up_w = await asyncio.wait_for(
                asyncio.open_connection(self._up_host, self._up_port, ssl=self._direct_ssl_ctx()),
                timeout=15.0,
            )
        except Exception as exc:
            log.warning("Direct upstream unavailable (%s:%s): %s", self._up_host, self._up_port, exc)
            await self._send_json(
                writer,
                503,
                {"error": {"message": "현재 집 AI 서버가 꺼져 있거나 응답하지 않습니다. 잠시 후 다시 시도해 주세요.", "type": "upstream_unavailable"}},
                cors=cors,
            )
            return

        try:
            full_path = f"{self._up_prefix}{target_path}"
            req_lines = [f"{method} {full_path} HTTP/1.1\r\n", f"Host: {self._up_host}:{self._up_port}\r\n"]
            for k, v in fwd_headers:
                req_lines.append(f"{k}: {v}\r\n")
            req_lines.append("Connection: close\r\n\r\n")
            up_w.write("".join(req_lines).encode("iso-8859-1"))
            await up_w.drain()

            if has_fixed_req or use_chunked_req:
                async for chunk in iter_http_body(reader, hdr_map, max_bytes=self.cfg.max_body_bytes):
                    if use_chunked_req:
                        up_w.write(encode_http_chunk(chunk))
                    else:
                        up_w.write(chunk)
                    await up_w.drain()
                if use_chunked_req:
                    up_w.write(b"0\r\n\r\n")
                    await up_w.drain()

            head = await asyncio.wait_for(read_http_head(up_r), timeout=UPSTREAM_TIMEOUT_S)
            if head is None:
                await self._send_json(writer, 502, {"error": {"message": "Empty upstream response"}}, cors=cors)
                return
            status_line, resp_headers, resp_map = head
            sp = status_line.split(" ", 2)
            status_code = int(sp[1]) if len(sp) >= 2 else 502
            reason = sp[2] if len(sp) >= 3 else ""

            out_headers = strip_hop_headers(resp_headers)
            out_headers = [(k, v) for k, v in out_headers if k.lower() not in ("content-length", "access-control-allow-origin")]
            is_sse = "text/event-stream" in resp_map.get("content-type", "").lower()
            out_headers.append(("X-Accel-Buffering", "no"))
            out_headers.append(("Cache-Control", "no-cache"))
            if cors:
                out_headers.append(("Access-Control-Allow-Origin", "*"))
            out_headers.append(("Transfer-Encoding", "chunked"))
            out_headers.append(("Connection", "close"))

            head_bytes = (
                f"HTTP/1.1 {status_code} {reason}\r\n"
                + "".join(f"{k}: {v}\r\n" for k, v in out_headers)
                + "\r\n"
            ).encode("iso-8859-1")
            writer.write(head_bytes)
            await writer.drain()

            read_eof = ("chunked" not in resp_map.get("transfer-encoding", "").lower()) and ("content-length" not in resp_map)
            async for chunk in iter_http_body(up_r, resp_map, max_bytes=0, read_until_eof=read_eof):
                writer.write(encode_http_chunk(chunk))
                await writer.drain()
                if is_sse:
                    await asyncio.sleep(0)
            writer.write(b"0\r\n\r\n")
            await writer.drain()
        except BodyTooLargeError:
            await self._send_json(writer, 413, {"error": {"message": "요청 크기가 최대 한도(36 MiB)를 초과했습니다."}}, cors=cors)
        except (ConnectionResetError, BrokenPipeError):
            pass
        except Exception as exc:
            log.warning("Direct forward error (%s %s): %s", method, target_path, exc)
        finally:
            try:
                up_w.close()
                await up_w.wait_closed()
            except Exception:
                pass

    async def _forward_tunnel(
        self,
        method: str,
        target_path: str,
        raw_headers: list[tuple[str, str]],
        hdr_map: dict[str, str],
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        *,
        cors: bool,
    ) -> None:
        session = self.tunnel
        if session is None or session.closed.is_set():
            await self._send_json(
                writer,
                503,
                {"error": {"message": "현재 집 AI 서버 터널이 연결되어 있지 않습니다. 잠시 후 다시 시도해 주세요.", "type": "tunnel_offline"}},
                cors=cors,
            )
            return

        fwd_headers = self._prepare_forward_headers(raw_headers, target_path=target_path)
        sid, queue = session.alloc_stream()
        sent_headers = False
        client_aborted = False

        try:
            meta = json.dumps({"method": method, "path": target_path, "headers": fwd_headers}).encode("utf-8")
            await session.send_msg(MSG_REQ_START, sid, meta)

            has_body = ("chunked" in hdr_map.get("transfer-encoding", "").lower()) or ("content-length" in hdr_map)
            if has_body:
                async for chunk in iter_http_body(reader, hdr_map, max_bytes=self.cfg.max_body_bytes):
                    await session.send_msg(MSG_REQ_BODY, sid, chunk)
            await session.send_msg(MSG_REQ_END, sid)

            while True:
                item = await asyncio.wait_for(queue.get(), timeout=UPSTREAM_TIMEOUT_S)
                if item is None:
                    if not sent_headers:
                        await self._send_json(
                            writer,
                            502,
                            {"error": {"message": "응답 수신 중 집 AI 서버 연결이 끊어졌습니다."}},
                            cors=cors,
                        )
                    break
                mtype, data = item
                if mtype == MSG_STREAM_ERR:
                    msg = data.decode("utf-8", errors="replace")
                    if not sent_headers:
                        await self._send_json(
                            writer,
                            503,
                            {"error": {"message": f"집 AI 서버 응답 오류: {msg}", "type": "upstream_error"}},
                            cors=cors,
                        )
                    break
                if mtype == MSG_RESP_START:
                    rmeta = json.loads(data.decode("utf-8"))
                    status_code = int(rmeta.get("status", 200))
                    reason = str(rmeta.get("reason", ""))
                    resp_headers = [(str(k), str(v)) for k, v in rmeta.get("headers", [])]
                    out_headers = strip_hop_headers(resp_headers)
                    out_headers = [(k, v) for k, v in out_headers if k.lower() not in ("content-length", "access-control-allow-origin")]
                    out_headers.append(("X-Accel-Buffering", "no"))
                    out_headers.append(("Cache-Control", "no-cache"))
                    if cors:
                        out_headers.append(("Access-Control-Allow-Origin", "*"))
                    out_headers.append(("Transfer-Encoding", "chunked"))
                    out_headers.append(("Connection", "close"))
                    head_bytes = (
                        f"HTTP/1.1 {status_code} {reason}\r\n"
                        + "".join(f"{k}: {v}\r\n" for k, v in out_headers)
                        + "\r\n"
                    ).encode("iso-8859-1")
                    writer.write(head_bytes)
                    await writer.drain()
                    sent_headers = True
                elif mtype == MSG_RESP_BODY:
                    if data and sent_headers:
                        writer.write(encode_http_chunk(data))
                        await writer.drain()
                elif mtype == MSG_RESP_END:
                    if sent_headers:
                        writer.write(b"0\r\n\r\n")
                        await writer.drain()
                    break
        except BodyTooLargeError:
            client_aborted = True
            if not sent_headers:
                await self._send_json(writer, 413, {"error": {"message": "요청 크기가 최대 한도(36 MiB)를 초과했습니다."}}, cors=cors)
        except (ConnectionResetError, BrokenPipeError):
            client_aborted = True
        except asyncio.TimeoutError:
            client_aborted = True
            if not sent_headers:
                await self._send_json(writer, 504, {"error": {"message": "AI 서버 응답 시간이 초과되었습니다."}}, cors=cors)
        except Exception as exc:
            client_aborted = True
            log.warning("Tunnel forward error (%s %s): %s", method, target_path, exc)
            if not sent_headers:
                await self._send_json(writer, 502, {"error": {"message": "릴레이 전송 오류가 발생했습니다."}}, cors=cors)
        finally:
            if client_aborted and not session.closed.is_set():
                try:
                    await session.send_msg(MSG_CANCEL, sid)
                except Exception:
                    pass
            session.release_stream(sid)

    async def _forward(
        self,
        method: str,
        target_path: str,
        raw_headers: list[tuple[str, str]],
        hdr_map: dict[str, str],
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        *,
        cors: bool,
    ) -> None:
        if self.cfg.mode == "tunnel":
            await self._forward_tunnel(method, target_path, raw_headers, hdr_map, reader, writer, cors=cors)
        else:
            await self._forward_direct(method, target_path, raw_headers, hdr_map, reader, writer, cors=cors)

    # ---- Tunnel Upgrade Handler ----

    async def _handle_tunnel_upgrade(
        self,
        hdr_map: dict[str, str],
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        if self.cfg.mode != "tunnel":
            await self._send_json(writer, 404, {"error": "Tunnel mode is disabled (UPSTREAM_URL != tunnel)"})
            return
        if not self._check_tunnel_token(hdr_map):
            log.warning("Rejected unauthorized tunnel connection from %s", self._client_ip(writer, hdr_map))
            await self._send_json(writer, 401, {"error": "Unauthorized tunnel token"})
            return
        ws_key = hdr_map.get("sec-websocket-key", "")
        if hdr_map.get("upgrade", "").lower() != "websocket" or not ws_key:
            await self._send_json(writer, 400, {"error": "Expected WebSocket upgrade"})
            return

        accept = ws_accept_key(ws_key)
        resp = (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
        ).encode("ascii")
        writer.write(resp)
        await writer.drain()

        peer = self._client_ip(writer, hdr_map)
        session = TunnelSession(reader, writer, peer)
        old = self.tunnel
        self.tunnel = session
        if old is not None and old is not session:
            asyncio.create_task(old.close("replaced by newer client"))
        log.info("Home tunnel connected from %s", peer)
        try:
            await session.run()
        finally:
            if self.tunnel is session:
                self.tunnel = None

    # ---- Main HTTP Client Handler ----

    async def handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        close_writer = True
        try:
            head = await asyncio.wait_for(read_http_head(reader), timeout=30.0)
            if head is None:
                return
            req_line, raw_headers, hdr_map = head
            parts = req_line.split(" ", 2)
            if len(parts) < 2:
                await self._send_json(writer, 400, {"error": "Malformed request line"})
                return
            method, raw_path = parts[0].upper(), parts[1]
            path = urlsplit(raw_path).path

            # 1) Outbound reverse tunnel WebSocket endpoint
            if method == "GET" and path == "/_tunnel":
                close_writer = False
                await self._handle_tunnel_upgrade(hdr_map, reader, writer)
                return

            # 2) CORS preflight for OpenAI/Anthropic API clients
            if method == "OPTIONS":
                resp = (
                    "HTTP/1.1 204 No Content\r\n"
                    "Access-Control-Allow-Origin: *\r\n"
                    "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                    "Access-Control-Allow-Headers: Authorization, Content-Type, x-api-key, anthropic-version\r\n"
                    "Access-Control-Max-Age: 86400\r\n"
                    "Connection: close\r\n\r\n"
                ).encode("ascii")
                writer.write(resp)
                await writer.drain()
                return

            # 3) Health probe (for IIS / monitoring)
            if method == "GET" and path == "/health":
                online = await self.upstream_online()
                await self._send_json(writer, 200, {"ok": True, "mode": self.cfg.mode, "upstream_online": online})
                return

            # 4) Web Chat UI + PWA assets
            if self.cfg.enable_chat_ui:
                if method == "GET" and path in ("/", "/index.html"):
                    await self._send_response(
                        writer,
                        200,
                        self._chat_html,
                        content_type="text/html; charset=utf-8",
                        extra_headers=[
                            ("X-Frame-Options", "DENY"),
                            ("Cache-Control", "no-cache"),
                        ],
                    )
                    return

                if method == "GET" and path == "/icon.svg":
                    await self._send_response(
                        writer,
                        200,
                        ICON_SVG,
                        content_type="image/svg+xml",
                        extra_headers=[("Cache-Control", "public, max-age=86400")],
                    )
                    return

                if method == "GET" and path == "/manifest.json":
                    manifest = {
                        "name": self.cfg.app_title,
                        "short_name": self.cfg.app_title,
                        "start_url": "/",
                        "display": "standalone",
                        "background_color": "#f8fafc",
                        "theme_color": "#2563eb",
                        "icons": [{"src": "/icon.svg", "sizes": "any", "type": "image/svg+xml"}],
                    }
                    await self._send_json(writer, 200, manifest)
                    return

                if method == "GET" and path == "/api/status":
                    authed = self._verify_session_cookie(hdr_map)
                    online = await self.upstream_online()
                    await self._send_json(
                        writer,
                        200,
                        {
                            "authenticated": authed,
                            "auth_required": bool(self.cfg.chat_password),
                            "upstream_online": online,
                            "app_title": self.cfg.app_title,
                            "mode": self.cfg.mode,
                        },
                    )
                    return

                if method == "POST" and path == "/auth/login":
                    ip = self._client_ip(writer, hdr_map)
                    if self.rate_limiter.is_blocked(ip):
                        await self._send_json(
                            writer,
                            429,
                            {"ok": False, "error": "로그인 시도가 너무 많습니다. 5분 뒤 다시 시도해 주세요."},
                        )
                        return
                    body = bytearray()
                    async for ch in iter_http_body(reader, hdr_map, max_bytes=16384):
                        body.extend(ch)
                    try:
                        payload = json.loads(body.decode("utf-8"))
                    except Exception:
                        await self._send_json(writer, 400, {"ok": False, "error": "잘못된 요청입니다."})
                        return
                    pw = str(payload.get("password", ""))
                    if self.cfg.chat_password and not hmac.compare_digest(pw, self.cfg.chat_password):
                        self.rate_limiter.record_failure(ip)
                        await self._send_json(writer, 401, {"ok": False, "error": "비밀번호가 올바르지 않습니다."})
                        return
                    self.rate_limiter.reset(ip)
                    exp = int(time.time()) + SESSION_TTL_S
                    token = self._sign_session(exp)
                    secure = "; Secure" if self._is_secure_request(hdr_map) else ""
                    cookie = f"{SESSION_COOKIE}={token}; Path=/; HttpOnly; SameSite=Lax; Max-Age={SESSION_TTL_S}{secure}"
                    await self._send_json(
                        writer,
                        200,
                        {"ok": True},
                        extra_headers=[("Set-Cookie", cookie)],
                    )
                    return

                if method == "POST" and path == "/auth/logout":
                    secure = "; Secure" if self._is_secure_request(hdr_map) else ""
                    cookie = f"{SESSION_COOKIE}=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0{secure}"
                    await self._send_json(writer, 200, {"ok": True}, extra_headers=[("Set-Cookie", cookie)])
                    return

                if path in ("/api/models", "/api/chat/completions"):
                    if not self._verify_session_cookie(hdr_map):
                        await self._send_json(writer, 401, {"error": {"message": "로그인이 필요합니다."}})
                        return
                    mapped = "/v1/models" if path == "/api/models" else "/v1/chat/completions"
                    await self._forward(method, mapped, raw_headers, hdr_map, reader, writer, cors=False)
                    return

            # 5) OpenAI & Anthropic Compatible API (/v1/*)
            if path == "/v1" or path.startswith("/v1/"):
                if not self._check_api_key(hdr_map):
                    await self._send_json(
                        writer,
                        401,
                        {"error": {"message": "Invalid or missing API key", "type": "authentication_error"}},
                        cors=True,
                    )
                    return
                await self._forward(method, raw_path, raw_headers, hdr_map, reader, writer, cors=True)
                return

            await self._send_json(writer, 404, {"error": {"message": "Not found"}})
        except (asyncio.TimeoutError, ConnectionResetError, BrokenPipeError, ProtocolError):
            pass
        except Exception as exc:
            log.exception("Unhandled client error: %s", exc)
        finally:
            if close_writer:
                try:
                    writer.close()
                    await writer.wait_closed()
                except Exception:
                    pass

    async def start(self) -> tuple[asyncio.Server, list[asyncio.Task[Any]]]:
        ssl_ctx = self.tls_mgr.base_ctx if self.tls_mgr else None
        server = await asyncio.start_server(
            self.handle_client,
            self.cfg.listen_host,
            self.cfg.listen_port,
            ssl=ssl_ctx,
            limit=1024 * 1024,
        )
        bg_tasks: list[asyncio.Task[Any]] = []
        if self.tls_mgr is not None:
            bg_tasks.append(asyncio.create_task(self.tls_mgr.watch_loop()))
        scheme = "https" if ssl_ctx else "http"
        log.info(
            "StrixFold Relay listening on %s://%s:%d (mode=%s, chat_ui=%s, api_keys=%d)",
            scheme,
            self.cfg.listen_host,
            self.cfg.listen_port,
            self.cfg.mode,
            "on" if self.cfg.enable_chat_ui else "off",
            len(self.cfg.api_keys),
        )
        if self.cfg.enable_chat_ui and not self.cfg.chat_password:
            log.warning("CHAT_PASSWORD is empty — Web Chat UI is accessible without a password!")
        if not self.cfg.api_keys:
            log.warning("API_KEYS is empty — all /v1/* API requests will return HTTP 401")
        return server, bg_tasks


async def run_forever(cfg: RelayConfig) -> None:
    relay = RelayServer(cfg)
    server, bg_tasks = await relay.start()
    stop_ev = asyncio.Event()
    loop = asyncio.get_running_loop()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_ev.set)
        except (NotImplementedError, RuntimeError):
            pass

    try:
        async with server:
            await stop_ev.wait()
    finally:
        for t in bg_tasks:
            t.cancel()
        if relay.tunnel is not None:
            await relay.tunnel.close("server shutdown")


def print_generated_secrets() -> None:
    print("# Copy these into your .env file:")
    print(f"API_KEYS=sk-strix-{secrets.token_hex(24)}")
    print(f"SESSION_SECRET={secrets.token_hex(32)}")
    print(f"TUNNEL_SECRET={secrets.token_hex(32)}")


def _prompt(label: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    try:
        val = input(f"{label}{suffix}: ").strip()
    except EOFError:
        return default
    return val if val else default


def find_openssl() -> str | None:
    """Locate openssl executable on Linux/macOS and Windows (PATH, Git for Windows, Conda, OpenSSL-Win64)."""
    found = shutil.which("openssl")
    if found:
        return found
    if os.name != "nt":
        return None
    py_dir = Path(sys.executable).resolve().parent
    prefix_dir = Path(sys.prefix).resolve()
    candidates = [
        Path(r"C:\Program Files\Git\usr\bin\openssl.exe"),
        Path(r"C:\Program Files\Git\mingw64\bin\openssl.exe"),
        Path(r"C:\Program Files (x86)\Git\usr\bin\openssl.exe"),
        py_dir / "Library" / "bin" / "openssl.exe",
        prefix_dir / "Library" / "bin" / "openssl.exe",
        Path(r"C:\Program Files\OpenSSL-Win64\bin\openssl.exe"),
        Path(r"C:\OpenSSL-Win64\bin\openssl.exe"),
    ]
    for p in candidates:
        if p.is_file():
            return str(p)
    return None


def detect_lan_ip() -> str:
    """Best-effort detection of this host's primary LAN IPv4 address without sending packets."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.settimeout(0.3)
            s.connect(("192.168.1.1", 80))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        pass
    try:
        ip = socket.gethostbyname(socket.gethostname())
        if ip and not ip.startswith("127."):
            return ip
    except OSError:
        pass
    return "127.0.0.1"


def _build_san_list(domains_csv: str) -> tuple[str, str]:
    """Return (cn, subjectAltName_value) supporting mixed IPs & hostnames separated by commas."""
    tokens = [t.strip() for t in domains_csv.replace(";", ",").split(",") if t.strip()]
    if not tokens:
        tokens = ["localhost"]
    cn = tokens[0]
    seen: list[str] = []

    def add(item: str) -> None:
        try:
            ipaddress.ip_address(item)
            entry = f"IP:{item}"
        except ValueError:
            entry = f"DNS:{item}"
        if entry not in seen:
            seen.append(entry)

    for tok in tokens:
        add(tok)
    add("127.0.0.1")
    add("localhost")
    return cn, ",".join(seen)


def generate_self_signed(cert_path: Path, key_path: Path, domains_csv: str) -> tuple[bool, str]:
    openssl = find_openssl()
    if not openssl:
        return False, "openssl 실행 파일을 찾지 못했습니다 (Git for Windows 또는 OpenSSL 설치 필요)."
    cert_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.parent.mkdir(parents=True, exist_ok=True)
    cn, san = _build_san_list(domains_csv)
    cmd = [
        openssl, "req", "-x509", "-newkey", "rsa:2048",
        "-keyout", str(key_path), "-out", str(cert_path),
        "-days", "3650", "-nodes",
        "-subj", f"/CN={cn}",
        "-addext", f"subjectAltName={san}",
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        return False, (res.stderr or "").strip() or f"openssl exit {res.returncode}"
    return True, f"CN={cn}, SAN={san}"


def _probe_upstream_quick(upstream_url: str, api_key: str) -> tuple[bool, str]:
    """Quick 1.5s connectivity probe during --init (non-fatal)."""
    base = upstream_url.rstrip("/")
    ctx = ssl._create_unverified_context() if base.startswith("https://") else None
    try:
        req = urllib.request.Request(f"{base}/health")
        with urllib.request.urlopen(req, timeout=1.5, context=ctx) as resp:
            if resp.status != 200:
                return False, f"/health HTTP {resp.status}"
    except Exception as exc:
        return False, f"연결 실패 ({exc})"
    try:
        hdrs = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        req2 = urllib.request.Request(f"{base}/v1/models", headers=hdrs)
        with urllib.request.urlopen(req2, timeout=1.5, context=ctx) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
            ids = [m.get("id", "") for m in data.get("data", [])]
            return True, f"정상 연결! 모델: {', '.join(ids) or 'ok'}"
    except urllib.error.HTTPError as exc:
        if exc.code == 401:
            return False, "/health는 OK이지만 UPSTREAM_API_KEY가 일치하지 않습니다 (HTTP 401)"
        return False, f"/v1/models HTTP {exc.code}"
    except Exception as exc:
        return False, f"/v1/models 확인 실패 ({exc})"


def run_init_wizard(env_path: str | Path, *, force: bool = False) -> int:
    target = Path(env_path)
    if target.exists() and not force:
        ans = _prompt(f"기존 설정 파일이 이미 있습니다 ({target}). 덮어쓸까요? (y/N)", "N")
        if ans.lower() not in ("y", "yes"):
            print("취소되었습니다. 기존 .env를 유지합니다.")
            return 0

    lan_ip = detect_lan_ip()
    host_name = socket.gethostname()

    print("")
    print("============================================================")
    print("  StrixFold Relay 초기 설정 마법사 (--init)")
    print("============================================================")
    print("  [1] 같은 인트라넷 직결 (Windows IIS/서버 ↔ LAN StrixFold) [추천]")
    print("  [2] 외부 VPS 아웃바운드 터널 (집 공유기 포트개방 0)")
    mode_sel = _prompt("연결 모드 선택 (1 또는 2)", "1")

    upstream_url = "tunnel"
    upstream_api_key = ""
    tunnel_secret = secrets.token_hex(32)

    if mode_sel != "2":
        upstream_url = _prompt("StrixFold node0 LAN 주소 (UPSTREAM_URL)", "http://192.168.1.157:8080")
        upstream_api_key = _prompt("node0 프록시 API Key (UPSTREAM_API_KEY, 없으면 Enter)", "")
        ok_up, msg_up = _probe_upstream_quick(upstream_url, upstream_api_key)
        print(f"  [{'OK' if ok_up else 'WARN'}] 업스트림 점검: {msg_up}")

    print("")
    print("  [1] Python 단독 HTTPS (:8443) + 공인 Let's Encrypt PEM (win-acme / certbot) [추천]")
    print("  [2] IIS 443 / Nginx / Caddy 리버스 프록시 뒤 (127.0.0.1:8088, HTTPS는 웹서버 처리)")
    print("  [3] 테스트용 Self-Signed HTTPS (:8443, OpenSSL 자동 생성)")
    tls_sel = _prompt("HTTPS 방식 선택 (1 / 2 / 3)", "3")

    listen_host = "0.0.0.0"
    listen_port = "8443"
    tls_cert = ""
    tls_key = ""
    trust_proxy = "0"

    if tls_sel == "2":
        listen_host = "127.0.0.1"
        listen_port = _prompt("로컬 리슨 포트", "8088")
        trust_proxy = "1"
    elif tls_sel == "3":
        listen_port = _prompt("HTTPS 포트", "8443")
        default_san = f"{lan_ip},{host_name}" if lan_ip != "127.0.0.1" else "localhost"
        domains_csv = _prompt("인증서 IP/도메인 (쉼표로 여러 개 가능)", default_san)
        certs_dir = target.parent / "certs"
        cpath = certs_dir / "selfsigned-cert.pem"
        kpath = certs_dir / "selfsigned-key.pem"
        ok_cert, cert_msg = generate_self_signed(cpath, kpath, domains_csv)
        tls_cert = str(cpath)
        tls_key = str(kpath)
        if ok_cert:
            print(f"  [OK] Self-Signed 인증서 생성 완료 ({cert_msg})")
            print(f"       cert: {cpath}")
        else:
            print(f"  [WARN] 인증서 자동 생성 실패: {cert_msg}")
            print("         relay_ctl.bat cert 메뉴에서 다시 생성할 수 있습니다.")
    else:
        listen_port = _prompt("HTTPS 포트", "8443")
        tls_cert = _prompt("공인 PEM 인증서 경로 (TLS_CERT, 나중에 입력 가능)", "")
        tls_key = _prompt("공인 PEM 개인키 경로 (TLS_KEY, 나중에 입력 가능)", "")

    print("")
    print("  [1] Chat API (/v1/*) + 내장 웹 채팅 UI (/) 모두 사용")
    print("  [2] 순수 Chat API (/v1/*) 전용 (API Key만 사용, 웹 채팅 페이지 닫힘)")
    ui_sel = _prompt("사용 방식 선택 (1 또는 2)", "1")
    enable_chat_ui = "0" if ui_sel == "2" else "1"

    app_title = "가족 AI 비서"
    chat_password = ""
    if enable_chat_ui == "1":
        app_title = _prompt("웹 채팅 화면 이름 (APP_TITLE)", "가족 AI 비서")
        chat_password = _prompt("웹 채팅 로그인 비밀번호 (CHAT_PASSWORD, Enter 시 자동 생성)", "")
        if not chat_password:
            chat_password = secrets.token_urlsafe(9)
            print(f"  [INFO] 비밀번호 미입력 -> 자동 생성됨: {chat_password}")

    api_key = f"sk-strix-{secrets.token_hex(24)}"
    session_secret = secrets.token_hex(32)

    lines = [
        "# Generated by: python relay_server.py --init",
        f"LISTEN_HOST={listen_host}",
        f"LISTEN_PORT={listen_port}",
        "",
        f"UPSTREAM_URL={upstream_url}",
        f"UPSTREAM_API_KEY={upstream_api_key}",
        "UPSTREAM_INSECURE_TLS=0",
        "",
        f"API_KEYS={api_key}",
        "",
        f"ENABLE_CHAT_UI={enable_chat_ui}",
        f"APP_TITLE={app_title}",
        f"CHAT_PASSWORD={chat_password}",
        f"SESSION_SECRET={session_secret}",
        "",
        f"TLS_CERT={tls_cert}",
        f"TLS_KEY={tls_key}",
        "TLS_RELOAD_S=60",
        f"TRUST_PROXY={trust_proxy}",
        "MAX_BODY_MIB=36",
    ]
    if upstream_url == "tunnel":
        lines.extend(["", f"TUNNEL_SECRET={tunnel_secret}"])

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        os.chmod(target, 0o600)
    except OSError:
        pass

    print("")
    print("============================================================")
    print(f"  설정 완료: {target}")
    print("============================================================")
    print(f"  외부 API Key (/v1/*) : {api_key}")
    if enable_chat_ui == "1":
        print(f"  웹 채팅 비밀번호 (/) : {chat_password}")
    else:
        print("  웹 채팅 UI (/)       : 비활성 (순수 API 전용 모드)")
    if upstream_url == "tunnel":
        print(f"  터널 비밀키          : {tunnel_secret}")
    print("")
    print("  다음 단계 (Windows 원클릭 헬퍼):")
    print("    relay_ctl.bat            (대화형 메뉴: 시작/방화벽/인증서/진단/서비스)")
    print("    relay_ctl.bat start      (백그라운드 시작)")
    print("    relay_ctl.bat test       (로컬 HTTPS + 업스트림 + API Key 자가진단)")
    print("============================================================")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="StrixFold Standalone HTTPS Relay & Family Chat Server")
    parser.add_argument("--env", default=str(HERE / ".env"), help="Path to .env config file (default: ./relay/.env)")
    parser.add_argument("--init", action="store_true", help="Interactive setup wizard to create .env and generate keys")
    parser.add_argument("--force", action="store_true", help="Overwrite existing .env without prompting (with --init)")
    parser.add_argument("--gen-secrets", action="store_true", help="Generate random secrets for .env and exit")
    parser.add_argument("--log-level", default=os.environ.get("LOG_LEVEL", "INFO"))
    args = parser.parse_args()

    if args.gen_secrets:
        print_generated_secrets()
        return

    if args.init:
        sys.exit(run_init_wizard(args.env, force=args.force))

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    load_dotenv(args.env)
    cfg = RelayConfig.from_env()
    try:
        asyncio.run(run_forever(cfg))
    except KeyboardInterrupt:
        log.info("Shutting down relay server...")


if __name__ == "__main__":
    main()
