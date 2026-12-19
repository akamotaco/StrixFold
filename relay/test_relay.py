#!/usr/bin/env python3
"""End-to-end automated test suite for StrixFold Standalone Relay (Direct + WSS Tunnel modes).

Uses only Python standard library (+ openssl CLI when available for real TLS 1.3 testing).
Run: python3 test_relay.py
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import ssl
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from protocol import (
    OP_BINARY,
    _xor_mask,
    encode_http_chunk,
    encode_ws_frame,
    iter_http_body,
    read_http_head,
    ws_read_message,
)
from relay_server import RelayConfig, RelayServer
from tunnel_client import TunnelClient


class MockStrixFold:
    """Mock StrixFold HTTP/1.1 + SSE backend verifying headers, streaming, and cancellation."""

    def __init__(self, expected_upstream_key: str = "") -> None:
        self.expected_key = expected_upstream_key
        self.seen_auth: list[str] = []
        self.cancelled_streams = 0
        self.server: asyncio.Server | None = None
        self.port = 0

    async def start(self) -> None:
        self.server = await asyncio.start_server(self._handle, "127.0.0.1", 0, limit=1024 * 1024)
        self.port = self.server.sockets[0].getsockname()[1]

    async def stop(self) -> None:
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            head = await read_http_head(reader)
            if head is None:
                return
            req_line, _raw, hdrs = head
            method, path, _ = req_line.split(" ", 2)
            auth = hdrs.get("authorization", "")
            self.seen_auth.append(auth)

            if path == "/health":
                body = b'{"ok":true}'
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
                    + body
                )
                await writer.drain()
                return

            if self.expected_key and auth != f"Bearer {self.expected_key}":
                body = b'{"error":"bad upstream key"}'
                writer.write(
                    b"HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\n"
                    + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
                    + body
                )
                await writer.drain()
                return

            if method == "GET" and path == "/v1/models":
                body = json.dumps({"object": "list", "data": [{"id": "dsv41-fitq-unbound"}]}).encode("utf-8")
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
                    + body
                )
                await writer.drain()
                return

            if method == "POST" and path == "/v1/chat/completions":
                raw_body = bytearray()
                async for ch in iter_http_body(reader, hdrs):
                    raw_body.extend(ch)
                req = json.loads(raw_body.decode("utf-8"))
                tag = str(req.get("tag", "ok"))
                slow = bool(req.get("slow", False))
                body_len = len(raw_body)

                writer.write(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: text/event-stream\r\n"
                    b"Transfer-Encoding: chunked\r\n"
                    b"Connection: close\r\n\r\n"
                )
                await writer.drain()

                tokens = [f"{tag}-0", f"{tag}-1", f"{tag}-len{body_len}"]
                if slow:
                    tokens = [f"slow-{i}" for i in range(40)]
                try:
                    for tok in tokens:
                        ev = f'data: {json.dumps({"choices":[{"delta":{"content":tok}}]})}\n\n'.encode("utf-8")
                        writer.write(encode_http_chunk(ev))
                        await writer.drain()
                        await asyncio.sleep(0.03 if slow else 0.005)
                    writer.write(encode_http_chunk(b"data: [DONE]\n\n"))
                    writer.write(b"0\r\n\r\n")
                    await writer.drain()
                except (ConnectionResetError, BrokenPipeError):
                    self.cancelled_streams += 1
                return

            writer.write(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            await writer.drain()
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass


async def http_request(
    host: str,
    port: int,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
    use_tls: bool = False,
) -> tuple[int, dict[str, str], bytes]:
    ssl_ctx = None
    if use_tls:
        ssl_ctx = ssl.create_default_context()
        ssl_ctx.check_hostname = False
        ssl_ctx.verify_mode = ssl.CERT_NONE
    r, w = await asyncio.open_connection(host, port, ssl=ssl_ctx, server_hostname=host if ssl_ctx else None)
    try:
        hdrs = {"Host": f"{host}:{port}", "Connection": "close"}
        if headers:
            hdrs.update(headers)
        if body is not None:
            hdrs["Content-Length"] = str(len(body))
        raw = f"{method} {path} HTTP/1.1\r\n" + "".join(f"{k}: {v}\r\n" for k, v in hdrs.items()) + "\r\n"
        w.write(raw.encode("iso-8859-1"))
        if body:
            w.write(body)
        await w.drain()

        head = await read_http_head(r)
        assert head is not None, "Empty HTTP response"
        status_line, _raw_h, resp_map = head
        status = int(status_line.split(" ", 2)[1])
        out = bytearray()
        read_eof = ("chunked" not in resp_map.get("transfer-encoding", "").lower()) and ("content-length" not in resp_map)
        async for ch in iter_http_body(r, resp_map, max_bytes=0, read_until_eof=read_eof):
            out.extend(ch)
        return status, resp_map, bytes(out)
    finally:
        w.close()
        await w.wait_closed()


def make_temp_cert(tmpdir: Path) -> tuple[str, str] | None:
    if not shutil.which("openssl"):
        return None
    cert = tmpdir / "cert.pem"
    key = tmpdir / "key.pem"
    subprocess.run(
        [
            "openssl", "req", "-x509", "-newkey", "rsa:2048",
            "-keyout", str(key), "-out", str(cert),
            "-days", "1", "-nodes", "-subj", "/CN=localhost",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return str(cert), str(key)


async def test_protocol_units() -> None:
    for n in (0, 1, 2, 3, 4, 5, 7, 125, 126, 127, 1024, 65537):
        data = os.urandom(n)
        key = os.urandom(4)
        masked = _xor_mask(data, key)
        assert _xor_mask(masked, key) == data, f"XOR roundtrip failed for n={n}"
        frame = encode_ws_frame(OP_BINARY, data, mask=True)
        sr = asyncio.StreamReader()
        sr.feed_data(frame)
        sr.feed_eof()
        op, out = await ws_read_message(sr, expect_masked=True)
        assert op == OP_BINARY and out == data, f"WS roundtrip failed for n={n}"
    print("[PASS] protocol_units (XOR + RFC 6455 framing)")


async def test_direct_mode(cert_pair: tuple[str, str] | None) -> None:
    mock = MockStrixFold(expected_upstream_key="internal-node0-key")
    await mock.start()

    use_tls = cert_pair is not None
    cfg = RelayConfig(
        listen_host="127.0.0.1",
        listen_port=0,
        upstream_url=f"http://127.0.0.1:{mock.port}",
        upstream_api_key="internal-node0-key",
        api_keys=["ext-key-1", "ext-key-2"],
        chat_password="mom-password-123",
        session_secret="test-session-secret",
        app_title="테스트 AI",
        tls_cert=cert_pair[0] if cert_pair else "",
        tls_key=cert_pair[1] if cert_pair else "",
        trust_proxy=True,
    )
    relay = RelayServer(cfg)
    srv, bg = await relay.start()
    port = srv.sockets[0].getsockname()[1]

    try:
        # 1. Health & Web UI assets
        st, _, body = await http_request("127.0.0.1", port, "GET", "/health", use_tls=use_tls)
        assert st == 200 and json.loads(body)["upstream_online"] is True
        st, _, html = await http_request("127.0.0.1", port, "GET", "/", use_tls=use_tls)
        assert st == 200 and b"prompt-input" in html
        st, _, man = await http_request("127.0.0.1", port, "GET", "/manifest.json", use_tls=use_tls)
        assert st == 200 and json.loads(man)["name"] == "테스트 AI"

        # 2. API auth enforcement + upstream key isolation
        st, _, _ = await http_request("127.0.0.1", port, "GET", "/v1/models", use_tls=use_tls)
        assert st == 401
        st, _, _ = await http_request("127.0.0.1", port, "GET", "/v1/models", headers={"Authorization": "Bearer wrong"}, use_tls=use_tls)
        assert st == 401
        st, _, body = await http_request("127.0.0.1", port, "GET", "/v1/models", headers={"Authorization": "Bearer ext-key-2"}, use_tls=use_tls)
        assert st == 200 and "dsv41-fitq-unbound" in body.decode()
        assert all(a in ("", "Bearer internal-node0-key") for a in mock.seen_auth), "External key leaked to upstream!"

        # 3. Large multimodal payload (1.5 MiB) + SSE streaming
        big_payload = json.dumps({"tag": "direct", "img_dummy": "A" * (1500 * 1024)}).encode("utf-8")
        st, _, sse = await http_request(
            "127.0.0.1", port, "POST", "/v1/chat/completions",
            headers={"Authorization": "Bearer ext-key-1", "Content-Type": "application/json"},
            body=big_payload,
            use_tls=use_tls,
        )
        assert st == 200
        text = sse.decode("utf-8")
        assert "direct-0" in text and f"direct-len{len(big_payload)}" in text and "[DONE]" in text

        # 4. Web UI cookie login + brute-force lockout + /api/chat/completions
        st, _, _ = await http_request("127.0.0.1", port, "GET", "/api/models", use_tls=use_tls)
        assert st == 401
        for _ in range(5):
            st, _, _ = await http_request(
                "127.0.0.1", port, "POST", "/auth/login",
                headers={"X-Forwarded-For": "203.0.113.10", "Content-Type": "application/json"},
                body=b'{"password":"nope"}',
                use_tls=use_tls,
            )
            assert st == 401
        st, _, _ = await http_request(
            "127.0.0.1", port, "POST", "/auth/login",
            headers={"X-Forwarded-For": "203.0.113.10", "Content-Type": "application/json"},
            body=b'{"password":"mom-password-123"}',
            use_tls=use_tls,
        )
        assert st == 429, f"Expected rate limit 429, got {st}"

        st, hdrs, _ = await http_request(
            "127.0.0.1", port, "POST", "/auth/login",
            headers={"X-Forwarded-For": "203.0.113.11", "Content-Type": "application/json"},
            body=b'{"password":"mom-password-123"}',
            use_tls=use_tls,
        )
        assert st == 200
        set_cookie = hdrs.get("set-cookie", "")
        assert "strix_session=" in set_cookie and "HttpOnly" in set_cookie
        cookie_val = set_cookie.split(";", 1)[0]

        st, _, sse = await http_request(
            "127.0.0.1", port, "POST", "/api/chat/completions",
            headers={"Cookie": cookie_val, "Content-Type": "application/json"},
            body=b'{"tag":"mom"}',
            use_tls=use_tls,
        )
        assert st == 200 and "mom-0" in sse.decode() and "[DONE]" in sse.decode()

        # 5. TLS hot-reload check
        if cert_pair and relay.tls_mgr is not None:
            p = Path(cert_pair[0])
            st_old = p.stat()
            os.utime(p, ns=(st_old.st_atime_ns, st_old.st_mtime_ns + 1_000_000_000))
            assert relay.tls_mgr.check_reload() is True
            st, _, _ = await http_request("127.0.0.1", port, "GET", "/health", use_tls=True)
            assert st == 200

        # 6. Upstream offline -> friendly 503
        await mock.stop()
        relay._direct_health_cache = (0.0, False)
        st, _, body = await http_request(
            "127.0.0.1", port, "POST", "/api/chat/completions",
            headers={"Cookie": cookie_val, "Content-Type": "application/json"},
            body=b'{"tag":"off"}',
            use_tls=use_tls,
        )
        assert st == 503 and "꺼져" in body.decode("utf-8")
        print(f"[PASS] direct_mode (TLS={'on+hotreload' if use_tls else 'off'}, auth, 1.5MiB SSE, cookie, lockout, 503)")
    finally:
        for t in bg:
            t.cancel()
        srv.close()
        await srv.wait_closed()
        await mock.stop()


async def test_tunnel_mode(cert_pair: tuple[str, str] | None) -> None:
    mock = MockStrixFold(expected_upstream_key="local-key")
    await mock.start()

    use_tls = cert_pair is not None
    cfg = RelayConfig(
        listen_host="127.0.0.1",
        listen_port=0,
        upstream_url="tunnel",
        tunnel_secret="super-secret-tunnel-token-256bit",
        api_keys=["ext-tunnel-key"],
        chat_password="family",
        session_secret="tunnel-sess-sec",
        tls_cert=cert_pair[0] if cert_pair else "",
        tls_key=cert_pair[1] if cert_pair else "",
    )
    relay = RelayServer(cfg)
    srv, bg = await relay.start()
    port = srv.sockets[0].getsockname()[1]

    scheme_ws = "wss" if use_tls else "ws"
    client = TunnelClient(
        f"{scheme_ws}://127.0.0.1:{port}/_tunnel",
        "super-secret-tunnel-token-256bit",
        f"http://127.0.0.1:{mock.port}",
        local_api_key="local-key",
        insecure_tls=True,
    )
    client_task: asyncio.Task | None = None

    try:
        # 1. Offline before tunnel connects
        st, _, body = await http_request("127.0.0.1", port, "GET", "/v1/models", headers={"Authorization": "Bearer ext-tunnel-key"}, use_tls=use_tls)
        assert st == 503 and "tunnel_offline" in body.decode()

        # 2. Unauthorized tunnel attempt rejected with 401
        st, _, _ = await http_request("127.0.0.1", port, "GET", "/_tunnel", headers={"X-Tunnel-Token": "wrong"}, use_tls=use_tls)
        assert st == 401

        # 3. Connect outbound WSS tunnel client
        client_task = asyncio.create_task(client.run_forever())
        for _ in range(50):
            if await relay.upstream_online():
                break
            await asyncio.sleep(0.05)
        assert await relay.upstream_online(), "Tunnel client failed to connect"

        # 4. 4 simultaneous multiplexed SSE streams over single WSS tunnel
        async def run_stream(i: int) -> None:
            payload = json.dumps({"tag": f"par{i}", "pad": "B" * (200 * 1024 if i == 0 else 1024)}).encode("utf-8")
            st2, _, sse2 = await http_request(
                "127.0.0.1", port, "POST", "/v1/chat/completions",
                headers={"Authorization": "Bearer ext-tunnel-key", "Content-Type": "application/json"},
                body=payload,
                use_tls=use_tls,
            )
            assert st2 == 200
            txt = sse2.decode("utf-8")
            assert f"par{i}-0" in txt and f"par{i}-1" in txt and f"par{i}-len{len(payload)}" in txt and "[DONE]" in txt

        await asyncio.gather(*(run_stream(i) for i in range(4)))

        # 5. Mid-stream client cancel propagates MSG_CANCEL to node0
        ssl_ctx = None
        if use_tls:
            ssl_ctx = ssl.create_default_context()
            ssl_ctx.check_hostname = False
            ssl_ctx.verify_mode = ssl.CERT_NONE
        r, w = await asyncio.open_connection("127.0.0.1", port, ssl=ssl_ctx, server_hostname="127.0.0.1" if ssl_ctx else None)
        body_c = b'{"tag":"cancel","slow":true}'
        req_c = (
            f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
            f"Authorization: Bearer ext-tunnel-key\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(body_c)}\r\nConnection: close\r\n\r\n"
        ).encode("ascii") + body_c
        w.write(req_c)
        await w.drain()
        # Read response headers + first SSE chunk, then abruptly disconnect
        _ = await read_http_head(r)
        _ = await r.read(128)
        w.close()
        await w.wait_closed()
        await asyncio.sleep(0.25)
        assert mock.cancelled_streams >= 1, "Expected upstream cancellation after client disconnect"

        print(f"[PASS] tunnel_mode ({scheme_ws.upper()}, 401 guard, 4x concurrent SSE mux, 200KiB upload, mid-stream cancel)")
    finally:
        client.stop()
        if client_task is not None:
            client_task.cancel()
            await asyncio.gather(client_task, return_exceptions=True)
        for t in bg:
            t.cancel()
        if relay.tunnel is not None:
            await relay.tunnel.close("test done")
        srv.close()
        await srv.wait_closed()
        await mock.stop()


async def test_init_wizard() -> None:
    relay_py = str(Path(__file__).resolve().parent / "relay_server.py")
    with tempfile.TemporaryDirectory() as td:
        env_file = Path(td) / ".env"
        # Mode 1 (direct), HTTPS 3 (self-signed), port 8443, multi-SAN IP+DNS, UI=1 (API+chat), title, custom pw
        answers = "1\nhttp://127.0.0.1:9\nnode0-internal-key\n3\n8443\n192.168.1.22,mimnas\n1\n우리집 AI\nmom-pw\n"
        res = subprocess.run(
            [sys.executable, relay_py, "--init", "--env", str(env_file)],
            input=answers,
            text=True,
            capture_output=True,
            check=True,
        )
        assert env_file.is_file(), "Expected --init to create .env"
        txt = env_file.read_text(encoding="utf-8")
        assert "UPSTREAM_URL=http://127.0.0.1:9" in txt
        assert "API_KEYS=sk-strix-" in txt
        assert "ENABLE_CHAT_UI=1" in txt
        assert "CHAT_PASSWORD=mom-pw" in txt
        assert "APP_TITLE=우리집 AI" in txt
        assert "외부 API Key" in res.stdout
        if shutil.which("openssl"):
            cpath = Path(td) / "certs" / "selfsigned-cert.pem"
            assert cpath.is_file()
            assert (Path(td) / "certs" / "selfsigned-key.pem").is_file()
            x509 = subprocess.check_output(
                ["openssl", "x509", "-in", str(cpath), "-noout", "-ext", "subjectAltName"],
                text=True,
            )
            assert "192.168.1.22" in x509 and "mimnas" in x509

        # API-only mode (ui_sel=2 -> ENABLE_CHAT_UI=0, no CHAT_PASSWORD prompt)
        env_api = Path(td) / ".env.api"
        answers_api = "1\nhttp://127.0.0.1:9\n\n2\n8088\n2\n"
        subprocess.run(
            [sys.executable, relay_py, "--init", "--env", str(env_api)],
            input=answers_api,
            text=True,
            capture_output=True,
            check=True,
        )
        txt_api = env_api.read_text(encoding="utf-8")
        assert "ENABLE_CHAT_UI=0" in txt_api
        assert "LISTEN_PORT=8088" in txt_api
        assert "TRUST_PROXY=1" in txt_api
    print("[PASS] init_wizard (--init API+chat, API-only, random API_KEYS, multi-SAN self-signed cert)")


async def test_helper_e2e(cert_pair: tuple[Path, Path]) -> None:
    import socket
    import relay_helper

    mock = MockStrixFold("internal-key-secret")
    await mock.start()
    helper_py = str(Path(__file__).resolve().parent / "relay_helper.py")
    cert_path, key_path = cert_pair
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with tempfile.TemporaryDirectory() as td:
        env_file = Path(td) / ".env"
        env_file.write_text(
            "\n".join([
                "LISTEN_HOST=127.0.0.1",
                f"LISTEN_PORT={port}",
                f"UPSTREAM_URL=http://127.0.0.1:{mock.port}",
                "UPSTREAM_API_KEY=internal-key-secret",
                "API_KEYS=sk-strix-helper-test-key",
                "ENABLE_CHAT_UI=0",
                f"TLS_CERT={cert_path}",
                f"TLS_KEY={key_path}",
                "TRUST_PROXY=0",
            ]) + "\n",
            encoding="utf-8",
        )
        # Verify update_env_values preserves existing keys and updates in-place
        relay_helper.update_env_values(env_file, {"ENABLE_CHAT_UI": "1", "NEW_KEY": "ok"})
        parsed = relay_helper.read_env_dict(env_file)
        assert parsed["ENABLE_CHAT_UI"] == "1" and parsed["NEW_KEY"] == "ok" and parsed["API_KEYS"] == "sk-strix-helper-test-key"

        # Start, test, info, stop via relay_helper.py CLI (in thread so MockStrixFold event loop serves requests)
        def run_cli(*cli_args: str) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                [sys.executable, helper_py, "--env", str(env_file), *cli_args],
                text=True, capture_output=True,
            )

        try:
            r_start = await asyncio.to_thread(run_cli, "start")
            assert r_start.returncode == 0, f"helper start failed:\n{r_start.stdout}\n{r_start.stderr}"
            r_test = await asyncio.to_thread(run_cli, "test")
            assert r_test.returncode == 0, f"helper test failed:\n{r_test.stdout}\n{r_test.stderr}"
            assert "[4/6 OK" in r_test.stdout and "[5/6 OK" in r_test.stdout
            r_info = await asyncio.to_thread(run_cli, "info")
            assert r_info.returncode == 0 and "sk-strix-helper-test-key" in r_info.stdout
        finally:
            await asyncio.to_thread(run_cli, "stop")
            await mock.stop()
    print("[PASS] relay_helper (env update, start, 6-step HTTPS+SSE self-test, info, stop)")


async def main() -> None:
    await test_protocol_units()
    await test_init_wizard()
    with tempfile.TemporaryDirectory() as td:
        cert_pair = make_temp_cert(Path(td))
        await test_direct_mode(cert_pair)
        await test_tunnel_mode(cert_pair)
        await test_helper_e2e(cert_pair)
    print("ALL RELAY TESTS PASSED!")


if __name__ == "__main__":
    asyncio.run(main())
