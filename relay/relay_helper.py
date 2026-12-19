#!/usr/bin/env python3
"""StrixFold Relay One-Click Operations Helper (Windows & Linux, stdlib-only).

Provides an interactive menu (like llm.sh) and CLI subcommands so Windows/Linux users
never have to edit .env manually, hunt for openssl.exe, or memorize netsh/schtasks syntax.

Usage:
  relay_ctl.bat                     # Interactive menu (Windows)
  python3 relay_helper.py           # Interactive menu (Linux/macOS/Windows)
  python3 relay_helper.py <cmd>     # init | start [--fg] | stop | restart | status |
                                    # test | cert | firewall | service | chat-ui | info | logs
"""
from __future__ import annotations

import argparse
import ctypes
import getpass
import ipaddress
import json
import os
import re
import secrets
import signal
import socket
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from relay_server import detect_lan_ip, find_openssl, generate_self_signed, run_init_wizard  # noqa: E402

DEFAULT_ENV = HERE / ".env"
PID_FILE = HERE / "relay.pid"
LOG_FILE = HERE / "relay.log"
TASK_NAME = "StrixFoldRelay"


# ---------------------------------------------------------------------------
# .env helpers (preserve comments & order when updating individual keys)
# ---------------------------------------------------------------------------

def read_env_dict(env_path: Path) -> dict[str, str]:
    data: dict[str, str] = {}
    if not env_path.is_file():
        return data
    for raw in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
            v = v[1:-1]
        data[k] = v
    return data


def update_env_values(env_path: Path, updates: dict[str, str]) -> None:
    lines: list[str] = []
    if env_path.is_file():
        lines = env_path.read_text(encoding="utf-8", errors="replace").splitlines()
    remaining = dict(updates)
    out: list[str] = []
    for raw in lines:
        stripped = raw.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            k = stripped.split("=", 1)[0].strip()
            if k in remaining:
                out.append(f"{k}={remaining.pop(k)}")
                continue
        out.append(raw)
    if remaining:
        if out and out[-1].strip():
            out.append("")
        for k, v in remaining.items():
            out.append(f"{k}={v}")
    env_path.parent.mkdir(parents=True, exist_ok=True)
    env_path.write_text("\n".join(out) + "\n", encoding="utf-8")
    try:
        os.chmod(env_path, 0o600)
    except OSError:
        pass


def env_scheme_and_port(env: dict[str, str]) -> tuple[str, int, str]:
    port = int(env.get("LISTEN_PORT", "8443") or "8443")
    host = env.get("LISTEN_HOST", "0.0.0.0").strip() or "0.0.0.0"
    tls_on = bool(env.get("TLS_CERT", "").strip() and env.get("TLS_KEY", "").strip())
    return ("https" if tls_on else "http"), port, host


def primary_api_key(env: dict[str, str]) -> str:
    raw = env.get("API_KEYS", "")
    for part in raw.split(","):
        k = part.strip()
        if k:
            return k
    return ""


# ---------------------------------------------------------------------------
# Process & HTTP probing helpers
# ---------------------------------------------------------------------------

def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        res = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True, text=True,
        )
        return str(pid) in (res.stdout or "")
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def read_running_pid() -> int | None:
    if not PID_FILE.is_file():
        return None
    try:
        pid = int(PID_FILE.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
    if _pid_is_alive(pid):
        return pid
    try:
        PID_FILE.unlink()
    except OSError:
        pass
    return None


def http_probe(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
    timeout: float = 4.0,
) -> tuple[int, bytes, str]:
    ctx = ssl._create_unverified_context() if url.startswith("https://") else None
    req = urllib.request.Request(url, data=body, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            return resp.status, resp.read(), ""
    except urllib.error.HTTPError as exc:
        try:
            data = exc.read()
        except Exception:
            data = b""
        return exc.code, data, str(exc)
    except Exception as exc:
        return 0, b"", str(exc)


def _is_windows_admin() -> bool:
    if os.name != "nt":
        return os.geteuid() == 0 if hasattr(os, "geteuid") else False
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def _run_elevated_windows(exe: str, args_list: list[str]) -> tuple[bool, str]:
    """Run an admin command on Windows, triggering UAC via PowerShell if not already elevated."""
    if os.name != "nt":
        return False, "Windows 전용 기능입니다."
    if _is_windows_admin():
        res = subprocess.run([exe, *args_list], capture_output=True, text=True)
        out = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
        return res.returncode == 0, out

    def _ps_quote(s: str) -> str:
        return "'" + s.replace("'", "''") + "'"

    ps_arg_arr = "@(" + ", ".join(_ps_quote(a) for a in args_list) + ")"
    ps_cmd = (
        f"$p = Start-Process -FilePath {_ps_quote(exe)} "
        f"-ArgumentList {ps_arg_arr} -Verb RunAs -PassThru -Wait; "
        f"exit $p.ExitCode"
    )
    res = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_cmd],
        capture_output=True, text=True,
    )
    if res.returncode == 0:
        return True, "관리자 권한(UAC)으로 적용 완료"
    return False, (res.stderr or res.stdout or f"exit {res.returncode}").strip()


def _prompt(label: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    try:
        val = input(f"{label}{suffix}: ").strip()
    except EOFError:
        return default
    return val if val else default


def _inspect_cert(cert_path: Path) -> str:
    if not cert_path.is_file():
        return f"(파일 없음: {cert_path})"
    openssl = find_openssl()
    if not openssl:
        return f"(존재함: {cert_path}, openssl 미설치로 상세 파싱 생략)"
    res = subprocess.run(
        [openssl, "x509", "-in", str(cert_path), "-noout", "-subject", "-dates", "-ext", "subjectAltName"],
        capture_output=True, text=True,
    )
    if res.returncode != 0:
        return f"(파싱 실패: {(res.stderr or '').strip()})"
    return res.stdout.strip()


def _check_windows_firewall_rule(port: int) -> bool | None:
    if os.name != "nt":
        return None
    rule_name = f"StrixFold Relay {port}"
    res = subprocess.run(
        ["netsh", "advfirewall", "firewall", "show", "rule", f"name={rule_name}"],
        capture_output=True, text=True,
    )
    return res.returncode == 0


def _check_windows_task() -> bool | None:
    if os.name != "nt":
        return None
    res = subprocess.run(
        ["schtasks", "/Query", "/TN", TASK_NAME],
        capture_output=True, text=True,
    )
    return res.returncode == 0


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------

def cmd_init(env_path: Path, force: bool = False) -> int:
    return run_init_wizard(env_path, force=force)


def cmd_start(env_path: Path, foreground: bool = False) -> int:
    if not env_path.is_file():
        print(f"[WARN] 설정 파일이 없습니다: {env_path}")
        ans = _prompt("초기 설정 마법사(--init)를 지금 실행할까요? (Y/n)", "Y")
        if ans.lower() in ("n", "no"):
            return 1
        rc = run_init_wizard(env_path)
        if rc != 0:
            return rc

    env = read_env_dict(env_path)
    scheme, port, host = env_scheme_and_port(env)
    tls_cert = env.get("TLS_CERT", "").strip()
    tls_key = env.get("TLS_KEY", "").strip()
    if (tls_cert or tls_key) and (not Path(tls_cert).is_file() or not Path(tls_key).is_file()):
        print("[ERROR] .env에 지정된 TLS 인증서/키 파일을 찾을 수 없습니다:")
        print(f"  TLS_CERT={tls_cert}")
        print(f"  TLS_KEY ={tls_key}")
        print("  -> '인증서 도우미(cert)' 메뉴에서 Self-Signed 또는 PEM 경로를 먼저 설정해 주세요.")
        return 1

    existing = read_running_pid()
    if existing:
        code, _, _ = http_probe(f"{scheme}://127.0.0.1:{port}/health", timeout=1.5)
        if code == 200:
            print(f"[INFO] 릴레이 서버가 이미 실행 중입니다 (PID={existing}, {scheme}://{host}:{port}).")
            return 0

    server_py = HERE / "relay_server.py"
    if foreground:
        print(f"[INFO] 포그라운드 실행 중 ({scheme}://{host}:{port}) — 종료: Ctrl+C")
        return subprocess.call([sys.executable, str(server_py), "--env", str(env_path)])

    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    log_fp = open(LOG_FILE, "a", encoding="utf-8")
    log_fp.write(f"\n--- StrixFold Relay start ({time.strftime('%Y-%m-%d %H:%M:%S')}) ---\n")
    log_fp.flush()

    kwargs: dict[str, Any] = {
        "cwd": str(HERE),
        "stdout": log_fp,
        "stderr": subprocess.STDOUT,
        "stdin": subprocess.DEVNULL,
    }
    if os.name == "nt":
        flags = 0
        for attr in ("CREATE_NEW_PROCESS_GROUP", "DETACHED_PROCESS", "CREATE_NO_WINDOW"):
            flags |= getattr(subprocess, attr, 0)
        kwargs["creationflags"] = flags
    else:
        kwargs["start_new_session"] = True

    proc = subprocess.Popen([sys.executable, str(server_py), "--env", str(env_path)], **kwargs)
    log_fp.close()
    PID_FILE.write_text(f"{proc.pid}\n", encoding="utf-8")

    # Wait up to 4s for /health
    deadline = time.monotonic() + 4.0
    ok = False
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            break
        code, _, _ = http_probe(f"{scheme}://127.0.0.1:{port}/health", timeout=1.0)
        if code == 200:
            ok = True
            break
        time.sleep(0.25)

    if ok:
        lan_ip = detect_lan_ip()
        print(f"[ OK ] 릴레이 서버 백그라운드 기동 성공! (PID={proc.pid})")
        print(f"       로컬 주소 : {scheme}://127.0.0.1:{port}")
        print(f"       LAN 주소  : {scheme}://{lan_ip}:{port}")
        print(f"       로그 파일 : {LOG_FILE}")
        fw_ok = _check_windows_firewall_rule(port)
        if fw_ok is False and host != "127.0.0.1":
            print(f"[TIP ] Windows 방화벽 규칙 'StrixFold Relay {port}'이 아직 없습니다.")
            print("       외부/LAN 기기에서 접속하려면 메뉴 [6] 방화벽 허용을 실행하세요!")
        return 0

    print("[ERROR] 서버 기동 확인에 실패했습니다. 최근 로그:")
    cmd_logs(20)
    return 1


def cmd_stop() -> int:
    pid = read_running_pid()
    if not pid:
        print("[INFO] 실행 중인 릴레이 백그라운드 프로세스가 없습니다 (relay.pid 없음).")
        return 0
    if os.name == "nt":
        res = subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, text=True)
        ok = res.returncode == 0
    else:
        try:
            os.kill(pid, signal.SIGTERM)
            for _ in range(20):
                if not _pid_is_alive(pid):
                    break
                time.sleep(0.1)
            ok = not _pid_is_alive(pid)
        except OSError:
            ok = False
    try:
        PID_FILE.unlink()
    except OSError:
        pass
    if ok:
        print(f"[ OK ] 릴레이 서버 중지 완료 (PID={pid}).")
        return 0
    print(f"[WARN] PID={pid} 종료에 실패했습니다. 작업 관리자/ps에서 확인해 주세요.")
    return 1


def cmd_status(env_path: Path) -> int:
    print("============================================================")
    print("  StrixFold Relay 상태")
    print("============================================================")
    if not env_path.is_file():
        print(f"  설정 파일 : 없음 ({env_path}) -> [1] 초기 설정 실행 필요")
        print("============================================================")
        return 1

    env = read_env_dict(env_path)
    scheme, port, host = env_scheme_and_port(env)
    lan_ip = detect_lan_ip()
    pid = read_running_pid()
    code, body, err = http_probe(f"{scheme}://127.0.0.1:{port}/health", timeout=2.0)

    print(f"  설정 파일 : {env_path}")
    print(f"  리슨 주소 : {scheme}://{host}:{port}  (LAN: {scheme}://{lan_ip}:{port})")
    print(f"  업스트림  : {env.get('UPSTREAM_URL', '(미설정)')}")
    print(f"  TLS 인증서: {'ON (' + env.get('TLS_CERT', '') + ')' if scheme == 'https' else 'OFF (HTTP)'}")
    ui_on = env.get("ENABLE_CHAT_UI", "1").strip() not in ("0", "false", "no")
    print(f"  웹 채팅 UI: {'ON (/)' if ui_on else 'OFF (순수 API /v1/* 전용)'}")
    if code == 200:
        pid_txt = f"PID={pid}" if pid else "외부/서비스 실행 중"
        print(f"  서버 상태 : [ OK ] 실행 중 ({pid_txt}) -> {body.decode('utf-8', 'replace').strip()}")
    else:
        print(f"  서버 상태 : [중지] ({err or f'HTTP {code}'})")

    if os.name == "nt":
        fw = _check_windows_firewall_rule(port)
        task = _check_windows_task()
        print(f"  방화벽({port}): {'[ OK ] 허용 규칙 있음' if fw else '[미등록] 메뉴 [6]으로 허용 가능'}")
        print(f"  자동 시작 : {'[ OK ] 작업 스케줄러 등록됨 (' + TASK_NAME + ')' if task else '미등록 (메뉴 [7])'}")
    print("============================================================")
    return 0 if code == 200 else 1


def cmd_test(env_path: Path) -> int:
    print("============================================================")
    print("  StrixFold Relay 원클릭 자가 진단")
    print("============================================================")
    if not env_path.is_file():
        print(f"[FAIL] .env 파일이 없습니다: {env_path}")
        return 1

    env = read_env_dict(env_path)
    scheme, port, host = env_scheme_and_port(env)
    lan_ip = detect_lan_ip()
    api_key = primary_api_key(env)
    upstream_url = env.get("UPSTREAM_URL", "").strip()
    upstream_key = env.get("UPSTREAM_API_KEY", "").strip()
    ok_all = True

    # 1. TLS cert check
    if scheme == "https":
        cert_p = Path(env.get("TLS_CERT", ""))
        key_p = Path(env.get("TLS_KEY", ""))
        if cert_p.is_file() and key_p.is_file():
            print(f"[1/6 OK  ] TLS 인증서/키 확인됨: {cert_p.name}")
            info = _inspect_cert(cert_p)
            for line in info.splitlines():
                if any(k in line for k in ("subject=", "notAfter=", "DNS:", "IP Address:")):
                    print(f"           {line.strip()}")
        else:
            print(f"[1/6 FAIL] TLS 파일 누락: cert={cert_p}, key={key_p}")
            ok_all = False
    else:
        print("[1/6 INFO] HTTP 모드 (TLS_CERT 미설정 — IIS/Nginx 앞단 프록시용)")

    # 2. Upstream check
    if upstream_url and upstream_url != "tunnel":
        base = upstream_url.rstrip("/")
        c_h, _, e_h = http_probe(f"{base}/health", timeout=3.0)
        hdrs = {"Authorization": f"Bearer {upstream_key}"} if upstream_key else {}
        c_m, b_m, e_m = http_probe(f"{base}/v1/models", headers=hdrs, timeout=3.0)
        if c_h == 200 and c_m == 200:
            try:
                mids = [m.get("id", "") for m in json.loads(b_m).get("data", [])]
            except Exception:
                mids = []
            print(f"[2/6 OK  ] 업스트림 node0 정상 ({base}) | 모델: {', '.join(mids)}")
        else:
            print(f"[2/6 FAIL] 업스트림 node0 연결 오류 ({base}): /health={c_h}({e_h}), /v1/models={c_m}({e_m})")
            ok_all = False
    else:
        print("[2/6 INFO] 업스트림: tunnel 모드 (집 node0 tunnel_client.py 연결 대기)")

    # 3. Local relay /health
    local_base = f"{scheme}://127.0.0.1:{port}"
    c_l, b_l, e_l = http_probe(f"{local_base}/health", timeout=3.0)
    if c_l == 200:
        print(f"[3/6 OK  ] 로컬 릴레이 응답 정상 ({local_base}/health) -> {b_l.decode('utf-8', 'replace').strip()}")
    else:
        print(f"[3/6 FAIL] 로컬 릴레이 응답 없음 ({local_base}/health): {e_l or f'HTTP {c_l}'}")
        print("           -> 먼저 'relay_ctl.bat start'로 서버를 시작하세요.")
        return 1

    # 4. API Auth guard (401 without key, 200 with key)
    c_no, _, _ = http_probe(f"{local_base}/v1/models", timeout=3.0)
    model_id = "dsv41-fitq-unbound"
    if not api_key:
        print("[4/6 WARN] .env의 API_KEYS가 비어 있어 /v1/*가 모두 401로 잠겨 있습니다.")
        ok_all = False
    else:
        c_ok, b_ok, e_ok = http_probe(
            f"{local_base}/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=5.0,
        )
        if c_no == 401 and c_ok == 200:
            try:
                mids = [m.get("id", "") for m in json.loads(b_ok).get("data", [])]
                if mids:
                    model_id = mids[0]
            except Exception:
                mids = []
            print(f"[4/6 OK  ] API 인증 통과 (키 없음=401 차단, 키 있음=200 | 모델: {model_id})")
        else:
            print(f"[4/6 FAIL] API 인증 점검 실패: 키없음={c_no}(기대 401), 키있음={c_ok}({e_ok})")
            ok_all = False

    # 5. Live SSE chat completions test
    if api_key and ok_all:
        payload = json.dumps({
            "model": model_id,
            "messages": [{"role": "user", "content": "Reply with one word: OK"}],
            "max_tokens": 12,
            "temperature": 0,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }).encode("utf-8")
        t0 = time.monotonic()
        c_chat, b_chat, e_chat = http_probe(
            f"{local_base}/v1/chat/completions",
            method="POST",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            body=payload,
            timeout=30.0,
        )
        dt = time.monotonic() - t0
        if c_chat == 200 and b"data:" in b_chat:
            text_out = []
            for raw in b_chat.decode("utf-8", "replace").splitlines():
                if raw.startswith("data: ") and raw != "data: [DONE]":
                    try:
                        obj = json.loads(raw[6:])
                        chs = obj.get("choices") or []
                        if chs:
                            delta = chs[0].get("delta") or {}
                            if delta.get("content"):
                                text_out.append(delta["content"])
                    except Exception:
                        pass
            preview = "".join(text_out).strip().replace("\n", " ")[:60]
            print(f"[5/6 OK  ] 실시간 SSE 스트리밍 성공 ({dt:.2f}s) -> \"{preview}\"")
        else:
            print(f"[5/6 FAIL] 스트리밍 요청 실패: HTTP {c_chat} ({e_chat})")
            ok_all = False
    else:
        print("[5/6 SKIP] 이전 단계 실패로 스트리밍 테스트 생략")

    # 6. LAN IP + Windows Firewall check
    if host != "127.0.0.1" and lan_ip != "127.0.0.1":
        c_lan, _, e_lan = http_probe(f"{scheme}://{lan_ip}:{port}/health", timeout=2.5)
        fw = _check_windows_firewall_rule(port)
        fw_txt = ""
        if fw is True:
            fw_txt = " | 방화벽 규칙 OK"
        elif fw is False:
            fw_txt = f" | [주의] 방화벽 규칙 없음 -> 메뉴 [6] 실행 필요!"
        if c_lan == 200:
            print(f"[6/6 OK  ] LAN 바인딩 확인 ({scheme}://{lan_ip}:{port}){fw_txt}")
        else:
            print(f"[6/6 WARN] LAN IP 로컬 접속 실패 ({scheme}://{lan_ip}:{port}): {e_lan}{fw_txt}")
    else:
        print("[6/6 INFO] 로컬 전용 리슨 (127.0.0.1 — IIS/Nginx 앞단 프록시 구성)")

    print("============================================================")
    return 0 if ok_all else 1


def _extract_cert_domain(cert_path: Path) -> str:
    """Extract first non-IP, non-localhost DNS name from a PEM cert (for shareable URL)."""
    if not cert_path.is_file():
        return ""
    info = _inspect_cert(cert_path)
    # Prefer SAN DNS entries first
    for m in re.finditer(r"DNS:([^,\s]+)", info):
        cand = m.group(1).strip()
        if cand and cand.lower() not in ("localhost", "mimnas") and "." in cand:
            return cand
    # Fallback to CN=...
    m_cn = re.search(r"CN\s*=\s*([^,\n/]+)", info)
    if m_cn:
        cand = m_cn.group(1).strip()
        try:
            ipaddress.ip_address(cand)
        except ValueError:
            if "." in cand and cand.lower() != "localhost":
                return cand
    return ""


def _resolve_share_host(env: dict[str, str]) -> tuple[str, bool]:
    """Return (host_for_url, is_public_domain)."""
    pub = env.get("PUBLIC_DOMAIN", "").strip()
    if pub:
        return pub, True
    cert_p = Path(env.get("TLS_CERT", "").strip())
    cert_dom = _extract_cert_domain(cert_p) if str(cert_p) else ""
    if cert_dom:
        return cert_dom, True
    return detect_lan_ip(), False


def _detect_live_model(env: dict[str, str]) -> str:
    scheme, port, _ = env_scheme_and_port(env)
    key = primary_api_key(env)
    if key:
        c, b, _ = http_probe(
            f"{scheme}://127.0.0.1:{port}/v1/models",
            headers={"Authorization": f"Bearer {key}"},
            timeout=1.5,
        )
        if c == 200:
            try:
                ids = [m.get("id", "") for m in json.loads(b).get("data", []) if m.get("id")]
                if ids:
                    return ids[0]
            except Exception:
                pass
    return "dsv41-fitq-unbound"


def _build_pi_models_json(base_url: str, api_key: str, primary_model: str) -> str:
    models_oai = [
        {
            "id": "dsv41-fitq-unbound",
            "name": "DeepSeek-V4.1-Flash 1214 Unbound (524K, Vision)",
            "reasoning": True,
            "input": ["text", "image"],
            "contextWindow": 524270,
            "maxTokens": 65536,
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            "compat": {
                "supportsStore": False,
                "supportsDeveloperRole": True,
                "supportsReasoningEffort": True,
                "supportsUsageInStreaming": True,
                "maxTokensField": "max_tokens",
                "thinkingFormat": "openai",
            },
        },
        {
            "id": "dsv41-fitq",
            "name": "DeepSeek-V4.1-Flash 1214 Stock (524K, Vision)",
            "reasoning": True,
            "input": ["text", "image"],
            "contextWindow": 524270,
            "maxTokens": 65536,
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
            "compat": {
                "supportsStore": False,
                "supportsDeveloperRole": True,
                "supportsReasoningEffort": True,
                "supportsUsageInStreaming": True,
                "maxTokensField": "max_tokens",
                "thinkingFormat": "openai",
            },
        },
    ]
    if primary_model == "dsv41-fitq":
        models_oai.reverse()
    models_ant = [{k: v for k, v in m.items() if k != "compat"} for m in models_oai]
    doc = {
        "providers": {
            "strixfold": {
                "baseUrl": f"{base_url}/v1",
                "api": "openai-completions",
                "apiKey": api_key,
                "models": models_oai,
            },
            "strixfold-anthropic": {
                "baseUrl": base_url,
                "api": "anthropic-messages",
                "apiKey": api_key,
                "models": models_ant,
            },
        }
    }
    return json.dumps(doc, indent=2, ensure_ascii=False)


def build_share_bundle(env: dict[str, str], *, api_key: str | None = None, model_id: str | None = None) -> dict[str, str]:
    """Generate copy-pasteable share templates (messenger card, pi models.json, curl/Python/Anthropic)."""
    scheme, port, _ = env_scheme_and_port(env)
    host, is_pub = _resolve_share_host(env)
    port_part = "" if (scheme == "https" and port == 443) or (scheme == "http" and port == 80) else f":{port}"
    base = f"{scheme}://{host}{port_part}"
    key = api_key if api_key is not None else primary_api_key(env)
    model = model_id or _detect_live_model(env)
    ui_on = env.get("ENABLE_CHAT_UI", "1").strip() not in ("0", "false", "no")
    k_flag = "" if is_pub else ("-k " if scheme == "https" else "")

    card_lines = [
        "============================================================",
        "  [AI 서버 접속 안내 — 상대방 전달용]",
        "============================================================",
        f"  OpenAI 호환 Base URL : {base}/v1",
        f"  Chat Completions URL : {base}/v1/chat/completions",
        f"  Anthropic Base URL   : {base}",
        f"  API Key              : {key or '(미설정)'}",
        f"  Model ID             : {model}",
        "  지원 기능            : 524K 컨텍스트 · 스트리밍 · 비전(이미지) · Reasoning",
        '  Thinking 제어        : 기본 ON (끄기: reasoning_effort="none" | 켜기: low/medium/high)',
        "",
        "  [OpenAI 호환 앱 입력값 (ChatBox / Cherry Studio / Open WebUI / Cursor 등)]",
        "   - Provider  : OpenAI Compatible (Custom)",
        f"   - Base URL  : {base}/v1",
        f"   - API Key   : {key or '(미설정)'}",
        f"   - Model     : {model}",
    ]
    if ui_on:
        card_lines.extend([
            "",
            "  [스마트폰/브라우저 웹 채팅 (앱 설치 불필요)]",
            f"   - 주소     : {base}/",
            f"   - 비밀번호 : {env.get('CHAT_PASSWORD', '(없음)')}",
        ])
    card_lines.append("============================================================")
    card = "\n".join(card_lines)

    pi_json = _build_pi_models_json(base, key, model)

    code_lines = [
        "# 1) curl Chat API 테스트 (실시간 스트리밍)",
        f'curl {k_flag}-N "{base}/v1/chat/completions" \\',
        f'  -H "Authorization: Bearer {key}" \\',
        '  -H "Content-Type: application/json" \\',
        f'  -d \'{{"model":"{model}","messages":[{{"role":"user","content":"안녕하세요!"}}],"stream":true,"temperature":0.6}}\'',
        "",
        "# 2) Python OpenAI SDK (pip install openai)",
        "from openai import OpenAI",
        f'client = OpenAI(base_url="{base}/v1", api_key="{key}")',
        "resp = client.chat.completions.create(",
        f'    model="{model}",',
        '    messages=[{"role": "user", "content": "안녕하세요!"}],',
        "    stream=True,",
        ")",
        "for chunk in resp:",
        "    print(chunk.choices[0].delta.content or '', end='', flush=True)",
        "",
        "# 3) Anthropic 호환 클라이언트 (Claude Code / Anthropic SDK)",
        f'export ANTHROPIC_BASE_URL="{base}"',
        f'export ANTHROPIC_API_KEY="{key}"',
    ]
    code_tmpl = "\n".join(code_lines)

    return {
        "base": base,
        "key": key,
        "model": model,
        "card": card,
        "pi_json": pi_json,
        "code": code_tmpl,
    }


def cmd_cert(env_path: Path) -> int:
    env = read_env_dict(env_path)
    lan_ip = detect_lan_ip()
    host_name = socket.gethostname()
    certs_dir = HERE / "certs"

    print("")
    print("============================================================")
    print("  인증서 도우미 (Self-Signed / IIS .pfx 변환 / 공인 Let's Encrypt)")
    print("============================================================")
    print("  [1] Self-Signed 인증서 원클릭 생성 & .env 자동 적용 (테스트용)")
    print("  [2] 기존 IIS .pfx 인증서 -> PEM 자동 변환 & .env 적용")
    print("  [3] 공인 Let's Encrypt (win-acme) 1줄 발급 가이드 & PEM 경로 적용")
    print("  [4] 현재 설정된 인증서 상세 정보 조회")
    print("  [0] 돌아가기")
    sel = _prompt("선택", "1")

    if sel == "0":
        return 0

    if sel == "1":
        default_san = f"{lan_ip},{host_name}" if lan_ip != "127.0.0.1" else "localhost"
        domains = _prompt("인증서에 넣을 IP/도메인 (쉼표 구분)", default_san)
        cpath = certs_dir / "selfsigned-cert.pem"
        kpath = certs_dir / "selfsigned-key.pem"
        ok, msg = generate_self_signed(cpath, kpath, domains)
        if not ok:
            print(f"[ERROR] 생성 실패: {msg}")
            return 1
        update_env_values(env_path, {"TLS_CERT": str(cpath), "TLS_KEY": str(kpath)})
        print(f"[ OK ] Self-Signed 생성 및 .env 적용 완료 ({msg})")
        print(f"       TLS_CERT={cpath}")
        print(f"       TLS_KEY ={kpath}")
        print("       (서버가 실행 중이었다면 60초 내 자동 리로드, HTTP->HTTPS 전환은 재시작 필요)")
        return 0

    if sel == "2":
        openssl = find_openssl()
        if not openssl:
            print("[ERROR] openssl 실행 파일을 찾지 못했습니다 (Git for Windows 또는 OpenSSL 설치 필요).")
            return 1
        pfx_str = _prompt("변환할 .pfx 파일 전체 경로 (예: C:\\certs\\site.pfx)")
        pfx_path = Path(pfx_str.strip('"'))
        if not pfx_path.is_file():
            print(f"[ERROR] 파일이 없습니다: {pfx_path}")
            return 1
        pfx_pw = getpass.getpass(".pfx 비밀번호 (없으면 그냥 Enter): ")
        cpath = certs_dir / "iis-cert.pem"
        kpath = certs_dir / "iis-key.pem"
        cpath.parent.mkdir(parents=True, exist_ok=True)
        pass_arg = f"pass:{pfx_pw}"
        r1 = subprocess.run(
            [openssl, "pkcs12", "-in", str(pfx_path), "-clcerts", "-nokeys", "-passin", pass_arg, "-out", str(cpath)],
            capture_output=True, text=True,
        )
        r2 = subprocess.run(
            [openssl, "pkcs12", "-in", str(pfx_path), "-nocerts", "-nodes", "-passin", pass_arg, "-out", str(kpath)],
            capture_output=True, text=True,
        )
        if r1.returncode != 0 or r2.returncode != 0:
            print(f"[ERROR] .pfx 변환 실패:\n{r1.stderr}\n{r2.stderr}")
            return 1
        update_env_values(env_path, {"TLS_CERT": str(cpath), "TLS_KEY": str(kpath)})
        print("[ OK ] .pfx -> PEM 변환 및 .env 적용 완료!")
        print(_inspect_cert(cpath))
        return 0

    if sel == "3":
        dom_default = env.get("PUBLIC_DOMAIN", "").strip() or "ai.example.com"
        dom = _prompt("공인 도메인 입력 (예: ai.tuever.net)", dom_default)
        certs_dir.mkdir(parents=True, exist_ok=True)
        sub_part = dom.split(".")[0] if "." in dom else dom
        print("")
        print("  ==========================================================")
        print("  [win-acme 공인 Let's Encrypt PEM 발급 가이드 (80포트 불필요)]")
        print("  ==========================================================")
        print("  * 추천: acme-dns (CNAME 1회 영구 등록 -> 이후 60일 무인 자동 갱신!)")
        print("  1) https://www.win-acme.com/ 압축 해제 -> 관리자 cmd에서 wacs.exe 실행")
        print(f"  2) M -> 2 -> {dom} -> Enter -> 4 (Single)")
        print("  3) 검증: 7 (acme-dns) -> https://auth.acme-dns.io/")
        print("     -> 화면에 뜨는 CNAME을 DNS 별명 관리에 1회 등록:")
        print(f"        도메인: _acme-challenge.{sub_part}  |  대상: <UUID>.auth.acme-dns.io")
        print("     -> (기존 같은 이름 TXT가 있다면 먼저 삭제, 전파 완료 후 Enter)")
        print(f"  4) 키/저장/설치: 2 (RSA) -> 2 (PEM) -> {certs_dir} -> 1 (None) -> 5 -> 3")
        print("")
        print("  * 참고 (이미 acme-dns CNAME을 등록해 둔 경우 재발급 1줄 명령):")
        print(f'     wacs.exe --source manual --host {dom} --validation acme-dns --acmednsserver https://auth.acme-dns.io/ --store pemfiles --pemfilespath "{certs_dir}" --installation none')
        print("  ==========================================================")
        print("")

        auto_chain = certs_dir / f"{dom}-chain.pem"
        auto_key = certs_dir / f"{dom}-key.pem"
        def_chain = str(auto_chain) if auto_chain.is_file() else ""
        def_key = str(auto_key) if auto_key.is_file() else ""
        if def_chain and def_key:
            print(f"  [자동 감지됨] {auto_chain.name} / {auto_key.name}")

        cert_in = _prompt("발급된 chain PEM 경로 (아직 미발급이면 그냥 Enter)", def_chain).strip('"')
        if not cert_in:
            if dom and dom != "ai.example.com":
                update_env_values(env_path, {"PUBLIC_DOMAIN": dom})
            print("발급 완료 후 다시 [5] -> [3]으로 들어오시면 자동 감지됩니다.")
            return 0
        key_in = _prompt("발급된 key PEM 경로", def_key).strip('"')
        if not Path(cert_in).is_file() or not Path(key_in).is_file():
            print(f"[ERROR] 파일이 존재하지 않습니다:\n  cert={cert_in}\n  key ={key_in}")
            return 1
        updates = {"TLS_CERT": cert_in, "TLS_KEY": key_in, "TRUST_PROXY": "0"}
        if dom and dom != "ai.example.com":
            updates["PUBLIC_DOMAIN"] = dom
        update_env_values(env_path, updates)
        print("[ OK ] 공인 PEM 경로 + PUBLIC_DOMAIN .env 적용 완료!")
        print(_inspect_cert(Path(cert_in)))
        print("       (실행 중인 서버는 최대 60초 내 자동 리로드됩니다. 즉시 반영: [3] 중지 -> [2] 시작)")
        return 0

    if sel == "4":
        cert_p = Path(env.get("TLS_CERT", ""))
        print("")
        print(f"  TLS_CERT={cert_p}")
        print(_inspect_cert(cert_p))
        return 0

    return 0


def cmd_firewall(env_path: Path) -> int:
    env = read_env_dict(env_path)
    _, port, _ = env_scheme_and_port(env)
    rule_name = f"StrixFold Relay {port}"
    if os.name != "nt":
        print(f"[INFO] Linux 환경입니다. UFW 사용 시: sudo ufw allow {port}/tcp")
        return 0

    exists = _check_windows_firewall_rule(port)
    print("")
    print(f"  Windows 방화벽 규칙: \"{rule_name}\" (TCP {port})")
    print(f"  현재 상태: {'[허용됨]' if exists else '[미등록]'}")
    print("  [1] 인바운드 허용 규칙 추가 (권장)")
    print("  [2] 규칙 삭제")
    print("  [0] 돌아가기")
    sel = _prompt("선택", "1" if not exists else "0")
    if sel == "1":
        if exists:
            _run_elevated_windows("netsh", ["advfirewall", "firewall", "delete", "rule", f"name={rule_name}"])
        ok, msg = _run_elevated_windows(
            "netsh",
            [
                "advfirewall", "firewall", "add", "rule",
                f"name={rule_name}", "dir=in", "action=allow",
                "protocol=TCP", f"localport={port}",
            ],
        )
        if ok:
            print(f"[ OK ] 방화벽 TCP {port} 인바운드 허용 완료! ({msg})")
            return 0
        print(f"[WARN] 자동 적용 실패: {msg}")
        print("       관리자 cmd에서 직접 아래 1줄을 실행하세요:")
        print(f'       netsh advfirewall firewall add rule name="{rule_name}" dir=in action=allow protocol=TCP localport={port}')
        return 1
    if sel == "2":
        ok, msg = _run_elevated_windows("netsh", ["advfirewall", "firewall", "delete", "rule", f"name={rule_name}"])
        print(f"[{'OK' if ok else 'WARN'}] {msg}")
        return 0 if ok else 1
    return 0


def cmd_service(env_path: Path) -> int:
    if os.name != "nt":
        print(f"[INFO] Linux 환경은 systemd 유저 서비스를 사용하세요 ({HERE / 'systemd'}).")
        return 0

    exists = _check_windows_task()
    py_exe = Path(sys.executable).resolve()
    pyw = py_exe.with_name("pythonw.exe")
    runner = str(pyw if pyw.is_file() else py_exe)
    server_py = str(HERE / "relay_server.py")

    print("")
    print(f"  Windows 백그라운드 자동 시작 (작업 스케줄러: {TASK_NAME})")
    print(f"  현재 상태: {'[등록됨]' if exists else '[미등록]'}")
    print("  [1] 재부팅 자동 시작 등록 & 즉시 실행 (nssm 불필요)")
    print("  [2] 자동 시작 등록 해제")
    print("  [0] 돌아가기")
    sel = _prompt("선택", "1" if not exists else "0")
    if sel == "1":
        # Use PowerShell Register-ScheduledTask so WorkingDirectory & RestartCount work cleanly
        ps_script = (
            f"$a = New-ScheduledTaskAction -Execute '{runner}' "
            f"-Argument '\"{server_py}\" --env \"{env_path}\"' "
            f"-WorkingDirectory '{HERE}'; "
            f"$t = New-ScheduledTaskTrigger -AtStartup; "
            f"$s = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries "
            f"-RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) "
            f"-ExecutionTimeLimit ([TimeSpan]::Zero); "
            f"Register-ScheduledTask -TaskName '{TASK_NAME}' -Action $a -Trigger $t -Settings $s "
            f"-User 'SYSTEM' -RunLevel Highest -Force | Out-Null; "
            f"Start-ScheduledTask -TaskName '{TASK_NAME}'"
        )
        ok, msg = _run_elevated_windows("powershell", ["-NoProfile", "-Command", ps_script])
        if ok:
            print(f"[ OK ] 작업 스케줄러 '{TASK_NAME}' 등록 및 실행 완료! (재부팅 후 자동 기동)")
            return 0
        print(f"[WARN] 자동 등록 실패: {msg}")
        return 1
    if sel == "2":
        ok, msg = _run_elevated_windows("schtasks", ["/Delete", "/TN", TASK_NAME, "/F"])
        print(f"[{'OK' if ok else 'WARN'}] {msg}")
        return 0 if ok else 1
    return 0


def cmd_chat_ui(env_path: Path, target: str = "") -> int:
    if not env_path.is_file():
        print(f"[ERROR] .env 파일이 없습니다: {env_path}")
        return 1
    env = read_env_dict(env_path)
    cur = env.get("ENABLE_CHAT_UI", "1").strip() not in ("0", "false", "no")
    if not target:
        print(f"\n  현재 웹 채팅 UI (/): {'ON (활성)' if cur else 'OFF (순수 API /v1/* 전용)'}")
        sel = _prompt("변경할 상태 (on / off)", "off" if cur else "on").lower()
    else:
        sel = target.lower()
    if sel in ("on", "1", "true"):
        update_env_values(env_path, {"ENABLE_CHAT_UI": "1"})
        print("[ OK ] ENABLE_CHAT_UI=1 적용 완료 (재시작 시 반영).")
    elif sel in ("off", "0", "false"):
        update_env_values(env_path, {"ENABLE_CHAT_UI": "0"})
        print("[ OK ] ENABLE_CHAT_UI=0 (순수 API 전용) 적용 완료 (재시작 시 반영).")
    else:
        print("변경하지 않았습니다.")
    return 0


def cmd_info(env_path: Path, interactive: bool = False) -> int:
    if not env_path.is_file():
        print(f"[ERROR] .env 파일이 없습니다: {env_path}")
        return 1
    env = read_env_dict(env_path)
    bundle = build_share_bundle(env)
    if not interactive:
        print(bundle["card"])
        print("")
        print("  [pi agent (~/.pi/agent/models.json) 복붙용 템플릿]")
        print(bundle["pi_json"])
        print("")
        print("  [Chat API 호출 코드 템플릿 (curl / Python / Anthropic)]")
        print(bundle["code"])
        return 0

    while True:
        env = read_env_dict(env_path)
        keys = [k.strip() for k in env.get("API_KEYS", "").split(",") if k.strip()]
        host, is_pub = _resolve_share_host(env)
        print("")
        print("============================================================")
        print("  접속 정보 & 상대방 전달용 Chat API 템플릿 (info / share)")
        print("============================================================")
        print(f"  표시 호스트 : {host} ({'공인 도메인' if is_pub else 'LAN IP — [5]에서 도메인 지정 가능'})")
        print(f"  등록 키 개수: {len(keys)}개")
        print("------------------------------------------------------------")
        print("  [1] 상대방 전달용 요약 카드 (카톡/메신저 복붙)")
        print("  [2] pi agent (models.json) 전체 템플릿 출력")
        print("  [3] Chat API 호출 코드 템플릿 (curl / Python / Anthropic)")
        print("  [4] 전체 한 번에 보기 & share_info.txt 파일로 저장")
        print("  [5] 표시할 공인 도메인 설정 (예: ai.tuever.net)")
        print("  [6] 상대방 전용 새 API Key 추가 발급 (개별 회수 가능)")
        print("  [0] 돌아가기")
        sel = _prompt("선택", "1")
        if sel == "0":
            return 0
        if sel in ("1", "2", "3", "4"):
            chosen_key = keys[0] if keys else ""
            if len(keys) > 1:
                print("  사용할 API Key 선택:")
                for idx, k in enumerate(keys, 1):
                    print(f"    [{idx}] {k}")
                k_idx = _prompt("키 번호", "1")
                if k_idx.isdigit() and 1 <= int(k_idx) <= len(keys):
                    chosen_key = keys[int(k_idx) - 1]
            b = build_share_bundle(env, api_key=chosen_key)
            if sel == "1":
                print("\n" + b["card"])
            elif sel == "2":
                print("\n# ~/.pi/agent/models.json\n" + b["pi_json"])
            elif sel == "3":
                print("\n" + b["code"])
            elif sel == "4":
                full_txt = (
                    b["card"]
                    + "\n\n=== [pi agent ~/.pi/agent/models.json] ===\n"
                    + b["pi_json"]
                    + "\n\n=== [Chat API 호출 코드 템플릿] ===\n"
                    + b["code"]
                    + "\n"
                )
                print("\n" + full_txt)
                out_f = HERE / "share_info.txt"
                out_f.write_text(full_txt, encoding="utf-8")
                try:
                    os.chmod(out_f, 0o600)
                except OSError:
                    pass
                print(f"[ OK ] 저장 완료: {out_f}  (메모장으로 열어 그대로 복사·전달 가능, gitignore 처리됨)")
        elif sel == "5":
            dom = _prompt("공인 도메인 (예: ai.tuever.net, 비우면 자동 감지)", env.get("PUBLIC_DOMAIN", ""))
            update_env_values(env_path, {"PUBLIC_DOMAIN": dom})
            print(f"[ OK ] PUBLIC_DOMAIN={dom or '(자동 감지)'} 적용 완료!")
        elif sel == "6":
            new_key = f"sk-strix-{secrets.token_hex(24)}"
            all_keys = [*keys, new_key]
            update_env_values(env_path, {"API_KEYS": ",".join(all_keys)})
            print(f"[ OK ] 새 상대방용 API Key 추가 발급 완료: {new_key}")
            print("       (새 키를 적용하려면 서버를 재시작하세요: [3] 중지 -> [2] 시작)")
            b = build_share_bundle(read_env_dict(env_path), api_key=new_key)
            print("\n" + b["card"])
        else:
            print("잘못된 선택입니다.")


def cmd_logs(lines: int = 40) -> int:
    if not LOG_FILE.is_file():
        print(f"[INFO] 로그 파일이 아직 없습니다: {LOG_FILE}")
        return 0
    content = LOG_FILE.read_text(encoding="utf-8", errors="replace").splitlines()
    print(f"--- {LOG_FILE} (최근 {min(lines, len(content))}줄) ---")
    for line in content[-lines:]:
        print(line)
    return 0


# ---------------------------------------------------------------------------
# Interactive Menu
# ---------------------------------------------------------------------------

def run_menu(env_path: Path) -> int:
    while True:
        print("")
        print("============================================================")
        print("  StrixFold HTTPS Relay 컨트롤 패널 (relay_ctl)")
        print("============================================================")
        if env_path.is_file():
            env = read_env_dict(env_path)
            scheme, port, host = env_scheme_and_port(env)
            code, _, _ = http_probe(f"{scheme}://127.0.0.1:{port}/health", timeout=1.0)
            st = "실행 중 (OK)" if code == 200 else "중지됨"
            ui_txt = "API+웹채팅" if env.get("ENABLE_CHAT_UI", "1") != "0" else "API전용"
            print(f"  상태: [{st}] | {scheme.upper()} {host}:{port} | {ui_txt} | LAN {detect_lan_ip()}")
        else:
            print("  상태: [.env 미설정] -> 먼저 [1] 초기 설정 마법사를 실행하세요")
        print("------------------------------------------------------------")
        print("  [1] 초기 설정 마법사 (--init)       [6] Windows 방화벽 포트 허용")
        print("  [2] 서버 시작 (백그라운드)          [7] Windows 자동 시작 서비스 등록")
        print("  [3] 서버 중지                       [8] 접속 정보 & 전달용 템플릿 (share)")
        print("  [4] 상태 & 원클릭 자가 진단 (test)  [9] 웹 채팅 UI 켜기/끄기 + 로그")
        print("  [5] 인증서 도우미 (Self/PFX/공인)   [0] 종료")
        print("============================================================")
        sel = _prompt("메뉴 번호", "4" if env_path.is_file() else "1")
        if sel == "0" or sel.lower() in ("q", "exit"):
            return 0
        elif sel == "1":
            cmd_init(env_path)
        elif sel == "2":
            cmd_start(env_path, foreground=False)
        elif sel == "3":
            cmd_stop()
        elif sel == "4":
            cmd_test(env_path)
        elif sel == "5":
            cmd_cert(env_path)
        elif sel == "6":
            cmd_firewall(env_path)
        elif sel == "7":
            cmd_service(env_path)
        elif sel == "8":
            cmd_info(env_path, interactive=True)
        elif sel == "9":
            sub = _prompt("  a) 웹 채팅 UI 켜기/끄기  |  b) 최근 로그 보기", "b").lower()
            if sub == "a":
                cmd_chat_ui(env_path)
            else:
                cmd_logs(40)
        else:
            print("잘못된 선택입니다.")


def main() -> None:
    parser = argparse.ArgumentParser(description="StrixFold Relay One-Click Helper")
    parser.add_argument("--env", default=str(DEFAULT_ENV), help="Path to .env file")
    parser.add_argument("command", nargs="?", default="menu",
                        help="menu | init | start | stop | restart | status | test | cert | firewall | service | chat-ui | info | logs")
    parser.add_argument("extra", nargs="?", default="", help="Optional sub-argument (e.g. on/off for chat-ui)")
    parser.add_argument("--fg", action="store_true", help="Run start in foreground")
    parser.add_argument("--force", action="store_true", help="Overwrite existing .env in init")
    args = parser.parse_args()

    env_path = Path(args.env)
    cmd = args.command.lower()
    if cmd == "menu":
        rc = run_menu(env_path)
    elif cmd == "init":
        rc = cmd_init(env_path, force=args.force)
    elif cmd == "start":
        rc = cmd_start(env_path, foreground=args.fg)
    elif cmd == "stop":
        rc = cmd_stop()
    elif cmd == "restart":
        cmd_stop()
        rc = cmd_start(env_path, foreground=args.fg)
    elif cmd == "status":
        rc = cmd_status(env_path)
    elif cmd == "test":
        rc = cmd_test(env_path)
    elif cmd == "cert":
        rc = cmd_cert(env_path)
    elif cmd == "firewall":
        rc = cmd_firewall(env_path)
    elif cmd == "service":
        rc = cmd_service(env_path)
    elif cmd == "chat-ui":
        rc = cmd_chat_ui(env_path, args.extra)
    elif cmd in ("info", "share"):
        rc = cmd_info(env_path, interactive=False)
    elif cmd == "logs":
        rc = cmd_logs(int(args.extra) if args.extra.isdigit() else 40)
    else:
        parser.print_help()
        rc = 2
    sys.exit(rc)


if __name__ == "__main__":
    main()
