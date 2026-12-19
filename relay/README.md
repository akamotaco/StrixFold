# StrixFold Standalone HTTPS Relay & Family Chat Server (`relay/`)

**외부 SaaS(Cloudflare·Tailscale) 의존 0%, `pip install` 의존성 0%(Python 3.10+ 표준 라이브러리 전용)** 으로 동작하는 **StrixFold 전용 스탠드얼론 HTTPS 릴레이 · OpenAI/Anthropic API 게이트웨이 · 가족용 모바일 웹 채팅(PWA) 서버**입니다.

Windows(IIS) 도메인 서버에 `git clone`만 해서 바로 띄울 수 있으며, **같은 인트라넷 직결 모드**와 **외부 VPS 아웃바운드 역방향 터널 모드**를 모두 지원합니다.

> **상세 설치 · API Key 자동 생성 · 공인/Self-Signed 인증서 · Windows 상시 서비스 가이드**: **[`SETUP.md`](SETUP.md)** 를 참고하세요!

---

## 1. 지원하는 2가지 구성 모드

### 모드 1: 같은 인트라넷 직결 (★ Windows IIS + StrixFold가 같은 공유기 아래일 때 추천)
`node0`에 추가 데몬을 띄울 필요 없이, Windows 서버가 LAN 내부 IP(`http://<NODE0_LAN_IP>:8080`)로 직접 중계합니다.

```text
[어머니 폰 / pi agent]
   │  공인 HTTPS (Let's Encrypt, 인증서 설치 0 · 경고 0)
   ▼  https://ai.내도메인.com(:8443)
[공유기] ──▶ [Windows IIS 서버: relay_server.py]
                ├─ /          : 어머니용 모바일 웹 채팅 UI (큰 글씨 · 사진 첨부 · 90일 로그인 유지)
                └─ /v1/*      : OpenAI & Anthropic 호환 API (API Key 상수시간 검증 · 0-버퍼링 SSE)
                │  같은 인트라넷 LAN
                ▼
             [StrixFold node0 (<NODE0_LAN_IP>:8080)]
```

### 모드 2: 외부 VPS 아웃바운드 역방향 터널 (OpenAI Secure MCP Tunnel 방식)
릴레이 서버가 집 밖의 별도 VPS에 있을 때 사용합니다. 집 `node0`가 먼저 바깥으로 암호화 WSS 터널을 열어두므로 **집 공유기 포트포워딩이 `0`개**입니다.

```text
[사용자] ──(공인 HTTPS)──▶ [외부 VPS: relay_server.py (UPSTREAM_URL=tunnel)]
                                   ▲  아웃바운드 WSS (TLS 1.3 + 256-bit 토큰)
                           [집 node0: tunnel_client.py] ──▶ [StrixFold :18080]
```

---

## 2. Windows(IIS) 서버 설치 가이드 (모드 1 — 같은 인트라넷)

### 공통 1단계: Windows 전용 `relay/`만 클론 & 원클릭 헬퍼 실행
> **Windows 주의**: 저장소 안에 리눅스 GPU 커널 파일(`zig/kernels/hip/dsv41/aux.hip`)이 있어 Windows NTFS 예약어(`AUX`) 때문에 일반 `git clone`은 체크아웃 에러가 납니다. 아래처럼 **`sparse-checkout`으로 `relay/`만 받으면** 에러 없이 깔끔하게 설치되고 이후 `git pull`도 정상 동작합니다.

Windows 서버에서 Anaconda Prompt(`cmd`) 또는 PowerShell을 열고 실행합니다 (Python 3.10+ 필요, 추가 패키지 설치 0개):

```bat
git clone -c core.protectNTFS=false --filter=blob:none --no-checkout https://github.com/akamotaco/StrixFold.git
cd StrixFold
git sparse-checkout set relay
git reset --hard HEAD
cd relay

:: 원클릭 대화형 컨트롤 패널 실행 (초기설정 / 인증서 / 방화벽 / 시작 / 자가진단 / 자동시작 서비스)
relay_ctl.bat
```

`relay_ctl.bat` 메뉴(또는 `relay_ctl.bat init` / `cert` / `firewall` / `start` / `test` / `service` / `info`)에서 `.env` 수동 편집 없이 모든 과정을 원클릭으로 처리할 수 있습니다:
- **초기 설정 (`[1]`)**: `UPSTREAM_URL`(`http://<NODE0_LAN_IP>:8080`) + `UPSTREAM_API_KEY` 자동 연결 점검, API 전용(`ENABLE_CHAT_UI=0`) vs 웹 채팅 포함 선택, API Key·세션키·Self-Signed 다중 SAN 인증서(Git/Conda `openssl.exe` 자동 탐색) 생성
- **인증서 도우미 (`[5]`)**: Self-Signed 재발급, 기존 IIS `.pfx` → PEM 자동 변환, 공인 Let's Encrypt PEM 경로 적용 및 인증서 상세 조회
- **방화벽 (`[6]`) & 백그라운드 자동 시작 (`[7]`)**: Windows 방화벽 포트 허용 및 작업 스케줄러 등록(`nssm` 불필요)
- **원클릭 자가 진단 (`[4]`)**: 인증서 · 업스트림 `node0` · 로컬 HTTPS · API Key 401/200 차단 · 실시간 SSE 스트리밍 · 방화벽까지 6단계 자동 검증!

*(수동 편집이나 세부 옵션은 [`SETUP.md`](SETUP.md) 참고.)*

### 공통 2단계: 서브도메인 DNS 추가
도메인 관리 페이지에서 **`ai.내도메인.com`** A 레코드 1개를 현재 Windows 서버 공인 IP로 추가합니다. (기존 IIS 메인 사이트는 그대로 유지됩니다.)

---

### 선택 A: IIS 무접촉 — Python 단독 HTTPS (`https://ai.내도메인.com:8443`) ★ 가장 간단

기존 IIS(80/443)를 전혀 건드리지 않고, Python 서버가 `8443` 포트에서 **공인 Let's Encrypt TLS 1.3**을 직접 처리합니다.

1. **`win-acme`로 공인 Let's Encrypt PEM 인증서 발급 (무료 · 자동 갱신)**:
   - [win-acme](https://www.win-acme.com/) 다운로드 후 관리자 PowerShell에서 `wacs.exe` 실행:
     - `M` (Create certificate, full options) → `2` (Manual input) → `ai.내도메인.com`
     - 검증 방식: DNS-01 *(IIS 80포트를 아예 안 건드림)* 또는 HTTP-01
     - 저장 방식: **`PEM encoded files`** 선택 → 경로 예: `C:\strixfold-relay\certs`
     - `win-acme`가 Windows 작업 스케줄러에 자동 갱신(60일 주기)을 등록하며, `relay_server.py`는 PEM 파일 변경을 감지해 **재기동 없이 자동 핫-리로드**합니다.
2. **`.env`에 인증서 경로 입력**:
   ```ini
   LISTEN_HOST=0.0.0.0
   LISTEN_PORT=8443
   TLS_CERT=C:\strixfold-relay\certs\ai.내도메인.com-chain.pem
   TLS_KEY=C:\strixfold-relay\certs\ai.내도메인.com-key.pem
   TRUST_PROXY=0
   ```
3. **방화벽 및 공유기 포트포워딩**:
   - Windows 방화벽 인바운드 규칙 `TCP 8443` 허용 (`New-NetFirewallRule -DisplayName "StrixFold Relay 8443" -Direction Inbound -Protocol TCP -LocalPort 8443 -Action Allow`).
   - 공유기에서 `외부 8443 → Windows 서버 8443` 포트포워딩 1개 추가.
4. **실행**:
   ```powershell
   python relay_server.py
   ```
   *(상시 백그라운드 실행은 Windows 작업 스케줄러 "시작 시 실행" 또는 [NSSM](https://nssm.cc/)으로 서비스 등록 추천)*

---

### 선택 B: 포트 번호 없는 깔끔한 주소 (`https://ai.내도메인.com`, IIS 443 경유)

카페·회사 방화벽(8443 차단)까지 100% 통과하고 주소창에 `:8443`이 안 보이게 하려면 IIS를 앞단에 둡니다.

1. **`.env`를 로컬 전용 HTTP로 설정**:
   ```ini
   LISTEN_HOST=127.0.0.1
   LISTEN_PORT=8088
   TLS_CERT=
   TLS_KEY=
   TRUST_PROXY=1
   ```
2. **IIS 설정**:
   - IIS에 **URL Rewrite 2.1** 및 **Application Request Routing (ARR) 3.0** 설치.
   - IIS 관리자 → 서버 노드 → `Application Request Routing Cache` → `Server Proxy Settings`:
     - **`Enable proxy`** 체크
     - **`Response buffer threshold (KB)` = `0`** *(★ 실시간 토큰 스트리밍 필수!)*
   - 새 사이트 추가: 호스트 이름 `ai.내도메인.com`, 빈 폴더(예: `C:\inetpub\strixfold-ai`) 지정 후 [`iis/web.config.example`](iis/web.config.example)을 `web.config`로 복사.
   - **`win-acme`**(`wacs.exe`) 실행 → `N` → IIS 사이트 `ai.내도메인.com` 선택 → **공인 Let's Encrypt HTTPS 자동 바인딩 완료!**
3. **실행**: `python relay_server.py` (로컬 `127.0.0.1:8088` 대기 → 외부 `https://ai.내도메인.com` 접속 확인!)

---

## 3. 어머니 스마트폰 10초 세팅 (인증서 설치 0)

1. 어머니 스마트폰 브라우저(아이폰 **Safari** / 안드로이드 **Chrome**)에서 `https://ai.내도메인.com` *(또는 `:8443`)* 접속.
2. 미리 정한 쉬운 가족 비밀번호 1회 입력 (90일간 자동 로그인 유지).
3. **홈 화면에 아이콘 추가**:
   - 아이폰 Safari: 하단 공유 버튼 → **홈 화면에 추가**
   - 안드로이드 Chrome: 우측 상단 `⋮` → **홈 화면에 추가 / 앱 설치**
4. 이후 카카오톡처럼 아이콘 터치 한 번으로 바로 대화·사진 첨부(📷)·큰 글씨(`가+`) 사용 가능!
   - 집 StrixFold가 꺼져 있으면 상단에 **"AI 쉬는 중"** 표시와 친절한 안내가 나옵니다.

---

## 4. `pi agent` / OpenAI 호환 앱 연결

공인 HTTPS이므로 `ca.crt` 설치나 `--use-system-ca` 없이 바로 연결됩니다:

```json
{
  "baseUrl": "https://ai.내도메인.com/v1",
  "apiKey": "<.env에 넣은 API_KEYS 중 하나>",
  "model": "dsv41-fitq-unbound"
}
```
*(선택 A 사용 시 `https://ai.내도메인.com:8443/v1`)*

---

## 5. 모드 2: 외부 VPS 아웃바운드 터널 사용법 (선택)

Windows/Linux 릴레이가 집 밖의 외부 VPS에 있다면:
1. **외부 VPS `.env`**: `UPSTREAM_URL=tunnel`, `TUNNEL_SECRET=<64자리 랜덤키>` 설정 후 `python relay_server.py` 실행.
2. **집 `node0`**: [`systemd/strixfold-tunnel.service.example`](systemd/strixfold-tunnel.service.example)을 `~/.config/systemd/user/strixfold-tunnel.service`로 복사·편집 후 `systemctl --user enable --now strixfold-tunnel.service` 실행.
   - 집 `node0`가 `wss://ai.내도메인.com(:8443)/_tunnel`로 아웃바운드 연결을 유지하며, 끊김 시 자동 재접속하고 클라이언트 중단 시 StrixFold 생성을 즉시 취소합니다.

---

## 6. 자체 테스트 실행

```bash
python3 test_relay.py
```
Direct 모드 + WSS TLS 아웃바운드 터널 모드(4스트림 동시 SSE 멀티플렉싱, 401 인증 차단, 웹 채팅 로그인 쿠키·브루트포스 잠금, 대용량 이미지 바디, 오프라인 503 안내)를 전부 자동 검증합니다.
