# StrixFold Relay 실전 셋업 가이드 (`SETUP.md`)

Windows(IIS) 도메인 서버 또는 Linux 서버에 `git clone` 후 **초기 설정 마법사(`--init`) → API Key 관리 → 인증서(공인 Let's Encrypt vs Self-Signed) → 상시 백그라운드 실행 → 어머니 스마트폰 등록**까지 한 번에 따라 할 수 있는 상세 가이드입니다.

---

## 1. 1분 빠른 시작 (Windows `relay_ctl.bat` 원클릭 헬퍼)

Python 3.10 이상만 있으면 `pip install` 없이 바로 실행됩니다.

> **Windows 주의**: 저장소의 GPU 커널 파일명 `aux.hip`이 Windows NTFS 예약어(`AUX`)와 충돌하므로, Windows에서는 반드시 **`sparse-checkout`으로 `relay/`만** 받으세요 (`aux.hip`은 디스크에 생성되지 않으며 `git pull`도 정상 동작합니다).

```bat
git clone -c core.protectNTFS=false --filter=blob:none --no-checkout https://github.com/akamotaco/StrixFold.git
cd StrixFold
git sparse-checkout set relay
git reset --hard HEAD
cd relay

:: 대화형 원클릭 컨트롤 패널 (초기설정 / 인증서 / 방화벽 / 시작 / 6단계 자가진단 / 서비스 등록)
relay_ctl.bat
```
*(리눅스/NAS에서는 `python3 relay_helper.py` 사용)*

`relay_ctl.bat` 또는 CLI 단축 명령으로 모든 작업을 처리할 수 있습니다:
- `relay_ctl.bat init` — 초기 설정 마법사 (업스트림 `node0` 자동 연결 검증, API 전용 `ENABLE_CHAT_UI=0` 선택, Git/Conda `openssl.exe` 자동 탐색 + 다중 SAN Self-Signed 자동 발급)
- `relay_ctl.bat cert` — 인증서 도우미 (Self-Signed 생성 / 기존 IIS `.pfx`→PEM 자동 변환 / 공인 `win-acme` PEM 경로 적용)
- `relay_ctl.bat firewall` — Windows 방화벽 인바운드 포트 1클릭 허용 (UAC 자동 승격)
- `relay_ctl.bat start` / `stop` / `restart` — 백그라운드 시작·중지 (`relay.log` 기록)
- `relay_ctl.bat test` — 6단계 원클릭 자가 진단 (인증서 · `node0` · 로컬 HTTPS · API Key 401/200 · 실시간 SSE · 방화벽)
- `relay_ctl.bat service` — Windows 작업 스케줄러 재부팅 자동 시작 등록/해제 (`nssm` 불필요)
- `relay_ctl.bat info` — `pi agent` / OpenAI 앱 / `curl` 복붙용 접속 정보 출력

---

## 2. API Key 자동 생성 및 다중 키 관리

### 자동 생성 명령 2가지
- **최초 셋업 시**: `python relay_server.py --init` → 256-bit 랜덤 `API_KEYS` (`sk-strix-...`), `SESSION_SECRET`, `TUNNEL_SECRET`을 자동 생성해 `.env`에 저장합니다.
- **추가 키만 필요할 때**: `python relay_server.py --gen-secrets` → 새 랜덤 키를 출력합니다.

### 다중 키 & 내부 키 분리 구조
`.env`에서 **외부 공개용 키(`API_KEYS`)**와 **집 내부 `node0` 키(`UPSTREAM_API_KEY`)**를 완전히 분리할 수 있습니다:

```ini
# 외부 클라이언트(pi agent, 가족 앱 등)가 사용하는 키 — 쉼표로 여러 개 발급 가능
API_KEYS=sk-strix-my-pi-agent-key,sk-strix-family-app-key

# 집 LAN 내부 node0 프록시로 전달할 때 릴레이가 자동으로 갈아끼우는 키
UPSTREAM_API_KEY=sk-strix-internal-node0-key
```

- 외부 키가 유출되어도 `.env`의 `API_KEYS`에서 해당 키 1개만 지우고 재기동하면 즉시 폐기됩니다.
- 어머니가 쓰는 웹 채팅 UI(`/`)는 **`CHAT_PASSWORD` + 90일 `HttpOnly` 쿠키**만 사용하므로 브라우저에 API Key가 절대 노출되지 않습니다.
- 보안상 `API_KEYS`를 비워 둔 채 서버를 켜면 `/v1/*` API는 자동으로 `HTTP 401`로 잠깁니다.

---

## 3. 인증서 설정 가이드 (공인 Let's Encrypt vs Self-Signed)

### 비교 한눈에 보기

| 구분 | **공인 Let's Encrypt (`win-acme`, ★ 실사용 추천)** | **Self-Signed (빠른 테스트용)** |
|---|---|---|
| **비용 / 갱신** | **무료** / 60일마다 자동 갱신 + Python 자동 핫-리로드 | 무료 / 10년 수동 |
| **어머니 폰 (브라우저·PWA)** | **경고 0**, 홈 화면 앱 설치(PWA) · 카메라 · 90일 로그인 완벽 | 매번 빨간 경고, iOS/Android PWA·카메라·쿠키 제한 발생 |
| **`pi agent` / OpenAI 앱** | `ca.crt` 설치 없이 `https://...` 바로 통과 | `UNABLE_TO_VERIFY_LEAF_SIGNATURE` 발생 (CA 수동 등록 필요) |
| **적합한 용도** | 어머니·가족 실사용 및 외부 접속 | 사내/집 내부 초기 동작 테스트 |

---

### 방법 3-1. 무료 공인 Let's Encrypt 인증서 (`win-acme`, Windows 추천)

도메인 DNS에 `ai.내도메인.com` A 레코드를 Windows 서버 공인 IP로 추가한 뒤 진행합니다.

#### 선택 A: IIS 무접촉 — Python 단독 HTTPS (`https://ai.내도메인.com:8443`)
1. [win-acme](https://www.win-acme.com/) 압축 해제 후 관리자 PowerShell에서 `wacs.exe` 실행:
   - `M` (Create certificate, full options)
   - `2` (Manual input) → `ai.내도메인.com`
   - 검증 방식 선택:
     - **DNS-01** *(권장 — IIS 80포트를 전혀 건드리지 않음; DNS 호스팅 API 또는 수동 TXT 레코드)*
     - 또는 HTTP-01 *(IIS가 80포트를 안 쓰거나 임시 허용 가능할 때)*
   - 저장 방식: **`2` (PEM encoded files)** → 저장 폴더 예: `C:\strixfold-relay\certs`
   - 설치 단계: `No (additional) installation steps` (Python이 직접 PEM을 읽으므로 IIS 바인딩 불필요)
2. `.env` 설정:
   ```ini
   LISTEN_HOST=0.0.0.0
   LISTEN_PORT=8443
   TLS_CERT=C:\strixfold-relay\certs\ai.내도메인.com-chain.pem
   TLS_KEY=C:\strixfold-relay\certs\ai.내도메인.com-key.pem
   TLS_RELOAD_S=60
   TRUST_PROXY=0
   ```
   > `win-acme`가 60일마다 PEM 파일을 갱신하면 `relay_server.py`가 파일 변경 시각(`mtime`)을 감지해 **서버 재기동 없이 새 인증서를 자동 적용**합니다.
3. **Windows 방화벽 + 공유기 포트포워딩**:
   ```powershell
   New-NetFirewallRule -DisplayName "StrixFold Relay 8443" -Direction Inbound -Protocol TCP -LocalPort 8443 -Action Allow
   ```
   - 공유기: 외부 `8443` → Windows 서버 내부 IP `8443` 포워딩 1개 추가.

#### 선택 B: IIS 443 경유 — 포트 번호 없는 깔끔한 주소 (`https://ai.내도메인.com`)
1. `.env` 설정 (`--init`에서 `[2]` 선택 시 자동 작성):
   ```ini
   LISTEN_HOST=127.0.0.1
   LISTEN_PORT=8088
   TLS_CERT=
   TLS_KEY=
   TRUST_PROXY=1
   ```
2. IIS에 **URL Rewrite 2.1** + **Application Request Routing (ARR) 3.0** 설치.
3. IIS 관리자 → 서버 노드 → `Application Request Routing Cache` → `Server Proxy Settings`:
   - `Enable proxy` 체크
   - **`Response buffer threshold (KB)` = `0`** *(★ 0이 아니면 답변이 끝날 때까지 화면에 안 나옵니다!)*
4. IIS에 새 사이트(`ai.내도메인.com`, 물리 경로 예: `C:\inetpub\strixfold-ai`) 생성 후 [`iis/web.config.example`](iis/web.config.example)을 `C:\inetpub\strixfold-ai\web.config`로 복사.
5. `wacs.exe` → `N` → IIS 사이트 `ai.내도메인.com` 선택 → 공인 HTTPS 바인딩 및 자동 갱신 완료!

---

### 방법 3-2. Self-Signed 인증서 사용 (빠른 동작 테스트용)

#### A) `--init` 마법사로 자동 생성
`python relay_server.py --init` 실행 중 HTTPS 방식에서 **`[3] 테스트용 Self-Signed HTTPS`**를 고르면 `certs/selfsigned-cert.pem`, `certs/selfsigned-key.pem`이 자동 생성됩니다 (`openssl` 설치 시).

#### B) 기존 IIS의 `.pfx` Self-Signed 인증서 변환
```powershell
mkdir certs
openssl pkcs12 -in C:\path\to\existing.pfx -clcerts -nokeys -out certs\cert.pem
openssl pkcs12 -in C:\path\to\existing.pfx -nocerts -nodes -out certs\key.pem
```
변환 후 `.env`에 `TLS_CERT=...\certs\cert.pem`, `TLS_KEY=...\certs\key.pem` 지정.

#### C) OpenSSL로 직접 1줄 생성
```powershell
mkdir certs
openssl req -x509 -newkey rsa:2048 -keyout certs\key.pem -out certs\cert.pem `
  -days 3650 -nodes -subj "/CN=ai.내도메인.com" `
  -addext "subjectAltName=DNS:ai.내도메인.com"
```

#### D) IIS 443 경유 시 기존 Self-Signed 그대로 쓰기
방법 3-1의 선택 B와 동일하게 IIS에 기존 self-signed 인증서만 바인딩하면 됩니다.

---

## 4. Windows 백그라운드 상시 실행 (재부팅 자동 시작)

### 방법 1: NSSM (가장 안정적 — Windows 서비스 등록)
```powershell
# https://nssm.cc 에서 nssm.exe 다운로드 후 관리자 PowerShell:
nssm install StrixFoldRelay "C:\Python312\python.exe" "C:\path\to\StrixFold\relay\relay_server.py"
nssm set StrixFoldRelay AppDirectory "C:\path\to\StrixFold\relay"
nssm set StrixFoldRelay AppStdout "C:\path\to\StrixFold\relay\relay.log"
nssm set StrixFoldRelay AppStderr "C:\path\to\StrixFold\relay\relay.log"
nssm start StrixFoldRelay
```

### 방법 2: Windows 작업 스케줄러 (추가 설치 없음)
```powershell
$action = New-ScheduledTaskAction -Execute "pythonw.exe" -Argument "relay_server.py" -WorkingDirectory "C:\path\to\StrixFold\relay"
$trigger = New-ScheduledTaskTrigger -AtStartup
$settings = New-ScheduledTaskSettingsSet -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) -ExecutionTimeLimit ([TimeSpan]::Zero)
Register-ScheduledTask -TaskName "StrixFoldRelay" -Action $action -Trigger $trigger -Settings $settings -User "SYSTEM" -RunLevel Highest
Start-ScheduledTask -TaskName "StrixFoldRelay"
```

---

## 5. 어머니 스마트폰 10초 세팅 & 확인 체크리스트

1. 스마트폰 브라우저에서 `https://ai.내도메인.com` *(또는 `:8443`)* 접속.
2. 자물쇠 아이콘(경고 없음) 확인 → 가족 비밀번호 1회 입력 (90일간 유지).
3. **홈 화면에 추가**:
   - 아이폰 **Safari**: 하단 공유(↑) → **홈 화면에 추가**
   - 안드로이드 **Chrome**: 우측 상단 `⋮` → **홈 화면에 추가 / 앱 설치**
4. 상단 초록 배지 **`AI 연결됨`** 확인 후 질문 또는 📷 사진 첨부 테스트!

---

## 6. 자주 겪는 문제 해결 (FAQ)

- **`AI 쉬는 중` / `503` 표시**: 집 `node0`의 StrixFold가 꺼져 있거나 `UPSTREAM_URL` IP/포트가 잘못됨. Windows 서버 PowerShell에서 `curl http://<NODE0_LAN_IP>:8080/health`로 내부 연결부터 확인하세요.
- **웹 채팅 로그인은 되는데 답변 시 `401` 오류**: `.env`의 `UPSTREAM_API_KEY`가 집 `node0`의 `~/.config/strixfold/api_key` 값과 일치하는지 확인하세요 (`~/llm.sh info`).
- **IIS 443 경유 시 답변이 한 글자씩 안 나오고 한꺼번에 뜸**: IIS ARR `Server Proxy Settings`에서 `Response buffer threshold (KB)`가 `0`인지, `web.config`의 `<urlCompression doDynamicCompression="false" />`가 적용되었는지 확인하세요.
- **로그인 5회 실패로 `429` 잠김**: 브루트포스 방어가 5분간 작동합니다. 5분 뒤 다시 시도하거나 릴레이 서버를 재시작하면 즉시 해제됩니다.
