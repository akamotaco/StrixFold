# StrixFold 2-Node Real-Time Monitoring Dashboard (`tools/monitor/`)

Zero-dependency (Python 3.10+ stdlib + built-in `sqlite3` only, zero CDN / works offline on LAN) real-time web operations dashboard for the 2-node StrixFold cluster.

## 5-Tab Layout (Clean, Focused Views — Live SSE Push + Persistent Usage History)
1. **📊 개요 (`#overview`)**: Compact alert banner, 4 core KPIs (`Decode tok/s`, `Prefill tok/s`, `MTP / TTFT`, `Today's Usage`), compact network/USB4 `40G+40G` & dual-node summary cards, and 2 live charts (`Throughput`, `GPU% & Temp`).
2. **⚡ 추론 · 성능 (`#inference`)**: Detailed LLM throughput KPIs, large `Decode & Prefill` chart, per-slot KV cache occupancy (`Slot 0..3`), Prompt Cache & `sf-disk` stats, and persistent recent completed requests table (detection timestamp `MM-DD HH:MM:SS`, 50 displayed / 1,000 rolling SQLite cap, survives LLM restarts).
3. **🖥️ 시스템 · 네트워크 (`#system`)**: Side-by-side `node0` / `node1` hardware cards (GPU%, SCLK, Power/TDP, CPU%, Temp, `IT8613E` Fan RPM/PWM, GTT, Non-CMA RAM, `CmaFree`), IPs/endpoints/relay/kernel flags (`amd_iommu=off`, `kho=off`, SMU H2H), USB4 `40G+40G` matrix + per-rail `usb4_rdma*` TX/RX Gbps & `rx_lost_frames` Δ, and 3 hardware charts.
4. **📈 사용량 히스토리 (`#usage`)**: Persistent SQLite usage tracking (`~/.local/share/strixfold-monitor/usage.db`, WAL mode, zero double-counting across LLM/dashboard restarts via `session_checkpoints`). Includes `오늘 / 이번 주 / 이번 달 / 전체 누적` summary cards, **Hourly (24h) / Daily (30d) / Weekly (12w) / Monthly (12m)** interactive bar charts (Output Tokens / Prompt Tokens / Requests / Energy `kWh`), detailed period table, and 1-click **CSV export** (`/api/usage.csv`).
5. **🚨 로그 · 알림 (`#logs`)**: Full alerts list + bounded log viewer (`alerts`, `rank0.log`, `rank1.log`, `journalctl -k` on both nodes — zero `sudo`) with `에러 / 경고 / 알림` severity filters, benign kernel noise hiding (`amdxdna` NPU, `workqueue` hogged CPU), and keyword search.

## Controls & Endpoints
- **Live Refresh Speed**: Top-bar selector (`빠름 1초` / `보통 2초` / `천천히 5초` / `매우 천천히 10초`, `POST /api/config`) + Pause toggle.
- **API Endpoints**: `GET /api/snapshot`, `GET /api/stream` (SSE), `GET /api/logs?source=...`, `GET /api/requests?limit=100`, `GET /api/usage?granularity=hourly|daily|weekly|monthly`, `GET /api/usage.csv?granularity=...`, `POST /api/config`.

## Usage

```bash
# Install & start as persistent systemd --user service on node1 (port 8899; avoids SearXNG :8888)
~/llm.sh dashboard start
~/llm.sh dashboard status
~/llm.sh dashboard restart
~/llm.sh dashboard stop

# Or run directly / verify usage store tests
./tools/monitor/dashboard_ctl.sh install
python3 ./tools/monitor/test_usage_store.py
```

Open **`http://<node1_LAN_IP>:8899`** from any PC or phone on your LAN.
