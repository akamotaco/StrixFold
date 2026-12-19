# StrixFold 2-Node Real-Time Monitoring Dashboard (`tools/monitor/`)

Zero-dependency (Python 3.10+ stdlib only, zero CDN / works offline on LAN) real-time web operations dashboard for the 2-node StrixFold cluster.

## What It Monitors (2s Live SSE Push, 6-Minute Rolling History)
- **IP & Endpoints**: `node0`/`node1` LAN IP, 10GbE control plane (`10.42.0.1 ↔ .2`), USB4-RDMA (`192.168.240.1 ↔ .2`), API Proxy (`:8080/:8443`), and optional external HTTPS relay (`STRIXFOLD_RELAY_URL`).
- **USB4 `40G + 40G` & RDMA Health**: Both nodes' `0-2`/`1-2` link speeds (`20.0 Gb/s x2` alert if degraded), per-rail `usb4_rdma*` live TX/RX Gbps and `rx_lost_frames` total & Δ, collectives `host=0` fallback check, `amd_iommu=off`, `kho=off`, and SMU H2H badges.
- **LLM Throughput & Slots**: Live `decode tok/s` & `prefill tok/s` (`/health`), active/queued streams, per-slot KV cache occupancy (`Slot 0..3`), DSpark MTP acceptance %, P50/P95 TTFT, GPU Prompt Cache hit rate, `sf-disk` write ms, and recent completed requests.
- **Hardware Utilization (`node0` & `node1`)**: GPU busy %, SCLK MHz, Package Power (W / TDP cap), CPU % & Load Avg, GPU/CPU Temp °C, `IT8613E` Fan RPM/PWM & thermal daemon state, GPU GTT GiB, Non-CMA Free RAM & `CmaFree`.
- **Alerts & Tabbed Log Viewer**: Automatic CRIT/WARN banners + searchable viewer for `alerts`, `rank0.log`, `rank1.log`, and `journalctl -k` on both nodes (zero `sudo`).

## Usage

```bash
# Install & start as persistent systemd --user service on node1 (port 8899; avoids SearXNG :8888)
~/llm.sh dashboard start
~/llm.sh dashboard status
~/llm.sh dashboard stop

# Or run directly
./tools/monitor/dashboard_ctl.sh install
```

Open **`http://<node1_LAN_IP>:8899`** from any PC or phone on your LAN.
