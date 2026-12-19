# Beelink GTR9 Pro Thermal / Dynamic TDP & Fan Control (`tools/thermal/`)

> [!CAUTION]
> **STRICTLY BEELINK GTR9 PRO ONLY (`AZW / GTR Pro`, AMD Ryzen AI Max+ 395 Strix Halo)**
>
> Everything in this directory interacts directly with:
> 1. **AMD SMU mailbox** via `RyzenAdj v0.19.0+` (`FAM_STRIXHALO`, PCI Root `1022:1507`), and
> 2. **ITE `IT8613E` Super I/O** (`0xa30`, rev 12) fan PWM registers (`pwm2` / `pwm3`) via `frankcrawford/it87`.
>
> **DO NOT run these scripts or fan writes on other Strix Halo systems** (e.g., Bosgame M5, Framework Desktop, GMKtec EVO-X2, Sixunited AXB35, HP ZBook Ultra G1a). Other boards use completely different Embedded Controllers (`IT5570`, Sixunited EC, Framework ChromeEC, etc.) and register layouts; blind writes can hang the board, corrupt EC state, or stall cooling fans.
>
> Every script here sources [`hw_guard.sh`](hw_guard.sh) and **hard-refuses** execution unless ALL of the following match:
> - `/sys/class/dmi/id/board_vendor` == `AZW`
> - `/sys/class/dmi/id/board_name` == `GTR Pro`
> - `/proc/cpuinfo`: `cpu family == 26` and `model == 112` (Strix Halo)
> - PCI `00:00.0` == `1022:1507`
> - (For fan PWM): `hwmon*/name == "it8613"` with `fan2_input`, `pwm2`, `pwm3`, `pwm2_enable`, `pwm3_enable`.

---

## Verified Hardware Findings (`2 × Beelink GTR9 Pro`, Linux `7.0.0-48-generic`)

### 1. Why BIOS `Performance (140W)` vs `Balanced (120W)` Matters for LLM Workloads
- **Decode (`tg`)** is primarily **LPDDR5X memory-bandwidth-bound** — raising TDP from 120W → 140W yields minimal decode gain.
- **Prefill (`pp`, 2K–97K+, `99.3%` GPU busy)** is **power- and clock-bound**:
  - In BIOS `Balanced (120W)`, both nodes pin at **`119.8–120.0 W`** throughout 14K–97K prefills, clamping GPU SCLK at **`2,403–2,444 MHz`** (out of `2,900 MHz` max — leaving **~450–490 MHz** untapped!).
  - However, switching BIOS permanently to `Performance (140W)` raises the EC's **idle baseline fan floor** so the fans stay audibly spinning even when the cluster is completely idle (`~10 W / 31–35 °C`).
- **Goal**: Keep BIOS in quiet **`Balanced (120W)`** for silent idle, and dynamically boost TDP (`132W` STAPM / `140W` Fast·Slow) + active fan curve **only when LLM GPU load arrives** (with an aggressive `summer` profile for hot ambient / 10GbE cooling).

### 2. Observed Hardware Signature (BIOS Revisions Verified Identical at Register Level)
Even two identical GTR9 Pro units can ship with different BIOS & SMU firmware revisions:
- **`node1`**: `vendor=AZW`, `board=GTR Pro`, **`bios=GTRPRPI1001C`** (`2026-05-12`), `smc_fw=0x0a640500`
- **`node0`**: `vendor=AZW`, `board=GTR Pro`, **`bios=GTRPR09`** (`2026-10-22`), `smc_fw=0x0a640700`

Using [`probe_readonly.sh`](probe_readonly.sh) (zero TDP/PWM writes), **both** BIOS revisions were confirmed 100% identical on:
- `SMU BIOS Interface Version: 25`, `PM Table Version: 64020c`, stock `120W / 90°C` limits
- `IT8613E` at `0xa30` rev 12, `fan2_input`, `pwm2/pwm3`, `freq=23437`, SmartGuardian `30°C(hyst 26) / 35°C / 91°C`, `slope=8`, `auto_start=70`

Always run [`probe_readonly.sh`](probe_readonly.sh) first on any new unit or after a BIOS update before enabling writes.

### 3. `RyzenAdj v0.19.0` Behavior on GTR9 Pro (`FAM_STRIXHALO`, SMU v25, PM Table `64020c`)
- Stock BIOS `Balanced`: `STAPM=120.0 W`, `PPT FAST=120.0 W`, `PPT SLOW=120.0 W`, `THM LIMIT=90.0 °C`.
- Applying `--stapm-limit=140000 --fast-limit=140000 --slow-limit=140000`:
  - `STAPM LIMIT` rises to **`132.0 W`** (firmware STAPM clamp in Balanced BIOS)
  - `PPT LIMIT FAST` & `PPT LIMIT SLOW` rise to **`140.0 W`**
  - Persists cleanly (no EC overwrite observed over 3s+ hold) and restores cleanly to `120.0 W`.

### 4. `IT8613E` Fan Control (`frankcrawford/it87` + `modprobe hwmon-vid`)
- Requires `modprobe hwmon-vid` before `insmod it87.ko` (`vid_from_reg` / `vid_which_vrm` dependency).
- Exposes `hwmon*/name = it8613` at `0xa30` (rev 12):
  - `fan2_input`: turbine fan tachometer (`0 RPM` at `≤30°C`, `1,421 RPM` at idle `pwm=70`, `2,616 RPM` at `pwm=160`).
  - `pwm2` & `pwm3`: dual turbine PWM channels (`0..255`, `freq=23437 Hz`), both BIOS default `enable=2` (SmartGuardian hardware auto: `point1=30°C`, `point2=35°C`, `point3=91°C`, `slope=8`, `auto_start=70`).
- **Critical `IT8613E` Restore Quirk**:
  - Switching directly from `pwm_enable=1` (e.g. `pwm=160`) back to `pwm_enable=2` while `temp1` is inside the `[30°C, 35°C]` hysteresis band leaves `160` latched in the PWM duty register (`2,616 RPM` stays stuck!).
  - **Mandatory restore sequence** (implemented in `restore_it8613_auto()` in [`hw_guard.sh`](hw_guard.sh)):
    1. Ensure `pwm2_enable=1`, `pwm3_enable=1`
    2. Write `70` (`pwm2_auto_start`) to `pwm2` and `pwm3`
    3. Write `2` to `pwm2_enable` and `pwm3_enable` → immediately returns to silent BIOS SmartGuardian (`0–1,420 RPM`).

---

## Prefill Power-Limit Baseline & 140W A/B Measurements

### Baseline: BIOS `Balanced (120W)` (`dsv41-fitq-unbound`, 80G RDMA, Phase 8 `kit 558e19f60906`)

| Cold Prompt (`cached=0`) | `prefill_s` | `pp` (`tok/s`) | `node0` Avg / Max Power & Clock & `Tmax` | `node1` Avg / Max Power & Clock & `Tmax` & Fan |
|---|---:|---:|---|---|
| **2.7K** (`2,722t`) | `1.877 s` | `1,450.0` | `80.9 / 80.9 W` · `1,918 MHz` · `42.0 °C` | `72.9 / 72.9 W` · `1,851 MHz` · `47.0 °C` · `1,421 RPM` |
| **14.3K** (`14,279t`) | `8.074 s` | `1,768.4` | `112.6 / 119.6 W` · `2,371 MHz` · `45.0 °C` | `113.2 / 119.1 W` · `2,466 MHz` · `59.0 °C` · `1,767 RPM` |
| **29.8K** (`29,779t`) | `16.679 s` | `1,785.4` | `117.9 / 119.8 W` · `2,403 MHz` · `50.0 °C` | `118.3 / 119.8 W` · `2,442 MHz` · `63.0 °C` · `1,844 RPM` |
| **97.3K** (`97,313t`) | `55.872 s` | `1,741.7` | **`119.0 / 120.0 W`** · `2,407 MHz` · `59.0 °C` | **`118.9 / 119.8 W`** · `2,444 MHz` · `73.0 °C` · `1,962 RPM` |

> **Key takeaway (120W)**: Both nodes are 100% power-capped at `120.0 W` (`~2,407–2,444 MHz` vs `2,900 MHz` max) with large winter thermal headroom (`59 °C` / `73 °C`, fan only `1,962 RPM`).

### Measured A/B: `120W Balanced` (`off`) vs `140W Dynamic Boost` (`strixfold-thermald boost-140w`, Phase 9D `kit 615eadfdd3ce`)

Both nodes ran the exact same cold real-code corpus (`cached=0`, `dsv41-fitq-unbound`, 80G RDMA `PREFILL_SPLIT=256`, **Phase 9D `752925e208b6`**) using the production `strixfold-thermal.service` daemon (`~/llm.sh thermal boost-140w` → automatic `140W / tctl=88°C` + dynamic PWM fan curve under load, automatic silent `120W / BIOS_AUTO` restore on idle/exit). Zero thermal throttling across `291K` consecutive cold prefill tokens (`14K + 30K + 97K + 150K`) on both `GTRPRPI1001C` and `GTRPR09`.

#### Cold Real-Code Prefill (`cached=0`)

| Cold Prompt (`cached=0`) | `120W` (`pp` / `prefill_s`) | **`140W` (`pp` / `prefill_s`)** | Gain (`Δ pp` / `Δ s`) | Sustained Power (`node0` / `node1`) | GPU SCLK (`node0` / `node1`) | `Tmax` (`node0` / `node1`) | Fan (`node0` / `node1`) |
|---|---:|---:|---:|---|---|---|---|
| **`prefill_2k`** (`2,018t`) | `1,812.0` (`1.114 s`) | **`1,901.3`** (`1.061 s`) | **`+4.9%`** (`-52 ms`) | `~134 W` / `~134 W` | `~2,590 / 2,600 MHz` | — | active PWM |
| **`14.3K`** (`14,275t`) | `1,782.1` (`8.013 s`) | **`1,878.2`** (`7.600 s`) | **`+5.4%`** (`-0.41 s`) | `133.4→139.2 W` / `134.5→139.4 W` | `2,591 / 2,602 MHz` | `55 / 71 °C` | `2,410 / 3,013 RPM` |
| **`29.8K`** (`29,775t`) | `1,787.0` (`16.664 s`) | **`1,865.8`** (`15.959 s`) | **`+4.4%`** (`-0.71 s`) | `136.1→138.6 W` / `136.8→138.6 W` | `2,572 / 2,602 MHz` | `58 / 75 °C` | `2,547 / 3,096 RPM` |
| **`97.3K`** (`97,309t`) | `1,748.9` (`55.642 s`) | **`1,836.0`** (`53.000 s`) | **`+5.0%`** (`-2.64 s`) | **`138.1→139.3 W`** / **`138.1→139.5 W`** | `2,586 / 2,497 MHz` | `64 / 80 °C` | `2,743 / 3,325 RPM` |
| **`150.2K`** (`150,229t`) | `1,696.3` (`88.564 s`) | **`1,791.4`** (`83.862 s`) | **`+5.6%`** (`-4.70 s`) | **`138.3→139.5 W`** / **`138.0→139.3 W`** | `2,558 / 2,609 MHz` | `67 / 83 °C` | `2,824 / 3,461 RPM` |

#### Decode & Multi-Stream Parallel (`bench_phase4.py` + `round-curve`, 10/10 0-bit exact SHA)

| Decode Workload (`temperature=0`, Unbound v2 `524K`) | `120W Balanced` (`off`) | **`140W Boost` (`boost-140w`)** | Δ | 0-bit SHA Parity |
|---|---:|---:|---:|---|
| **`code_400`** (`DRAFTS=1`, 400t) | `85.96 tok/s` | **`86.60 tok/s`** | `+0.7%` | `e33caf596e65` ✅ |
| **`prose_372`** (`DRAFTS=1`, 372t) | `49.24 tok/s` | **`49.53 tok/s`** | `+0.6%` | `7c96533b573a` ✅ |
| **`korean_200`** (`DRAFTS=1`, 200t) | `54.85 tok/s` | **`55.16 tok/s`** | `+0.6%` | `25a33ac32b27` ✅ |
| **`par2_200`** (`2×200t`, agg / sum) | `71.89 / 96.93 tok/s` | **`72.28 / 99.57 tok/s`** | `+0.5%` agg / `+2.7%` sum | 2/2 ✅ |
| **`par4_200`** (`4×200t`, agg / sum) | `92.61 / 120.27 tok/s` | **`93.76 / 121.22 tok/s`** | **`+1.2%` agg** | 4/4 ✅ |
| **`AR_N1`** (`R=1`, 64t, sum / agg) | `35.15 / 32.65 tok/s` | **`35.21 / 32.79 tok/s`** | `+0.2%` | `896ca8ae40aa` ✅ |
| **`AR_N3`** (`R=3`, 3×64t, sum / agg) | `65.05 / 59.18 tok/s` | **`65.44 / 59.51 tok/s`** | `+0.6%` | 3/3 ✅ |
| **`AR_N4`** (`R=4`, 4×64t, sum / agg) | `75.28 / 68.12 tok/s` | **`75.85 / 68.60 tok/s`** | **`+0.8%`** | 4/4 ✅ |

*(Earlier Phase 8 `kit 558e19f60906` manual `RyzenAdj` + `pwm=170` A/B from cool idle measured `14.3K`: `1,768.4 → 1,866.4` `+5.5%`, `29.8K`: `1,785.4 → 1,866.1` `+4.5%`, `97.3K`: `1,741.7 → 1,822.0` `+4.6%`.)*

#### Analysis & Practical Takeaways
1. **Why `+16%` Watts yields `+4.5% ~ +5.5%` Prefill (`pp`)**:
   - Near the top of Strix Halo's V/f curve, `+16%` power (`119 → 138 W`) gives **`+7.1% ~ +9.1%`** GPU clock (`2.42 → 2.62 GHz`).
   - DeepSeek V4.1 MoE prefill (`PREFILL_SPLIT=256`) is roughly **55–60% GPU-compute-bound** (scales with SCLK) and **40–45% LPDDR5X MoE weight-streaming-bound** (fixed memory bandwidth regardless of TDP), yielding **`+4.5% ~ +5.5%`** net prefill speedup.
2. **Summer Cooling Value (Even at 120W!)**:
   - In cool winter ambient (`~33 °C` idle), `node1` already reaches `73 °C` at 120W (BIOS auto `1,962 RPM`) and `79 °C` at 140W (`2,766 RPM`).
   - In summer (`+10–15 °C` higher ambient), BIOS auto `120W` risks approaching the `90 °C` thermal throttle ceiling on `node1`. Dynamic software fan control via `IT8613E` allows **silent idle (`en=2`, `pwm=70`)** while ramping fans proactively under LLM load — with or without the 140W TDP boost.

### Dynamic Thermal / Fan Daemon & `llm.sh` Integration (GTR9 Pro Only)

| Component | Purpose |
|---|---|
| [`hw_guard.sh`](hw_guard.sh) | Strict Beelink GTR9 Pro identity gate (`AZW / GTR Pro`, `Fam26/Mod112`, PCI `1022:1507`, `it8613`) + safe `restore_it8613_auto()` |
| [`probe_readonly.sh`](probe_readonly.sh) | Zero-write compatibility verifier (SMU Interface, PM Table, `IT8613E` SmartGuardian curve) |
| [`bench_prefill_tdp_ab.sh`](bench_prefill_tdp_ab.sh) | Dual-node 140W cold prefill A/B benchmark with unconditional `EXIT` restore |
| [`strixfold_thermald.py`](strixfold_thermald.py) | Root `systemd` daemon per node: polls sysfs at 2 Hz (`<0.2 ms`, zero PCI spam at idle), dynamically scales TDP & `pwm2`/`pwm3`, thermal backstop (`≥82–84 °C → 120W`), fail-safe `SIGTERM`/`EXIT` restore |
| [`install_thermal.sh`](install_thermal.sh) | One-time dual-node installer (`ryzenadj`, `it87` DKMS + `/etc/modules-load.d/it87-gtr9pro.conf`, `strixfold-thermal.service`, default mode `off`; supports `--local-only` & `--uninstall`) |
| [`thermal_ctl.sh`](thermal_ctl.sh) | Passwordless 2-node mode switcher (`off` / `boost-140w` / `summer-120w` / `summer-140w` / `status` / `check` / `preflight`); **hard-errors on non-GTR9 Pro boards** |

#### Supported Modes (Quiet Idle on ALL Modes!)

| Mode | Idle Behavior | Active LLM Load Behavior | Thermal Backstop | Best For |
|---|---|---|---|---|
| **`off`** *(Default)* | `120W`, BIOS SmartGuardian auto (`en=2`, silent) | `120W`, BIOS auto (zero daemon writes) | BIOS `90 °C` | Quiet daily operation / non-GTR9 Pro boxes |
| **`boost-140w`** (`--thermal=on`) | `120W`, BIOS auto (`pwm=70 → en=2`, silent) | `140W` (`tctl=88 °C`) + balanced active fan (`130→250` PWM) when `gpu_busy ≥ 35%` or `≥ 45W` (`≥1s`) | `≥ 84 °C → 120W` (resume `≤ 76 °C`) | Faster prefill (`+4.5–5.5%`) with quiet idle |
| **`summer-120w`** (`--summer`) | `120W`, BIOS auto while `≤ 50 °C` (kicks in if chassis `≥ 58 °C`) | `120W` (`tctl=86 °C`) + aggressive summer fan (`145→255` PWM) when `gpu_busy ≥ 25%` or `≥ 35W` | `120W` cap + `255` PWM at `≥ 80 °C` | Hot summer ambient cooling without extra watts |
| **`summer-140w`** (`--summer-boost`) | Same quiet idle as `summer-120w` | `140W` (`tctl=86 °C`) + aggressive summer fan (`145→255` PWM) | `≥ 82 °C → 120W` (resume `≤ 74 °C`) | Max prefill + aggressive summer cooling |

#### Step-by-Step Installation & Usage (Fresh Box → Ready)

##### Step 0. Build Prerequisites on `node1` (Once)
Both nodes need `dkms`, `gcc`, `make`, and running kernel headers (on `node0` too, because `install_thermal.sh` builds the `it87` DKMS module locally on each node). `RyzenAdj` only needs to be built once on `node1` (`install_thermal.sh` copies the binary to `node0`):

```bash
# On BOTH node1 and node0:
sudo apt update && sudo apt install -y git build-essential cmake libpci-dev dkms "linux-headers-$(uname -r)"

# On node1: build RyzenAdj (v0.19.0+ with FAM_STRIXHALO) & clone frankcrawford/it87
mkdir -p ~/ai/thermal && cd ~/ai/thermal

git clone --depth 1 https://github.com/FlyGoat/RyzenAdj.git
cd RyzenAdj && mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
make -j"$(nproc)"
./ryzenadj --version   # expect v0.19.0+

cd ~/ai/thermal
git clone --depth 1 https://github.com/frankcrawford/it87.git
```

*(If you place `RyzenAdj` or `it87` elsewhere, pass `RYZENADJ_SRC=/path/to/ryzenadj IT87_SRC_DIR=/path/to/it87` when running `install_thermal.sh`.)*

##### Step 1. Read-Only Hardware & BIOS Compatibility Check (Zero Writes)
Always run the zero-write probe first on any new unit or after a BIOS update (also run on `node0` via `ssh -t node0-lan`):
```bash
sudo /home/ubuntu/ai/StrixFold/tools/thermal/probe_readonly.sh
```

##### Step 2. One-Time Dual-Node Daemon + `it87` DKMS Installation
Installs `/usr/local/bin/ryzenadj`, DKMS `it87` + `/etc/modules-load.d/it87-gtr9pro.conf` (survives reboots & kernel updates), and `strixfold-thermal.service` on **both** `node1` and `node0` (starts in quiet **`off`** mode):
```bash
/home/ubuntu/ai/StrixFold/tools/thermal/install_thermal.sh
```

##### Step 3. Daily Use via `~/llm.sh` (Passwordless On/Off)
```bash
# Interactive menu: start 1~4 asks OFF (default quiet) vs boost-140w / summer-120w / summer-140w
~/llm.sh

# Direct CLI launch (hard-errors immediately if NOT Beelink GTR9 Pro when ON!)
~/llm.sh start 524k --unbound                       # Default: thermal OFF (quiet 120W)
~/llm.sh start 524k --unbound --thermal=boost-140w  # Quiet idle <-> 140W prefill boost
~/llm.sh start 524k --unbound --thermal=summer-120w # Quiet idle <-> aggressive summer fan (120W)
~/llm.sh start 524k --unbound --thermal=summer-140w # Quiet idle <-> 140W boost + summer fan

# Toggle live at any time without restarting the LLM (or menu 10 in ~/llm.sh)
~/llm.sh thermal status
~/llm.sh thermal boost-140w
~/llm.sh thermal summer-120w
~/llm.sh thermal off
```

##### Step 4. Clean Uninstall (Optional)
Stops the service (restoring `120W` + BIOS SmartGuardian auto fan) and removes the unit + `it87` DKMS from both nodes:
```bash
/home/ubuntu/ai/StrixFold/tools/thermal/install_thermal.sh --uninstall
```

#### Verified Live E2E (`2 × Beelink GTR9 Pro`, `it87` DKMS MOK-signed, `strixfold-thermal.service`)
- **`boost-140w` Idle**: `node0 10.3W / 32.0°C / BIOS_AUTO (1,403 RPM)` · `node1 10.8W / 33.8°C / BIOS_AUTO (1,442 RPM)` (dead-silent)
- **During 14.3K Cold Prefill (`+4s`)**: `node0 ACTIVE 136.4W / 51.0°C / pwm=136 (2,272 RPM) / 2,577 MHz` · `node1 ACTIVE 135.8W / 64.0°C / pwm=172 (2,710 RPM) / 2,606 MHz` (`1,852.0 tok/s`)
- **15s Post-Prefill Cooldown**: automatically returned to `IDLE 120W / BIOS_AUTO (1,403 / 1,424 RPM)` on both nodes with zero PWM latching.
