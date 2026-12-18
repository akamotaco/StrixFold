# Getting started: two new boxes to a first answer

This page gives the order of the steps, from two new boxes to a first answer and a benchmark, on either of the two box
types we use. The long parts already have their own guides. This page links to the right section of each and lists the
commands to run in order.

Using an AI coding tool to do it? Read [AI-SETUP.md](AI-SETUP.md) yourself first: it says what changes on your boxes and has the
lines to give the tool. Either way, `./strixfold doctor` in a clone of this repository says what a box still needs at any point. It
only reads.

The two boxes play different parts. **node0** is rank 0 and serves the API. **node1** is rank 1, and it is also where
you build and run the scripts. Pick which box is which before you start.

Our published numbers come from a pair of AMD Ryzen AI Halo boxes (see [Tested on](../README.md#tested-on)). We've
also run pairs of Bosgame M5s: their speed, cooling and USB4 links are in [BOSGAME-M5.md](BOSGAME-M5.md). To run
StrixFold's userspace in a rootless Podman container on Fedora instead, see [FEDORA-PODMAN.md](FEDORA-PODMAN.md).

## 1. What you need

- **Two boxes of the same type:** two AMD Ryzen AI Halo developer boxes, or two Bosgame M5s. Both types have the Ryzen
  AI Max+ 395 (Radeon 8060S, gfx1151) with 128 GB of memory. Other brands with that chip and memory work too, including
  pairs of two different brands: [HARDWARE.md](HARDWARE.md) lists them, with their USB4 ports and BIOS notes.
- **Two USB4 cables** between the boxes.
- **For a Bosgame M5:** a USB stick of 1 GB or more, a monitor and a USB keyboard
  ([BOSGAME-M5.md](BOSGAME-M5.md)).
- **Internet on both boxes,** for packages and for the standalone ~440 GiB FITQ model file (`AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw`, downloaded on `node1`).
- **Free disk space:** about 700 GB on `node1` (440 GiB `model.fitq` + 100 GiB `rank1` cache + 64 GiB `sf-disk`) and 360 GB on `node0` (100 GiB `rank0` cache + 185 GiB Engram + 64 GiB `sf-disk`).
- **Time:** about 30 minutes per box for OS/ROCm/USB4 setup, plus model download and FITQ rank-cache conversion (`prepare_fitq_inputs.cpp`).

## 2a. AMD Ryzen AI Halo

The Ryzen AI Halo ships with AMD's OS "AMD Ryzen AI Developer Platform 1 (rex)", which is based on Debian 13. Ours came
with the stack StrixFold needs already installed:
- kernel 7.2.7+rex-amd64, from AMD's apt repositories;
- ROCm 10.0.0-4 and therock-gfx1151;
- Secure Boot on;
- the kernel options that give the GPU 124 GiB.

Check each of these on both boxes:

```bash
grep PRETTY_NAME /etc/os-release       # AMD Ryzen AI Developer Platform 1 (rex)
uname -r                               # 7.2.7+rex-amd64
mokutil --sb-state                     # SecureBoot enabled
cat /sys/class/dmi/id/bios_version     # ours: 04.01
dpkg -l linux-image-7.2.7+rex-amd64 amdrocm-core10.0-gfx1151 amdrocm-core-sdk10.0-gfx1151 therock-gfx1151
cat /sys/class/drm/card*/device/mem_info_gtt_total   # 133143986176 (124 GiB)
```

- **Packages:** each package's line in the `dpkg -l` output should start with `ii` (installed) or `hi` (installed and
  held). The ROCm packages should be at 10.0.0-4 and therock-gfx1151 at 10.0+rex1bvdebian13.1. Install any missing package with the command in
  [BOSGAME-M5.md step 7](BOSGAME-M5.md#7-rocm-100), which uses the same repository.
- **GPU memory:** if the GTT total is lower than 133143986176, the kernel options are missing. Add them as in
  [BOSGAME-M5.md step 5](BOSGAME-M5.md#5-give-the-gpu-124-gib), then restart.
- **Sleep:** if the box is set to sleep when idle, mask the sleep targets as in that step too. The input preparation
  runs for a long time.

You don't need the Secure Boot step: the Ryzen AI Halo's firmware already trusts the kernel's signer.

Hold the stack at these versions. This also stops their security updates; see
[BOSGAME-M5.md step 4](BOSGAME-M5.md#4-kernel-727-and-firmware) for how to take one.

```bash
sudo apt-mark hold linux-image-7.2.7+rex-amd64 firmware-amd-graphics amd64-microcode
sudo apt-mark hold $(dpkg-query -W -f '${Package}\n' 'amdrocm*') therock-gfx1151
sudo usermod -aG render,video "$USER"
```

Log out and back in (or open a new SSH session) so the new groups apply, then check the GPU:

```bash
/opt/rocm/core-10.0/bin/rocminfo | grep -m1 gfx1151
/opt/rocm/core-10.0/bin/hipconfig --version   # 7.15...
/sbin/ldconfig -p | grep libamdhip64.so.7     # => /opt/rocm/lib/libamdhip64.so.7
```

Then go to step 3.

## 2b. Bosgame M5

Follow steps 1 to 7 of [BOSGAME-M5.md](BOSGAME-M5.md) on both boxes. It sets up the BIOS and installs Debian 13. It
installs the 7.2.7 kernel with Secure Boot on, gives the GPU 124 GiB, and installs ROCm 10.0. That is the same stack
as the Ryzen AI Halo. Then go to step 3.

## 2c. Beelink GTR9 Pro (Ubuntu 26.04 / Linux 7.0+ — Our Verified Production Stack)

On **both** `node0` and `node1`:
1. **BIOS**: Keep default **`Balanced (120W)`** for silent idle (optional software `140W` prefill boost & summer fan control can be added later via [`tools/thermal/`](../tools/thermal/README.md)), and set UMA/VRAM to Auto (Linux GTT handles up to 124 GiB dynamically).
2. **Kernel options (Linux 7.0+ `kho=off` + 124 GiB GPU GTT)**:
   - On Linux 7.0+, **always add `kho=off`** to `GRUB_CMDLINE_LINUX_DEFAULT` in `/etc/default/grub` alongside `amdgpu.gttsize=126976 ttm.pages_limit=32505856 ttm.page_pool_size=32505856`, then run `sudo update-grub && sudo reboot`.
   - Verify after reboot:
     ```bash
     grep -E 'MemAvailable|CmaFree' /proc/meminfo   # CmaFree should be 0 kB (recovers ~13.3 GiB/node!)
     cat /sys/class/drm/card*/device/mem_info_gtt_total   # ~133143986176 (124 GiB)
     ```
3. **Keep cluster alive after closing SSH / PuTTY (`systemd` Linger — CRITICAL!)**:
   Run on **both** `node0` and `node1` once so closing your last SSH/PuTTY window does NOT stop the LLM:
   ```bash
   sudo loginctl enable-linger "$USER"
   loginctl show-user "$USER" -p Linger   # expect: Linger=yes
   ```
4. **SMU H2H (Beelink GTR9 Pro USB4 full bandwidth)**: Ensure `gtr9-usb4-h2h` is applied on boot (`[ -f /run/gtr9-usb4-h2h.applied ]`) if using Dual USB4 TCP or RDMA.

Then go to step 3.

## 3. Link the two boxes

Why the link is set up this way (two cables with separate jobs, MTU 1500) is in
[TUNING.md](TUNING.md#the-link). The addresses below are the ones `serve.conf` expects.

| | node0 | node1 |
|---|---|---|
| `thunderbolt0` (control and per-token data) | 10.40.0.1/24 | 10.40.0.2/24 |
| `thunderbolt1` (stripe and bulk copies) | 10.40.1.1/24 | 10.40.1.2/24 |
| MTU | 1500 on both | 1500 on both |

Connect each USB4 port to the matching port on the other box. Each cable shows up as a network interface from the
`thunderbolt_net` driver:

```bash
ip -br link | grep thunderbolt     # thunderbolt0 and thunderbolt1; if none, run: sudo modprobe thunderbolt_net
```

If a cable still makes no interface, try another pair of ports. On other machines than these two, not every USB4 port
links to another computer: a Framework Desktop and a Minisforum MS-S1 Max found no link between their AMD USB4 ports,
and linked when the Framework's USB4 port was cabled to one of the MS-S1 Max's Intel USB4 v2 ports (a community
report, November 2026). `sudo dmesg | grep -i thunderbolt` shows whether the boxes saw each other at all.

Give the interfaces fixed addresses that survive a restart, with IPv6 off on the link. A Bosgame M5 set up with
BOSGAME-M5.md uses ifupdown; write this file on node0, and on node1 the same file with `.2` in place of `.1` in both
addresses:

```bash
sudo tee /etc/network/interfaces.d/usb4 >/dev/null <<'EOF'
allow-hotplug thunderbolt0
iface thunderbolt0 inet static
    address 10.40.0.1/24
    mtu 1500
    post-up sysctl -q -w net.ipv6.conf.thunderbolt0.disable_ipv6=1

allow-hotplug thunderbolt1
iface thunderbolt1 inet static
    address 10.40.1.1/24
    mtu 1500
    post-up sysctl -q -w net.ipv6.conf.thunderbolt1.disable_ipv6=1
EOF
sudo ifup thunderbolt0 thunderbolt1
```

The Ryzen AI Halo's OS uses NetworkManager instead. Add one profile per cable; these are node0's, use `.2` on node1
(ours are set up exactly like this):

```bash
sudo nmcli con add type ethernet ifname thunderbolt0 con-name usb4-a ipv4.method manual ipv4.addresses 10.40.0.1/24 ethernet.mtu 1500 ipv6.method disabled
sudo nmcli con add type ethernet ifname thunderbolt1 con-name usb4-b ipv4.method manual ipv4.addresses 10.40.1.1/24 ethernet.mtu 1500 ipv6.method disabled
```

Check from node1:

```bash
ping -c 3 10.40.0.1 && ping -c 3 10.40.1.1
ip link show thunderbolt0 | grep -o 'mtu [0-9]*'   # mtu 1500
```

If only one ping answers, the cables are crossed: each box's `thunderbolt0` must be on the same cable. Swap the two
cables at one box, or swap the two addresses in that box's configuration.

node1 reaches node0 over SSH with no password prompt via **two** aliases: `node0` (USB4 TCP `10.40.0.1`) and `node0-lan` (your LAN IP or direct 10GbE `10.42.0.1`, used by `llm.sh`, `set_node0_ip.sh`, `cluster_power.sh`, and Option 2 RDMA). On node1:

```bash
[ -f ~/.ssh/strixfold ] || ssh-keygen -t ed25519 -N '' -C strixfold -f ~/.ssh/strixfold   # for node0 only, no passphrase
ssh-copy-id -i ~/.ssh/strixfold.pub -o PreferredAuthentications=keyboard-interactive,password 10.40.0.1
# Replace <NODE0_LAN_IP> with node0's LAN IP (or 10.42.0.1 for wired standalone):
cat >> ~/.ssh/config <<'EOF'

Host node0
    HostName 10.40.0.1
    IdentityFile ~/.ssh/strixfold
    IdentitiesOnly yes

Host node0-lan
    HostName <NODE0_LAN_IP>
    IdentityFile ~/.ssh/strixfold
    IdentitiesOnly yes
EOF
chmod 600 ~/.ssh/config
ssh node0 true && ssh node0-lan true
```

> **Optional — Option 2: 80 Gbps USB4-over-RDMA (Max Performance)**:
> If you also connect a direct Ethernet cable between `node0` and `node1` (`10.42.0.1/24` ↔ `10.42.0.2/24`), you can upgrade the interconnect to **80G USB4-over-RDMA** (with optional `amd_iommu=off`) by following [`tools/usb4-rdma/README.md`](../tools/usb4-rdma/README.md). Validate both USB4 cables under bidirectional load with `tools/dsv41-hip/usb4_cable_test.sh`. `llm.sh` auto-detects TCP vs RDMA with zero config fork.

The scripts use this key with nobody there to type a passphrase, so it is a key of its own: your other keys keep theirs.
Anything that runs as you on node1 can use it to run commands as you on node0. Add a `User` line under `Host node0` if your user name on node0 is different. Large copies to node0 then go over the
USB4 link.

## 4. Toolchain and source

On both boxes (`first_light.sh` asks the server's `/health` with `curl`):

```bash
sudo apt install git rsync wget curl python3-venv
```

On node1, install Zig 0.17.0 so that `~/opt/zig/zig` is the zig binary (`zig_build.sh` looks there; set `ZIG` to
use another path). The hash is the one [ziglang.org](https://ziglang.org/download/) publishes for this file:

```bash
cd /tmp && wget https://ziglang.org/download/0.17.0/zig-x86_64-linux-0.17.0.tar.xz
echo "1cbe9df9f27e6b78d14ccbca43b6703a404ef79ef1c463de901d7f088d4e2026  zig-x86_64-linux-0.17.0.tar.xz" | sha256sum -c
mkdir -p ~/opt && tar -xf zig-x86_64-linux-0.17.0.tar.xz -C ~/opt && ln -sfn zig-x86_64-linux-0.17.0 ~/opt/zig
~/opt/zig/zig version                 # 0.17.0
cd ~
```

Clone this repository on node1:

```bash
mkdir -p ~/ai && git clone https://github.com/akamotaco/StrixFold.git ~/ai/StrixFold
cd ~/ai/StrixFold
```

Both boxes need the Python venv for the input tools. node1 uses it to prepare the inputs, and both use it to check
them. It is pinned by hash in `tools/dsv41-hip/requirements-inputs.lock.txt`; Debian 13's `python3` is 3.13, which the
lock file needs.

```bash
python3 -m venv ~/venvs/tfp-inputs
~/venvs/tfp-inputs/bin/pip install --no-deps --require-hashes -r tools/dsv41-hip/requirements-inputs.lock.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu
scp tools/dsv41-hip/requirements-inputs.lock.txt node0:/tmp/
ssh node0 'python3 -m venv ~/venvs/tfp-inputs && ~/venvs/tfp-inputs/bin/pip install --no-deps --require-hashes \
    -r /tmp/requirements-inputs.lock.txt --extra-index-url https://download.pytorch.org/whl/cpu'
```

On node1, make a second venv for the pinned AMD Triton build, which compiles the auxiliary kernels. The wheel is
named in [tri/README.md](../tools/dsv41-hip/tri/README.md) under "Toolchain":
`triton==3.8.0+git675c5987.rocm10.1.0a20260822` (cp313), from AMD's nightly index. Download it, check it and install
it:

```bash
mkdir -p ~/tfp/tri/wheels && cd ~/tfp/tri/wheels
W=triton-3.8.0+git675c5987.rocm10.1.0a20260822-cp313-cp313-linux_x86_64.whl
wget -O $W "https://rocm.nightlies.amd.com/whl-multi-arch/${W/+/%2B}"
echo "1bab2eeb8f4beccad389a497a45b3018fa6291ab93c577f04b1376cf12422499  $W" | sha256sum -c
python3 -m venv ~/venvs/triton && ~/venvs/triton/bin/pip install --no-deps ./$W
cd ~/tfp/src/TensorFold
```

## 5. Build, prepare, deploy, serve

Each part below follows [BUILD_AND_RUN.md](../tools/dsv41-hip/BUILD_AND_RUN.md). Run everything on node1, from
`~/tfp/src/TensorFold`, unless it says otherwise.

### The Triton kit (once)

Compile the recorded and derived Triton launches for gfx1151 into `~/tfp/tri/kit/gfx1151`. This is step 3 of
[tri/README.md](../tools/dsv41-hip/tri/README.md).

```bash
cd tools/dsv41-hip/tri
systemd-run --user --scope -p CPUQuota=800% -p MemoryHigh=12G -p MemoryMax=16G taskset -c 8-15,24-31 nice -n 10 \
    ~/venvs/triton/bin/python aot_build.py ../../../zig/src/families/dsv41/fixtures/launches.json ~/tfp/tri/kit/gfx1151 \
    --extra ../../../zig/src/families/dsv41/fixtures/derived_launches.json --jobs 8
cd ~/tfp/src/TensorFold
```

You can skip steps 1 and 2 of that README. They regenerate files that are already committed: `tri_kernels.py`,
`derived_launches.json`, and the recorded launches, which are byte-identical to the committed `launches.json`.

### Build and tests

```bash
tools/dsv41-hip/zig_build.sh test-dsv41-hip-host dsv41-cpu native-hip -Dhip-triton-kit=$HOME/tfp/tri/kit/gfx1151 -Doptimize=ReleaseFast
```

### Model files & FITQ Inputs

This repository is **FITQ-only** and uses the standalone FITQ 1.0 (`t3`, 3.0 bpw) checkpoint:

- Base model: [`AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw`](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw) (`model.fitq`, 439.75 GiB, SHA-256 `29d25450320eec702b5e39d417ff70cceb3676acf827a3e984d9eb8d7b288dc4`)
- Optional Unbound v2 sidecar source: [`nokeepai/DeepSeek-V4.1-Flash-1214-Unbound`](https://huggingface.co/nokeepai/DeepSeek-V4.1-Flash-1214-Unbound) ([UNCENSORED.md](UNCENSORED.md))

Follow [DEEPSEEK-1214.md](DEEPSEEK-1214.md) step-by-step to:
1. Download and verify `AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw`.
2. Convert `model.fitq` into TP2 `rank0`/`rank1` caches and `engram_fitq.json` with `tools/dsv41-hip/prepare_fitq_inputs.cpp`.
3. Generate `dsv41_token_map.json` (`tools/dsv41-zig/inputs/make_token_map.py`) and 524K/1M RoPE tables (`tools/dsv41-zig/kit/make_rope.py`).
4. Extract Vision weights (`tools/dsv41-hip/extract_fitq_vision.py`) if using `MODALITIES=text_image`.
5. Sync `rank0` to `node0` and deploy both nodes with `tools/dsv41-hip/deploy_rank0.sh`.

### Serve & Daily Operations (`llm.sh`)

For convenient one-command control from `node1`, link the helper scripts into `~` once:

```bash
ln -sf ~/ai/StrixFold/tools/dsv41-hip/llm.sh ~/llm.sh
ln -sf ~/ai/StrixFold/tools/dsv41-hip/set_node0_ip.sh ~/set_node0_ip.sh
ln -sf ~/ai/StrixFold/tools/dsv41-hip/cluster_power.sh ~/cluster_power.sh
```

1. **API-Key Proxy on `node0` (once)** — exposes LAN HTTP (`:8080`, easiest for home LAN) and TLS 1.3 HTTPS (`:8443`) in front of `127.0.0.1:18080`:
   See [DEEPSEEK-1214.md §6.1](DEEPSEEK-1214.md#61-api-key-http--https-proxy-setup-on-node0-once) for the exact copy-paste `strixfold-https-proxy.service` setup.
2. **Start, inspect, test, and stop the 2-node cluster**:
   ```bash
   ~/llm.sh                                      # Interactive control panel (recommended for beginners!)
   ~/llm.sh start 524k                           # Direct start: Stock 524K (default quiet 120W)
   ~/llm.sh start 524k --unbound                 # Unbound v2 524K
   ~/llm.sh start wide --unbound                 # 3–4 concurrent sessions (524K ctx / 2M KV pool)
   ~/llm.sh start 1m --unbound                   # Full 1M context window (2M KV pool)
   ~/llm.sh status                               # Check USB4 40G+40G, RAM/GTT, proxy, thermal status
   ~/llm.sh test                                 # End-to-end auth + live streaming check
   ~/llm.sh info                                 # Print API URLs, API Key, pi agent models.json path
   ~/llm.sh stop                                 # Gracefully stop LLM (flushes sf-disk cache)
   ```
3. **Additional operations**:
   - **Switch `node0` IP (LAN ↔ direct wired standalone `10.42.0.1`)**: `~/llm.sh ip` (or `~/set_node0_ip.sh`)
   - **Power off / reboot both boxes safely together**: `~/cluster_power.sh off` or `~/cluster_power.sh reboot` (or `~/llm.sh poweroff`)
   - **Optional — Beelink GTR9 Pro Dynamic `140W` Prefill Boost & Summer Fan Control**: see [`tools/thermal/README.md`](../tools/thermal/README.md) (GTR9 Pro only; hard-refuses other boards). Once installed, pass `--thermal=boost-140w` / `--thermal=summer-120w` / `--thermal=off` to `~/llm.sh start`, or toggle live via `~/llm.sh thermal`.

For coding agents (`pi agent`, OpenCode, DeepSeek Harness) and recommended sampling (`TEMPERATURE=0.6`, `TOP_K_MAX=56`, `SEED_RANDOM=1`, `DRAFT_TEMPERATURE=1.0`, `MAX_TOKENS=65536`), see [DEEPSEEK-1214.md §6](DEEPSEEK-1214.md#6-recommended-production-serveconf-settings-524k--1m-pool--4-streams--agents) and [AGENTS.md](AGENTS.md).

### Benchmark

The published numbers come from `qual/qual_bench.sh`, which runs the prompt set of the published two-DGX-Spark
benchmark ([RESULTS.md](RESULTS.md#how-we-measure)). It starts its own run, so stop the server first.

It needs the benchmark's prompt file, from the repository and commit that `source_lock.json` names under `recipe`:

```bash
TF_SERVE_CONF=$HOME/tfp/run/conf/my.conf ./first_light.sh down
git clone https://github.com/tonyd2wild/DeepSeek-V4.1-Flash-vLLM-DGX-Spark ~/tfp/qual/recipe
git -C ~/tfp/qual/recipe checkout 9fa230d3eb119f588e690bf9b87ce41ed902db60
mkdir -p ~/tfp/qual/bench/creator && cp ~/tfp/qual/recipe/bench/prompts-v1.json ~/tfp/qual/bench/creator/

cd ~/tfp/src/TensorFold/tools/dsv41-hip
qual/qual_bench.sh bench '$HOME/tfp/run/conf/my.conf' first --reps 5 --prefill 2000,8000
```

Results land in `~/tfp/qual/out/bench-first/`.

Ours, from [Results](../README.md#results):
- One chat writes 52.8 tok/s: the mean of the eight category medians, drafting on.
- Prompt reading is 1,414 tok/s at 2,952 tokens and 1,543 tok/s at 11,594 tokens.

Prompts longer than about 8,000 tokens need a larger `CONTEXT` in your configuration
([Settings that matter](../tools/dsv41-hip/BUILD_AND_RUN.md#settings-that-matter)).

Our numbers were measured inside quiet windows on both boxes, with nothing else running. Other load on either box
lowers the speed (`QUIET_BIN` in [BUILD_AND_RUN.md §6](../tools/dsv41-hip/BUILD_AND_RUN.md#6-check-and-measure)).
That section also has the served functional suite (`qual/qual_serve.sh`) and the fault checks. If you measure a pair,
please add your numbers to [COMMUNITY-RESULTS.md](COMMUNITY-RESULTS.md).

## 6. If something goes wrong

- **Box setup** (USB stick, boot menu, GPU memory, Secure Boot):
  [BOSGAME-M5.md, If something goes wrong](BOSGAME-M5.md#if-something-goes-wrong).
- **The link:** [TUNING.md](TUNING.md). A missing ping usually means crossed cables (step 3).
- **Serving, the ranks and the link at run time:**
  [BUILD_AND_RUN.md §7 Debugging](../tools/dsv41-hip/BUILD_AND_RUN.md#7-debugging) and
  [§8 Known issues](../tools/dsv41-hip/BUILD_AND_RUN.md#8-known-issues).
- **`inputs_manifest.json is X, the config pins Y`:** `BUNDLE_SHA256` in your configuration isn't your bundle's hash.
  Set it to `$H` (above) on both boxes.
- **`no verify report`:** run `verify_inputs.sh` on that box (the Inputs and Deploy steps above).
- **`is not idle` or `MemAvailable ... a rank needs`:** another engine is running on that box, or there's too little
  free memory. A rank needs `PEAK_GIB` + 8 GiB free.
- **`the GPU lock ... was not free`:** another GPU job holds `/var/tmp/halo-gpu.lock` on that box (a benchmark, a
  test, another engine). A run of this pair is not one: `up` says so when one is still up (`./first_light.sh down`
  first) and clears one whose rank 0 died.
- **Rank 0's log is empty after `up` returns:** your system ends a session's processes when SSH disconnects. See
  `SPAWN_UNIT` in `serve.conf`.
- **Questions:** the [StrixFold Discord](https://discord.gg/D4FgAJnKd9) or a GitHub issue.
