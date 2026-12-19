# USB4-over-RDMA Toolkit (`gufo-org/donnerkeule` + Linux 7.0 Backports)

Optional **Option 2** interconnect setup for two AMD Strix Halo (`gfx1151`) boxes connected with **2 × 40 Gbps USB4 cables + 1 × direct Ethernet cable** (e.g., 10GbE `enp198s0` control plane).

> **Single-Repo Compatibility**: The StrixFold binary and HIP kernels are 100% identical across **Option 1 (Dual USB4 TCP)**, **Option 2 (USB4-over-RDMA, default IOMMU)**, and **Option 2+ (USB4-over-RDMA + `amd_iommu=off`)**. No separate git branch is needed — [`../dsv41-hip/llm.sh`](../dsv41-hip/llm.sh) automatically detects whether the booted kernel is running RDMA (`usb4_rdma*`) or TCP (`thunderbolt0`), auto-pairs `RDMA_DEV0`/`RDMA_DEV1` across crossed or straight cables, and applies the matching transport settings.

---

## Included Patches (`patches/`)

1. **`0001-ibdev-set-byte-len-rdma-write-with-imm.patch`**: Fixes `donnerkeule` `IB_WC_RECV_RDMA_WITH_IMM` completion `wc.byte_len` (required by StrixFold `rdma_core.zig`'s exact byte-length verification).
2. **`0003-thunderbolt-Clear-the-ring-interrupt-status-in-ring_work-linux70.patch`**: Linux 7.0 backport of `thunderbolt-ringfix` v3 (prevents NHI lost interrupts without the v1 bandwidth penalty).
3. **`0005-thunderbolt-Export-tb_ring_throttling-linux70.patch`**: Backports Linux 7.1+'s `tb_ring_throttling()` helper into Linux 7.0 `nhi.c` so `donnerkeule` disables the hardcoded `128 µs` MSI-X interrupt throttle on RDMA data rings (`ib_write_lat 64 B`: **`65.29 µs → 7.72–8.33 µs`**, **8× faster**).

---

## Quick Setup (Ubuntu 26.04 / Linux 7.0+)

```bash
cd tools/usb4-rdma

# 1. Build donnerkeule + Linux 7.0 ringfix + matching usb4-rdma-provider .deb (on node1)
./usb4_rdma_ctl.sh build

# 2. Sync staged artifacts to node0
./usb4_rdma_ctl.sh sync-node0

# 3. Install DKMS + provider + tbv0 + direct 10GbE control plane on both nodes
sudo ./usb4_rdma_ctl.sh install node1
ssh -t node0-lan "sudo $(pwd)/usb4_rdma_ctl.sh install node0"

# 4. (Recommended for max performance: 115.3 Gbps bidir, 86.4 tok/s code, 1,819 tok/s prefill @ 120W / 1,888 @ 140W)
#    Add reversible GRUB drop-in /etc/default/grub.d/95-usb4-rdma-iommu.cfg (amd_iommu=off,
#    originally recommended by gufo-org/donnerkeule docs/STRIX_HALO_BOARDS.md)
sudo ./usb4_rdma_ctl.sh iommu-off
ssh -t node0-lan "sudo $(pwd)/usb4_rdma_ctl.sh iommu-off"

# 5. Reboot both nodes, then verify 40G+40G & 0 lost frames
./usb4_rdma_ctl.sh status
../dsv41-hip/usb4_cable_test.sh node0-lan 10.42.0.1
```

## Rolling Back (Option 2 → Option 1 TCP, or `amd_iommu=off` → Default IOMMU)

```bash
# Restore default IOMMU only (keeps RDMA active):
sudo ./usb4_rdma_ctl.sh iommu-on
ssh -t node0-lan "sudo $(pwd)/usb4_rdma_ctl.sh iommu-on"

# Full rollback back to stock thunderbolt.ko + thunderbolt_net Dual USB4 TCP:
sudo ./usb4_rdma_ctl.sh rollback node1
ssh -t node0-lan "sudo $(pwd)/usb4_rdma_ctl.sh rollback node0"
# Then reboot both nodes; ~/llm.sh auto-detects TCP mode immediately.
```

## Verified Results (`2 × Beelink GTR9 Pro`, `40G + 40G` Certified Cables)

| Config | `4 MiB` Unidir / Bidir | `64B / 120K / 320K` Lat | `code_400` | `par4_200` (sum / agg) | `prefill_2k` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Option 1: Dual USB4 TCP** *(default, Phase 8)* | — | TCP `33 / 67 / 148 µs` | `83.36 tok/s` | `115.82 / 86.54` | `1,747 tok/s` |
| **Option 2: 80G RDMA** *(default IOMMU, Phase 8)* | `74.49 / 103.55 Gbps` | `8.8 / 33.1 / 63.3 µs` | `84.71 tok/s` | `118.85 / 88.52` | `1,789 tok/s` |
| **Option 2+: 80G RDMA + `amd_iommu=off`** *(Phase 9C, 120W)* | **`74.2 / 115.29 Gbps`** | **`8.3 / 32.5 / 63.0 µs`** | **`86.43 tok/s`** | **`119.44 / 91.74`** | **`1,819 tok/s`** |
| **Option 2+: 80G RDMA + `amd_iommu=off` + `140W` GTR9 Boost** *(Phase 9C)* | **`74.2 / 115.29 Gbps`** | **`8.3 / 32.5 / 63.0 µs`** | **`86.70 tok/s`** | **`119.46 / 93.21`** | **`1,888 tok/s`** |

## Credits & Attribution

- **USB4-over-RDMA driver, 4-rail striping, `thunderbolt-ringfix` v3, and Strix Halo `amd_iommu=off` guidance**: [`gufo-org/donnerkeule`](https://github.com/gufo-org/donnerkeule) (Federico Izzo / `gufo-org`, see [`docs/STRIX_HALO_BOARDS.md`](https://github.com/gufo-org/donnerkeule/blob/main/docs/STRIX_HALO_BOARDS.md)), forked from [`hellas-ai/thunderbolt-ibverbs`](https://github.com/hellas-ai/thunderbolt-ibverbs) for [`neuhaus/gufo`](https://github.com/neuhaus/gufo) ([issue #24](https://github.com/neuhaus/gufo/issues/24)).
- **This toolkit's additions**: `0001` (`wc.byte_len` fix for StrixFold `IB_WC_RECV_RDMA_WITH_IMM`), `0003`/`0005` Linux 7.0 backports (`tb_ring_throttling()`), and the `usb4_rdma_ctl.sh` lifecycle wrapper.
