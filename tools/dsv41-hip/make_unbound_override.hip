// make_unbound_override.hip
// Offline HIP GPU generator for DeepSeek-V4.1-Flash-1214 Unbound v2 FITQ Q-bit Overwrite sidecar.
//
// Reads a rank's existing TFDSRK01 rank-cache (104 GiB, untouched) + Unbound v2 overlay
// (deepseek_v41_1214_unbound_v2.safetensors, 22.65 MB), and emits a ~4.38 GiB TFDSRK01
// WEIGHT_OVERRIDE sidecar file for that rank (rank 0 on node0, rank 1 on node1 in parallel):
//   - ffn.gate.bias               (29 layers, exact F32 add)
//   - ffn.shared_experts.w2       (29 layers, FP8 E4M3fn + UE8M0 block-32, Stage-1 + Stage-2 Dual-RTN)
//   - attn.wo_b                   (27 layers, FITQ t4 Fine-Only Dual-RTN in rotated space; coarse 100% intact)
//   - ffn.fitq.down_streams       (29 layers x 64 sparse expert patches, FITQ t3 Active-Tile Beam + Dual-Lagrange)
//
// Runtime overhead when loaded via TF_DS_WEIGHT_OVERRIDE: 0.00% tok/s, 0 MiB extra VRAM.
// Build:
//   hipcc -O3 --offload-arch=gfx1151 -I/home/ubuntu/ai/gufo_win/include \
//     tools/dsv41-hip/make_unbound_override.hip -o make_unbound_override
#include <hip/hip_runtime.h>
#include <fitq_common/format.hpp>
#include <fitq_common/reference_impl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

using namespace gufo::fitq;
using namespace gufo::fitq::detail;

#define HIP_CHECK(expr) do { \
  hipError_t _e = (expr); \
  if (_e != hipSuccess) { \
    fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(_e)); \
    std::exit(1); \
  } \
} while (0)

// ===========================================================================
// Device FITQ & FP8 primitives
// ===========================================================================
__device__ __forceinline__ uint32_t d_word_syav(uint32_t x, int t) {
  constexpr uint32_t K[4] = {0x229C08B7U, 0x1721C301U, 0x1CBE79B1U, 0xEF93FDEDU};
  const uint32_t r1 = x * K[t & 3];
  return (r1 & 0x87878787U) * 0x11U + r1;
}

__device__ __forceinline__ uint32_t d_coarse_q3(uint32_t x, int t) {
  constexpr uint32_t K0[4] = {0xA4B0A0D3U, 0x56A38BFBU, 0x67BC822DU, 0xED744423U};
  constexpr uint32_t K1[4] = {0xCA260199U, 0xE0A3BAE7U, 0x30541CA5U, 0x6764AA37U};
  const uint32_t a = x * K0[t & 3];
  const uint32_t b = x * K1[t & 3];
  return (a & 0x0F0F0F0FU) + ((a >> 4) & 0x0F0F0F0FU) + (b & 0x0F0F0F0FU);
}

__device__ __forceinline__ float d_err4_t3_w(uint32_t r, float z0, float z1, float z2, float z3, float wr) {
  float d0 = float(r & 0xFFU) - z0;
  float d1 = float((r >> 8) & 0xFFU) - z1;
  float d2 = float((r >> 16) & 0xFFU) - z2;
  float d3 = float((r >> 24) & 0xFFU) - z3;
  return wr * fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)));
}

__device__ __forceinline__ void wave32_argmin(float& cost, uint32_t& payload) {
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    float oc = __shfl_xor(cost, off, 32);
    uint32_t op = __shfl_xor(payload, off, 32);
    if (oc < cost || (oc == cost && op < payload)) {
      cost = oc;
      payload = op;
    }
  }
}

// OCP FP8 E4M3fn magnitudes (0..126; 127 is NaN) — exact match to prepare_fitq_inputs.cpp / fp8.hip
__constant__ float c_fp8_mag[127];

static void InitFp8LutOnDevice() {
  float lut[127];
  for (int m = 0; m < 127; ++m) {
    if (m >= 8) {
      uint32_t uu = (uint32_t(m) << 20) + 0x3C000000u;
      std::memcpy(&lut[m], &uu, 4);
    } else {
      lut[m] = float(m) / 512.0f;
    }
  }
  HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(c_fp8_mag), lut, sizeof(lut)));
}

static inline float HostFp8DecodeByte(uint8_t b) {
  uint32_t mag = b & 0x7Fu;
  float v = 0.0f;
  if (mag >= 8u) {
    uint32_t uu = (uint32_t(b & 0x80u) << 24) | ((mag << 20) + 0x3C000000u);
    std::memcpy(&v, &uu, 4);
  } else {
    v = float(mag) / 512.0f;
    if (b & 0x80u) v = -v;
  }
  return v;
}

static inline float HostUe8m0Scale(uint8_t sc) {
  uint32_t u = uint32_t(sc) << 23;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

__device__ __forceinline__ uint8_t d_quant_fp8_rne(float x, float* out_val) {
  uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
  float a = fabsf(x);
  if (a >= 448.0f) {
    *out_val = sign ? -448.0f : 448.0f;
    return sign | 0x7Eu;
  }
  // Binary search in sorted c_fp8_mag[0..126]
  int lo = 0, hi = 126;
  while (lo + 1 < hi) {
    int mid = (lo + hi) >> 1;
    if (c_fp8_mag[mid] <= a) lo = mid;
    else hi = mid;
  }
  float d_lo = a - c_fp8_mag[lo];
  float d_hi = c_fp8_mag[hi] - a;
  int idx = (d_hi < d_lo || (d_hi == d_lo && (hi & 1) == 0)) ? hi : lo;
  float v = c_fp8_mag[idx];
  *out_val = sign ? -v : v;
  return sign | uint8_t(idx);
}

// ===========================================================================
// GPU Kernels: FP8 Dual-RTN (shared_experts.w2)
// ===========================================================================
template <int MAX_K>
__global__ void fp8_quant_and_resid_kernel(
    const float* __restrict__ W_tgt,     // [N, K]
    const uint8_t* __restrict__ scales,  // [N, K/32] UE8M0
    const float* __restrict__ B,         // [k, N]
    const float* __restrict__ mu,        // [k, K]
    float* __restrict__ R_out,           // [k, K]
    uint8_t* __restrict__ q_out,         // optional [N, K]
    float* __restrict__ Wq_out,          // optional [N, K]
    int N, int K, int k_basis) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= K) return;
  float loc_mu[MAX_K], loc_R[MAX_K];
  for (int b = 0; b < k_basis; ++b) {
    loc_mu[b] = mu[(size_t)b * K + c];
    loc_R[b] = 0.0f;
  }
  int cb = c >> 5;
  int nb = K >> 5;
  for (int r = 0; r < N; ++r) {
    float shift = 0.0f;
    for (int b = 0; b < k_basis; ++b) shift = fmaf(B[(size_t)b * N + r], loc_mu[b], shift);
    float wt = W_tgt[(size_t)r * K + c];
    uint32_t su = uint32_t(scales[(size_t)r * nb + cb]) << 23;
    float sc = __uint_as_float(su);
    float uval = 0.0f;
    uint8_t qb = d_quant_fp8_rne((wt - shift) / sc, &uval);
    float wq = uval * sc;
    float diff = wq - wt;
    for (int b = 0; b < k_basis; ++b) loc_R[b] = fmaf(B[(size_t)b * N + r], diff, loc_R[b]);
    if (q_out) q_out[(size_t)r * K + c] = qb;
    if (Wq_out) Wq_out[(size_t)r * K + c] = wq;
  }
  for (int b = 0; b < k_basis; ++b) R_out[(size_t)b * K + c] = loc_R[b];
}

// ===========================================================================
// GPU Kernels: FITQ t4 Fine-Only Dual-RTN (attn.wo_b)
// ===========================================================================
__global__ void decode_t4_coarse_kernel(
    const uint32_t* __restrict__ streams, uint8_t* __restrict__ cv_out, int N, int K) {
  int tile = blockIdx.x * 4 + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31, tiles_k = K >> 4;
  if (tile >= (N >> 4) * tiles_k) return;
  int tr = tile / tiles_k, tc = tile % tiles_k, wave = threadIdx.x >> 5;
  __shared__ uint8_t s_b[4][64];
  const uint32_t* w = streams + (size_t)tile * 32;
  if (lane < 16) {
    uint32_t wv = w[lane];
    s_b[wave][4*lane+0] = (wv>>24)&0xFFU; s_b[wave][4*lane+1] = (wv>>16)&0xFFU;
    s_b[wave][4*lane+2] = (wv>>8)&0xFFU;  s_b[wave][4*lane+3] = wv&0xFFU;
  }
  __syncwarp();
  for (int t = lane; t < 64; t += 32) {
    uint32_t x = (uint32_t(s_b[wave][(t-3)&63])<<24)|(uint32_t(s_b[wave][(t-2)&63])<<16)|
                 (uint32_t(s_b[wave][(t-1)&63])<<8)|uint32_t(s_b[wave][t]);
    uint32_t cv = d_coarse_q3(x, t);
    uint8_t* dst = cv_out + (size_t)((tr<<4)+(t>>2))*K + (tc<<4)+((t&3)<<2);
    dst[0]=cv&0xFFU; dst[1]=(cv>>8)&0xFFU; dst[2]=(cv>>16)&0xFFU; dst[3]=(cv>>24)&0xFFU;
  }
}

template <int MAX_K>
__global__ void t4_fine_quant_and_resid_kernel(
    const float* __restrict__ W_tgt, const uint8_t* __restrict__ cv,
    const float* __restrict__ s_row, const float* __restrict__ B_rot,
    const float* __restrict__ mu, float* __restrict__ R_out,
    float* __restrict__ Wq_out, uint8_t* __restrict__ fv_out,
    int N, int K, int k_basis, float centre) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= K) return;
  float loc_mu[MAX_K], loc_R[MAX_K];
  for (int b = 0; b < k_basis; ++b) { loc_mu[b] = mu[(size_t)b * K + c]; loc_R[b] = 0.0f; }
  for (int r = 0; r < N; ++r) {
    float shift = 0.0f;
    for (int b = 0; b < k_basis; ++b) shift = fmaf(B_rot[(size_t)b * N + r], loc_mu[b], shift);
    float wt = W_tgt[(size_t)r * K + c], su = s_row[r];
    float z = (wt - shift) / su + centre;
    float cval = float(cv[(size_t)r * K + c]);
    float fv = fminf(3.0f, fmaxf(0.0f, rintf((z - cval) * 0.25f)));
    float wq = (fmaf(4.0f, fv, cval) - centre) * su;
    float diff = wq - wt;
    for (int b = 0; b < k_basis; ++b) loc_R[b] = fmaf(B_rot[(size_t)b * N + r], diff, loc_R[b]);
    if (Wq_out) Wq_out[(size_t)r * K + c] = wq;
    if (fv_out) fv_out[(size_t)r * K + c] = uint8_t(fv);
  }
  for (int b = 0; b < k_basis; ++b) R_out[(size_t)b * K + c] = loc_R[b];
}

__global__ void pack_t4_fine_kernel(const uint8_t* __restrict__ fv_in, uint32_t* __restrict__ streams, int N, int K) {
  int tile = blockIdx.x * 8 + (threadIdx.x >> 4);
  int lane = threadIdx.x & 15, tiles_k = K >> 4;
  if (tile >= (N >> 4) * tiles_k) return;
  int tr = tile / tiles_k, tc = tile % tiles_k;
  const uint8_t* row = fv_in + (size_t)((tr << 4) + lane) * K + (tc << 4);
  uint32_t fw = 0;
  for (int sub = 0; sub < 4; ++sub) {
    uint32_t fv4 = (row[4*sub+0]&3U)|((row[4*sub+1]&3U)<<8)|((row[4*sub+2]&3U)<<16)|((row[4*sub+3]&3U)<<24);
    fw |= fv4 << (2 * sub);
  }
  streams[(size_t)tile * 32 + 16 + lane] = fw;
}

__global__ void dual_update_col_kernel(
    const float* __restrict__ R, float* __restrict__ R_prev,
    float* __restrict__ mu, float* __restrict__ alpha,
    float* __restrict__ best_err, float* __restrict__ best_mu,
    int K, int k_basis, int iter) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= K) return;
  float ce2 = 0.0f;
  for (int b = 0; b < k_basis; ++b) { float rv = R[(size_t)b * K + c]; ce2 = fmaf(rv, rv, ce2); }
  float ce = sqrtf(ce2);
  if (ce < best_err[c]) {
    best_err[c] = ce;
    for (int b = 0; b < k_basis; ++b) best_mu[(size_t)b * K + c] = mu[(size_t)b * K + c];
  }
  for (int b = 0; b < k_basis; ++b) {
    size_t idx = (size_t)b * K + c;
    float rv = R[idx], al = alpha[idx];
    if (iter > 0) {
      float rp = R_prev[idx];
      if (rv * rp < 0.0f) al *= 0.55f;
      else al = fminf(al * 1.15f, 4.0f);
      alpha[idx] = al;
    }
    mu[idx] += al * rv;
    R_prev[idx] = rv;
  }
}

// ===========================================================================
// GPU Kernels: FITQ t3 Compact Active-Tile Worklist + Fixed-Anchor Beam
// ===========================================================================
__global__ void t3_prep_and_filter_kernel(
    const float* __restrict__ W_tgt, const float* __restrict__ s_row,
    const float* __restrict__ s_row_sq, const float* __restrict__ B_rot,
    const float* __restrict__ mu, const uint32_t* __restrict__ orig_streams,
    float* __restrict__ z_tiles, uint32_t* __restrict__ out_streams,
    int* __restrict__ active_tiles, int* __restrict__ active_count,
    int N, int K, int k_basis, float centre, float skip_th) {
  const int tile = blockIdx.x;
  const int tid = threadIdx.x;  // 0..255
  const int tiles_k = K >> 4;
  const int tr = tile / tiles_k, tc = tile % tiles_k;
  const int r = (tr << 4) + (tid >> 4), c = (tc << 4) + (tid & 15);

  float shift = 0.0f;
  for (int b = 0; b < k_basis; ++b) shift = fmaf(B_rot[(size_t)b * N + r], mu[(size_t)b * K + c], shift);
  float zv = (W_tgt[(size_t)r * K + c] - shift) / s_row[r] + centre;
  z_tiles[(size_t)tile * 256 + tid] = zv;

  __shared__ float s_z[256];
  __shared__ uint16_t s_sym[64];
  __shared__ float s_oc[64], s_te[64];
  s_z[tid] = zv;
  if (tid < 24) out_streams[(size_t)tile * 24 + tid] = orig_streams[(size_t)tile * 24 + tid];
  if (tid < 8) {
    const uint32_t* ow = orig_streams + (size_t)tile * 24;
    uint32_t w0 = ow[3*tid+0], w1 = ow[3*tid+1], w2 = ow[3*tid+2];
    s_sym[8*tid+0]=(w0>>20)&0xFFFU; s_sym[8*tid+1]=(w0>>8)&0xFFFU;
    s_sym[8*tid+2]=((w0&0xFFU)<<4)|(w1>>28); s_sym[8*tid+3]=(w1>>16)&0xFFFU;
    s_sym[8*tid+4]=(w1>>4)&0xFFFU; s_sym[8*tid+5]=((w1&0xFU)<<8)|(w2>>24);
    s_sym[8*tid+6]=(w2>>12)&0xFFFU; s_sym[8*tid+7]=w2&0xFFFU;
  }
  __syncthreads();

  if (tid < 64) {
    uint32_t x = ((uint32_t(s_sym[(tid-2)&63])&0xFFU)<<24)|(uint32_t(s_sym[(tid-1)&63])<<12)|uint32_t(s_sym[tid]);
    uint32_t q4 = d_word_syav(x, tid);
    float wr = s_row_sq[(tr << 4) + (tid >> 2)];
    s_oc[tid] = d_err4_t3_w(q4, s_z[4*tid], s_z[4*tid+1], s_z[4*tid+2], s_z[4*tid+3], wr);
    float e0=float(q4&0xFFU)-centre, e1=float((q4>>8)&0xFFU)-centre;
    float e2=float((q4>>16)&0xFFU)-centre, e3=float((q4>>24)&0xFFU)-centre;
    s_te[tid] = wr * fmaf(e0,e0,fmaf(e1,e1,fmaf(e2,e2,e3*e3)));
  }
  __syncthreads();
  if (tid == 0) {
    float oc = 0.0f, te = 0.0f;
    for (int i = 0; i < 64; ++i) { oc += s_oc[i]; te += s_te[i]; }
    if (oc >= skip_th * te) {
      int pos = atomicAdd(active_count, 1);
      active_tiles[pos] = tile;
    }
  }
}

template <int BEAM, int WAVES_PER_BLK>
__global__ __launch_bounds__(WAVES_PER_BLK * 32) void encode_t3_active_kernel(
    const float* __restrict__ z_tiles, const float* __restrict__ s_row_sq,
    const uint32_t* __restrict__ orig_streams, uint32_t* __restrict__ out_streams,
    const int* __restrict__ active_tiles, int num_active, int N, int K) {
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int aidx = blockIdx.x * WAVES_PER_BLK + wave;
  if (aidx >= num_active) return;
  const int tile = active_tiles[aidx];
  const int tiles_k = K >> 4;
  const int tr = tile / tiles_k;

  __shared__ float s_z[WAVES_PER_BLK][256];
  __shared__ float s_w[WAVES_PER_BLK][16];
  __shared__ uint16_t s_orig_s[WAVES_PER_BLK][64];
  __shared__ uint32_t s_state[WAVES_PER_BLK][BEAM];
  __shared__ float s_cost[WAVES_PER_BLK][BEAM];
  __shared__ uint16_t s_hist[WAVES_PER_BLK][64][BEAM];
  __shared__ uint8_t s_par[WAVES_PER_BLK][64][BEAM];

  const float* z_g = z_tiles + (size_t)tile * 256;
  for (int i = lane; i < 256; i += 32) s_z[wave][i] = z_g[i];
  if (lane < 16) s_w[wave][lane] = s_row_sq[(tr << 4) + lane];
  const uint32_t* ow_in = orig_streams + (size_t)tile * 24;
  if (lane < 8) {
    uint32_t w0 = ow_in[3*lane+0], w1 = ow_in[3*lane+1], w2 = ow_in[3*lane+2];
    s_orig_s[wave][8*lane+0]=(w0>>20)&0xFFFU; s_orig_s[wave][8*lane+1]=(w0>>8)&0xFFFU;
    s_orig_s[wave][8*lane+2]=((w0&0xFFU)<<4)|(w1>>28); s_orig_s[wave][8*lane+3]=(w1>>16)&0xFFFU;
    s_orig_s[wave][8*lane+4]=(w1>>4)&0xFFFU; s_orig_s[wave][8*lane+5]=((w1&0xFU)<<8)|(w2>>24);
    s_orig_s[wave][8*lane+6]=(w2>>12)&0xFFFU; s_orig_s[wave][8*lane+7]=w2&0xFFFU;
  }
  __syncwarp();

  float orig_c = 0.0f;
  for (int t = lane; t < 64; t += 32) {
    uint32_t x = ((uint32_t(s_orig_s[wave][(t-2)&63])&0xFFU)<<24)|(uint32_t(s_orig_s[wave][(t-1)&63])<<12)|uint32_t(s_orig_s[wave][t]);
    orig_c += d_err4_t3_w(d_word_syav(x, t), s_z[wave][4*t], s_z[wave][4*t+1], s_z[wave][4*t+2], s_z[wave][4*t+3], s_w[wave][t>>2]);
  }
  for (int off = 16; off >= 1; off >>= 1) orig_c += __shfl_xor(orig_c, off, 32);

  const uint32_t anchor0 = s_orig_s[wave][0], anchor1 = s_orig_s[wave][1];
  uint32_t init_st = ((anchor0 & 0xFFU) << 12) | anchor1;
  if (lane < BEAM) { s_state[wave][lane] = init_st; s_cost[wave][lane] = (lane == 0) ? 0.0f : 1e30f; }
  __syncwarp();

  for (int t = 2; t <= 62; ++t) {
    const float z0=s_z[wave][4*t+0], z1=s_z[wave][4*t+1], z2=s_z[wave][4*t+2], z3=s_z[wave][4*t+3];
    const float wr = s_w[wave][t >> 2];
    const int active = (t == 2) ? 1 : BEAM;
    float c0 = 1e30f, c1 = 1e30f; uint32_t i0 = 0, i1 = 0;
    for (int idx = lane; idx < active * 4096; idx += 32) {
      int b = idx >> 12; int sym = (idx + b * 13) & 4095;
      uint32_t x = (s_state[wave][b] << 12) | uint32_t(sym);
      float c = s_cost[wave][b] + d_err4_t3_w(d_word_syav(x, t), z0, z1, z2, z3, wr);
      if (c < c1) {
        uint32_t info = (uint32_t(b) << 12) | uint32_t(sym);
        if (c < c0) { c1 = c0; i1 = i0; c0 = c; i0 = info; } else { c1 = c; i1 = info; }
      }
    }
    uint32_t next_st = 0; float next_co = 1e30f; uint16_t next_sym = 0; uint8_t next_par = 0;
    for (int k = 0; k < BEAM; ++k) {
      float bc = c0; uint32_t bi = i0;
      wave32_argmin(bc, bi);
      if (lane == k) {
        int pb = bi >> 12, sym = bi & 4095;
        next_st = (s_state[wave][pb] << 12) | uint32_t(sym);
        next_co = bc; next_sym = uint16_t(sym); next_par = uint8_t(pb);
      }
      if (i0 == bi && c0 == bc) { c0 = c1; i0 = i1; c1 = 1e30f; i1 = 0; }
    }
    if (lane < BEAM) {
      s_state[wave][lane] = next_st; s_cost[wave][lane] = next_co;
      s_hist[wave][t][lane] = next_sym; s_par[wave][t][lane] = next_par;
    }
    __syncwarp();
  }

  const float z63_0=s_z[wave][252], z63_1=s_z[wave][253], z63_2=s_z[wave][254], z63_3=s_z[wave][255];
  const float z0_0=s_z[wave][0], z0_1=s_z[wave][1], z0_2=s_z[wave][2], z0_3=s_z[wave][3];
  const float z1_0=s_z[wave][4], z1_1=s_z[wave][5], z1_2=s_z[wave][6], z1_3=s_z[wave][7];
  const float w63 = s_w[wave][15], w0 = s_w[wave][0];
  float my_c = 1e30f; uint32_t my_i = 0;
  for (int idx = lane; idx < BEAM * 4096; idx += 32) {
    int b = idx >> 12, sym = idx & 4095;
    uint32_t st = s_state[wave][b], s62 = st & 0xFFFU;
    uint32_t x63 = (st << 12) | uint32_t(sym);
    uint32_t x0 = ((s62 & 0xFFU) << 24) | (uint32_t(sym) << 12) | anchor0;
    uint32_t x1 = ((uint32_t(sym) & 0xFFU) << 24) | (anchor0 << 12) | anchor1;
    float c = s_cost[wave][b] +
              d_err4_t3_w(d_word_syav(x63, 63), z63_0, z63_1, z63_2, z63_3, w63) +
              d_err4_t3_w(d_word_syav(x0, 0), z0_0, z0_1, z0_2, z0_3, w0) +
              d_err4_t3_w(d_word_syav(x1, 1), z1_0, z1_1, z1_2, z1_3, w0);
    if (c < my_c) { my_c = c; my_i = (uint32_t(b) << 12) | uint32_t(sym); }
  }
  wave32_argmin(my_c, my_i);
  if (my_c < orig_c) {
    if (lane == 0) {
      s_orig_s[wave][0] = uint16_t(anchor0);
      s_orig_s[wave][1] = uint16_t(anchor1);
      s_orig_s[wave][63] = uint16_t(my_i & 4095U);
      int cur = my_i >> 12;
      for (int t = 62; t >= 2; --t) { s_orig_s[wave][t] = s_hist[wave][t][cur]; cur = s_par[wave][t][cur]; }
    }
    __syncwarp();
    uint32_t* ow = out_streams + (size_t)tile * 24;
    if (lane < 8) {
      uint32_t s0=s_orig_s[wave][8*lane+0], s1=s_orig_s[wave][8*lane+1], s2=s_orig_s[wave][8*lane+2], s3=s_orig_s[wave][8*lane+3];
      uint32_t s4=s_orig_s[wave][8*lane+4], s5=s_orig_s[wave][8*lane+5], s6=s_orig_s[wave][8*lane+6], s7=s_orig_s[wave][8*lane+7];
      ow[3*lane+0] = (s0<<20)|(s1<<8)|(s2>>4);
      ow[3*lane+1] = ((s2&0xFU)<<28)|(s3<<16)|(s4<<4)|(s5>>8);
      ow[3*lane+2] = ((s5&0xFFU)<<24)|(s6<<12)|s7;
    }
  }
}

__global__ void decode_t3_and_resid_kernel(
    const uint32_t* __restrict__ streams, const float* __restrict__ W_tgt,
    const float* __restrict__ s_row, const float* __restrict__ B_rot,
    float* __restrict__ R_out, float* __restrict__ Wq_out,
    int N, int K, int k_basis, float centre) {
  int tc = blockIdx.x, tid = threadIdx.x;
  int tiles_r = N >> 4, tiles_k = K >> 4, c0 = tc << 4;
  __shared__ uint16_t s_sym[64];
  __shared__ float s_R[8][16];
  if (tid < k_basis * 16) s_R[tid >> 4][tid & 15] = 0.0f;
  __syncthreads();
  for (int tr = 0; tr < tiles_r; ++tr) {
    const uint32_t* ow = streams + (size_t)(tr * tiles_k + tc) * 24;
    if (tid < 8) {
      uint32_t w0 = ow[3*tid+0], w1 = ow[3*tid+1], w2 = ow[3*tid+2];
      s_sym[8*tid+0]=(w0>>20)&0xFFFU; s_sym[8*tid+1]=(w0>>8)&0xFFFU;
      s_sym[8*tid+2]=((w0&0xFFU)<<4)|(w1>>28); s_sym[8*tid+3]=(w1>>16)&0xFFFU;
      s_sym[8*tid+4]=(w1>>4)&0xFFFU; s_sym[8*tid+5]=((w1&0xFU)<<8)|(w2>>24);
      s_sym[8*tid+6]=(w2>>12)&0xFFFU; s_sym[8*tid+7]=w2&0xFFFU;
    }
    __syncthreads();
    uint32_t x = ((uint32_t(s_sym[(tid-2)&63])&0xFFU)<<24)|(uint32_t(s_sym[(tid-1)&63])<<12)|uint32_t(s_sym[tid]);
    uint32_t q4 = d_word_syav(x, tid);
    int r = (tr << 4) + (tid >> 2), lc0 = (tid & 3) << 2;
    float su = s_row[r];
    for (int v = 0; v < 4; ++v) {
      float wq = (float((q4>>(8*v))&0xFFU) - centre) * su;
      int c = c0 + lc0 + v;
      if (Wq_out) Wq_out[(size_t)r * K + c] = wq;
      float diff = wq - W_tgt[(size_t)r * K + c];
      for (int b = 0; b < k_basis; ++b) atomicAdd(&s_R[b][lc0 + v], B_rot[(size_t)b * N + r] * diff);
    }
    __syncthreads();
  }
  if (tid < k_basis * 16) R_out[(size_t)(tid>>4)*K + c0 + (tid&15)] = s_R[tid>>4][tid&15];
}

__global__ void dual_update_tilecol_kernel(
    const float* __restrict__ R, float* __restrict__ R_prev,
    float* __restrict__ mu, float* __restrict__ alpha,
    float* __restrict__ best_err_tc, float* __restrict__ best_mu,
    int K, int k_basis, int iter) {
  int tc = blockIdx.x, lane = threadIdx.x, c = tc * 16 + lane;
  if (c >= K) return;
  float my_e2 = 0.0f;
  for (int b = 0; b < k_basis; ++b) { float rv = R[(size_t)b*K+c]; my_e2 = fmaf(rv, rv, my_e2); }
  __shared__ float s_e2[16];
  s_e2[lane] = my_e2;
  __syncthreads();
  float tot = 0.0f;
  for (int i = 0; i < 16; ++i) tot += s_e2[i];
  float ce = sqrtf(tot);
  if (ce < best_err_tc[tc]) {
    if (lane == 0) best_err_tc[tc] = ce;
    for (int b = 0; b < k_basis; ++b) best_mu[(size_t)b*K+c] = mu[(size_t)b*K+c];
  }
  for (int b = 0; b < k_basis; ++b) {
    size_t idx = (size_t)b*K+c;
    float rv = R[idx], al = alpha[idx];
    if (iter > 0) {
      float rp = R_prev[idx];
      if (rv * rp < 0.0f) al *= 0.55f;
      else al = fminf(al * 1.15f, 4.0f);
      alpha[idx] = al;
    }
    mu[idx] += al * rv;
    R_prev[idx] = rv;
  }
}

// ===========================================================================
// Minimal JSON parser for TFDSRK01 and Safetensors headers
// ===========================================================================
struct JVal {
  enum Type { kNull, kNum, kStr, kArr, kObj } type = kNull;
  double num = 0;
  uint64_t u64 = 0;
  std::string str;
  std::vector<JVal> arr;
  std::map<std::string, JVal> obj;
};

struct JParser {
  const char* s;
  size_t len, pos = 0;
  void skip() { while (pos < len && (s[pos]==' '||s[pos]=='\t'||s[pos]=='\n'||s[pos]=='\r')) ++pos; }
  std::string parseStr() {
    skip();
    if (pos >= len || s[pos] != '"') throw std::runtime_error("json expected '\"'");
    ++pos;
    std::string out;
    while (pos < len && s[pos] != '"') {
      if (s[pos] == '\\') {
        ++pos;
        if (pos >= len) throw std::runtime_error("json eof in escape");
        char c = s[pos++];
        if (c == '"' || c == '\\' || c == '/') out.push_back(c);
        else if (c == 'n') out.push_back('\n');
        else if (c == 'r') out.push_back('\r');
        else if (c == 't') out.push_back('\t');
        else if (c == 'u') { pos += 4; out.push_back('?'); }
        else out.push_back(c);
      } else {
        out.push_back(s[pos++]);
      }
    }
    if (pos >= len) throw std::runtime_error("json unterminated string");
    ++pos;
    return out;
  }
  JVal parse() {
    skip();
    if (pos >= len) throw std::runtime_error("json unexpected eof");
    char c = s[pos];
    if (c == '"') { JVal v; v.type = JVal::kStr; v.str = parseStr(); return v; }
    if (c == '[') {
      ++pos; JVal v; v.type = JVal::kArr; skip();
      if (pos < len && s[pos] == ']') { ++pos; return v; }
      while (true) {
        v.arr.push_back(parse()); skip();
        if (pos < len && s[pos] == ',') { ++pos; continue; }
        if (pos < len && s[pos] == ']') { ++pos; return v; }
        throw std::runtime_error("json bad array");
      }
    }
    if (c == '{') {
      ++pos; JVal v; v.type = JVal::kObj; skip();
      if (pos < len && s[pos] == '}') { ++pos; return v; }
      while (true) {
        std::string k = parseStr(); skip();
        if (pos >= len || s[pos] != ':') throw std::runtime_error("json expected ':'");
        ++pos;
        v.obj[k] = parse(); skip();
        if (pos < len && s[pos] == ',') { ++pos; continue; }
        if (pos < len && s[pos] == '}') { ++pos; return v; }
        throw std::runtime_error("json bad object");
      }
    }
    if (c == 't' && pos + 4 <= len) { pos += 4; return JVal{}; }
    if (c == 'f' && pos + 5 <= len) { pos += 5; return JVal{}; }
    if (c == 'n' && pos + 4 <= len) { pos += 4; return JVal{}; }
    // Number
    size_t st = pos;
    while (pos < len && (isdigit((unsigned char)s[pos]) || s[pos]=='-' || s[pos]=='+' || s[pos]=='.' || s[pos]=='e' || s[pos]=='E')) ++pos;
    std::string ns(s + st, pos - st);
    JVal v; v.type = JVal::kNum;
    v.num = std::stod(ns);
    if (ns.find('.') == std::string::npos && ns.find('e') == std::string::npos && ns.find('E') == std::string::npos && ns[0] != '-') {
      v.u64 = std::stoull(ns);
    }
    return v;
  }
};

// ===========================================================================
// Positional file I/O + RankCache Reader/Writer + Safetensors Reader
// ===========================================================================
static void PreadAll(int fd, void* dst, size_t nbytes, uint64_t off) {
  uint8_t* p = (uint8_t*)dst;
  size_t done = 0;
  while (done < nbytes) {
    ssize_t r = pread(fd, p + done, nbytes - done, (off_t)(off + done));
    if (r <= 0) throw std::runtime_error("pread failed");
    done += (size_t)r;
  }
}

static void WriteAll(int fd, const void* src, size_t nbytes) {
  const uint8_t* p = (const uint8_t*)src;
  size_t done = 0;
  while (done < nbytes) {
    ssize_t w = write(fd, p + done, nbytes - done);
    if (w <= 0) throw std::runtime_error("write failed");
    done += (size_t)w;
  }
}

struct CacheEntry {
  std::string key;
  std::string dtype;
  std::vector<uint64_t> shape;
  uint64_t offset = 0;
  uint64_t bytes = 0;
};

struct RankCacheReader {
  int fd = -1;
  std::unordered_map<std::string, CacheEntry> entries;
  void open(const std::string& path) {
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("failed opening rank cache: " + path);
    off_t sz = lseek(fd, 0, SEEK_END);
    if (sz < 16) throw std::runtime_error("rank cache too small");
    uint8_t tail[16];
    PreadAll(fd, tail, 16, (uint64_t)sz - 16);
    if (memcmp(tail + 8, "TFDSRK01", 8) != 0) throw std::runtime_error("bad TFDSRK01 magic");
    uint64_t idx_off = 0;
    memcpy(&idx_off, tail, 8);
    size_t idx_len = (size_t)((uint64_t)sz - 16 - idx_off);
    std::string json(idx_len, '\0');
    PreadAll(fd, json.data(), idx_len, idx_off);
    JParser jp{json.data(), json.size(), 0};
    JVal root = jp.parse();
    for (const auto& row : root.arr) {
      CacheEntry e;
      e.key = row.arr[0].str;
      e.dtype = row.arr[1].str;
      for (const auto& d : row.arr[2].arr) e.shape.push_back(d.u64);
      e.offset = row.arr[3].u64;
      e.bytes = row.arr[4].u64;
      entries[e.key] = e;
    }
  }
  const CacheEntry& get(const std::string& k) const {
    auto it = entries.find(k);
    if (it == entries.end()) throw std::runtime_error("missing rank cache key: " + k);
    return it->second;
  }
  std::vector<uint8_t> readBytes(const std::string& k) const {
    const auto& e = get(k);
    std::vector<uint8_t> buf(e.bytes);
    PreadAll(fd, buf.data(), e.bytes, e.offset);
    return buf;
  }
  void close() { if (fd >= 0) { ::close(fd); fd = -1; } }
};

struct RankCacheWriter {
  int fd = -1;
  uint64_t pos = 0;
  std::vector<CacheEntry> rows;
  void open(const std::string& path) {
    fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) throw std::runtime_error("failed creating output: " + path);
  }
  void writeEntry(const std::string& key, const std::string& dtype, const std::vector<uint64_t>& shape,
                  const void* data, uint64_t bytes) {
    CacheEntry e{key, dtype, shape, pos, bytes};
    WriteAll(fd, data, bytes);
    pos += bytes;
    rows.push_back(std::move(e));
  }
  void finish() {
    std::ostringstream os;
    os << "[";
    for (size_t i = 0; i < rows.size(); ++i) {
      if (i > 0) os << ", ";
      const auto& e = rows[i];
      os << "[\"" << e.key << "\", \"" << e.dtype << "\", [";
      for (size_t j = 0; j < e.shape.size(); ++j) {
        if (j > 0) os << ", ";
        os << e.shape[j];
      }
      os << "], " << e.offset << ", " << e.bytes << "]";
    }
    os << "]";
    std::string js = os.str();
    uint64_t idx_off = pos;
    WriteAll(fd, js.data(), js.size());
    uint8_t tail[16];
    memcpy(tail, &idx_off, 8);
    memcpy(tail + 8, "TFDSRK01", 8);
    WriteAll(fd, tail, 16);
    fsync(fd);
    ::close(fd);
    fd = -1;
  }
};

struct SafetensorsReader {
  struct Tensor { std::string dtype; std::vector<uint64_t> shape; uint64_t lo, hi; };
  std::vector<uint8_t> file_buf;
  uint64_t data_base = 0;
  std::unordered_map<std::string, Tensor> tensors;
  void load(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("failed opening overlay: " + path);
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    file_buf.resize(sz);
    f.read((char*)file_buf.data(), sz);
    uint64_t hlen = 0;
    memcpy(&hlen, file_buf.data(), 8);
    data_base = 8 + hlen;
    JParser jp{(const char*)file_buf.data() + 8, (size_t)hlen, 0};
    JVal root = jp.parse();
    for (const auto& [k, v] : root.obj) {
      if (k == "__metadata__") continue;
      Tensor t;
      t.dtype = v.obj.at("dtype").str;
      for (const auto& d : v.obj.at("shape").arr) t.shape.push_back(d.u64);
      t.lo = v.obj.at("data_offsets").arr[0].u64;
      t.hi = v.obj.at("data_offsets").arr[1].u64;
      tensors[k] = std::move(t);
    }
  }
  bool has(const std::string& k) const { return tensors.count(k) > 0; }
  std::vector<float> getFloat(const std::string& k) const {
    const auto& t = tensors.at(k);
    const uint8_t* p = file_buf.data() + data_base + t.lo;
    size_t nb = (size_t)(t.hi - t.lo);
    if (t.dtype == "F32") {
      std::vector<float> out(nb / 4);
      memcpy(out.data(), p, nb);
      return out;
    } else if (t.dtype == "F16") {
      std::vector<float> out(nb / 2);
      const uint16_t* h = (const uint16_t*)p;
      for (size_t i = 0; i < out.size(); ++i) out[i] = HalfToFloat(h[i]);
      return out;
    }
    throw std::runtime_error("unsupported overlay float dtype: " + t.dtype);
  }
  std::vector<int32_t> getI32(const std::string& k) const {
    const auto& t = tensors.at(k);
    const uint8_t* p = file_buf.data() + data_base + t.lo;
    size_t nb = (size_t)(t.hi - t.lo);
    std::vector<int32_t> out(nb / 4);
    memcpy(out.data(), p, nb);
    return out;
  }
};

// ===========================================================================
// Host rotation & linear algebra helpers
// ===========================================================================
static void RotateMatrix(float* mat, uint32_t N, uint32_t K,
                         const uint32_t* sign_in, uint32_t rot_in,
                         const uint32_t* sign_out, uint32_t rot_out) {
  if (rot_out > 1u) {
    const float inv_s = float(1.0 / std::sqrt(double(rot_out)));
    for (uint32_t r0 = 0; r0 < N; r0 += rot_out) {
      for (uint32_t r = 0; r < rot_out; ++r) {
        float s = SignBit(sign_out, r0+r) ? -inv_s : inv_s;
        float* row = mat + (size_t)(r0+r)*K;
        for (uint32_t c = 0; c < K; ++c) row[c] *= s;
      }
      for (uint32_t h = 1; h < rot_out; h <<= 1)
        for (uint32_t i = 0; i < rot_out; i += (h<<1))
          for (uint32_t j = 0; j < h; ++j) {
            float* pa = mat + (size_t)(r0+i+j)*K;
            float* pb = mat + (size_t)(r0+i+j+h)*K;
            for (uint32_t c = 0; c < K; ++c) { float a=pa[c], b=pb[c]; pa[c]=a+b; pb[c]=a-b; }
          }
    }
  }
  if (rot_in > 1u) {
    for (uint32_t r = 0; r < N; ++r) {
      float* row = mat + (size_t)r*K;
      for (uint32_t c = 0; c < K; ++c) if (SignBit(sign_in, c)) row[c] = -row[c];
      FwhtBlocks(row, K, rot_in);
    }
  }
}

static void UnrotateMatrix(float* mat, uint32_t N, uint32_t K,
                           const uint32_t* si, uint32_t ri, const uint32_t* so, uint32_t ro) {
  for (uint32_t r0 = 0; r0 < N; r0 += ro)
    UnrotateChunkRows(mat + (size_t)r0*K, r0, ro, K, si, ri, so, ro);
}

static std::vector<float> RotateBasisRows(const float* B, int k, uint32_t N,
                                          const uint32_t* so, uint32_t ro) {
  std::vector<float> Br((size_t)k * N);
  for (int b = 0; b < k; ++b) {
    for (uint32_t r = 0; r < N; ++r) Br[(size_t)b*N+r] = SignBit(so, r) ? -B[(size_t)b*N+r] : B[(size_t)b*N+r];
    FwhtBlocks(Br.data() + (size_t)b*N, N, ro);
  }
  return Br;
}

static std::vector<float> OrthonormalizeRows(const std::vector<float>& M, int k_in, uint32_t N, int& k_out) {
  std::vector<double> out;
  k_out = 0;
  for (int i = 0; i < k_in; ++i) {
    std::vector<double> v(N);
    for (uint32_t r = 0; r < N; ++r) v[r] = M[(size_t)i*N+r];
    for (int p = 0; p < 2; ++p)
      for (int j = 0; j < k_out; ++j) {
        double dot = 0.0;
        for (uint32_t r = 0; r < N; ++r) dot += out[(size_t)j*N+r] * v[r];
        for (uint32_t r = 0; r < N; ++r) v[r] -= dot * out[(size_t)j*N+r];
      }
    double norm = 0.0;
    for (double x : v) norm += x * x;
    norm = std::sqrt(norm);
    if (norm > 1e-6) {
      out.resize((size_t)(k_out + 1) * N);
      for (uint32_t r = 0; r < N; ++r) out[(size_t)k_out*N+r] = v[r] / norm;
      ++k_out;
    }
  }
  std::vector<float> res((size_t)k_out * N);
  for (size_t i = 0; i < res.size(); ++i) res[i] = float(out[i]);
  return res;
}

static double ProjNorm(const float* B, int kb, const float* A, const float* C, uint32_t N, uint32_t K) {
  double s2 = 0.0;
  for (int b = 0; b < kb; ++b) {
    std::vector<double> acc(K, 0.0);
    for (uint32_t r = 0; r < N; ++r) {
      double bv = B[(size_t)b*N+r];
      const float* ar = A + (size_t)r*K;
      const float* cr = C + (size_t)r*K;
      for (uint32_t c = 0; c < K; ++c) acc[c] += bv * (double(ar[c]) - double(cr[c]));
    }
    for (double x : acc) s2 += x * x;
  }
  return std::sqrt(s2);
}

static double OrthNoise(const float* Wq, const float* W0, const float* Ball, int kall, uint32_t N, uint32_t K) {
  double d2 = 0.0, w02 = 0.0;
  for (size_t i = 0; i < (size_t)N*K; ++i) {
    double d = double(Wq[i]) - double(W0[i]);
    d2 += d * d;
    w02 += double(W0[i]) * W0[i];
  }
  double p = ProjNorm(Ball, kall, Wq, W0, N, K);
  return std::sqrt(std::max(0.0, d2 - p*p) / std::max(w02, 1e-12));
}

// Compute Stage-1 target: W_tgt = col_norm_preserve(W0 - B^T diag(s) B W0)
static std::vector<float> MakeStage1Target(
    const std::vector<float>& W0, const std::vector<float>& B, const std::vector<float>& s,
    uint32_t N, uint32_t K, double& out_delta_norm) {
  std::vector<float> BW0(3 * K, 0.0f);
  for (int bi = 0; bi < 3; ++bi)
    for (uint32_t r = 0; r < N; ++r) {
      float br = B[(size_t)bi*N+r];
      const float* wr = W0.data() + (size_t)r*K;
      float* bw = BW0.data() + (size_t)bi*K;
      for (uint32_t c = 0; c < K; ++c) bw[c] += br * wr[c];
    }
  double dn2 = 0.0;
  for (int bi = 0; bi < 3; ++bi)
    for (uint32_t c = 0; c < K; ++c) { double v = double(s[bi]) * BW0[(size_t)bi*K+c]; dn2 += v * v; }
  out_delta_norm = std::sqrt(dn2);

  std::vector<float> Wt = W0;
  for (uint32_t r = 0; r < N; ++r) {
    float b0 = B[r]*s[0], b1 = B[N+r]*s[1], b2 = B[2*N+r]*s[2];
    float* wr = Wt.data() + (size_t)r*K;
    for (uint32_t c = 0; c < K; ++c) wr[c] -= b0*BW0[c] + b1*BW0[K+c] + b2*BW0[2*K+c];
  }
  // Column-wise norm_preserve (dim=0, exact match to dual_rtn_v2.py)
  std::vector<double> cn0(K, 0.0), cnt(K, 0.0);
  for (uint32_t r = 0; r < N; ++r) {
    const float* w0r = W0.data() + (size_t)r*K;
    const float* wtr = Wt.data() + (size_t)r*K;
    for (uint32_t c = 0; c < K; ++c) {
      cn0[c] += double(w0r[c]) * w0r[c];
      cnt[c] += double(wtr[c]) * wtr[c];
    }
  }
  std::vector<float> col_sc(K);
  for (uint32_t c = 0; c < K; ++c) col_sc[c] = float(std::sqrt(cn0[c] / std::max(cnt[c], 1e-24)));
  for (uint32_t r = 0; r < N; ++r) {
    float* wtr = Wt.data() + (size_t)r*K;
    for (uint32_t c = 0; c < K; ++c) wtr[c] *= col_sc[c];
  }
  return Wt;
}

// ===========================================================================
// Reusable GPU workspace (allocated once, zero per-expert malloc churn!)
// ===========================================================================
struct GpuWorkspace {
  static constexpr uint32_t N = 5120;
  static constexpr uint32_t K_wob = 4096;
  static constexpr uint32_t K_sh = 1152;
  static constexpr uint32_t K_exp = 1152;
  static constexpr uint32_t T_wob = (N / 16) * (K_wob / 16);   // 81,920
  static constexpr uint32_t T_exp = (N / 16) * (K_exp / 16);   // 23,040

  // Shared max-sized buffers (sized for wob [5120, 4096])
  float *d_Wt, *d_Wq, *d_zt, *d_su, *d_sq, *d_B, *d_mu, *d_bmu, *d_al, *d_R, *d_Rp, *d_be;
  uint8_t *d_cv, *d_fv, *d_fp8_d, *d_fp8_s;
  uint32_t *d_orig, *d_out;
  int *d_act, *d_cnt;

  void init() {
    HIP_CHECK(hipMalloc(&d_Wt, (size_t)N * K_wob * 4));
    HIP_CHECK(hipMalloc(&d_Wq, (size_t)N * K_wob * 4));
    HIP_CHECK(hipMalloc(&d_zt, (size_t)N * K_exp * 4));
    HIP_CHECK(hipMalloc(&d_su, N * 4));
    HIP_CHECK(hipMalloc(&d_sq, N * 4));
    HIP_CHECK(hipMalloc(&d_B, (size_t)40 * N * 4));
    HIP_CHECK(hipMalloc(&d_mu, (size_t)40 * K_wob * 4));
    HIP_CHECK(hipMalloc(&d_bmu, (size_t)40 * K_wob * 4));
    HIP_CHECK(hipMalloc(&d_al, (size_t)40 * K_wob * 4));
    HIP_CHECK(hipMalloc(&d_R, (size_t)40 * K_wob * 4));
    HIP_CHECK(hipMalloc(&d_Rp, (size_t)40 * K_wob * 4));
    HIP_CHECK(hipMalloc(&d_be, K_wob * 4));
    HIP_CHECK(hipMalloc(&d_cv, (size_t)N * K_wob));
    HIP_CHECK(hipMalloc(&d_fv, (size_t)N * K_wob));
    HIP_CHECK(hipMalloc(&d_fp8_d, (size_t)N * K_sh));
    HIP_CHECK(hipMalloc(&d_fp8_s, (size_t)N * (K_sh / 32)));
    HIP_CHECK(hipMalloc(&d_orig, (size_t)T_wob * 32 * 4));
    HIP_CHECK(hipMalloc(&d_out, (size_t)T_wob * 32 * 4));
    HIP_CHECK(hipMalloc(&d_act, T_exp * 4));
    HIP_CHECK(hipMalloc(&d_cnt, 4));
  }
  void freeAll() {
    (void)hipFree(d_Wt); (void)hipFree(d_Wq); (void)hipFree(d_zt); (void)hipFree(d_su); (void)hipFree(d_sq);
    (void)hipFree(d_B); (void)hipFree(d_mu); (void)hipFree(d_bmu); (void)hipFree(d_al); (void)hipFree(d_R);
    (void)hipFree(d_Rp); (void)hipFree(d_be); (void)hipFree(d_cv); (void)hipFree(d_fv);
    (void)hipFree(d_fp8_d); (void)hipFree(d_fp8_s); (void)hipFree(d_orig); (void)hipFree(d_out);
    (void)hipFree(d_act); (void)hipFree(d_cnt);
  }
};

int main(int argc, char** argv) {
  std::string cache_path, overlay_path, out_path;
  int rank = -1;
  int beam = 8;
  int iters_t3 = 24;
  int iters_t4 = 32;
  int iters_fp8 = 24;
  float skip_th = 0.022f;
  int only_layer = -1;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--rank-cache" && i + 1 < argc) cache_path = argv[++i];
    else if (a == "--overlay" && i + 1 < argc) overlay_path = argv[++i];
    else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    else if (a == "--rank" && i + 1 < argc) rank = std::stoi(argv[++i]);
    else if (a == "--beam" && i + 1 < argc) beam = std::stoi(argv[++i]);
    else if (a == "--iters-t3" && i + 1 < argc) iters_t3 = std::stoi(argv[++i]);
    else if (a == "--iters-t4" && i + 1 < argc) iters_t4 = std::stoi(argv[++i]);
    else if (a == "--skip-th" && i + 1 < argc) skip_th = std::stof(argv[++i]);
    else if (a == "--layer" && i + 1 < argc) only_layer = std::stoi(argv[++i]);
    else {
      fprintf(stderr, "Usage: %s --rank-cache <bin> --overlay <safetensors> --rank <0|1> --out <bin> [--beam 8|16] [--iters-t3 24] [--skip-th 0.022] [--layer L]\n", argv[0]);
      return 2;
    }
  }
  if (cache_path.empty() || overlay_path.empty() || out_path.empty() || (rank != 0 && rank != 1)) {
    fprintf(stderr, "Missing required args (--rank-cache, --overlay, --rank 0|1, --out)\n");
    return 2;
  }
  if (beam != 8 && beam != 16) {
    fprintf(stderr, "--beam must be 8 or 16\n");
    return 2;
  }

  auto t_start = std::chrono::steady_clock::now();
  InitFp8LutOnDevice();

  RankCacheReader rc;
  rc.open(cache_path);
  SafetensorsReader ov;
  ov.load(overlay_path);

  std::string tmp_out = out_path + ".tmp";
  RankCacheWriter out;
  out.open(tmp_out);

  GpuWorkspace ws;
  ws.init();

  constexpr uint32_t N = 5120;
  constexpr uint32_t K_wob = 4096;
  constexpr uint32_t K_sh = 1152;
  constexpr uint32_t K_exp = 1152;
  const std::string wob_rng = (rank == 0) ? "(0, 4096)" : "(4096, 8192)";
  const std::string sh_rng = (rank == 0) ? "(0, 1152)" : "(1152, 2304)";
  const uint32_t wob_c0 = (uint32_t)rank * K_wob;
  const uint32_t sh_c0 = (uint32_t)rank * K_sh;

  // Discover all overlay layers sorted
  std::set<int> ov_layers;
  for (const auto& [k, _] : ov.tensors) {
    if (k.size() > 1 && k[0] == 'L' && isdigit((unsigned char)k[1])) {
      size_t dot = k.find('.');
      if (dot != std::string::npos) ov_layers.insert(std::stoi(k.substr(1, dot - 1)));
    }
  }

  printf("[unbound-v2] rank=%d beam=%d iters_t3=%d skip_th=%.3f iters_t4=%d layers=%zu (only=%d)\n",
         rank, beam, iters_t3, skip_th, iters_t4, ov_layers.size(), only_layer);
  fflush(stdout);

  const FitqCodeInfo& ci_t4 = kCodeInfos[size_t(FitqCode::kT4)];
  const FitqCodeInfo& ci_t3 = kCodeInfos[size_t(FitqCode::kT3)];

  double sum_wob_r1 = 0, sum_wob_r2 = 0, sum_wob_orth = 0; int cnt_wob1 = 0, cnt_wob2 = 0, cnt_wob = 0;
  double sum_sh_r1 = 0, sum_sh_r2 = 0, sum_sh_orth = 0; int cnt_sh1 = 0, cnt_sh2 = 0, cnt_sh = 0;
  double sum_exp_r1 = 0, sum_exp_orth = 0; int cnt_exp = 0;

  for (int li : ov_layers) {
    if (only_layer >= 0 && li != only_layer) continue;
    auto t_lay = std::chrono::steady_clock::now();
    std::string lp = "L" + std::to_string(li);
    std::string cp = "layers." + std::to_string(li);

    std::vector<float> B = ov.has(lp + ".B") ? ov.getFloat(lp + ".B") : std::vector<float>{};
    std::vector<float> s_attn = ov.has(lp + ".s_attn") ? ov.getFloat(lp + ".s_attn") : std::vector<float>{0, 0, 0};
    std::vector<float> s_sh = ov.has(lp + ".s_shared") ? ov.getFloat(lp + ".s_shared") : std::vector<float>{0, 0, 0};
    std::vector<float> s_rt = ov.has(lp + ".s_routed") ? ov.getFloat(lp + ".s_routed") : std::vector<float>{0, 0, 0};
    auto max3 = [](const std::vector<float>& v) { return std::max({v[0], v[1], v[2]}); };

    // -----------------------------------------------------------------------
    // 1) ffn.gate.bias (exact F32 add)
    // -----------------------------------------------------------------------
    if (ov.has(lp + ".gate_bias_delta")) {
      std::string gk = cp + ".ffn.gate.bias|torch.float32";
      auto gb_raw = rc.readBytes(gk);
      auto delta = ov.getFloat(lp + ".gate_bias_delta");
      if (gb_raw.size() != delta.size() * 4) throw std::runtime_error("gate.bias size mismatch");
      std::vector<float> gb(delta.size());
      memcpy(gb.data(), gb_raw.data(), gb_raw.size());
      for (size_t i = 0; i < gb.size(); ++i) gb[i] += delta[i];
      out.writeEntry(gk, "float32", {gb.size()}, gb.data(), gb.size() * 4);
    }

    // -----------------------------------------------------------------------
    // 2) attn.wo_b (FITQ t4 Fine-Only Dual-RTN in rotated space)
    // -----------------------------------------------------------------------
    bool do_wob_s1 = (!B.empty() && max3(s_attn) > 0.0f);
    bool do_wob_s2 = ov.has(lp + ".wob_U");
    if (do_wob_s1 || do_wob_s2) {
      std::string base = cp + ".attn.wo_b|None|" + wob_rng;
      auto mf = rc.readBytes(base + "|fitq_meta_f32");
      float unit_f32 = 0.0f;
      memcpy(&unit_f32, mf.data(), 4);
      double unit = double(unit_f32);
      auto st_raw = rc.readBytes(base + "|fitq_streams");
      auto sr_raw = rc.readBytes(base + "|fitq_s_row");
      auto os_raw = rc.readBytes(base + "|fitq_out_signs");
      auto si_raw = rc.readBytes(base + "|fitq_sign_in");

      const uint32_t num_tiles = (N / 16) * (K_wob / 16);
      std::vector<uint32_t> orig_s(num_tiles * 32);
      std::vector<uint16_t> s_row_h(N);
      std::vector<uint32_t> sign_out(N / 32), sign_in(K_wob / 32);
      memcpy(orig_s.data(), st_raw.data(), st_raw.size());
      memcpy(s_row_h.data(), sr_raw.data(), sr_raw.size());
      memcpy(sign_out.data(), os_raw.data(), os_raw.size());
      memcpy(sign_in.data(), si_raw.data(), si_raw.size());

      std::vector<float> s_su(N);
      for (uint32_t r = 0; r < N; ++r) s_su[r] = HalfToFloat(s_row_h[r]) * float(unit);

      std::vector<float> W0_rot((size_t)N * K_wob);
      DecodePackedRotatedImpl(ci_t4, orig_s.data(), unit, s_row_h.data(), N, K_wob, W0_rot.data());
      std::vector<float> W0 = W0_rot;
      UnrotateMatrix(W0.data(), N, K_wob, sign_in.data(), 128, sign_out.data(), 128);

      double d1n = 0.0, d2n = 0.0;
      std::vector<float> Wt = do_wob_s1 ? MakeStage1Target(W0, B, s_attn, N, K_wob, d1n) : W0;

      std::vector<float> B1_rot, Q2_rot;
      int k2 = 0;
      if (do_wob_s1) B1_rot = RotateBasisRows(B.data(), 3, N, sign_out.data(), 128);
      if (do_wob_s2) {
        auto U = ov.getFloat(lp + ".wob_U");  // [5120, 32]
        auto V = ov.getFloat(lp + ".wob_V");  // [32, 8192]
        double d2n2 = 0.0;
        for (uint32_t r = 0; r < N; ++r) {
          const float* ur = U.data() + (size_t)r * 32;
          float* wr = Wt.data() + (size_t)r * K_wob;
          for (uint32_t c = 0; c < K_wob; ++c) {
            float s = 0.0f;
            for (int j = 0; j < 32; ++j) s += ur[j] * V[(size_t)j * 8192 + wob_c0 + c];
            wr[c] += s;
            d2n2 += double(s) * s;
          }
        }
        d2n = std::sqrt(d2n2);
        std::vector<float> U_T(32 * N);
        for (uint32_t r = 0; r < N; ++r)
          for (int j = 0; j < 32; ++j) U_T[(size_t)j * N + r] = U[(size_t)r * 32 + j];
        Q2_rot = RotateBasisRows(OrthonormalizeRows(U_T, 32, N, k2).data(), k2, N, sign_out.data(), 128);
      }

      std::vector<float> Wt_rot = Wt;
      RotateMatrix(Wt_rot.data(), N, K_wob, sign_in.data(), 128, sign_out.data(), 128);

      std::vector<float> B_comb;
      int k_in = 0;
      if (do_wob_s1) { B_comb.insert(B_comb.end(), B1_rot.begin(), B1_rot.end()); k_in += 3; }
      if (do_wob_s2) { B_comb.insert(B_comb.end(), Q2_rot.begin(), Q2_rot.end()); k_in += k2; }
      int k_all = 0;
      std::vector<float> Ball_rot = OrthonormalizeRows(B_comb, k_in, N, k_all);

      HIP_CHECK(hipMemcpy(ws.d_Wt, Wt_rot.data(), (size_t)N * K_wob * 4, hipMemcpyHostToDevice));
      HIP_CHECK(hipMemcpy(ws.d_su, s_su.data(), N * 4, hipMemcpyHostToDevice));
      HIP_CHECK(hipMemcpy(ws.d_B, Ball_rot.data(), (size_t)k_all * N * 4, hipMemcpyHostToDevice));
      HIP_CHECK(hipMemcpy(ws.d_orig, orig_s.data(), st_raw.size(), hipMemcpyHostToDevice));
      decode_t4_coarse_kernel<<<(num_tiles + 3) / 4, 128>>>(ws.d_orig, ws.d_cv, N, K_wob);

      HIP_CHECK(hipMemset(ws.d_mu, 0, (size_t)k_all * K_wob * 4));
      HIP_CHECK(hipMemset(ws.d_bmu, 0, (size_t)k_all * K_wob * 4));
      HIP_CHECK(hipMemset(ws.d_Rp, 0, (size_t)k_all * K_wob * 4));
      std::vector<float> ha((size_t)k_all * K_wob, 1.5f), hb(K_wob, 1e30f);
      HIP_CHECK(hipMemcpy(ws.d_al, ha.data(), ha.size() * 4, hipMemcpyHostToDevice));
      HIP_CHECK(hipMemcpy(ws.d_be, hb.data(), hb.size() * 4, hipMemcpyHostToDevice));

      for (int it = 0; it < iters_t4; ++it) {
        if (k_all <= 4) t4_fine_quant_and_resid_kernel<4><<<(K_wob+63)/64, 64>>>(ws.d_Wt, ws.d_cv, ws.d_su, ws.d_B, ws.d_mu, ws.d_R, nullptr, nullptr, N, K_wob, k_all, ci_t4.Centre());
        else t4_fine_quant_and_resid_kernel<40><<<(K_wob+63)/64, 64>>>(ws.d_Wt, ws.d_cv, ws.d_su, ws.d_B, ws.d_mu, ws.d_R, nullptr, nullptr, N, K_wob, k_all, ci_t4.Centre());
        dual_update_col_kernel<<<(K_wob+63)/64, 64>>>(ws.d_R, ws.d_Rp, ws.d_mu, ws.d_al, ws.d_be, ws.d_bmu, K_wob, k_all, it);
      }
      if (k_all <= 4) t4_fine_quant_and_resid_kernel<4><<<(K_wob+63)/64, 64>>>(ws.d_Wt, ws.d_cv, ws.d_su, ws.d_B, ws.d_bmu, ws.d_R, ws.d_Wq, ws.d_fv, N, K_wob, k_all, ci_t4.Centre());
      else t4_fine_quant_and_resid_kernel<40><<<(K_wob+63)/64, 64>>>(ws.d_Wt, ws.d_cv, ws.d_su, ws.d_B, ws.d_bmu, ws.d_R, ws.d_Wq, ws.d_fv, N, K_wob, k_all, ci_t4.Centre());
      HIP_CHECK(hipMemcpy(ws.d_out, ws.d_orig, st_raw.size(), hipMemcpyDeviceToDevice));
      pack_t4_fine_kernel<<<(num_tiles + 7) / 8, 128>>>(ws.d_fv, ws.d_out, N, K_wob);
      HIP_CHECK(hipDeviceSynchronize());

      std::vector<uint32_t> out_s(num_tiles * 32);
      std::vector<float> Wq_rot((size_t)N * K_wob);
      HIP_CHECK(hipMemcpy(out_s.data(), ws.d_out, st_raw.size(), hipMemcpyDeviceToHost));
      HIP_CHECK(hipMemcpy(Wq_rot.data(), ws.d_Wq, (size_t)N * K_wob * 4, hipMemcpyDeviceToHost));

      double r1 = do_wob_s1 ? 100.0 * (1.0 - ProjNorm(B1_rot.data(), 3, Wq_rot.data(), Wt_rot.data(), N, K_wob) / std::max(d1n, 1e-12)) : -1.0;
      double r2 = do_wob_s2 ? 100.0 * (1.0 - ProjNorm(Q2_rot.data(), k2, Wq_rot.data(), Wt_rot.data(), N, K_wob) / std::max(d2n, 1e-12)) : -1.0;
      double orth = OrthNoise(Wq_rot.data(), W0_rot.data(), Ball_rot.data(), k_all, N, K_wob);
      if (do_wob_s1) { sum_wob_r1 += r1; ++cnt_wob1; }
      if (do_wob_s2) { sum_wob_r2 += r2; ++cnt_wob2; }
      sum_wob_orth += orth; ++cnt_wob;

      out.writeEntry(base + "|fitq_streams", "uint8", {st_raw.size()}, out_s.data(), st_raw.size());
      printf("  L%02d wo_b (t4 k=%2d): ret_s1=%6.2f%% ret_s2=%6.2f%% orth=%.4f\n", li, k_all, r1, r2, orth);
    }

    // -----------------------------------------------------------------------
    // 3) ffn.shared_experts.w2 (FP8 E4M3fn + UE8M0 block-32, Stage-1 + Stage-2 Dual-RTN)
    // -----------------------------------------------------------------------
    bool do_sh_s1 = (!B.empty() && max3(s_sh) > 0.0f);
    bool do_sh_s2 = ov.has(lp + ".sh_U");
    if (do_sh_s1 || do_sh_s2) {
      std::string base = cp + ".ffn.shared_experts.w2|None|" + sh_rng;
      auto d_raw = rc.readBytes(base + "|fp8_data");
      auto s_raw = rc.readBytes(base + "|fp8_scales");
      const uint32_t nb = K_sh / 32;
      std::vector<float> W0((size_t)N * K_sh);
      for (uint32_t r = 0; r < N; ++r) {
        for (uint32_t b = 0; b < nb; ++b) {
          float sc = HostUe8m0Scale(s_raw[(size_t)r * nb + b]);
          for (uint32_t j = 0; j < 32; ++j)
            W0[(size_t)r * K_sh + b * 32 + j] = HostFp8DecodeByte(d_raw[(size_t)r * K_sh + b * 32 + j]) * sc;
        }
      }

      double d1n = 0.0, d2n = 0.0;
      std::vector<float> Wt = do_sh_s1 ? MakeStage1Target(W0, B, s_sh, N, K_sh, d1n) : W0;
      std::vector<float> Q2;
      int k2 = 0;
      if (do_sh_s2) {
        auto U = ov.getFloat(lp + ".sh_U");  // [5120, 32]
        auto V = ov.getFloat(lp + ".sh_V");  // [32, 2304]
        double d2n2 = 0.0;
        for (uint32_t r = 0; r < N; ++r) {
          const float* ur = U.data() + (size_t)r * 32;
          float* wr = Wt.data() + (size_t)r * K_sh;
          for (uint32_t c = 0; c < K_sh; ++c) {
            float s = 0.0f;
            for (int j = 0; j < 32; ++j) s += ur[j] * V[(size_t)j * 2304 + sh_c0 + c];
            wr[c] += s;
            d2n2 += double(s) * s;
          }
        }
        d2n = std::sqrt(d2n2);
        std::vector<float> U_T(32 * N);
        for (uint32_t r = 0; r < N; ++r)
          for (int j = 0; j < 32; ++j) U_T[(size_t)j * N + r] = U[(size_t)r * 32 + j];
        Q2 = OrthonormalizeRows(U_T, 32, N, k2);
      }

      // Recompute optimal UE8M0 scale per 32-element block from Wt (prevents any clipping!)
      std::vector<uint8_t> new_scales((size_t)N * nb);
      for (uint32_t r = 0; r < N; ++r) {
        for (uint32_t b = 0; b < nb; ++b) {
          float amax = 0.0f;
          for (uint32_t j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(Wt[(size_t)r * K_sh + b * 32 + j]));
          int sc = 127;
          if (amax > 1e-30f) {
            int exp_need = (int)std::ceil(std::log2(double(amax) / 448.0));
            sc = std::clamp(exp_need + 127, 1, 254);
          }
          new_scales[(size_t)r * nb + b] = (uint8_t)sc;
        }
      }

      std::vector<float> B_comb;
      int k_in = 0;
      if (do_sh_s1) { B_comb.insert(B_comb.end(), B.begin(), B.end()); k_in += 3; }
      if (do_sh_s2) { B_comb.insert(B_comb.end(), Q2.begin(), Q2.end()); k_in += k2; }
      int k_all = 0;
      std::vector<float> Ball = OrthonormalizeRows(B_comb, k_in, N, k_all);

      HIP_CHECK(hipMemcpy(ws.d_Wt, Wt.data(), (size_t)N * K_sh * 4, hipMemcpyHostToDevice));
      HIP_CHECK(hipMemcpy(ws.d_fp8_s, new_scales.data(), new_scales.size(), hipMemcpyHostToDevice));
      HIP_CHECK(hipMemcpy(ws.d_B, Ball.data(), (size_t)k_all * N * 4, hipMemcpyHostToDevice));
      HIP_CHECK(hipMemset(ws.d_mu, 0, (size_t)k_all * K_sh * 4));
      HIP_CHECK(hipMemset(ws.d_bmu, 0, (size_t)k_all * K_sh * 4));
      HIP_CHECK(hipMemset(ws.d_Rp, 0, (size_t)k_all * K_sh * 4));
      std::vector<float> ha((size_t)k_all * K_sh, 1.5f), hb(K_sh, 1e30f);
      HIP_CHECK(hipMemcpy(ws.d_al, ha.data(), ha.size() * 4, hipMemcpyHostToDevice));
      HIP_CHECK(hipMemcpy(ws.d_be, hb.data(), hb.size() * 4, hipMemcpyHostToDevice));

      for (int it = 0; it < iters_fp8; ++it) {
        if (k_all <= 4) fp8_quant_and_resid_kernel<4><<<(K_sh+63)/64, 64>>>(ws.d_Wt, ws.d_fp8_s, ws.d_B, ws.d_mu, ws.d_R, nullptr, nullptr, N, K_sh, k_all);
        else fp8_quant_and_resid_kernel<40><<<(K_sh+63)/64, 64>>>(ws.d_Wt, ws.d_fp8_s, ws.d_B, ws.d_mu, ws.d_R, nullptr, nullptr, N, K_sh, k_all);
        dual_update_col_kernel<<<(K_sh+63)/64, 64>>>(ws.d_R, ws.d_Rp, ws.d_mu, ws.d_al, ws.d_be, ws.d_bmu, K_sh, k_all, it);
      }
      if (k_all <= 4) fp8_quant_and_resid_kernel<4><<<(K_sh+63)/64, 64>>>(ws.d_Wt, ws.d_fp8_s, ws.d_B, ws.d_bmu, ws.d_R, ws.d_fp8_d, ws.d_Wq, N, K_sh, k_all);
      else fp8_quant_and_resid_kernel<40><<<(K_sh+63)/64, 64>>>(ws.d_Wt, ws.d_fp8_s, ws.d_B, ws.d_bmu, ws.d_R, ws.d_fp8_d, ws.d_Wq, N, K_sh, k_all);
      HIP_CHECK(hipDeviceSynchronize());

      std::vector<uint8_t> new_fp8((size_t)N * K_sh);
      std::vector<float> Wq((size_t)N * K_sh);
      HIP_CHECK(hipMemcpy(new_fp8.data(), ws.d_fp8_d, new_fp8.size(), hipMemcpyDeviceToHost));
      HIP_CHECK(hipMemcpy(Wq.data(), ws.d_Wq, Wq.size() * 4, hipMemcpyDeviceToHost));

      double r1 = do_sh_s1 ? 100.0 * (1.0 - ProjNorm(B.data(), 3, Wq.data(), Wt.data(), N, K_sh) / std::max(d1n, 1e-12)) : -1.0;
      double r2 = do_sh_s2 ? 100.0 * (1.0 - ProjNorm(Q2.data(), k2, Wq.data(), Wt.data(), N, K_sh) / std::max(d2n, 1e-12)) : -1.0;
      double orth = OrthNoise(Wq.data(), W0.data(), Ball.data(), k_all, N, K_sh);
      if (do_sh_s1) { sum_sh_r1 += r1; ++cnt_sh1; }
      if (do_sh_s2) { sum_sh_r2 += r2; ++cnt_sh2; }
      sum_sh_orth += orth; ++cnt_sh;

      out.writeEntry(base + "|fp8_data", "float8_e4m3fn", {N, K_sh}, new_fp8.data(), new_fp8.size());
      out.writeEntry(base + "|fp8_scales", "uint8", {N, nb}, new_scales.data(), new_scales.size());
      printf("  L%02d sh_w2 (fp8 k=%2d): ret_s1=%6.2f%% ret_s2=%6.2f%% orth=%.4f\n", li, k_all, r1, r2, orth);
    }

    // -----------------------------------------------------------------------
    // 4) ffn.fitq.down_streams sparse patches (64 experts x FITQ t3 [5120, 1152])
    // -----------------------------------------------------------------------
    bool do_rt = (!B.empty() && max3(s_rt) > 0.0f && ov.has(lp + ".experts"));
    if (do_rt) {
      auto exp_ids = ov.getI32(lp + ".experts");
      auto mf = rc.readBytes(cp + ".ffn.fitq.meta_f32|None");
      float unit_down_f32 = 0.0f;
      memcpy(&unit_down_f32, mf.data() + 4, 4);  // [unit_gu, unit_down, c_shift]
      double unit = double(unit_down_f32);

      const auto& e_si = rc.get(cp + ".ffn.fitq.down_sign_in|None");
      const auto& e_sr = rc.get(cp + ".ffn.fitq.down_s_row|None");
      const auto& e_os = rc.get(cp + ".ffn.fitq.down_out_signs|None");
      const auto& e_st = rc.get(cp + ".ffn.fitq.down_streams|None");

      constexpr uint32_t kExpTiles = (N / 16) * (K_exp / 16);  // 23,040
      constexpr uint64_t kExpBytes = (uint64_t)kExpTiles * 96; // 2,211,840
      std::vector<uint8_t> patch_data((size_t)exp_ids.size() * kExpBytes);

      std::vector<uint32_t> orig_s(kExpTiles * 24), out_s(kExpTiles * 24);
      std::vector<uint16_t> s_row_h(N);
      std::vector<uint32_t> sign_in(K_exp / 32), sign_out(N / 32);
      std::vector<float> s_su(N), s_sq(N), W0_rot((size_t)N * K_exp), Wq_rot((size_t)N * K_exp);
      std::vector<float> h_al(3 * K_exp, 1.5f), h_be(K_exp / 16, 1e30f);

      double lay_r1 = 0.0, lay_orth = 0.0;
      for (size_t ei_idx = 0; ei_idx < exp_ids.size(); ++ei_idx) {
        int eid = exp_ids[ei_idx];
        if (eid < 0 || eid >= 384) throw std::runtime_error("bad expert id");
        PreadAll(rc.fd, sign_in.data(), 144, e_si.offset + (uint64_t)eid * 144);
        PreadAll(rc.fd, s_row_h.data(), N * 2, e_sr.offset + (uint64_t)eid * N * 2);
        PreadAll(rc.fd, sign_out.data(), 640, e_os.offset + (uint64_t)eid * 640);
        PreadAll(rc.fd, orig_s.data(), kExpBytes, e_st.offset + (uint64_t)eid * kExpBytes);

        for (uint32_t r = 0; r < N; ++r) {
          s_su[r] = HalfToFloat(s_row_h[r]) * float(unit);
          s_sq[r] = s_su[r] * s_su[r];
        }
        DecodePackedRotatedImpl(ci_t3, orig_s.data(), unit, s_row_h.data(), N, K_exp, W0_rot.data());
        std::vector<float> W0 = W0_rot;
        UnrotateMatrix(W0.data(), N, K_exp, sign_in.data(), 128, sign_out.data(), 128);

        double d1n = 0.0;
        std::vector<float> Wt = MakeStage1Target(W0, B, s_rt, N, K_exp, d1n);
        std::vector<float> Wt_rot = Wt;
        RotateMatrix(Wt_rot.data(), N, K_exp, sign_in.data(), 128, sign_out.data(), 128);
        std::vector<float> B1_rot = RotateBasisRows(B.data(), 3, N, sign_out.data(), 128);

        HIP_CHECK(hipMemcpy(ws.d_Wt, Wt_rot.data(), (size_t)N * K_exp * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(ws.d_su, s_su.data(), N * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(ws.d_sq, s_sq.data(), N * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(ws.d_B, B1_rot.data(), 3 * N * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(ws.d_orig, orig_s.data(), kExpBytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemset(ws.d_mu, 0, 3 * K_exp * 4));
        HIP_CHECK(hipMemset(ws.d_bmu, 0, 3 * K_exp * 4));
        HIP_CHECK(hipMemset(ws.d_Rp, 0, 3 * K_exp * 4));
        HIP_CHECK(hipMemcpy(ws.d_al, h_al.data(), 3 * K_exp * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(ws.d_be, h_be.data(), (K_exp / 16) * 4, hipMemcpyHostToDevice));

        auto run_step = [&](const float* mu_ptr) {
          HIP_CHECK(hipMemset(ws.d_cnt, 0, 4));
          t3_prep_and_filter_kernel<<<kExpTiles, 256>>>(
              ws.d_Wt, ws.d_su, ws.d_sq, ws.d_B, mu_ptr, ws.d_orig, ws.d_zt, ws.d_out,
              ws.d_act, ws.d_cnt, N, K_exp, 3, ci_t3.Centre(), skip_th);
          int h_cnt = 0;
          HIP_CHECK(hipMemcpy(&h_cnt, ws.d_cnt, 4, hipMemcpyDeviceToHost));
          if (h_cnt > 0) {
            if (beam == 8)
              encode_t3_active_kernel<8, 4><<<(h_cnt + 3) / 4, 128>>>(ws.d_zt, ws.d_sq, ws.d_orig, ws.d_out, ws.d_act, h_cnt, N, K_exp);
            else
              encode_t3_active_kernel<16, 4><<<(h_cnt + 3) / 4, 128>>>(ws.d_zt, ws.d_sq, ws.d_orig, ws.d_out, ws.d_act, h_cnt, N, K_exp);
          }
        };

        for (int it = 0; it < iters_t3; ++it) {
          run_step(ws.d_mu);
          decode_t3_and_resid_kernel<<<K_exp / 16, 64>>>(ws.d_out, ws.d_Wt, ws.d_su, ws.d_B, ws.d_R, nullptr, N, K_exp, 3, ci_t3.Centre());
          dual_update_tilecol_kernel<<<K_exp / 16, 16>>>(ws.d_R, ws.d_Rp, ws.d_mu, ws.d_al, ws.d_be, ws.d_bmu, K_exp, 3, it);
        }
        run_step(ws.d_bmu);
        decode_t3_and_resid_kernel<<<K_exp / 16, 64>>>(ws.d_out, ws.d_Wt, ws.d_su, ws.d_B, ws.d_R, ws.d_Wq, N, K_exp, 3, ci_t3.Centre());
        HIP_CHECK(hipDeviceSynchronize());

        HIP_CHECK(hipMemcpy(patch_data.data() + ei_idx * kExpBytes, ws.d_out, kExpBytes, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(Wq_rot.data(), ws.d_Wq, (size_t)N * K_exp * 4, hipMemcpyDeviceToHost));

        double r1 = 100.0 * (1.0 - ProjNorm(B1_rot.data(), 3, Wq_rot.data(), Wt_rot.data(), N, K_exp) / std::max(d1n, 1e-12));
        double orth = OrthNoise(Wq_rot.data(), W0_rot.data(), B1_rot.data(), 3, N, K_exp);
        lay_r1 += r1; lay_orth += orth;
        sum_exp_r1 += r1; sum_exp_orth += orth; ++cnt_exp;
      }

      std::string dk = cp + ".ffn.fitq.down_streams|None";
      out.writeEntry(dk + "|patch_ids", "int32", {exp_ids.size()}, exp_ids.data(), exp_ids.size() * 4);
      out.writeEntry(dk + "|patch_data", "uint8", {exp_ids.size(), kExpBytes}, patch_data.data(), patch_data.size());
      double lsec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_lay).count();
      double tot_min = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count() / 60.0;
      printf("  L%02d routed (64x t3 B=%d): avg_ret_s1=%6.2f%% avg_orth=%.4f | layer=%.1fs elapsed=%.1fmin written=%.2fGiB\n",
             li, beam, lay_r1 / exp_ids.size(), lay_orth / exp_ids.size(), lsec, tot_min, double(out.pos) / (1024.0*1024.0*1024.0));
    }
    fflush(stdout);
  }

  out.finish();
  if (rename(tmp_out.c_str(), out_path.c_str()) != 0) throw std::runtime_error("rename failed");
  ws.freeAll();
  rc.close();

  double tot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  printf("\n[DONE] rank=%d -> %s (%.2f GiB, %zu entries) in %.1f s (%.1f min)\n",
         rank, out_path.c_str(), double(out.pos) / (1024.0*1024.0*1024.0), out.rows.size(), tot_s, tot_s / 60.0);
  if (cnt_wob > 0)
    printf("  wo_b   (%2d layers): avg_ret_s1=%.2f%% avg_ret_s2=%.2f%% avg_orth=%.4f\n",
           cnt_wob, cnt_wob1 ? sum_wob_r1/cnt_wob1 : -1.0, cnt_wob2 ? sum_wob_r2/cnt_wob2 : -1.0, sum_wob_orth/cnt_wob);
  if (cnt_sh > 0)
    printf("  sh_w2  (%2d layers): avg_ret_s1=%.2f%% avg_ret_s2=%.2f%% avg_orth=%.4f\n",
           cnt_sh, cnt_sh1 ? sum_sh_r1/cnt_sh1 : -1.0, cnt_sh2 ? sum_sh_r2/cnt_sh2 : -1.0, sum_sh_orth/cnt_sh);
  if (cnt_exp > 0)
    printf("  routed (%4d exps) : avg_ret_s1=%.2f%% avg_orth=%.4f\n",
           cnt_exp, sum_exp_r1/cnt_exp, sum_exp_orth/cnt_exp);
  return 0;
}
