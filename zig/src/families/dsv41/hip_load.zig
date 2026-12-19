//! The family's kernel sets from the AMD kit (HIP builds only: model.zig's HIP branch; a CUDA build never references
//! this file). The helpers are glue.* (glue.hip), aux.* (aux*.hip), dense.* (dense.hip), fp8.* (fp8.hip), and fitq.*
//! (fitq_moe.hip, fitq_linear.hip) in the kit's registry; each is bound with the parameter list its launcher packs, so
//! a kernel whose compiled arguments differ from that packing refuses the model's open (AbiMismatch naming it), and in
//! strict mode every launch is checked again against its metadata (zig/src/gpu/hip/kit.zig). A host test runs every
//! launcher and holds its packing to these lists. The kit owns every module: the sets' unload leaves them.
const std = @import("std");
const gpu = @import("gpu");
const ops_mod = @import("ops.zig");
const exact_mod = @import("exact.zig");
const weights = @import("weights.zig");
const tri_aux = @import("tri_aux.zig");
const dense_mod = @import("dense.zig");
const fitq_experts = @import("fitq_experts.zig");
const fitq_linear = @import("fitq_linear.zig");
const vit_hip = @import("vit_hip.zig");

/// The parameter lists, field for field in the order ops.zig and exact.zig add them (u64: a device address or a u64).
pub const params = struct {
    pub const Convert = extern struct { in: u64, out: u64, count: u64 };
    pub const Add2Bf16 = extern struct { g0: u64, g1: u64, out: u64, count: u64 };
    pub const TopkI64 = extern struct { keys: u64, ks: i64, n: i32, k: i32, top: u64 };
    pub const TopkIndices = extern struct { score: u64, ss: i64, n: i32, k: i32, vis: u64, out: u64 };
    pub const ScatterRows = extern struct { src: u64, src_ld: i64, idx: u64, dst: u64, dst_ld: i64, bytes: i64, rows: i32 };
    pub const CandFast = extern struct { score: u64, ss: i64, nb: i32, bsize: i32, vis: u64, out: u64, os: i64 };
    pub const IotaVis = extern struct { vis: u64, out: u64, nb: i32 };
    pub const BlockMax = extern struct { score: u64, ss: i64, width: i32, bsize: i32, vis: u64, out: u64, os: i64, nb: i32 };
    pub const PoolPick = extern struct { bmax: u64, bs: i64, nb: i32, idx: u64, k: i32, mask: u64, ms: i64, cblk: u64 };
    pub const ApplyPool = extern struct { score: u64, ss: i64, width: i32, bsize: i32, mask: u64, ms: i64 };
    pub const StridedCopy = extern struct { src: u64, dst: u64, outer: u64, middle: u64, inner: u64, src_outer: u64, src_middle: u64, dst_outer: u64, dst_middle: u64 };
    pub const GatherRows = extern struct { src: u64, dst: u64, idx: u64, rows: u64, src_rows: u64, bytes: u64, invalid: u64 };
    pub const CopyRows16 = extern struct { src: u64, src_ld: u64, dst: u64, dst_ld: u64, n16: u64 };
    pub const ArgmaxRows = extern struct { logits: u64, ld: u64, n: i32, out: u64 };
    pub const HeadLocal = extern struct { logits: u64, ld: u64, n: i32, id_base: u32, out: u64 };
    pub const Clock = extern struct { buf: u64, tag: u32, reset: u32, cap: u32, ns_q32: u64 };
    pub const L2Prefetch = extern struct { pf: ops_mod.Prefetch, delay_ns: i64, wave_ns: i64 };
    pub const RmsNorm = extern struct { x: u64, ldx: i64, w: u64, out: u64, ldo: i64, rows: i32, d: i32, factor: f32, eps: f32 };
    pub const Compress2 = extern struct { kv: u64, score: u64, out: u64, g: i32, c: i32 };
    pub const Rope = extern struct { x: u64, ldx: i64, off: i32, cos: u64, sin: u64, pos: u64, n: i32, half: i32, inverse: i32 };
    pub const Bf16Scale = extern struct { in: u64, out: u64, count: u64, scale: f32 };
    pub const HcMean4 = extern struct { h: u64, out: u64, os: i64, rows: i32, d: i32 };
    // w-tri's kernels for Triton launches (tri_aux.zig): one by-value struct each
    pub const AuxAttn = extern struct { a: tri_aux.AttnArgs };
    pub const AuxIndex = extern struct { a: tri_aux.IndexArgs };
    pub const AuxIndexDec = extern struct { a: tri_aux.IndexDecArgs };
    pub const AuxGatherTiles = extern struct { a: tri_aux.GatherTilesArgs };
    pub const AuxHcMix = extern struct { a: tri_aux.HcMixArgs };
    pub const AuxHcFinish = extern struct { a: tri_aux.HcFinishArgs };
    pub const AuxGate = extern struct { a: tri_aux.GateArgs };
    pub const AuxRoute = extern struct { a: tri_aux.RouteArgs };
    pub const AuxRowmmParts = extern struct { a: tri_aux.RowmmPartsArgs };
    pub const AuxRopeHeads = extern struct { a: tri_aux.RopeHeadsArgs };
    pub const AuxMarkovRace = extern struct { a: tri_aux.MarkovRaceArgs };

    // dense.zig (dense.hip / fp8.hip)
    pub const DenseGemv = extern struct { w: u64, x: u64, y: u64, k: i32, n: i32, rows: i32, ldx: i64, ldy: i64, accumulate: i32 };
    pub const DenseGemvBf16 = extern struct { w: u64, x: u64, y: u64, k: i32, n: i32, rows: i32, ldx: i64, ldy: i64 };
    pub const DenseGemmWmmaF32 = extern struct { w: u64, x: u64, y: u64, m: i32, n: i32, k: i32, ldx: i64, ldy: i64, accumulate: i32 };
    pub const Fp8Gemv = extern struct { w: u64, scales: u64, x: u64, y: u64, k: i32, n: i32, rows: i32, ldx: i64, ldy: i64, accumulate: i32 };
    pub const Fp8GemvBf16 = extern struct { w: u64, scales: u64, x: u64, y: u64, k: i32, n: i32, rows: i32, ldx: i64, ldy: i64 };
    pub const Fp8Multi = extern struct { a: dense_mod.Fp8MultiArgs };
    pub const Fp8SharedSwiglu = extern struct { w1: u64, s1: u64, w3: u64, s3: u64, x: u64, h: u64, k: i32, n: i32, rows: i32, ldx: i64, ldh: i64, limit: f32 };
    pub const Fp8GemmWmmaF32 = extern struct { w: u64, scales: u64, x: u64, y: u64, m: i32, n: i32, k: i32, ldx: i64, ldy: i64, accumulate: i32 };
    pub const Fp8GemmWmmaBf16 = extern struct { w: u64, scales: u64, x: u64, y: u64, m: i32, n: i32, k: i32, ldx: i64, ldy: i64 };
    pub const DenseSwiglu = extern struct { g: u64, u: u64, ld: i64, h: u64, ldh: i64, rows: i32, width: i32, limit: f32 };
    pub const DenseEdit = extern struct { r: u64, g: u64, alpha: f32, y: u64, ldy: i64, out: u64, ldo: i64, n: i32, accumulate: i32 };
    // fitq_experts.zig: every fitq.moe.* kernel takes tf_ds_fitq_moe_args (240 B)
    pub const FitqMoe = extern struct { a: fitq_experts.Args };
    // fitq_linear.zig (fitq_linear.hip): native FITQ t4 attention projections & plain8 head
    pub const FitqRotQ = extern struct { x: u64, sign_in: u64, act_i8: u64, act_scale: u64, act_sum: u64, rows: i32, k: i32, ldx: i64 };
    pub const FitqRotQRope = extern struct { x: u64, sign_in: u64, cos_t: u64, sin_t: u64, pos: u64, act_i8: u64, act_scale: u64, act_sum: u64, rows: i32, groups: i32, rd: i32, ldx: i64 };
    pub const FitqRmsnormRotQ256 = extern struct { x: u64, w_norm: u64, out_norm: u64, sign_in: u64, act_i8: u64, act_scale: u64, act_sum: u64, rows: i32, k: i32, ldx: i64, ldo: i64, eps: f32 };
    pub const FitqAttnRot1024 = extern struct { a: fitq_linear.AttnRot1024Args };
    pub const FitqRotF32 = extern struct { x: u64, sign_in: u64, x_rot: u64, rows: i32, ldx: i64 };
    pub const FitqLinDecT4F32 = extern struct { streams: u64, s_row: u64, out_signs: u64, act_i8: u64, act_scale: u64, act_sum: u64, y: u64, n: i32, k: i32, rows: i32, ldy: i64, unit: f32, c_shift: f32, accumulate: i32 };
    pub const FitqLinDecT4Bf16 = extern struct { streams: u64, s_row: u64, out_signs: u64, act_i8: u64, act_scale: u64, act_sum: u64, y: u64, n: i32, k: i32, rows: i32, ldy: i64, unit: f32, c_shift: f32 };
    pub const FitqLinDecT4Bf16Rope = extern struct { streams: u64, s_row: u64, out_signs: u64, act_i8: u64, act_scale: u64, act_sum: u64, y: u64, cos_t: u64, sin_t: u64, pos: u64, n: i32, k: i32, rows: i32, rd: i32, ldy: i64, unit: f32, c_shift: f32 };
    pub const FitqWoaDecT4Bf16 = extern struct { st0: u64, st1: u64, st2: u64, st3: u64, sr0: u64, sr1: u64, sr2: u64, sr3: u64, os0: u64, os1: u64, os2: u64, os3: u64, act_i8: u64, act_scale: u64, act_sum: u64, y: u64, n_group: i32, k: i32, groups: i32, rows: i32, ldy: i64, unit: f32, c_shift: f32 };
    pub const FitqLinPreT4F32 = extern struct { streams: u64, s_row: u64, out_signs: u64, act_i8: u64, act_scale: u64, act_sum: u64, y: u64, m: i32, n: i32, k: i32, ldy: i64, unit: f32, c_shift: f32, accumulate: i32 };
    pub const FitqLinPreT4Bf16 = extern struct { streams: u64, s_row: u64, out_signs: u64, act_i8: u64, act_scale: u64, act_sum: u64, y: u64, m: i32, n: i32, k: i32, ldy: i64, unit: f32, c_shift: f32 };
    pub const FitqHeadPlain8 = extern struct { q8: u64, s_row: u64, x_rot: u64, y: u64, k: i32, n: i32, rows: i32, ldy: i64 };
};

/// The by-value kernel arguments have one definition for hipcc and Zig: abi.h's structs. The family's Zig structs must
/// lay every field where abi.h does (and be as large), or this file does not compile.
fn sameLayout(comptime Z: type, comptime C: type) void {
    if (@sizeOf(Z) != @sizeOf(C)) @compileError(@typeName(Z) ++ " and abi.h's " ++ @typeName(C) ++ " differ in size");
    for (@typeInfo(Z).@"struct".field_names) |name| {
        if (@offsetOf(Z, name) != @offsetOf(C, name)) @compileError(@typeName(Z) ++ "." ++ name ++ " is not where abi.h puts it");
    }
}

comptime {
    const C = gpu.kernel_abi;
    sameLayout(ops_mod.Prefetch, C.tf_ds_prefetch);
    sameLayout(tri_aux.AttnArgs, C.tf_ds_aux_attn_args);
    sameLayout(tri_aux.IndexArgs, C.tf_ds_aux_index_args);
    sameLayout(tri_aux.IndexDecArgs, C.tf_ds_aux_index_dec_args);
    sameLayout(tri_aux.GatherTilesArgs, C.tf_ds_aux_gather_tiles_args);
    sameLayout(fitq_linear.AttnRot1024Args, C.tf_ds_fitq_attn_rot1024_args);
    sameLayout(tri_aux.HcMixArgs, C.tf_ds_aux_hc_mix_args);
    sameLayout(tri_aux.HcFinishArgs, C.tf_ds_aux_hc_finish_args);
    sameLayout(tri_aux.RouteArgs, C.tf_ds_aux_route_args);
    sameLayout(tri_aux.RowmmPartsArgs, C.tf_ds_aux_rowmm_parts_args);
    sameLayout(fitq_experts.Args, C.tf_ds_fitq_moe_args);
    sameLayout(dense_mod.Fp8MultiArgs, C.tf_ds_fp8_multi_args);
}

fn bind(kit: *const gpu.Kit, comptime id: []const u8, comptime P: type) !gpu.Function {
    return (try gpu.Kernel(id, P).bind(kit, &.{})).f;
}

/// A kernel the kit may leave out (its feature is off): null when absent, AbiMismatch when present but different.
fn optional(kit: *const gpu.Kit, comptime id: []const u8, comptime P: type) !?gpu.Function {
    if (kit.find(id, &.{}) == null) return null;
    return try bind(kit, id, P);
}

fn optionalSpec(kit: *const gpu.Kit, comptime id: []const u8, comptime P: type, spec: []const gpu.kit.SpecItem) !?gpu.Function {
    if (kit.find(id, spec) == null) return null;
    return (try gpu.Kernel(id, P).bind(kit, spec)).f;
}

/// dense.hip's kernels (the dense projections of a checkpoint that has them): null when the kit has neither, an
/// error when it has only one of them.
pub fn dense(kit: *const gpu.Kit) !?dense_mod.Kernels {
    const gemv = try optional(kit, "dense.gemv", params.DenseGemv);
    const swiglu = try optional(kit, "dense.swiglu", params.DenseSwiglu);
    if (gemv == null and swiglu == null) return null;
    return .{
        .gemv = gemv orelse return error.MissingKernel,
        .swiglu = swiglu orelse return error.MissingKernel,
        .edit = try optional(kit, "dense.edit", params.DenseEdit),
        .gemv_bf16 = try optional(kit, "dense.gemv_bf16", params.DenseGemvBf16),
        .gemm_wmma_128_f32 = try optional(kit, "dense.gemm_wmma_128_f32", params.DenseGemmWmmaF32),
        .gemm_wmma_64_f32 = try optional(kit, "dense.gemm_wmma_64_f32", params.DenseGemmWmmaF32),
        .fp8_gemv = try optional(kit, "fp8.gemv", params.Fp8Gemv),
        .fp8_gemv_bf16 = try optional(kit, "fp8.gemv_bf16", params.Fp8GemvBf16),
        .fp8_shared_swiglu = try optional(kit, "fp8.shared_swiglu", params.Fp8SharedSwiglu),
        .fp8_gemv_wmma_ks4 = try optional(kit, "fp8.gemv_wmma_ks4", params.Fp8Gemv),
        .fp8_gemv_wmma_ks8 = try optional(kit, "fp8.gemv_wmma_ks8", params.Fp8Gemv),
        .fp8_gemv_bf16_wmma_ks4 = try optional(kit, "fp8.gemv_bf16_wmma_ks4", params.Fp8GemvBf16),
        .fp8_gemv_bf16_wmma_ks8 = try optional(kit, "fp8.gemv_bf16_wmma_ks8", params.Fp8GemvBf16),
        .fp8_gemv_multi_wmma_ks8 = try optional(kit, "fp8.gemv_multi_wmma_ks8", params.Fp8Multi),
        .fp8_shared_swiglu_wmma_ks4 = try optional(kit, "fp8.shared_swiglu_wmma_ks4", params.Fp8SharedSwiglu),
        .fp8_shared_swiglu_wmma_ks8 = try optional(kit, "fp8.shared_swiglu_wmma_ks8", params.Fp8SharedSwiglu),
        .fp8_gemm_wmma_128_f32 = try optional(kit, "fp8.gemm_wmma_128_f32", params.Fp8GemmWmmaF32),
        .fp8_gemm_wmma_128_bf16 = try optional(kit, "fp8.gemm_wmma_128_bf16", params.Fp8GemmWmmaBf16),
        .fp8_gemm_wmma_64_f32 = try optional(kit, "fp8.gemm_wmma_64_f32", params.Fp8GemmWmmaF32),
        .fp8_gemm_wmma_64_bf16 = try optional(kit, "fp8.gemm_wmma_64_bf16", params.Fp8GemmWmmaBf16),
        .fp8_moe_q4_gateup = try optional(kit, "fp8.moe_q4_gateup", params.FitqMoe),
        .fp8_moe_q4_down = try optional(kit, "fp8.moe_q4_down", params.FitqMoe),
    };
}

/// fitq_moe.hip's kernels (EP=2 FITQ t3 routed experts): null when absent from the kit.
pub fn fitqExperts(kit: *const gpu.Kit) !?fitq_experts.Kernels {
    const p = params.FitqMoe;
    const rot_in = try optional(kit, "fitq.moe.rot_in", p) orelse return null;
    return .{
        .rot_quant_in = rot_in,
        .rot_quant_mid = try bind(kit, "fitq.moe.rot_mid", p),
        .decode_route = try bind(kit, "fitq.moe.dec_route", p),
        .prefill_route = try bind(kit, "fitq.moe.pre_route", p),
        .gateup_dec_ks4 = try bind(kit, "fitq.moe.gateup_dec_ks4", p),
        .down_dec = try bind(kit, "fitq.moe.down_dec", p),
        .gateup_pre = try bind(kit, "fitq.moe.gateup_pre", p),
        .down_pre = try bind(kit, "fitq.moe.down_pre", p),
        .combine = try bind(kit, "fitq.moe.combine", p),
    };
}

/// fitq_linear.hip's kernels (native FITQ t4 linears & plain8 head): null when absent from the kit.
pub fn fitqLinear(kit: *const gpu.Kit) !?fitq_linear.Kernels {
    const p = params;
    const rot128 = try optional(kit, "fitq.lin.rot_q_128", p.FitqRotQ) orelse return null;
    return .{
        .rot_q_128 = rot128,
        .rot_q_256 = try bind(kit, "fitq.lin.rot_q_256", p.FitqRotQ),
        .rmsnorm_rot_q_256 = try optional(kit, "fitq.lin.rmsnorm_rot_q_256", p.FitqRmsnormRotQ256),
        .rot_q_1024 = try bind(kit, "fitq.lin.rot_q_1024", p.FitqRotQ),
        .rot_q_1024_rope = try optional(kit, "fitq.lin.rot_q_1024_rope", p.FitqRotQRope),
        .attn_merge_rope_rot1024 = try optional(kit, "fitq.lin.attn_merge_rope_rot1024", p.FitqAttnRot1024),
        .rot_f32_1024 = try bind(kit, "fitq.lin.rot_f32_1024", p.FitqRotF32),
        .dec_t4_f32 = try bind(kit, "fitq.lin.dec_t4_f32", p.FitqLinDecT4F32),
        .dec_t4_bf16 = try bind(kit, "fitq.lin.dec_t4_bf16", p.FitqLinDecT4Bf16),
        .dec_t4_bf16_rope = try optional(kit, "fitq.lin.dec_t4_bf16_rope", p.FitqLinDecT4Bf16Rope),
        .woa_dec_t4_bf16 = try bind(kit, "fitq.lin.woa_dec_t4_bf16", p.FitqWoaDecT4Bf16),
        .pre_t4_f32 = try bind(kit, "fitq.lin.pre_t4_f32", p.FitqLinPreT4F32),
        .pre_t4_bf16 = try bind(kit, "fitq.lin.pre_t4_bf16", p.FitqLinPreT4Bf16),
        .woa_pre_t4_bf16 = try bind(kit, "fitq.lin.woa_pre_t4_bf16", p.FitqWoaDecT4Bf16),
        .pre_t4_128_f32 = try optional(kit, "fitq.lin.pre_t4_128_f32", p.FitqLinPreT4F32),
        .pre_t4_128_bf16 = try optional(kit, "fitq.lin.pre_t4_128_bf16", p.FitqLinPreT4Bf16),
        .woa_pre_t4_128_bf16 = try optional(kit, "fitq.lin.woa_pre_t4_128_bf16", p.FitqWoaDecT4Bf16),
        .head_plain8 = try bind(kit, "fitq.lin.head_plain8", p.FitqHeadPlain8),
    };
}

/// vision.hip's kernels (the tower, for text_image): null when the kit has none of them, an error when only some.
pub fn vision(kit: *const gpu.Kit) !?vit_hip.Kernels {
    const vp = vit_hip.params;
    const k: vit_hip.Kernels = .{
        .linear = try optional(kit, "vision.linear", vp.Linear) orelse return if (kit.find("vision.rms_norm", &.{}) == null) null else error.MissingKernel,
        .rms_norm = try optional(kit, "vision.rms_norm", vp.RmsNorm) orelse return error.MissingKernel,
        .attention = try optional(kit, "vision.attention", vp.Attention) orelse return error.MissingKernel,
        .rope = try optional(kit, "vision.rope", vp.Rope) orelse return error.MissingKernel,
        .add = try optional(kit, "vision.add", vp.Add) orelse return error.MissingKernel,
        .silu_mul = try optional(kit, "vision.silu_mul", vp.SiluMul) orelse return error.MissingKernel,
        .gelu = try optional(kit, "vision.gelu", vp.Gelu) orelse return error.MissingKernel,
        .unfold = try optional(kit, "vision.unfold", vp.Unfold) orelse return error.MissingKernel,
        .span = try optional(kit, "vision.span", vp.Span) orelse return error.MissingKernel,
    };
    return k;
}

/// Nanoseconds a tick of a `hz` clock in 32.32 fixed point (glue.clock's ns_q32), rounded to nearest.
pub fn nsPerTickQ32(hz: u64) u64 {
    return @intCast(((@as(u128, 1_000_000_000) << 32) + hz / 2) / hz);
}

/// The helpers; `wall_clock_hz` is the device's constant clock (caps), which glue.clock turns into nanoseconds.
pub fn ops(kit: *const gpu.Kit, wall_clock_hz: u64) !ops_mod.Ops {
    const p = params;
    return .{
        .pointwise = undefined,
        .movement = undefined,
        .family = undefined,
        .kit_owned = true,
        .to_f32 = try bind(kit, "glue.bf16_to_f32", p.Convert),
        .f16_to_f32 = try bind(kit, "glue.f16_to_f32", p.Convert),
        .add2_bf16 = try bind(kit, "glue.add2_bf16", p.Add2Bf16),
        .topk_i64 = try bind(kit, "aux.topk_i64", p.TopkI64),
        .topk_indices = try bind(kit, "aux.topk_indices", p.TopkIndices),
        .scatter = try bind(kit, "glue.scatter_rows", p.ScatterRows),
        .cand_fast = try bind(kit, "aux.cand_fast", p.CandFast),
        .iota_vis = try bind(kit, "aux.iota_vis", p.IotaVis),
        .l2_prefetch = try optional(kit, "glue.l2_prefetch", p.L2Prefetch), // the MALL prefetch (glue.hip)
        .block_max = try bind(kit, "aux.block_max", p.BlockMax),
        .pool_pick = try bind(kit, "aux.pool_pick", p.PoolPick),
        .apply_pool = try bind(kit, "aux.apply_pool", p.ApplyPool),
        .to_bf16 = null, // loaded by the CUDA set, never launched by the family
        .strided = try bind(kit, "glue.strided_copy", p.StridedCopy),
        .gather = try bind(kit, "glue.gather_rows", p.GatherRows),
        .copy16 = try bind(kit, "glue.copy_rows16", p.CopyRows16),
        .argmax_rows = try bind(kit, "glue.argmax_rows", p.ArgmaxRows),
        .head_argmax_local = try optional(kit, "glue.head_argmax_local", p.HeadLocal),
        .head_topk64_local = try optional(kit, "glue.head_topk64_local", p.HeadLocal),
        .gpu_clock = try optional(kit, "glue.clock", p.Clock), // profiles only
        .clock_ns_q32 = nsPerTickQ32(wall_clock_hz),
    };
}

pub fn exact(kit: *const gpu.Kit) !exact_mod.Exact {
    const p = params;
    return .{
        .module = undefined,
        .kit_owned = true,
        .k_rms_norm = try bind(kit, "aux.rms_norm", p.RmsNorm),
        .k_compress2 = try bind(kit, "aux.compress2", p.Compress2),
        .k_rope = try bind(kit, "aux.rope", p.Rope),
        .k_bf16_scale = try bind(kit, "aux.bf16_scale", p.Bf16Scale),
        .k_hc_mean4 = try bind(kit, "aux.hc_mean4", p.HcMean4),
    };
}

/// w-tri's kernels for the launches `which` names (TF_DS_AUX); the others stay null (Triton, or hipBLAS for the gates).
/// Each is the kit entry of its compiled shape (registry.json's spec: tri_aux.zig's constants).
pub fn aux(kit: *const gpu.Kit, which: tri_aux.Which) !tri_aux.Aux {
    const p = params;
    return .{
        .attn = if (which.attn) (try gpu.Kernel("aux.sparse_attn", p.AuxAttn).bind(kit, &aux_specs.attn)).f else null,
        .index = if (which.index) (try gpu.Kernel("aux.index_rows", p.AuxIndex).bind(kit, &aux_specs.index)).f else null,
        .index_pooled = if (which.index) try optionalSpec(kit, "aux.index_rows_pooled", p.AuxIndex, &aux_specs.index) else null,
        .index_dec = if (which.index) try optionalSpec(kit, "aux.index_dec", p.AuxIndexDec, &aux_specs.index) else null,
        .gather_tiles = if (which.index) try optionalSpec(kit, "aux.gather_tiles", p.AuxGatherTiles, &aux_specs.gather_tiles) else null,
        .hc_mix = if (which.hc) (try gpu.Kernel("aux.hc_mix_pf", p.AuxHcMix).bind(kit, &aux_specs.hc)).f else null,
        .hc_mix_dec = if (which.hc) try optionalSpec(kit, "aux.hc_mix_dec", p.AuxHcMix, &aux_specs.hc) else null,
        .hc_finish = if (which.hc) try optionalSpec(kit, "aux.hc_finish", p.AuxHcFinish, &aux_specs.hc) else null,
        .gate = if (which.gate) (try gpu.Kernel("aux.gate_logits", p.AuxGate).bind(kit, &aux_specs.gate)).f else null,
        .gate32 = if (which.idxw) (try gpu.Kernel("aux.gate_logits", p.AuxGate).bind(kit, &aux_specs.gate32)).f else null,
        .route = if (which.gate) try optional(kit, "aux.route", p.AuxRoute) else null,
        .rowmm_parts = if (which.gate) try optionalSpec(kit, "aux.rowmm_parts", p.AuxRowmmParts, &aux_specs.rowmm_w2) else null,
        .rowmm_parts_small = if (which.gate) try optionalSpec(kit, "aux.rowmm_parts", p.AuxRowmmParts, &aux_specs.rowmm_w4) else null,
        .rope = if (which.rope) (try gpu.Kernel("aux.rope_heads", p.AuxRopeHeads).bind(kit, &aux_specs.rope)).f else null,
        // a kit without it (an older one) drafts every stream greedily
        .markov_race = try optional(kit, "aux.markov_race", p.AuxMarkovRace),
    };
}

/// The aux kernels' registry specs.
const aux_specs = struct {
    const attn = [_]gpu.kit.SpecItem{ .{ .key = "heads", .value = tri_aux.attn_heads }, .{ .key = "hd", .value = tri_aux.attn_hd } };
    const index = [_]gpu.kit.SpecItem{ .{ .key = "heads", .value = tri_aux.index_heads }, .{ .key = "dim", .value = tri_aux.index_dim } };
    const gather_tiles = [_]gpu.kit.SpecItem{.{ .key = "bn", .value = tri_aux.gather_tiles_bn }};
    const hc = [_]gpu.kit.SpecItem{ .{ .key = "d", .value = tri_aux.hc_d }, .{ .key = "nb", .value = tri_aux.hc_nb } };
    const gate = [_]gpu.kit.SpecItem{ .{ .key = "d", .value = tri_aux.gate_d }, .{ .key = "bn", .value = tri_aux.gate_bn } };
    const gate32 = [_]gpu.kit.SpecItem{ .{ .key = "d", .value = tri_aux.gate_d }, .{ .key = "bn", .value = tri_aux.gate32_ne } };
    const rowmm_w2 = [_]gpu.kit.SpecItem{ .{ .key = "ewg", .value = tri_aux.rowmm_ewg }, .{ .key = "epw", .value = tri_aux.rowmm_epw_w2 } };
    const rowmm_w4 = [_]gpu.kit.SpecItem{ .{ .key = "ewg", .value = tri_aux.rowmm_ewg }, .{ .key = "epw", .value = tri_aux.rowmm_epw_w4 } };
    const rope = [_]gpu.kit.SpecItem{};
};

test "the aux kernels' specs are registry.json's" {
    const reg = @embedFile("dsv41_registry");
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const v = try std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), reg, .{});
    const want = [_]struct { []const u8, []const gpu.kit.SpecItem, i64 }{
        .{ "aux.sparse_attn", &aux_specs.attn, 256 },  .{ "aux.index_rows", &aux_specs.index, 256 },
        .{ "aux.index_rows_pooled", &aux_specs.index, 256 }, .{ "aux.index_dec", &aux_specs.index, 256 },
        .{ "aux.gather_tiles", &aux_specs.gather_tiles, tri_aux.gather_tiles_block },
        .{ "aux.hc_mix_pf", &aux_specs.hc, 256 },
        .{ "aux.hc_mix_dec", &aux_specs.hc, tri_aux.hc_dec_block }, .{ "aux.hc_finish", &aux_specs.hc, tri_aux.hc_finish_block },
        .{ "aux.gate_logits", &aux_specs.gate, 256 }, .{ "aux.gate_logits", &aux_specs.gate32, tri_aux.gate32_block },
        .{ "aux.route", &aux_specs.rope, tri_aux.route_block },
        .{ "aux.rowmm_parts", &aux_specs.rowmm_w2, tri_aux.rowmm_block_w2 },
        .{ "aux.rowmm_parts", &aux_specs.rowmm_w4, tri_aux.rowmm_block_w4 },
        .{ "aux.rope_heads", &aux_specs.rope, 256 },
        .{ "aux.markov_race", &aux_specs.rope, tri_aux.markov_race_block },
    };
    for (want) |w| {
        // exactly one entry of the id has this spec (aux.gate_logits has two builds), with the block the launch uses
        var found: usize = 0;
        for (v.object.get("sources").?.array.items) |src| for (src.object.get("kernels").?.array.items) |k| {
            if (!std.mem.eql(u8, k.object.get("id").?.string, w[0])) continue;
            const spec = k.object.get("spec");
            var same = (if (spec) |sp| sp.object.count() else 0) == w[1].len;
            for (w[1]) |item| {
                const got = if (spec) |sp| sp.object.get(item.key) else null;
                same = same and got != null and got.?.integer == item.value;
            }
            if (!same) continue;
            try std.testing.expectEqual(w[2], k.object.get("block").?.array.items[0].integer);
            found += 1;
        };
        try std.testing.expectEqual(@as(usize, 1), found);
    }
}

test "a 99.81 MHz wall clock is 10.019 ns a tick in 32.32" {
    const q = nsPerTickQ32(99_810_000);
    // 1e9 / 99.81e6 = 10.01903617...
    try std.testing.expectEqual(@as(u64, 10), q >> 32);
    // rounded to nearest: within half a unit of 2^-32 ns (1.2e-11 relative)
    try std.testing.expectApproxEqRel(@as(f64, 1e9 / 99.81e6), @as(f64, @floatFromInt(q)) / 4294967296.0, 2e-11);
    // 100 MHz is exactly 10 ns
    try std.testing.expectEqual(@as(u64, 10) << 32, nsPerTickQ32(100_000_000));
}

/// The launches the packing tests saw, in order (a fake runtime accepts each one after launch.before records it).
const seen = struct {
    const Launch = struct { handle: usize, count: usize, offsets: [32]u16, sizes: [32]u16 };
    var launches: [16]Launch = undefined;
    var n: usize = 0;
};

fn record(f: gpu.Function, _: gpu.Config, args: *const gpu.Args) gpu.Error!void {
    const l = &seen.launches[seen.n];
    seen.n += 1;
    l.handle = @intFromPtr(f.handle);
    l.count = args.count;
    @memcpy(l.offsets[0..args.count], args.offsets[0..args.count]);
    @memcpy(l.sizes[0..args.count], args.sizes[0..args.count]);
}

fn accept(_: gpu.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: gpu.abi.Stream, _: gpu.abi.Params, _: gpu.abi.Params) callconv(.c) gpu.abi.Result {
    return 0;
}

/// Launch `i` of the last call was `f`, packed exactly as `P` declares.
fn expectLaunch(i: usize, comptime P: type, f: gpu.Function) !void {
    const t = comptime gpu.kernelTable.table(P);
    const l = seen.launches[i];
    try std.testing.expectEqual(@intFromPtr(f.handle), l.handle);
    try std.testing.expectEqual(t.len, l.count);
    for (t, 0..) |q, j| {
        try std.testing.expectEqual(q.offset, l.offsets[j]);
        try std.testing.expectEqual(q.size, l.sizes[j]);
    }
}

/// One launcher call, which must have made exactly the launches `want` lists (function, parameter list) in order (the
/// call is evaluated as the argument, before this runs; the record starts empty for the next one).
fn expectPacked(launched: anytype, want: anytype) !void {
    defer seen.n = 0;
    try launched;
    try std.testing.expectEqual(want.len, seen.n);
    inline for (want, 0..) |w, i| try expectLaunch(i, w[1], w[0]);
}

var fake_driver: gpu.Driver = undefined;

/// A launcher's result without its value (hcMixPf returns the streams it posted).
fn dropValue(r: anytype) !void {
    _ = try r;
}

/// A function handle the fake runtime launches (distinct per call).
fn fake(next: *usize) gpu.Function {
    next.* += 0x10;
    return .{ .d = &fake_driver, .handle = @ptrFromInt(next.*) };
}

test "every launcher packs exactly the parameter list its kernel is bound with" {
    const saved = gpu.launch.before;
    defer gpu.launch.before = saved;
    gpu.launch.before = record;
    fake_driver.api.hipModuleLaunchKernel = accept;
    var n: usize = 0x1000;
    const o: ops_mod.Ops = .{
        .pointwise = undefined, .movement = undefined, .family = undefined, .kit_owned = true,
        .to_f32 = fake(&n), .f16_to_f32 = fake(&n), .add2_bf16 = fake(&n), .topk_i64 = fake(&n), .topk_indices = fake(&n),
        .scatter = fake(&n), .cand_fast = fake(&n), .iota_vis = fake(&n), .l2_prefetch = fake(&n), .block_max = fake(&n),
        .pool_pick = fake(&n), .apply_pool = fake(&n), .to_bf16 = null, .strided = fake(&n), .gather = fake(&n),
        .copy16 = fake(&n), .argmax_rows = fake(&n), .head_argmax_local = fake(&n), .head_topk64_local = fake(&n), .gpu_clock = fake(&n), .clock_ns_q32 = 1,
    };
    const x: exact_mod.Exact = .{
        .module = undefined, .kit_owned = true, .k_rms_norm = fake(&n), .k_compress2 = fake(&n), .k_rope = fake(&n),
        .k_bf16_scale = fake(&n), .k_hc_mean4 = fake(&n),
    };
    const s: gpu.Stream = .{ .d = &fake_driver, .handle = @ptrFromInt(0x20) };
    const p = params;
    try expectPacked(o.toF32(s, 16, 32, 100), .{.{ o.to_f32, p.Convert }});
    try expectPacked(o.f16ToF32(s, 16, 32, 100), .{.{ o.f16_to_f32, p.Convert }});
    try expectPacked(o.add2Bf16(s, 16, 32, 48, 100), .{.{ o.add2_bf16, p.Add2Bf16 }});
    try expectPacked(o.topkI64(s, 16, 4096, 2, 4096, 512, 32), .{.{ o.topk_i64, p.TopkI64 }});
    try expectPacked(o.topkIndices(s, 16, 4096, 2, 4096, 2048, 32, 48), .{.{ o.topk_indices, p.TopkIndices }});
    try expectPacked(o.scatterRows(s, 16, 1024, 32, 48, 1024, 1024, 4), .{.{ o.scatter, p.ScatterRows }});
    try expectPacked(o.candFast(s, 16, 4096, 32, 128, 32, 48, 64, 2), .{.{ o.cand_fast, p.CandFast }});
    try expectPacked(o.iotaVis(s, 16, 32, 64, 2), .{.{ o.iota_vis, p.IotaVis }});
    try expectPacked(o.blockMax(s, 16, 4096, 4096, 128, 32, 48, 64, 2), .{.{ o.block_max, p.BlockMax }});
    try expectPacked(o.poolPick(s, 16, 64, 32, 32, 8, 48, 64, 80, 2), .{.{ o.pool_pick, p.PoolPick }});
    try expectPacked(o.applyPool(s, 16, 4096, 4096, 128, 32, 64, 2), .{.{ o.apply_pool, p.ApplyPool }});
    try expectPacked(o.copyRows(s, 16, 1024, 32, 2048, 1024, 4), .{.{ o.copy16, p.CopyRows16 }});
    try expectPacked(o.copyRows(s, 16, 1000, 32, 2000, 1000, 4), .{.{ o.strided, p.StridedCopy }});
    try expectPacked(o.argmaxRows(s, 16, 129280, 129280, 2, 32), .{.{ o.argmax_rows, p.ArgmaxRows }});
    try expectPacked(o.headArgmaxLocal(s, 16, 64640, 64640, 0, 2, 32), .{.{ o.head_argmax_local.?, p.HeadLocal }});
    try expectPacked(o.headTopk64Local(s, 16, 64640, 64640, 64640, 4, 32), .{.{ o.head_topk64_local.?, p.HeadLocal }});
    try expectPacked(o.gpuClock(s, 16, 7, true, 512), .{.{ o.gpu_clock.?, p.Clock }});
    var pf_arg: ops_mod.Prefetch = .{};
    pf_arg.ptr[0] = 0x1000;
    pf_arg.bytes[0] = 4096;
    pf_arg.n = 1;
    try expectPacked(o.l2Prefetch(s, pf_arg), .{.{ o.l2_prefetch.?, p.L2Prefetch }});
    try expectPacked(o.gatherRows(s, 16, 100, 32, 48, 512, 4, 64), .{.{ o.gather, p.GatherRows }});
    try expectPacked(x.rmsNorm(s, 16, 5120, 32, 48, 5120, 4, 5120, 1e-6), .{.{ x.k_rms_norm, p.RmsNorm }});
    try expectPacked(x.compress2(s, 16, 32, 48, 4, 512), .{.{ x.k_compress2, p.Compress2 }});
    try expectPacked(x.rope(s, 16, 576, 512, 32, 48, 64, 4, 32, false), .{.{ x.k_rope, p.Rope }});
    try expectPacked(x.bf16Scale(s, 16, 32, 128, 0.0156), .{.{ x.k_bf16_scale, p.Bf16Scale }});
    try expectPacked(x.hcMean4(s, 16, 32, 5120, 4, 5120), .{.{ x.k_hc_mean4, p.HcMean4 }});

    // w-tri's kernels for Triton launches, through the Triton wrappers that hand them over (prompt-chunk shapes)
    const ax: tri_aux.Aux = .{ .attn = fake(&n), .index = fake(&n), .index_pooled = fake(&n), .index_dec = fake(&n), .gather_tiles = fake(&n), .hc_mix = fake(&n), .hc_mix_dec = fake(&n), .hc_finish = fake(&n), .gate = fake(&n), .gate32 = fake(&n), .route = fake(&n), .rowmm_parts = fake(&n), .rowmm_parts_small = fake(&n), .rope = fake(&n), .markov_race = fake(&n) };
    const t: @import("tri.zig").Tri = .{ .stream = s, .aux = &ax };
    const attn = @import("tri_attn.zig");
    try expectPacked(attn.sparseAttn(t, .{ .q = 16, .out = 32, .rows = 2048, .h = 32, .hd = 512, .sink = 48, .wsrc = 64, .wsrc_rows = 2048, .wlo = 80, .ring = false, .comp = .{ .fp4 = .{ .codes = 96, .scales = 112 } }, .idx = 128, .n_idx = 512, .pos = 144, .scale = 0.044194173, .window = 128 }), .{.{ ax.attn.?, p.AuxAttn }});
    try expectPacked(@import("tri_index.zig").indexScore(t, 16, .{ .fp4 = .{ .codes = 32, .scales = 48 } }, 64, 80, 8192, 96, null, true, 112, false, 2048, 32, 128), .{.{ ax.index.?, p.AuxIndex }});
    try expectPacked(dropValue(@import("tri_index.zig").indexScorePooled(t, 16, .{ .fp4 = .{ .codes = 32, .scales = 48 } }, 64, 80, 32768, 96, 112, 4096, 8, 256, 32, 128)), .{.{ ax.index_pooled.?, p.AuxIndex }});
    try expectPacked(@import("tri_index.zig").indexScore(t, 16, .{ .fp4 = .{ .codes = 32, .scales = 48 } }, 64, 80, 8192, 96, 128, false, null, false, 4, 32, 128), .{.{ ax.index_dec.?, p.AuxIndexDec }});
    try expectPacked(@import("tri_index.zig").indexKeys(t, 16, .{ .fp4 = .{ .codes = 32, .scales = 48 } }, 64, 80, 8192, 128, .{ .mask = 144, .stride = 64 }, 128, 112, 512, 96, 4, 32, 128), .{.{ ax.index_dec.?, p.AuxIndexDec }});
    try expectPacked(@import("tri_index.zig").indexKeysCand(t, 16, .{ .fp4 = .{ .codes = 32, .scales = 48 } }, 64, 80, 65536, 144, 64, 64, 128, 128, 96, 4, 32, 128), .{.{ ax.index_dec.?, p.AuxIndexDec }});
    try expectPacked(dropValue(@import("tri_hc.zig").hcMixPf(t, 16, 32, 48, .{ .gathered = 64, .world = 2, .h_out = 80 }, 96, 112, 2048, 5120)), .{.{ ax.hc_mix.?, p.AuxHcMix }});
    try expectPacked(dropValue(@import("tri_hc.zig").hcPrePf(t, 16, 32, 48, 64, 80, 96, 1e-20, 1e-6, 20, 112, 128, 144, 160, 176, .{ .gathered = 192, .world = 2, .h_out = 208 }, 1024, 5120)), .{ .{ ax.hc_mix.?, p.AuxHcMix }, .{ ax.hc_finish.?, p.AuxHcFinish } });
    const norm = @import("tri_norm.zig");
    try expectPacked(dropValue(norm.gateLogits(t, 16, 32, 48, 2048, 5120, 384)), .{.{ ax.gate.?, p.AuxGate }});
    try expectPacked(dropValue(norm.gateLogits(t, 16, 32, 48, 2048, 5120, 32)), .{.{ ax.gate32.?, p.AuxGate }});
    try expectPacked(norm.route(t, 16, 20, 32, 6, 1.5, 384, 48, 64, 6, 384, 7), .{.{ ax.route.?, p.AuxRoute }});
    try expectPacked(dropValue(norm.rowmmGate(t, 16, 5120, 32, 48, 6, 5120, 384)), .{.{ ax.rowmm_parts.?, p.AuxRowmmParts }});
    try expectPacked(dropValue(norm.rowmmGate(t, 16, 5120, 32, 48, 5, 5120, 128)), .{.{ ax.rowmm_parts_small.?, p.AuxRowmmParts }});
    try expectPacked(@import("tri_index.zig").gatherTiles(t, 16, 65536, 32, 48, 64, 65536, 512), .{.{ ax.gather_tiles.?, p.AuxGatherTiles }});
    try expectPacked(norm.ropeHeads(t, 16, 32, 48, 64, 64, false, 2048, 32, 512), .{.{ ax.rope.?, p.AuxRopeHeads }});
    const mk = @import("tri_markov.zig");
    try expectPacked(mk.race(t, ax.markov_race.?, .{ .lg = 16, .tok = 32, .slot = 48, .cache = 64, .stage = 80, .keys = 96, .send = 112, .l_row = 5 * 64640, .t_stride = 6, .c_row = 64640, .s_row = 64640, .n_rows = 4, .n_cols = 64640, .id0 = 64640, .step = 2 }), .{.{ ax.markov_race.?, p.AuxMarkovRace }});

    // dense.hip, on dense/FP8 shapes
    const dk: dense_mod.Kernels = .{
        .gemv = fake(&n), .swiglu = fake(&n), .edit = fake(&n), .gemv_bf16 = fake(&n),
        .gemm_wmma_128_f32 = fake(&n), .gemm_wmma_64_f32 = fake(&n),
        .fp8_gemv = fake(&n), .fp8_gemv_bf16 = fake(&n), .fp8_shared_swiglu = fake(&n),
        .fp8_gemv_wmma_ks4 = fake(&n), .fp8_gemv_wmma_ks8 = fake(&n),
        .fp8_gemv_bf16_wmma_ks4 = fake(&n), .fp8_gemv_bf16_wmma_ks8 = fake(&n), .fp8_gemv_multi_wmma_ks8 = fake(&n),
        .fp8_shared_swiglu_wmma_ks4 = fake(&n), .fp8_shared_swiglu_wmma_ks8 = fake(&n),
        .fp8_gemm_wmma_128_f32 = fake(&n), .fp8_gemm_wmma_128_bf16 = fake(&n),
        .fp8_gemm_wmma_64_f32 = fake(&n), .fp8_gemm_wmma_64_bf16 = fake(&n),
        .fp8_moe_q4_gateup = fake(&n), .fp8_moe_q4_down = fake(&n),
    };
    const dl: @import("weights.zig").Linear = .{ .k = 4096, .n = 5120, .dense = 0x10000 };
    const dl_sh: @import("weights.zig").Linear = .{ .k = 5120, .n = 1152, .dense = 0x30000 };
    try expectPacked(dense_mod.gemv(&dk, s, dl, 0x1000, 4096, 0x2000, 5120, 6, true), .{.{ dk.gemv, p.DenseGemv }});
    try expectPacked(dense_mod.gemvBf16(&dk, s, dl, 0x1000, 4096, 0x2000, 5120, 6), .{.{ dk.gemv_bf16.?, p.DenseGemvBf16 }});
    const fake_blas: @import("blas.zig").Blas = undefined;
    try expectPacked(dense_mod.gemm(&dk, s, &fake_blas, dl, 0x1000, 4096, 0x2000, 5120, 256, false), .{.{ dk.gemm_wmma_128_f32.?, p.DenseGemmWmmaF32 }});
    try expectPacked(dense_mod.gemm(&dk, s, &fake_blas, dl_sh, 0x1000, 5120, 0x2000, 1152, 256, true), .{.{ dk.gemm_wmma_64_f32.?, p.DenseGemmWmmaF32 }});
    // fp8.hip native FP8 E4M3fn + UE8M0 dispatch through dense.zig (WMMA ks4/ks8 for all aligned rows + scalar fallback when x%16!=0)
    const fp8_lg: @import("weights.zig").Linear = .{ .k = 3072, .n = 12800, .dense = 0x80000, .fp8_scales = 0x88000 };
    const fp8_sh: @import("weights.zig").Linear = .{ .k = 5120, .n = 1152, .dense = 0x90000, .fp8_scales = 0x98000 };
    const fp8_w2: @import("weights.zig").Linear = .{ .k = 1152, .n = 5120, .dense = 0xa0000, .fp8_scales = 0xa8000 };
    try expectPacked(dense_mod.gemv(&dk, s, fp8_w2, 0x1008, 1152, 0x2000, 5120, 1, true), .{.{ dk.fp8_gemv.?, p.Fp8Gemv }});
    try expectPacked(dense_mod.gemvBf16(&dk, s, fp8_sh, 0x1008, 5120, 0x2000, 1152, 1), .{.{ dk.fp8_gemv_bf16.?, p.Fp8GemvBf16 }});
    try expectPacked(dense_mod.sharedSwiglu(&dk, s, fp8_sh, fp8_sh, 0x1008, 5120, 0x2000, 1152, 1, 10.0), .{.{ dk.fp8_shared_swiglu.?, p.Fp8SharedSwiglu }});
    try expectPacked(dense_mod.gemv(&dk, s, fp8_lg, 0x1000, 3072, 0x2000, 12800, 1, true), .{.{ dk.fp8_gemv_wmma_ks8.?, p.Fp8Gemv }});
    try expectPacked(dense_mod.gemv(&dk, s, fp8_w2, 0x1000, 1152, 0x2000, 5120, 4, true), .{.{ dk.fp8_gemv_wmma_ks4.?, p.Fp8Gemv }});
    try expectPacked(dense_mod.gemvBf16(&dk, s, fp8_sh, 0x1000, 5120, 0x2000, 1152, 1), .{.{ dk.fp8_gemv_bf16_wmma_ks8.?, p.Fp8GemvBf16 }});
    try expectPacked(dense_mod.gemvMulti(&dk, s, &.{ fp8_sh, fp8_sh }, &.{ 0x1000, 0x1000 }, &.{ 5120, 5120 }, &.{ 0x2000, 0x3000 }, &.{ 1152, 1152 }, &.{ true, false }, 4), .{.{ dk.fp8_gemv_multi_wmma_ks8.?, p.Fp8Multi }});
    try expectPacked(dense_mod.gemvBf16(&dk, s, fp8_w2, 0x1000, 1152, 0x2000, 5120, 4), .{.{ dk.fp8_gemv_bf16_wmma_ks4.?, p.Fp8GemvBf16 }});
    try expectPacked(dense_mod.sharedSwiglu(&dk, s, fp8_sh, fp8_sh, 0x1000, 5120, 0x2000, 1152, 1, 10.0), .{.{ dk.fp8_shared_swiglu_wmma_ks8.?, p.Fp8SharedSwiglu }});
    try expectPacked(dense_mod.sharedSwiglu(&dk, s, fp8_w2, fp8_w2, 0x1000, 1152, 0x2000, 5120, 4, 10.0), .{.{ dk.fp8_shared_swiglu_wmma_ks4.?, p.Fp8SharedSwiglu }});
    try expectPacked(dense_mod.gemmOut(&dk, s, &fake_blas, fp8_lg, 0x1000, 3072, 0x2000, 12800, 256, false, false), .{.{ dk.fp8_gemm_wmma_128_f32.?, p.Fp8GemmWmmaF32 }});
    try expectPacked(dense_mod.gemmOut(&dk, s, &fake_blas, fp8_lg, 0x1000, 3072, 0x2000, 12800, 256, false, true), .{.{ dk.fp8_gemm_wmma_128_bf16.?, p.Fp8GemmWmmaBf16 }});
    try expectPacked(dense_mod.gemmOut(&dk, s, &fake_blas, fp8_sh, 0x1000, 5120, 0x2000, 1152, 64, true, false), .{.{ dk.fp8_gemm_wmma_64_f32.?, p.Fp8GemmWmmaF32 }});
    try expectPacked(dense_mod.gemmOut(&dk, s, &fake_blas, fp8_sh, 0x1000, 5120, 0x2000, 1152, 64, false, true), .{.{ dk.fp8_gemm_wmma_64_bf16.?, p.Fp8GemmWmmaBf16 }});
    try expectPacked(dense_mod.swiglu(&dk, s, 0x1000, 0x2000, 1152, 0x3000, 1152, 6, 1152, 10.0), .{.{ dk.swiglu, p.DenseSwiglu }});
    // fitq_moe.hip, on EP=2 DeepSeek-V4.1 shapes (decode and prefill paths)
    const fk: fitq_experts.Kernels = .{
        .rot_quant_in = fake(&n), .rot_quant_mid = fake(&n), .decode_route = fake(&n), .prefill_route = fake(&n),
        .gateup_dec_ks4 = fake(&n), .down_dec = fake(&n), .gateup_pre = fake(&n),
        .down_pre = fake(&n), .combine = fake(&n),
    };
    const fex: @import("weights.zig").FitqExperts = .{
        .gu_streams = 0x100000, .gu_s_row = 0x110000, .gu_out_signs = 0x120000, .gu_sign_in = 0x130000,
        .down_streams = 0x140000, .down_s_row = 0x150000, .down_out_signs = 0x160000, .down_sign_in = 0x170000,
        .expert_lo = 0, .e_local = 192, .d = 5120, .inter = 2304, .unit_gu = 0.0209, .unit_down = 0.0209, .c_shift = -1.64453125,
    };
    const fsc: fitq_experts.Scratch = .{
        .cap = 128, .top_k = 6, .e_local = 192, .act_i8 = 0x200000, .act_scale = 0x210000, .act_sum = 0x220000,
        .mid = 0x230000, .down_out = 0x240000, .rows_token = 0x250000, .rows_expert = 0x260000, .slot_to_pos = 0x270000,
        .groups = 0x280000, .bounds = 0x290000, .counters = 0x2a0000,
    };
    const F = p.FitqMoe;
    try expectPacked(fitq_experts.decode(&fk, s, fex, fsc, 0x1000, 5120, 0x2000, 0x3000, 7, 0x4000, 5120, 4, 6, 10.0), .{
        .{ fk.rot_quant_in, F }, .{ fk.decode_route, F }, .{ fk.gateup_dec_ks4, F }, .{ fk.rot_quant_mid, F }, .{ fk.down_dec, F }, .{ fk.combine, F },
    });
    try expectPacked(fitq_experts.prompt(&fk, s, fex, fsc, 0x1000, 5120, 0x2000, 0x3000, 7, 0x4000, 5120, 64, 6, 10.0), .{
        .{ fk.rot_quant_in, F }, .{ fk.prefill_route, F }, .{ fk.gateup_pre, F }, .{ fk.rot_quant_mid, F }, .{ fk.down_pre, F }, .{ fk.combine, F },
    });
    // Pure TP=2 MoE shape (e_local=384, inter=1152)
    var fex_tp2 = fex;
    fex_tp2.e_local = 384;
    fex_tp2.inter = 1152;
    var fsc_tp2 = fsc;
    fsc_tp2.e_local = 384;
    try expectPacked(fitq_experts.decode(&fk, s, fex_tp2, fsc_tp2, 0x1000, 5120, 0x2000, 0x3000, 7, 0x4000, 5120, 4, 6, 10.0), .{
        .{ fk.rot_quant_in, F }, .{ fk.decode_route, F }, .{ fk.gateup_dec_ks4, F }, .{ fk.rot_quant_mid, F }, .{ fk.down_dec, F }, .{ fk.combine, F },
    });
    // Native Q4_0 grouped MoE (DSpark TP=2 shape: e_local=128, inter=1152, top_k=3)
    const q4_ex: weights.Fp8Experts = .{
        .gu_data = 0x180000, .gu_scales = 0x190000, .down_data = 0x1a0000, .down_scales = 0x1b0000,
        .expert_lo = 0, .e_local = 128, .d = 5120, .inter = 1152, .is_q4 = true,
    };
    try expectPacked(fitq_experts.decodeFp8(&dk, &fk, s, q4_ex, fsc, 0x1000, 5120, 0x2000, 0x3000, 4, 0x4000, 5120, 5, 3, 10.0), .{
        .{ fk.decode_route, F }, .{ dk.fp8_moe_q4_gateup.?, F }, .{ dk.fp8_moe_q4_down.?, F }, .{ fk.combine, F },
    });
    // fitq_linear.hip: native FITQ t4 (wo_b, wq_b, wo_a) + plain8 head
    const flk: fitq_linear.Kernels = .{
        .rot_q_128 = fake(&n), .rot_q_256 = fake(&n), .rmsnorm_rot_q_256 = fake(&n),
        .rot_q_1024 = fake(&n), .rot_q_1024_rope = fake(&n), .attn_merge_rope_rot1024 = fake(&n), .rot_f32_1024 = fake(&n),
        .dec_t4_f32 = fake(&n), .dec_t4_bf16 = fake(&n), .dec_t4_bf16_rope = fake(&n), .woa_dec_t4_bf16 = fake(&n),
        .pre_t4_f32 = fake(&n), .pre_t4_bf16 = fake(&n), .woa_pre_t4_bf16 = fake(&n),
        .pre_t4_128_f32 = fake(&n), .pre_t4_128_bf16 = fake(&n), .woa_pre_t4_128_bf16 = fake(&n),
        .head_plain8 = fake(&n),
    };
    const flsc: fitq_linear.Scratch = .{ .cap = 128, .x_rot_cap = 64, .act_i8 = 0x300000, .act_scale = 0x310000, .act_sum = 0x320000, .x_rot = 0x330000 };
    const fl_wob: weights.Linear = .{ .k = 4096, .n = 5120, .fitq = .{ .kind = .t4, .streams = 0x1000, .s_row = 0x2000, .out_signs = 0x3000, .sign_in = 0x4000, .rot_in = 128, .rot_out = 128, .unit = 0.12, .c_shift = 28.5, .stream_bytes = 10485760 } };
    const fl_wqb: weights.Linear = .{ .k = 1280, .n = 16384, .fitq = .{ .kind = .t4, .streams = 0x1000, .s_row = 0x2000, .out_signs = 0x3000, .sign_in = 0x4000, .rot_in = 256, .rot_out = 128, .unit = 0.12, .c_shift = 28.5, .stream_bytes = 10485760 } };
    const fl_woa_one: weights.Linear = .{ .k = 4096, .n = 1024, .fitq = .{ .kind = .t4, .streams = 0x1000, .s_row = 0x2000, .out_signs = 0x3000, .sign_in = 0x4000, .rot_in = 1024, .rot_out = 128, .unit = 0.12, .c_shift = 28.5, .stream_bytes = 2097152 } };
    const fl_woa = [_]weights.Linear{ fl_woa_one, fl_woa_one, fl_woa_one, fl_woa_one };
    const fl_head: weights.Linear = .{ .k = 5120, .n = 64640, .fitq = .{ .kind = .plain8, .streams = 0x1000, .s_row = 0x2000, .out_signs = 0, .sign_in = 0x4000, .rot_in = 1024, .rot_out = 1, .unit = 1.0, .c_shift = 0.0, .stream_bytes = 330956800 } };
    try expectPacked(fitq_linear.linear(&flk, s, fl_wob, flsc, 0x1000, 4096, 0x2000, 5120, 4, false, false), .{ .{ flk.rot_q_128, p.FitqRotQ }, .{ flk.dec_t4_f32, p.FitqLinDecT4F32 } });
    try expectPacked(fitq_linear.linear(&flk, s, fl_wqb, flsc, 0x1000, 1280, 0x2000, 16384, 4, true, false), .{ .{ flk.rot_q_256, p.FitqRotQ }, .{ flk.dec_t4_bf16, p.FitqLinDecT4Bf16 } });
    try expectPacked(fitq_linear.rmsnormRot256(&flk, s, fl_wqb, flsc, 0x1000, 1280, 0x2000, 0x3000, 1280, 1e-6, 4), .{.{ flk.rmsnorm_rot_q_256.?, p.FitqRmsnormRotQ256 }});
    try expectPacked(fitq_linear.linearPreRotated(&flk, s, fl_wqb, flsc, 0x2000, 16384, 4, true, false), .{.{ flk.dec_t4_bf16, p.FitqLinDecT4Bf16 }});
    try expectPacked(fitq_linear.linearPreRotatedRope(&flk, s, fl_wqb, flsc, 0x2000, 16384, 0x3000, 0x4000, 0x5000, 64, 4), .{.{ flk.dec_t4_bf16_rope.?, p.FitqLinDecT4Bf16Rope }});
    try expectPacked(fitq_linear.woa(&flk, s, &fl_woa, flsc, 0x1000, 16384, 0x2000, 4096, 4), .{ .{ flk.rot_q_1024, p.FitqRotQ }, .{ flk.woa_dec_t4_bf16, p.FitqWoaDecT4Bf16 } });
    try expectPacked(fitq_linear.woaInvRope(&flk, s, &fl_woa, flsc, 0x1000, 16384, 0x3000, 0x4000, 0x5000, 64, 0x2000, 4096, 64), .{ .{ flk.rot_q_1024_rope.?, p.FitqRotQRope }, .{ flk.woa_pre_t4_bf16, p.FitqWoaDecT4Bf16 } });
    try expectPacked(fitq_linear.woaFromAttnParts(&flk, s, &fl_woa, flsc, 0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000, 0x7000, 8, 64, 0x8000, 4096, 4), .{ .{ flk.attn_merge_rope_rot1024.?, p.FitqAttnRot1024 }, .{ flk.woa_dec_t4_bf16, p.FitqWoaDecT4Bf16 } });
    try expectPacked(fitq_linear.linear(&flk, s, fl_wob, flsc, 0x1000, 4096, 0x2000, 5120, 64, false, false), .{ .{ flk.rot_q_128, p.FitqRotQ }, .{ flk.pre_t4_f32, p.FitqLinPreT4F32 } });
    try expectPacked(fitq_linear.linear(&flk, s, fl_wqb, flsc, 0x1000, 1280, 0x2000, 16384, 64, true, false), .{ .{ flk.rot_q_256, p.FitqRotQ }, .{ flk.pre_t4_bf16, p.FitqLinPreT4Bf16 } });
    try expectPacked(fitq_linear.woa(&flk, s, &fl_woa, flsc, 0x1000, 16384, 0x2000, 4096, 64), .{ .{ flk.rot_q_1024, p.FitqRotQ }, .{ flk.woa_pre_t4_bf16, p.FitqWoaDecT4Bf16 } });
    try expectPacked(fitq_linear.linear(&flk, s, fl_wob, flsc, 0x1000, 4096, 0x2000, 5120, 128, false, false), .{ .{ flk.rot_q_128, p.FitqRotQ }, .{ flk.pre_t4_128_f32.?, p.FitqLinPreT4F32 } });
    try expectPacked(fitq_linear.linear(&flk, s, fl_wqb, flsc, 0x1000, 1280, 0x2000, 16384, 128, true, false), .{ .{ flk.rot_q_256, p.FitqRotQ }, .{ flk.pre_t4_128_bf16.?, p.FitqLinPreT4Bf16 } });
    try expectPacked(fitq_linear.woa(&flk, s, &fl_woa, flsc, 0x1000, 16384, 0x2000, 4096, 128), .{ .{ flk.rot_q_1024, p.FitqRotQ }, .{ flk.woa_pre_t4_128_bf16.?, p.FitqWoaDecT4Bf16 } });
    try expectPacked(fitq_linear.linear(&flk, s, fl_head, flsc, 0x1000, 5120, 0x2000, 64640, 4, false, false), .{ .{ flk.rot_f32_1024, p.FitqRotF32 }, .{ flk.head_plain8, p.FitqHeadPlain8 } });
    // the edit (edit.zig) of a block's wo_b output in place, and of its shared down's added to the MoE sum
    try expectPacked(dense_mod.edit(&dk, s, .{ .r = 0x1000, .g = 0x2000, .alpha = 6.0 }, 0x3000, 5120, 0x3000, 5120, 5120, 6, false), .{.{ dk.edit.?, p.DenseEdit }});
    try expectPacked(dense_mod.edit(&dk, s, .{ .r = 0x1000, .g = 0x2000, .alpha = 6.0 }, 0x3000, 5120, 0x4000, 5120, 5120, 6, true), .{.{ dk.edit.?, p.DenseEdit }});

    // vision.hip, on a 1920x1080 picture's shapes (8418 patches, 968 cells) through vit_hip.zig's launchers
    const vk: vit_hip.Kernels = .{ .linear = fake(&n), .rms_norm = fake(&n), .attention = fake(&n), .rope = fake(&n), .add = fake(&n), .silu_mul = fake(&n), .gelu = fake(&n), .unfold = fake(&n), .span = fake(&n) };
    const vp = vit_hip.params;
    try expectPacked(vit_hip.linear(&vk, s, 0x1000, 0x2000, 0x3000, 0x4000, 8418, 3072, 1024), .{.{ vk.linear, vp.Linear }});
    try expectPacked(vit_hip.rmsNorm(&vk, s, 0x1000, 0x2000, 0x3000, 8418), .{.{ vk.rms_norm, vp.RmsNorm }});
    try expectPacked(vit_hip.add(&vk, s, 0x1000, 0x2000, 8418 * 1024), .{.{ vk.add, vp.Add }});
    try expectPacked(vit_hip.rope(&vk, s, 0x1000, 0x2000, 0x3000, 8418), .{.{ vk.rope, vp.Rope }});
    try expectPacked(vit_hip.attention(&vk, s, 0x1000, 0x2000, 8418), .{.{ vk.attention, vp.Attention }});
    try expectPacked(vit_hip.siluMul(&vk, s, 0x1000, 0x2000, 8418), .{.{ vk.silu_mul, vp.SiluMul }});
    try expectPacked(vit_hip.gelu(&vk, s, 0x1000, 968 * 5120), .{.{ vk.gelu, vp.Gelu }});
    try expectPacked(vit_hip.unfold(&vk, s, 0x1000, 0x2000, .{ .best_h = 1078, .best_w = 1918, .n_vit_h = 77, .n_vit_w = 137, .n_llm_h = 26, .n_llm_w = 46 }), .{.{ vk.unfold, vp.Unfold }});
    try expectPacked(vit_hip.span(&vk, s, 0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 44, 22), .{.{ vk.span, vp.Span }});
}
