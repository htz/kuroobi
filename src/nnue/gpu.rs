//! The stacked-read-out model's training step on the GPU.

use std::sync::mpsc;

use wgpu::util::DeviceExt;

use super::*;
use crate::trainer::{Example, SymPlan};

/// Where the kernels find things, from a network's widths.
trait Layout: Dims {
    /// Per-example record the forward/backward kernel writes, in f32 slots.
    const R_DRAW: usize = 0;
    const R_DPA: usize = Self::R_DRAW + Self::ACC / 2;
    /// `xin` followed by the mobility input, so L1's inputs are contiguous.
    const R_XIN: usize = Self::R_DPA + Self::PA / 2;
    /// From here on every slot starts on a vec4, which `K_DENSE_FB` reads and writes in.
    const R_A1: usize = (Self::R_XIN + Self::L1_IN).div_ceil(4) * 4;
    const R_V2: usize = Self::R_A1 + Self::L1 * 2;
    const R_DL1: usize = Self::R_V2 + Self::L2;
    const R_DL2: usize = Self::R_DL1 + Self::L1;
    const R_ERR: usize = Self::R_DL2 + Self::L2;
    const R_SQ: usize = Self::R_ERR + 1;
    const REC: usize = (Self::R_SQ + 1).div_ceil(16) * 16;
    /// vec4s per stage in `dense_t` (`TS` in `T_LAYOUT`).
    const T_STAGE: usize = (Self::L1_IN * Self::L1
        + Self::SKIP
        + Self::L2 * Self::L1 * 2
        + Self::L2
        + Self::L1
        + Self::L2)
        / 4
        + 1;

    /// The dense parameter vector: the six read-out tables in `apply_adamw_batch`'s order, then the transformer bias, then the phase-adaptive biases.
    const D_L1W: usize = 0;
    const D_L1B: usize = Self::D_L1W + Self::SO_SIZES.0;
    const D_L2W: usize = Self::D_L1B + Self::SO_SIZES.1;
    const D_L2B: usize = Self::D_L2W + Self::SO_SIZES.2;
    const D_OW: usize = Self::D_L2B + Self::SO_SIZES.3;
    const D_OB: usize = Self::D_OW + Self::SO_SIZES.4;
    const D_FTB: usize = Self::D_OB + Self::SO_SIZES.5;
    const D_PAB: usize = Self::D_FTB + Self::ACC;
    const N_DENSE: usize = Self::D_PAB + Self::PA_BUCKETS * Self::PA;

    /// The width of one chunk's partial sums: transformer lanes, then the phase-adaptive lanes per bucket.
    const PART: usize = Self::ACC + Self::PA_BUCKETS * Self::PA;

    const FACTOR_LEN: usize = Self::SO_SIZES.0 / SO_STAGES
        + Self::SO_SIZES.1 / SO_STAGES
        + Self::SO_SIZES.2 / SO_STAGES
        + Self::SO_SIZES.3 / SO_STAGES
        + Self::SO_SIZES.4 / SO_STAGES
        + 1;

    /// Where the read-out's tables lie in the dense buffer, in `SO_SIZES` order.
    fn so_ranges() -> [(usize, usize); 6] {
        [
            (Self::D_L1W, Self::D_L1B),
            (Self::D_L1B, Self::D_L2W),
            (Self::D_L2W, Self::D_L2B),
            (Self::D_L2B, Self::D_OW),
            (Self::D_OW, Self::D_OB),
            (Self::D_OB, Self::D_FTB),
        ]
    }
}

impl<D: Dims> Layout for D {}

/// The dense buffer: the read-out's tables in `SO_SIZES` order, then the two biases.
fn pack_dense<D: Dims, T: AsRef<[f32]>>(so: &[T], ft_bias: &[f32], pa_bias: &[f32]) -> Vec<f32> {
    let mut v = Vec::with_capacity(D::N_DENSE);
    for t in so {
        v.extend_from_slice(t.as_ref());
    }
    v.extend_from_slice(ft_bias);
    v.extend_from_slice(pa_bias);
    v.resize(D::N_DENSE, 0.0);
    v
}

/// The inverse of [`pack_dense`].
fn unpack_dense<'a, D: Dims>(
    d: &[f32],
    so: impl IntoIterator<Item = &'a mut [f32]>,
    ft_bias: &mut [f32],
    pa_bias: &mut [f32],
) {
    for (t, (lo, hi)) in so.into_iter().zip(D::so_ranges()) {
        t.copy_from_slice(&d[lo..hi]);
    }
    ft_bias.copy_from_slice(&d[D::D_FTB..D::D_PAB]);
    pa_bias.copy_from_slice(&d[D::D_PAB..D::N_DENSE]);
}

fn net_so<D: Dims>(nn: &NnueOf<D>) -> [&[f32]; 6] {
    [
        &nn.so_l1_w,
        &nn.so_l1_b,
        &nn.so_l2_w,
        &nn.so_l2_b,
        &nn.so_out_w,
        &nn.so_out_b,
    ]
}

/// Examples per workgroup in the bias-partial kernel.
const CHUNK: usize = 256;

const WG: usize = 256;
/// Examples one `K_ROW_GRAD` segment covers; longer rows are split so no single segment's serial loop bounds the kernel.
const SEG: u32 = 256;
const NO_PART: u32 = u32::MAX;
/// Fields of the uniform block every kernel reads; see `Params` in the shader prelude.
const N_PARAMS: usize = 24;

/// Workgroups per dispatch dimension a conforming device must accept.
const MAX_WG: u32 = 65535;

fn prelude<D: Dims>() -> String {
    format!(
        r#"
const ACC: u32 = {acc}u;
const NSG_MAX: u32 = 32u;
const HH: u32 = {h}u;
const PAD: u32 = {pad}u;
const PAB: u32 = {pab}u;
const SKIP: u32 = {skip}u;
const L1: u32 = {l1}u;
const L1IN: u32 = {l1in}u;
const L2: u32 = {l2}u;
const OUTIN: u32 = {outin}u;
const NST: u32 = {nst}u;
const TILE_L1: u32 = {tile_l1}u;
const TILE_L2: u32 = {tile_l2}u;
const REC: u32 = {rec}u;
const R_DRAW: u32 = {r_draw}u;
const R_DPA: u32 = {r_dpa}u;
const GQ: u32 = {gq}u;
const G_PA: u32 = {g_pa}u;
const R_XIN: u32 = {r_xin}u;
const R_A1: u32 = {r_a1}u;
const R_V2: u32 = {r_v2}u;
const R_DL1: u32 = {r_dl1}u;
const R_DL2: u32 = {r_dl2}u;
const R_ERR: u32 = {r_err}u;
const R_SQ: u32 = {r_sq}u;
const D_L1W: u32 = {d_l1w}u;
const D_L1B: u32 = {d_l1b}u;
const D_L2W: u32 = {d_l2w}u;
const D_L2B: u32 = {d_l2b}u;
const D_OW: u32 = {d_ow}u;
const D_OB: u32 = {d_ob}u;
const D_FTB: u32 = {d_ftb}u;
const D_PAB: u32 = {d_pab}u;
const N_DENSE: u32 = {n_dense}u;
const CHUNK: u32 = {chunk}u;
const NO_PART: u32 = 0xffffffffu;
const PART: u32 = {part}u;
const ACT_SCALE: f32 = {act_scale};
const SO_SCORE: f32 = {so_score};
const SO_MAX_W: f32 = {so_max_w};
const CLIP_NORM: f32 = {clip_norm};
const SZ0: u32 = L1 * L1IN;
const SZ1: u32 = L1;
const SZ2: u32 = L2 * L1 * 2u;
const SZ3: u32 = L2;
const SZ4: u32 = OUTIN;
const F1: u32 = SZ0;
const F2: u32 = F1 + SZ1;
const F3: u32 = F2 + SZ2;
const F4: u32 = F3 + SZ3;
const F5: u32 = F4 + SZ4;
const SH: u32 = F5 + 1u;

struct Params {{
    n_ex: u32,
    n_masks: u32,
    nfb: u32,
    n_items: u32,
    width: u32,
    rec_off: u32,
    n_chunks: u32,
    n_a: u32,
    n_b: u32,
    n_c: u32,
    flags: u32,
    /// The optimizer step this batch is; `K_ROW_STEP` replays the gap between it and each row's `last`.
    t_now: u32,
    scale: f32,
    lr: f32,
    wd: f32,
    bc1: f32,
    bc2s: f32,
    alpha: f32,
    b1: f32,
    b2: f32,
    eps: f32,
    pad1: f32,
    pad2: f32,
    pad3: f32,
}}

fn linear_wg(wg: vec3<u32>, nwg: vec3<u32>) -> u32 {{
    return wg.x + wg.y * nwg.x;
}}

/// A gradient word holds two half pairs (words 2q and 2q + 1 of the pair layout) as the top bytes of their halves.
fn q8_lo(u: u32) -> vec2<f32> {{
    return unpack2x16float(((u & 0xffu) << 8u) | ((u & 0xff00u) << 16u));
}}

fn q8_hi(u: u32) -> vec2<f32> {{
    return unpack2x16float(((u >> 8u) & 0xff00u) | (u & 0xff000000u));
}}

fn q8_mix(x: u32) -> u32 {{
    var h = x * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    return (h >> 22u) ^ h;
}}

/// Each half keeps its top byte, rounded up with the probability of the dropped one, so sums over examples stay unbiased.
fn q8_pack(a: vec2<f32>, b: vec2<f32>, r: u32) -> u32 {{
    let x = pack2x16float(a);
    let y = pack2x16float(b);
    let a0 = (((x & 0xffffu) + (r & 0xffu)) >> 8u) & 0xffu;
    let a1 = (((x >> 16u) + ((r >> 8u) & 0xffu)) >> 8u) & 0xffu;
    let b0 = (((y & 0xffffu) + ((r >> 16u) & 0xffu)) >> 8u) & 0xffu;
    let b1 = (((y >> 16u) + (r >> 24u)) >> 8u) & 0xffu;
    return a0 | (a1 << 8u) | (b0 << 16u) | (b1 << 24u);
}}
"#,
        acc = D::ACC,
        h = D::H,
        pad = D::PA,
        pab = D::PA_BUCKETS,
        skip = D::SKIP,
        l1 = D::L1,
        l1in = D::L1_IN,
        l2 = D::L2,
        outin = D::OUT_IN,
        nst = SO_STAGES,
        tile_l1 = DENSE_TILE.0,
        tile_l2 = DENSE_TILE.1,
        rec = D::REC,
        r_draw = D::R_DRAW,
        r_dpa = D::R_DPA,
        gq = (D::ACC + D::PA) / 4,
        g_pa = D::ACC / 4,
        r_xin = D::R_XIN,
        r_a1 = D::R_A1,
        r_v2 = D::R_V2,
        r_dl1 = D::R_DL1,
        r_dl2 = D::R_DL2,
        r_err = D::R_ERR,
        r_sq = D::R_SQ,
        d_l1w = D::D_L1W,
        d_l1b = D::D_L1B,
        d_l2w = D::D_L2W,
        d_l2b = D::D_L2B,
        d_ow = D::D_OW,
        d_ob = D::D_OB,
        d_ftb = D::D_FTB,
        d_pab = D::D_PAB,
        n_dense = D::N_DENSE,
        chunk = CHUNK,
        part = D::PART,
        act_scale = ACT_SCALE,
        so_score = SO_SCORE,
        so_max_w = 127.0 / 64.0,
        clip_norm = GRAD_CLIP_NORM,
    )
}

/// Sums one example's rows per workgroup from the half-precision copies, a word (two columns) of each table per thread and pass; leaves the activation derivatives in the record's gradient slots for `K_DENSE_FB` to scale.
const K_GATHER: &str = r#"
@group(0) @binding(0) var<storage, read> inp: array<u32>;
@group(0) @binding(1) var<storage, read> ft16: array<u32>;
@group(0) @binding(2) var<storage, read> pa16: array<u32>;
@group(0) @binding(3) var<storage, read> dense: array<f32>;
@group(0) @binding(4) var<storage, read_write> rec: array<f32>;
@group(0) @binding(5) var<uniform> P: Params;

const GW: u32 = 64u;
const PW: u32 = PAD / 2u;
const FT_PER: u32 = (HH + GW - 1u) / GW;
const PA_PER: u32 = (PW + GW - 1u) / GW;

fn ft_out(rb: u32, j: u32, s: vec2<f32>) {
    let a = s.x;
    let b = s.y;
    let ca = clamp(a, 0.0, 1.0);
    let cb = clamp(b, 0.0, 1.0);
    let acc = ca * cb * ACT_SCALE;
    rec[rb + R_XIN + j] = clamp(acc, 0.0, 1.0);
    var g = vec2<f32>(0.0, 0.0);
    if (acc > 0.0 && acc < 1.0) {
        if (a > 0.0 && a < 1.0) {
            g.x = cb * ACT_SCALE;
        }
        if (b > 0.0 && b < 1.0) {
            g.y = ca * ACT_SCALE;
        }
    }
    rec[rb + R_DRAW + j] = bitcast<f32>(pack2x16float(g));
}

fn pa_out(rb: u32, j: u32, z: vec2<f32>) {
    let zc = clamp(z, vec2<f32>(0.0), vec2<f32>(1.0));
    let x = zc * zc * ACT_SCALE;
    rec[rb + R_XIN + HH + j] = x.x;
    rec[rb + R_XIN + HH + PW + j] = x.y;
    let gp = select(vec2<f32>(0.0), 2.0 * z * ACT_SCALE, z > vec2<f32>(0.0) & z < vec2<f32>(1.0));
    rec[rb + R_DPA + j] = bitcast<f32>(pack2x16float(gp));
}

@compute @workgroup_size(GW)
fn main(@builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(workgroup_id) wg: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let ex = linear_wg(wg, nwg);
    if (ex >= P.n_ex) {
        return;
    }
    let h = lid.x;
    let ib = ex * (P.n_masks + 3u);
    let stage = inp[ib + P.n_masks];
    let bucket = min(stage / (NST / PAB), PAB - 1u);
    let base = bucket * P.nfb;
    let pb = D_PAB + bucket * PAD;
    // Columns past the table's width read word 0 and are never written out.
    var fj: array<u32, FT_PER>;
    var s: array<vec2<f32>, FT_PER>;
    for (var q = 0u; q < FT_PER; q++) {
        let j = h + GW * q;
        fj[q] = select(0u, j, j < HH);
        s[q] = vec2<f32>(dense[D_FTB + fj[q]], dense[D_FTB + HH + fj[q]]);
    }
    var pj: array<u32, PA_PER>;
    var z: array<vec2<f32>, PA_PER>;
    for (var q = 0u; q < PA_PER; q++) {
        let j = h + GW * q;
        pj[q] = select(0u, j, j < PW);
        z[q] = vec2<f32>(dense[pb + pj[q]], dense[pb + PW + pj[q]]);
    }
    var m = 0u;
    for (; m + 4u <= P.n_masks; m += 4u) {
        let f0 = inp[ib + m];
        let f1 = inp[ib + m + 1u];
        let f2 = inp[ib + m + 2u];
        let f3 = inp[ib + m + 3u];
        for (var q = 0u; q < FT_PER; q++) {
            let w0 = ft16[f0 * HH + fj[q]];
            let w1 = ft16[f1 * HH + fj[q]];
            let w2 = ft16[f2 * HH + fj[q]];
            let w3 = ft16[f3 * HH + fj[q]];
            s[q] += (unpack2x16float(w0) + unpack2x16float(w1)) + (unpack2x16float(w2) + unpack2x16float(w3));
        }
        for (var q = 0u; q < PA_PER; q++) {
            let w0 = pa16[(base + f0) * PW + pj[q]];
            let w1 = pa16[(base + f1) * PW + pj[q]];
            let w2 = pa16[(base + f2) * PW + pj[q]];
            let w3 = pa16[(base + f3) * PW + pj[q]];
            z[q] += (unpack2x16float(w0) + unpack2x16float(w1)) + (unpack2x16float(w2) + unpack2x16float(w3));
        }
    }
    for (; m < P.n_masks; m++) {
        let f = inp[ib + m];
        for (var q = 0u; q < FT_PER; q++) {
            s[q] += unpack2x16float(ft16[f * HH + fj[q]]);
        }
        for (var q = 0u; q < PA_PER; q++) {
            z[q] += unpack2x16float(pa16[(base + f) * PW + pj[q]]);
        }
    }
    let rb = ex * REC;
    for (var q = 0u; q < FT_PER; q++) {
        if (h + GW * q < HH) {
            ft_out(rb, h + GW * q, s[q]);
        }
    }
    for (var q = 0u; q < PA_PER; q++) {
        if (h + GW * q < PW) {
            pa_out(rb, h + GW * q, z[q]);
        }
    }
    if (h == 0u) {
        rec[rb + R_XIN + SKIP] = bitcast<f32>(inp[ib + P.n_masks + 1u]);
    }
}
"#;

/// One stage's heads in `dense_t`, in vec4s: L1's weights by input (all of L1's outputs for one input in `L1 / 4` vec4s, the mobility input last), the read-out's skip weights, L2's rows, the read-out's L2 weights, then the biases.
const T_LAYOUT: &str = r#"
const A1W: u32 = L1 * 2u;
const T_W1: u32 = 0u;
const T_OWS: u32 = T_W1 + L1IN * (L1 / 4u);
const T_W2: u32 = T_OWS + SKIP / 4u;
const T_OW2: u32 = T_W2 + L2 * (A1W / 4u);
const T_B1: u32 = T_OW2 + L2 / 4u;
const T_B2: u32 = T_B1 + L1 / 4u;
const T_OB: u32 = T_B2 + L2 / 4u;
const TS: u32 = T_OB + 1u;
"#;

/// Rewrites the heads into `dense_t` before each forward pass.
const K_DENSE_T: &str = r#"
@group(0) @binding(0) var<storage, read> dense: array<f32>;
@group(0) @binding(1) var<storage, read_write> dt: array<vec4<f32>>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(workgroup_id) wg: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = linear_wg(wg, nwg) * 256u + lid.x;
    if (idx >= NST * TS) {
        return;
    }
    let st = idx / TS;
    let r = idx - st * TS;
    var v = vec4<f32>(0.0);
    if (r < T_OWS) {
        let k = r / (L1 / 4u);
        let q = r - k * (L1 / 4u);
        for (var c = 0u; c < 4u; c++) {
            v[c] = dense[D_L1W + (st * L1 + 4u * q + c) * L1IN + k];
        }
    } else if (r < T_W2) {
        for (var c = 0u; c < 4u; c++) {
            v[c] = dense[D_OW + st * OUTIN + L2 + 4u * (r - T_OWS) + c];
        }
    } else if (r < T_OW2) {
        let j = r - T_W2;
        let o = j / (A1W / 4u);
        let q = j - o * (A1W / 4u);
        for (var c = 0u; c < 4u; c++) {
            v[c] = dense[D_L2W + (st * L2 + o) * A1W + 4u * q + c];
        }
    } else if (r < T_B1) {
        for (var c = 0u; c < 4u; c++) {
            v[c] = dense[D_OW + st * OUTIN + 4u * (r - T_OW2) + c];
        }
    } else if (r < T_B2) {
        for (var c = 0u; c < 4u; c++) {
            v[c] = dense[D_L1B + st * L1 + 4u * (r - T_B1) + c];
        }
    } else if (r < T_OB) {
        for (var c = 0u; c < 4u; c++) {
            v[c] = dense[D_L2B + st * L2 + 4u * (r - T_B2) + c];
        }
    } else {
        v.x = dense[D_OB + st];
    }
    dt[idx] = v;
}
"#;

/// The heads forward and backward, one example per thread; a workgroup holds 64 examples of one stage so every weight load is the same address across it.
const K_DENSE_FB: &str = r#"
@group(0) @binding(0) var<storage, read> inp: array<u32>;
@group(0) @binding(1) var<storage, read> stage_off: array<u32>;
@group(0) @binding(2) var<storage, read> dt: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> rec: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> P: Params;
@group(0) @binding(5) var<storage, read_write> gq: array<u32>;

fn rd(i: u32) -> f32 {
    return rec[i / 4u][i % 4u];
}

fn wr(i: u32, v: f32) {
    rec[i / 4u][i % 4u] = v;
}

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(workgroup_id) wg: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let w = linear_wg(wg, nwg);
    var st = 0u;
    var first = 0u;
    loop {
        if (st >= NST) {
            return;
        }
        let tiles = (stage_off[st + 1u] - stage_off[st] + 63u) / 64u;
        if (w < first + tiles) {
            break;
        }
        first += tiles;
        st++;
    }
    let x = stage_off[st] + (w - first) * 64u + lid.x;
    if (x >= stage_off[st + 1u]) {
        return;
    }
    let rb = x * REC;
    let rv = rb / 4u;
    let tgt = bitcast<f32>(inp[x * (P.n_masks + 3u) + P.n_masks + 2u]);
    let mob = rd(rb + R_XIN + SKIP);
    let tb = st * TS;

    var h1: array<vec4<f32>, L1 / 4u>;
    for (var q = 0u; q < L1 / 4u; q++) {
        h1[q] = dt[tb + T_B1 + q] + dt[tb + T_W1 + SKIP * (L1 / 4u) + q] * mob;
    }
    var t = dt[tb + T_OB].x;
    for (var kb = 0u; kb < SKIP / 4u; kb++) {
        let xv = rec[rv + R_XIN / 4u + kb];
        t += dot(dt[tb + T_OWS + kb], xv);
        for (var c = 0u; c < 4u; c++) {
            let k = 4u * kb + c;
            for (var q = 0u; q < L1 / 4u; q++) {
                h1[q] += dt[tb + T_W1 + k * (L1 / 4u) + q] * xv[c];
            }
        }
    }
    var a1: array<vec4<f32>, A1W / 4u>;
    for (var q = 0u; q < L1 / 4u; q++) {
        let v = h1[q];
        a1[q] = clamp(v * v * ACT_SCALE, vec4<f32>(0.0), vec4<f32>(1.0));
        a1[L1 / 4u + q] = clamp(v, vec4<f32>(0.0), vec4<f32>(1.0));
    }
    for (var q = 0u; q < A1W / 4u; q++) {
        rec[rv + R_A1 / 4u + q] = a1[q];
    }
    var l2: array<f32, L2>;
    for (var o = 0u; o < L2; o++) {
        var v = dt[tb + T_B2 + o / 4u][o % 4u];
        for (var q = 0u; q < A1W / 4u; q++) {
            v += dot(dt[tb + T_W2 + o * (A1W / 4u) + q], a1[q]);
        }
        l2[o] = v;
    }
    for (var ob = 0u; ob < L2 / 4u; ob++) {
        let c = clamp(vec4<f32>(l2[4u * ob], l2[4u * ob + 1u], l2[4u * ob + 2u], l2[4u * ob + 3u]), vec4<f32>(0.0), vec4<f32>(1.0));
        let v2 = c * c * ACT_SCALE;
        rec[rv + R_V2 / 4u + ob] = v2;
        t += dot(dt[tb + T_OW2 + ob], v2);
    }
    let ed = t * SO_SCORE - tgt;
    let err = 2.0 * ed / SO_SCORE;
    wr(rb + R_ERR, err);
    wr(rb + R_SQ, ed * ed);

    var da1: array<vec4<f32>, A1W / 4u>;
    for (var o = 0u; o < L2; o++) {
        let v = l2[o];
        var d = 0.0;
        if (v > 0.0 && v < 1.0) {
            d = err * dt[tb + T_OW2 + o / 4u][o % 4u] * 2.0 * v * ACT_SCALE;
        }
        wr(rb + R_DL2 + o, d);
        for (var q = 0u; q < A1W / 4u; q++) {
            da1[q] += d * dt[tb + T_W2 + o * (A1W / 4u) + q];
        }
    }
    var dl1: array<vec4<f32>, L1 / 4u>;
    for (var q = 0u; q < L1 / 4u; q++) {
        let v = h1[q];
        let sq = v * v * ACT_SCALE;
        let d = select(vec4<f32>(0.0), da1[q] * 2.0 * v * ACT_SCALE, sq > vec4<f32>(0.0) & sq < vec4<f32>(1.0))
            + select(vec4<f32>(0.0), da1[L1 / 4u + q], v > vec4<f32>(0.0) & v < vec4<f32>(1.0));
        dl1[q] = d;
        rec[rv + R_DL1 / 4u + q] = d;
    }
    // Four pair words in, two gradient words out, written below the words still to be read.
    let seed = q8_mix(x ^ (P.t_now * 0x9e3779b9u));
    for (var kb = 0u; kb < HH / 4u; kb++) {
        let dx = dx4(tb, err, &dl1, kb);
        let o = rec[rv + (R_DRAW / 4u) + kb];
        var g: array<vec2<f32>, 4>;
        for (var c = 0u; c < 4u; c++) {
            g[c] = unpack2x16float(bitcast<u32>(o[c])) * dx[c];
        }
        let qi = x * GQ + 2u * kb;
        gq[qi] = q8_pack(g[0], g[1], q8_mix(seed + 2u * kb));
        gq[qi + 1u] = q8_pack(g[2], g[3], q8_mix(seed + 2u * kb + 1u));
    }
    // Phase-adaptive pair words pair columns j and j + PAD / 2.
    for (var jb = 0u; jb < PAD / 8u; jb++) {
        let lo = dx4(tb, err, &dl1, HH / 4u + jb);
        let hi = dx4(tb, err, &dl1, HH / 4u + PAD / 8u + jb);
        let o = rec[rv + (R_DPA / 4u) + jb];
        var g: array<vec2<f32>, 4>;
        for (var c = 0u; c < 4u; c++) {
            g[c] = unpack2x16float(bitcast<u32>(o[c])) * vec2<f32>(lo[c], hi[c]);
        }
        let qi = x * GQ + G_PA + 2u * jb;
        let r = seed + HH + 2u * jb;
        gq[qi] = q8_pack(g[0], g[1], q8_mix(r));
        gq[qi + 1u] = q8_pack(g[2], g[3], q8_mix(r + 1u));
    }
}

/// The gradient reaching L1's inputs 4 * kb .. 4 * kb + 3.
fn dx4(tb: u32, err: f32, dl1: ptr<function, array<vec4<f32>, L1 / 4u>>, kb: u32) -> vec4<f32> {
    var dx = err * dt[tb + T_OWS + kb];
    for (var c = 0u; c < 4u; c++) {
        let k = 4u * kb + c;
        var s = 0.0;
        for (var q = 0u; q < L1 / 4u; q++) {
            s += dot((*dl1)[q], dt[tb + T_W1 + k * (L1 / 4u) + q]);
        }
        dx[c] += s;
    }
    return dx;
}
"#;

/// AdamW on one cell, catching it up over the steps since its row last moved; Adam's moments are bfloat16 `m | v << 16`.
const ADAM_FNS: &str = r#"
fn hash(x: u32) -> u32 {
    var h = x * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    return (h >> 22u) ^ h;
}

/// bfloat16, rounded up with the probability of the dropped fraction: nearest rounding would lose `v`'s 0.1% steps under bf16's 0.4% spacing.
fn bf16_sr(x: f32, r: u32) -> u32 {
    return (bitcast<u32>(x) + r) >> 16u;
}

/// What a row's skipped steps do to each of its cells, the same for all of them.
struct Catchup {
    miss: bool,
    // Step size and denominator factors of the skipped steps summed as a series, the denominator taken where that series has its weight.
    gain: f32,
    b2m: f32,
    inv_c2: f32,
    b1r: f32,
    b2r: f32,
    wdr: f32,
}

fn catchup(lastv: u32) -> Catchup {
    var c: Catchup;
    c.miss = P.t_now > lastv + 1u;
    if (!c.miss) {
        return c;
    }
    let fn_ = f32(P.t_now - lastv - 1u);
    let p1 = pow(P.b1, f32(lastv));
    let p2 = pow(P.b2, f32(lastv));
    c.b1r = pow(P.b1, fn_);
    c.b2r = pow(P.b2, fn_);
    c.wdr = pow(1.0 - P.wd * P.lr, fn_);
    let mid = min(0.5 * (fn_ + 1.0), P.b1 / (1.0 - P.b1));
    let b1m = pow(P.b1, mid);
    c.b2m = pow(P.b2, mid);
    c.inv_c2 = 1.0 / sqrt(1.0 - p2 * c.b2m);
    c.gain = (P.lr / (1.0 - p1 * b1m)) * (P.b1 * (1.0 - c.b1r) / (1.0 - P.b1));
    return c;
}

fn adam(cell: u32, g_in: f32, cu: Catchup) -> f32 {
    let packed = mv[cell];
    var mm = bitcast<f32>(packed << 16u);
    var vv = bitcast<f32>(packed & 0xffff0000u);
    var ww = w[cell];
    if (cu.miss) {
        if (abs(mm) > 1e-12) {
            ww = ww - cu.gain * mm / (sqrt(vv * cu.b2m) * cu.inv_c2 + P.eps);
        }
        mm = mm * cu.b1r;
        vv = vv * cu.b2r;
        ww = ww * cu.wdr;
    }
    let g = g_in;
    mm = P.b1 * mm + (1.0 - P.b1) * g;
    vv = P.b2 * vv + (1.0 - P.b2) * g * g;
    let r = hash(cell ^ (P.t_now * 0x9e3779b9u));
    mv[cell] = bf16_sr(mm, r & 0xffffu) | (bf16_sr(vv, r >> 16u) << 16u);
    ww = ww * (1.0 - P.wd * P.lr) - (P.lr / P.bc1) * mm / (sqrt(vv) / P.bc2s + P.eps);
    w[cell] = ww;
    return ww;
}
"#;

/// `PER` row segments per workgroup, a thread per gradient word (column pairs 2h and 2h + 1): each sums the gradients of up to `SEG` examples that used the row (CSR order); a row of one segment then takes its Adam step here, with the clipping factor the step before left.
const K_ROW_STEP: &str = r#"
@group(0) @binding(0) var<storage, read> rec: array<f32>;
@group(0) @binding(1) var<storage, read> segs: array<u32>;
@group(0) @binding(2) var<storage, read> exids: array<u32>;
@group(0) @binding(3) var<storage, read> touched: array<u32>;
@group(0) @binding(4) var<storage, read_write> w: array<f32>;
@group(0) @binding(5) var<storage, read_write> mv: array<u32>;
@group(0) @binding(6) var<storage, read> last: array<u32>;
@group(0) @binding(7) var<storage, read> step: array<f32>;
@group(0) @binding(8) var<storage, read_write> w16: array<u32>;
@group(0) @binding(9) var<storage, read_write> sq: array<f32>;
@group(0) @binding(10) var<storage, read_write> part: array<f32>;
@group(0) @binding(11) var<uniform> P: Params;

const HALF: u32 = W / 2u;
const QW: u32 = W / 4u;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(workgroup_id) wg: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(subgroup_id) sg_id: u32,
        @builtin(subgroup_invocation_id) sg_inv: u32,
        @builtin(num_subgroups) n_sg: u32) {
    let sub = lid.x / QW;
    let h = lid.x - sub * QW;
    let t = linear_wg(wg, nwg) * PER + sub;
    let live = sub < PER && t < P.n_items;
    var ti = 0u;
    var pi = NO_PART;
    var gg = 0.0;
    if (live) {
        ti = segs[4u * t];
        let lo = segs[4u * t + 1u];
        let hi = segs[4u * t + 2u];
        pi = segs[4u * t + 3u];
        let at = P.rec_off + h;
        var sa = vec2<f32>(0.0);
        var sb = vec2<f32>(0.0);
        var e = lo;
        for (; e + 8u <= hi; e += 8u) {
            let u0 = bitcast<u32>(rec[exids[e] * GQ + at]);
            let u1 = bitcast<u32>(rec[exids[e + 1u] * GQ + at]);
            let u2 = bitcast<u32>(rec[exids[e + 2u] * GQ + at]);
            let u3 = bitcast<u32>(rec[exids[e + 3u] * GQ + at]);
            let u4 = bitcast<u32>(rec[exids[e + 4u] * GQ + at]);
            let u5 = bitcast<u32>(rec[exids[e + 5u] * GQ + at]);
            let u6 = bitcast<u32>(rec[exids[e + 6u] * GQ + at]);
            let u7 = bitcast<u32>(rec[exids[e + 7u] * GQ + at]);
            sa += ((q8_lo(u0) + q8_lo(u1)) + (q8_lo(u2) + q8_lo(u3))) + ((q8_lo(u4) + q8_lo(u5)) + (q8_lo(u6) + q8_lo(u7)));
            sb += ((q8_hi(u0) + q8_hi(u1)) + (q8_hi(u2) + q8_hi(u3))) + ((q8_hi(u4) + q8_hi(u5)) + (q8_hi(u6) + q8_hi(u7)));
        }
        for (; e < hi; e++) {
            let u = bitcast<u32>(rec[exids[e] * GQ + at]);
            sa += q8_lo(u);
            sb += q8_hi(u);
        }
        let c0 = 2u * h;
        let c1 = c0 + 1u;
        if (pi != NO_PART) {
            part[pi * W + c0] = sa.x;
            part[pi * W + HALF + c0] = sa.y;
            part[pi * W + c1] = sb.x;
            part[pi * W + HALF + c1] = sb.y;
        } else {
            let ga = sa * P.scale;
            let gb = sb * P.scale;
            gg = dot(ga, ga) + dot(gb, gb);
            if ((P.flags & 1u) == 0u) {
                let row = touched[ti];
                let cu = catchup(last[row]);
                let f = step[0];
                let w0 = adam(row * W + c0, ga.x * f, cu);
                let w1 = adam(row * W + HALF + c0, ga.y * f, cu);
                let w2 = adam(row * W + c1, gb.x * f, cu);
                let w3 = adam(row * W + HALF + c1, gb.y * f, cu);
                w16[row * HALF + c0] = pack2x16float(vec2<f32>(w0, w1));
                w16[row * HALF + c1] = pack2x16float(vec2<f32>(w2, w3));
            }
        }
    }
    if (PER == 1u && (!live || pi != NO_PART)) {
        return;
    }
    if (TREE) {
        red[lid.x] = gg;
        workgroupBarrier();
        for (var v = QW / 2u; v > 0u; v = v / 2u) {
            if (h < v) {
                red[lid.x] += red[lid.x + v];
            }
            workgroupBarrier();
        }
        if (h == 0u && live && pi == NO_PART) {
            sq[ti] = red[lid.x];
        }
    } else {
        let gs = subgroupAdd(gg);
        if (sg_inv == 0u) {
            red[sg_id] = gs;
        }
        workgroupBarrier();
        if (h == 0u && live && pi == NO_PART) {
            let mine = n_sg / PER;
            var sum = 0.0;
            for (var i = sub * mine; i < (sub + 1u) * mine; i++) {
                sum += red[i];
            }
            sq[ti] = sum;
        }
    }
}
"#;

/// One long row per workgroup: add up the partial sums its segments left, then take the row's Adam step.
const K_ROW_FINISH: &str = r#"
@group(0) @binding(0) var<storage, read> multi: array<u32>;
@group(0) @binding(1) var<storage, read> part: array<f32>;
@group(0) @binding(2) var<storage, read> touched: array<u32>;
@group(0) @binding(3) var<storage, read_write> w: array<f32>;
@group(0) @binding(4) var<storage, read_write> mv: array<u32>;
@group(0) @binding(5) var<storage, read> last: array<u32>;
@group(0) @binding(6) var<storage, read> step: array<f32>;
@group(0) @binding(7) var<storage, read_write> w16: array<u32>;
@group(0) @binding(8) var<storage, read_write> sq: array<f32>;
@group(0) @binding(9) var<uniform> P: Params;

var<workgroup> red: array<f32, NSG_MAX>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(workgroup_id) wg: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(subgroup_id) sg_id: u32,
        @builtin(subgroup_invocation_id) sg_inv: u32,
        @builtin(num_subgroups) n_sg: u32) {
    let t = linear_wg(wg, nwg);
    if (t >= P.n_items) {
        return;
    }
    let h = lid.x;
    let ti = multi[3u * t];
    let plo = multi[3u * t + 1u];
    let phi = multi[3u * t + 2u];
    let half = P.width / 2u;
    var gg = 0.0;
    if (h < half) {
        var s = vec2<f32>(0.0);
        for (var p = plo; p < phi; p++) {
            s += vec2<f32>(part[p * P.width + h], part[p * P.width + half + h]);
        }
        let g = s * P.scale;
        gg = dot(g, g);
        if ((P.flags & 1u) == 0u) {
            let row = touched[ti];
            let cu = catchup(last[row]);
            let f = step[0];
            let w0 = adam(row * P.width + h, g.x * f, cu);
            let w1 = adam(row * P.width + half + h, g.y * f, cu);
            w16[row * half + h] = pack2x16float(vec2<f32>(w0, w1));
        }
    }
    let gs = subgroupAdd(gg);
    if (sg_inv == 0u) {
        red[sg_id] = gs;
    }
    workgroupBarrier();
    if (h == 0u) {
        var sum = 0.0;
        for (var i = 0u; i < n_sg; i++) {
            sum += red[i];
        }
        sq[ti] = sum;
    }
}
"#;

/// Per chunk of `CHUNK` examples: the bias gradients' partial sums and the chunk's squared error.
const K_BIAS_PART: &str = r#"
@group(0) @binding(0) var<storage, read> rec: array<f32>;
@group(0) @binding(1) var<storage, read> inp: array<u32>;
@group(0) @binding(2) var<storage, read_write> part: array<f32>;
@group(0) @binding(3) var<storage, read_write> sqe: array<f32>;
@group(0) @binding(4) var<uniform> P: Params;
@group(0) @binding(5) var<storage, read> gq: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(workgroup_id) wg: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let c = linear_wg(wg, nwg);
    if (c >= P.n_chunks) {
        return;
    }
    let h = lid.x;
    let lo = c * CHUNK;
    let hi = min(lo + CHUNK, P.n_ex);
    let slot = h % HH;
    let lo_half = h < HH;
    if (h < ACC) {
        var s = 0.0;
        for (var e = lo; e < hi; e++) {
            let u = gq[e * GQ + slot / 2u];
            let v = select(q8_lo(u), q8_hi(u), (slot & 1u) == 1u);
            s += select(v.y, v.x, lo_half);
        }
        part[c * PART + h] = s;
    }
    if (h < PAD) {
        var sb: array<f32, PAB>;
        for (var b = 0u; b < PAB; b++) {
            sb[b] = 0.0;
        }
        for (var e = lo; e < hi; e++) {
            let stage = inp[e * (P.n_masks + 3u) + P.n_masks];
            let b = min(stage / (NST / PAB), PAB - 1u);
            let ps = h % (PAD / 2u);
            let u = gq[e * GQ + G_PA + ps / 2u];
            let v = select(q8_lo(u), q8_hi(u), (ps & 1u) == 1u);
            sb[b] += select(v.y, v.x, h < PAD / 2u);
        }
        for (var b = 0u; b < PAB; b++) {
            part[c * PART + ACC + b * PAD + h] = sb[b];
        }
    }
    if (h == 0u) {
        var q = 0.0;
        for (var e = lo; e < hi; e++) {
            q += rec[e * REC + R_SQ];
        }
        sqe[c] = q;
    }
}
"#;

/// One thread per dense parameter: its gradient summed over the examples of its stage (the read-out) or over the chunk partials (the biases).
/// The L1 and L2 weights' gradients, a thread per (stage, input, block of output rows), so an input is read once per block rather than once per row; each sum still runs over the stage's examples in order.
const K_DENSE_TILED: &str = r#"
@group(0) @binding(0) var<storage, read> rec: array<f32>;
@group(0) @binding(1) var<storage, read> stage_off: array<u32>;
@group(0) @binding(2) var<storage, read_write> grad: array<f32>;
@group(0) @binding(3) var<uniform> P: Params;

const A1W: u32 = L1 * 2u;
const N1: u32 = (D_L1B - D_L1W) / TILE_L1;
const N2: u32 = (D_L2B - D_L2W) / TILE_L2;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(workgroup_id) wg: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let t = linear_wg(wg, nwg) * 64u + lid.x;
    if (t < N1) {
        let per = (L1 / TILE_L1) * L1IN;
        let st = t / per;
        let rem = t - st * per;
        let g = rem / L1IN;
        let k = rem - g * L1IN;
        var s: array<f32, TILE_L1>;
        for (var x = stage_off[st]; x < stage_off[st + 1u]; x++) {
            let xk = rec[x * REC + R_XIN + k];
            for (var r = 0u; r < TILE_L1; r++) {
                s[r] += rec[x * REC + R_DL1 + g * TILE_L1 + r] * xk;
            }
        }
        for (var r = 0u; r < TILE_L1; r++) {
            grad[D_L1W + (st * L1 + g * TILE_L1 + r) * L1IN + k] = s[r] * P.scale;
        }
        return;
    }
    let t2 = t - N1;
    let per = (L2 / TILE_L2) * A1W;
    if (t2 >= N2) {
        return;
    }
    let st = t2 / per;
    let rem = t2 - st * per;
    let g = rem / A1W;
    let i = rem - g * A1W;
    var s: array<f32, TILE_L2>;
    for (var x = stage_off[st]; x < stage_off[st + 1u]; x++) {
        let ai = rec[x * REC + R_A1 + i];
        for (var r = 0u; r < TILE_L2; r++) {
            s[r] += rec[x * REC + R_DL2 + g * TILE_L2 + r] * ai;
        }
    }
    for (var r = 0u; r < TILE_L2; r++) {
        grad[D_L2W + (st * L2 + g * TILE_L2 + r) * A1W + i] = s[r] * P.scale;
    }
}
"#;

const K_DENSE_GRAD: &str = r#"
@group(0) @binding(0) var<storage, read> rec: array<f32>;
@group(0) @binding(1) var<storage, read> stage_off: array<u32>;
@group(0) @binding(2) var<storage, read> part: array<f32>;
@group(0) @binding(3) var<storage, read_write> grad: array<f32>;
@group(0) @binding(4) var<storage, read_write> sq: array<f32>;
@group(0) @binding(5) var<uniform> P: Params;

var<workgroup> red: array<f32, 256>;

/// Sum over stage `st`'s examples of `rec[a]`, times `rec[b]` when `two`; eight loads go ahead of their adds, which keep example order (a factor of 1.0 is exact).
fn stage_sum(st: u32, a: u32, b: u32, two: bool) -> f32 {
    var s = 0.0;
    let hi = stage_off[st + 1u];
    var x = stage_off[st];
    for (; x + 8u <= hi; x += 8u) {
        let a0 = rec[(x + 0u) * REC + a];
        let a1 = rec[(x + 1u) * REC + a];
        let a2 = rec[(x + 2u) * REC + a];
        let a3 = rec[(x + 3u) * REC + a];
        let a4 = rec[(x + 4u) * REC + a];
        let a5 = rec[(x + 5u) * REC + a];
        let a6 = rec[(x + 6u) * REC + a];
        let a7 = rec[(x + 7u) * REC + a];
        let b0 = select(1.0, rec[(x + 0u) * REC + b], two);
        let b1 = select(1.0, rec[(x + 1u) * REC + b], two);
        let b2 = select(1.0, rec[(x + 2u) * REC + b], two);
        let b3 = select(1.0, rec[(x + 3u) * REC + b], two);
        let b4 = select(1.0, rec[(x + 4u) * REC + b], two);
        let b5 = select(1.0, rec[(x + 5u) * REC + b], two);
        let b6 = select(1.0, rec[(x + 6u) * REC + b], two);
        let b7 = select(1.0, rec[(x + 7u) * REC + b], two);
        s += a0 * b0;
        s += a1 * b1;
        s += a2 * b2;
        s += a3 * b3;
        s += a4 * b4;
        s += a5 * b5;
        s += a6 * b6;
        s += a7 * b7;
    }
    for (; x < hi; x++) {
        s += rec[x * REC + a] * select(1.0, rec[x * REC + b], two);
    }
    return s;
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(workgroup_id) wg: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let w = linear_wg(wg, nwg);
    let e = w * 256u + lid.x;
    var g = 0.0;
    if (e < D_L1B || (e >= D_L2W && e < D_L2B)) {
        g = grad[e];
    } else if (e < N_DENSE) {
        var s = 0.0;
        if (e < D_L2W) {
            let r = e - D_L1B;
            let st = r / L1;
            s = stage_sum(st, R_DL1 + r - st * L1, 0u, false);
        } else if (e < D_OW) {
            let r = e - D_L2B;
            let st = r / L2;
            s = stage_sum(st, R_DL2 + r - st * L2, 0u, false);
        } else if (e < D_OB) {
            let r = e - D_OW;
            let st = r / OUTIN;
            let q = r - st * OUTIN;
            s = stage_sum(st, R_ERR, select(R_XIN + q - L2, R_V2 + q, q < L2), true);
        } else if (e < D_FTB) {
            s = stage_sum(e - D_OB, R_ERR, 0u, false);
        } else {
            let k = e - D_FTB;
            for (var c = 0u; c < P.n_chunks; c++) {
                s += part[c * PART + k];
            }
        }
        g = s * P.scale;
        grad[e] = g;
    }
    red[lid.x] = g * g;
    workgroupBarrier();
    for (var v = 128u; v > 0u; v = v / 2u) {
        if (lid.x < v) {
            red[lid.x] += red[lid.x + v];
        }
        workgroupBarrier();
    }
    if (lid.x == 0u) {
        sq[w] = red[0];
    }
}
"#;

/// Global gradient norm from the three partial-sum arrays; the clip factor every step kernel multiplies by.
const K_FINALIZE: &str = r#"
@group(0) @binding(0) var<storage, read> sq_a: array<f32>;
@group(0) @binding(1) var<storage, read> sq_b: array<f32>;
@group(0) @binding(2) var<storage, read> sq_c: array<f32>;
@group(0) @binding(3) var<storage, read> sqe: array<f32>;
@group(0) @binding(4) var<storage, read_write> step: array<f32>;
@group(0) @binding(5) var<storage, read_write> stats: array<f32>;
@group(0) @binding(6) var<uniform> P: Params;

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let h = lid.x;
    // Eight loads ahead of their adds, which keep the order of a plain strided loop.
    var s = 0.0;
    var i = h;
    for (; i + 1792u < P.n_a; i += 2048u) {
        let v0 = sq_a[i + 0u];
        let v1 = sq_a[i + 256u];
        let v2 = sq_a[i + 512u];
        let v3 = sq_a[i + 768u];
        let v4 = sq_a[i + 1024u];
        let v5 = sq_a[i + 1280u];
        let v6 = sq_a[i + 1536u];
        let v7 = sq_a[i + 1792u];
        s += v0;
        s += v1;
        s += v2;
        s += v3;
        s += v4;
        s += v5;
        s += v6;
        s += v7;
    }
    for (; i < P.n_a; i += 256u) {
        s += sq_a[i];
    }
    i = h;
    for (; i + 1792u < P.n_b; i += 2048u) {
        let v0 = sq_b[i + 0u];
        let v1 = sq_b[i + 256u];
        let v2 = sq_b[i + 512u];
        let v3 = sq_b[i + 768u];
        let v4 = sq_b[i + 1024u];
        let v5 = sq_b[i + 1280u];
        let v6 = sq_b[i + 1536u];
        let v7 = sq_b[i + 1792u];
        s += v0;
        s += v1;
        s += v2;
        s += v3;
        s += v4;
        s += v5;
        s += v6;
        s += v7;
    }
    for (; i < P.n_b; i += 256u) {
        s += sq_b[i];
    }
    i = h;
    for (; i + 1792u < P.n_c; i += 2048u) {
        let v0 = sq_c[i + 0u];
        let v1 = sq_c[i + 256u];
        let v2 = sq_c[i + 512u];
        let v3 = sq_c[i + 768u];
        let v4 = sq_c[i + 1024u];
        let v5 = sq_c[i + 1280u];
        let v6 = sq_c[i + 1536u];
        let v7 = sq_c[i + 1792u];
        s += v0;
        s += v1;
        s += v2;
        s += v3;
        s += v4;
        s += v5;
        s += v6;
        s += v7;
    }
    for (; i < P.n_c; i += 256u) {
        s += sq_c[i];
    }
    red[h] = s;
    workgroupBarrier();
    for (var w = 128u; w > 0u; w = w / 2u) {
        if (h < w) {
            red[h] += red[h + w];
        }
        workgroupBarrier();
    }
    if (h == 0u) {
        let norm = sqrt(red[0]);
        var f = 1.0;
        if (norm > CLIP_NORM && norm < 1e30) {
            f = CLIP_NORM / norm;
        }
        step[0] = f;
    }
    workgroupBarrier();
    var q = 0.0;
    i = h;
    for (; i + 1792u < P.n_chunks; i += 2048u) {
        let v0 = sqe[i + 0u];
        let v1 = sqe[i + 256u];
        let v2 = sqe[i + 512u];
        let v3 = sqe[i + 768u];
        let v4 = sqe[i + 1024u];
        let v5 = sqe[i + 1280u];
        let v6 = sqe[i + 1536u];
        let v7 = sqe[i + 1792u];
        q += v0;
        q += v1;
        q += v2;
        q += v3;
        q += v4;
        q += v5;
        q += v6;
        q += v7;
    }
    for (; i < P.n_chunks; i += 256u) {
        q += sqe[i];
    }
    red[h] = q;
    workgroupBarrier();
    for (var w = 128u; w > 0u; w = w / 2u) {
        if (h < w) {
            red[h] += red[h + w];
        }
        workgroupBarrier();
    }
    if (h == 0u) {
        stats[0] += red[0];
    }
}
"#;

/// Runs after `K_ROW_STEP` and `K_ROW_FINISH`: stamping inside them races with the row's other cells still reading `last`.
const K_STAMP_ROWS: &str = r#"
@group(0) @binding(0) var<storage, read> touched: array<u32>;
@group(0) @binding(1) var<storage, read_write> last: array<u32>;
@group(0) @binding(2) var<uniform> P: Params;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(workgroup_id) wg: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = linear_wg(wg, nwg) * 256u + lid.x;
    if (i * P.width >= P.n_items) {
        return;
    }
    last[touched[i]] = P.t_now;
}
"#;

/// Fold the fast weights into the slow copy, and nothing else.
const K_LA_FOLD: &str = r#"
@group(0) @binding(0) var<storage, read_write> w: array<f32>;
@group(0) @binding(1) var<storage, read_write> slow: array<f32>;
@group(0) @binding(2) var<uniform> P: Params;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(workgroup_id) wg: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = linear_wg(wg, nwg) * 256u + lid.x;
    if (i >= P.n_items) {
        return;
    }
    let s = slow[i] + P.alpha * (w[i] - slow[i]);
    slow[i] = s;
    w[i] = s;
}
"#;

/// `K_LA_FOLD` for a table with a half-precision copy, one thread per column pair; `ROWS` folds only the rows stepped since the last fold (`last` past `n_a`: the rest hold fast == slow), `PACK` only writes the copy.
const K_LA_FOLD_PAIRS: &str = r#"
@group(0) @binding(0) var<storage, read_write> w: array<f32>;
@group(0) @binding(1) var<storage, read_write> slow: array<f32>;
@group(0) @binding(2) var<storage, read> last: array<u32>;
@group(0) @binding(3) var<uniform> P: Params;
@group(0) @binding(4) var<storage, read_write> w16: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(workgroup_id) wg: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = linear_wg(wg, nwg) * 256u + lid.x;
    if (2u * i >= P.n_items) {
        return;
    }
    let half = P.width / 2u;
    let row = i / half;
    let c0 = row * P.width + (i - row * half);
    let c1 = c0 + half;
    if (PACK) {
        w16[i] = pack2x16float(vec2<f32>(w[c0], w[c1]));
        return;
    }
    if (ROWS && last[row] <= P.n_a) {
        return;
    }
    let s0 = slow[c0] + P.alpha * (w[c0] - slow[c0]);
    let s1 = slow[c1] + P.alpha * (w[c1] - slow[c1]);
    slow[c0] = s0;
    slow[c1] = s1;
    w[c0] = s0;
    w[c1] = s1;
    w16[i] = pack2x16float(vec2<f32>(s0, s1));
}
"#;

/// `K_LA_FOLD_PAIRS`'s `ROWS` with a workgroup per 64 rows: the rows stepped since the last fold are listed first, then folded by the whole workgroup, so the untouched majority costs one read each.
const K_LA_FOLD_ROWS: &str = r#"
@group(0) @binding(0) var<storage, read_write> w: array<f32>;
@group(0) @binding(1) var<storage, read_write> slow: array<f32>;
@group(0) @binding(2) var<storage, read> last: array<u32>;
@group(0) @binding(3) var<uniform> P: Params;
@group(0) @binding(4) var<storage, read_write> w16: array<u32>;

var<workgroup> list: array<u32, 64>;
var<workgroup> count: atomic<u32>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(workgroup_id) wg: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    if (lid.x == 0u) {
        atomicStore(&count, 0u);
    }
    workgroupBarrier();
    let rows = P.n_items / P.width;
    let row = linear_wg(wg, nwg) * 64u + lid.x;
    if (row < rows && last[row] > P.n_a) {
        list[atomicAdd(&count, 1u)] = row;
    }
    let n = workgroupUniformLoad(&count);
    let half = P.width / 2u;
    for (var k = 0u; k < n; k++) {
        let r = list[k];
        for (var j = lid.x; j < half; j += 64u) {
            let c0 = r * P.width + j;
            let c1 = c0 + half;
            let s0 = slow[c0] + P.alpha * (w[c0] - slow[c0]);
            let s1 = slow[c1] + P.alpha * (w[c1] - slow[c1]);
            slow[c0] = s0;
            slow[c1] = s1;
            w[c0] = s0;
            w[c1] = s1;
            w16[r * half + j] = pack2x16float(vec2<f32>(s0, s1));
        }
    }
}
"#;

/// Adam over the read-out factor every stage shares; writes the step each stage's head then adds.
const K_FACTOR: &str = r#"
@group(0) @binding(0) var<storage, read> grad: array<f32>;
@group(0) @binding(1) var<storage, read> step: array<f32>;
@group(0) @binding(2) var<storage, read_write> fm: array<f32>;
@group(0) @binding(3) var<storage, read_write> fv: array<f32>;
@group(0) @binding(4) var<storage, read_write> fd: array<f32>;
@group(0) @binding(5) var<uniform> P: Params;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(workgroup_id) wg: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let j = linear_wg(wg, nwg) * 256u + lid.x;
    if (j >= SH) {
        return;
    }
    var base = D_OB;
    var sz = 1u;
    var off = 0u;
    if (j < F1) { base = D_L1W; sz = SZ0; off = j; }
    else if (j < F2) { base = D_L1B; sz = SZ1; off = j - F1; }
    else if (j < F3) { base = D_L2W; sz = SZ2; off = j - F2; }
    else if (j < F4) { base = D_L2B; sz = SZ3; off = j - F3; }
    else if (j < F5) { base = D_OW; sz = SZ4; off = j - F4; }
    var g = 0.0;
    for (var st = 0u; st < NST; st++) {
        g += grad[base + st * sz + off];
    }
    g *= step[0];
    let mm = P.b1 * fm[j] + (1.0 - P.b1) * g;
    let vv = P.b2 * fv[j] + (1.0 - P.b2) * g * g;
    fm[j] = mm;
    fv[j] = vv;
    fd[j] = -(P.lr / P.bc1) * mm / (sqrt(vv) / P.bc2s + P.eps);
}
"#;

/// AdamW over the dense vector.
const K_STEP_DENSE: &str = r#"
@group(0) @binding(0) var<storage, read_write> w: array<f32>;
@group(0) @binding(1) var<storage, read_write> m: array<f32>;
@group(0) @binding(2) var<storage, read_write> v: array<f32>;
@group(0) @binding(3) var<storage, read> grad: array<f32>;
@group(0) @binding(4) var<storage, read> step: array<f32>;
@group(0) @binding(5) var<uniform> P: Params;
@group(0) @binding(6) var<storage, read> fd: array<f32>;

fn factor_index(i: u32) -> u32 {
    if (i < D_L1B) { return (i - D_L1W) % SZ0; }
    if (i < D_L2W) { return F1 + (i - D_L1B) % SZ1; }
    if (i < D_L2B) { return F2 + (i - D_L2W) % SZ2; }
    if (i < D_OW) { return F3 + (i - D_L2B) % SZ3; }
    if (i < D_OB) { return F4 + (i - D_OW) % SZ4; }
    return F5;
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(workgroup_id) wg: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = linear_wg(wg, nwg) * 256u + lid.x;
    if (i >= N_DENSE) {
        return;
    }
    if ((P.flags & 2u) != 0u && i >= D_FTB && i < D_PAB) {
        return;
    }
    let hidden = i < D_L1B || (i >= D_L2W && i < D_L2B);
    let decay = hidden || (i >= D_OW && i < D_OB);
    let g = grad[i] * step[0];
    let mm = P.b1 * m[i] + (1.0 - P.b1) * g;
    let vv = P.b2 * v[i] + (1.0 - P.b2) * g * g;
    m[i] = mm;
    v[i] = vv;
    var d = 0.0;
    if (decay) {
        d = P.wd;
    }
    var nw = w[i] * (1.0 - d * P.lr) - (P.lr / P.bc1) * mm / (sqrt(vv) / P.bc2s + P.eps);
    if (i < D_FTB) {
        nw += fd[factor_index(i)];
    }
    if (hidden) {
        nw = clamp(nw, -SO_MAX_W, SO_MAX_W);
    }
    w[i] = nw;
}
"#;

/// Training-only factor folded into the stored weights: one read-out every stage head adds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Factors {
    pub heads: bool,
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Params {
    n_ex: u32,
    n_masks: u32,
    nfb: u32,
    n_items: u32,
    width: u32,
    rec_off: u32,
    n_chunks: u32,
    n_a: u32,
    n_b: u32,
    n_c: u32,
    flags: u32,
    t_now: u32,
    scale: f32,
    lr: f32,
    wd: f32,
    bc1: f32,
    bc2s: f32,
    alpha: f32,
    b1: f32,
    b2: f32,
    eps: f32,
    pad1: f32,
    pad2: f32,
    pad3: f32,
}

impl Params {
    fn bytes(&self) -> [u8; N_PARAMS * 4] {
        let mut out = [0u8; N_PARAMS * 4];
        let words: [u32; N_PARAMS] = [
            self.n_ex,
            self.n_masks,
            self.nfb,
            self.n_items,
            self.width,
            self.rec_off,
            self.n_chunks,
            self.n_a,
            self.n_b,
            self.n_c,
            self.flags,
            self.t_now,
            self.scale.to_bits(),
            self.lr.to_bits(),
            self.wd.to_bits(),
            self.bc1.to_bits(),
            self.bc2s.to_bits(),
            self.alpha.to_bits(),
            self.b1.to_bits(),
            self.b2.to_bits(),
            self.eps.to_bits(),
            self.pad1.to_bits(),
            self.pad2.to_bits(),
            self.pad3.to_bits(),
        ];
        for (i, w) in words.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        out
    }
}

/// Output rows per thread in `K_DENSE_TILED`, L1 then L2: 4/8 and 16/32 were slower (1.2-1.35 ms against 1.0 per batch).
const DENSE_TILE: (usize, usize) = (8, 16);

/// Bytes per read-back: the staging buffer is this size, not the largest table (2 GB).
const RB_CHUNK: usize = 64 << 20;

/// Threads per table when building a batch's CSRs.
const CSR_PARTS: usize = 4;

/// A CSR over one sparse table for one batch: which rows the batch touched, and which examples touched each.
struct Csr {
    counts: Vec<u32>,
    rowptr: Vec<u32>,
    exids: Vec<u32>,
    /// Row segments of at most `SEG` examples, four words each: touched row, span start and end in `exids`, and the partial-sum slot or `NO_PART` when the row is one segment.
    segs: Vec<u32>,
    /// Rows of more than one segment, three words each: touched row and its partial-sum slot range.
    multi: Vec<u32>,
    /// The rows the batch touched, ascending.
    touched: Vec<u32>,
    /// `(row << 32) | example` pairs, binned by the thread that read them and the row range that owns them (`parts * parts`).
    bins: Vec<Vec<u64>>,
    /// Per row range: the rows it touched and their running example counts.
    part_rows: Vec<Vec<u32>>,
    part_ends: Vec<Vec<u32>>,
}

impl Csr {
    fn new(n_rows: usize) -> Csr {
        Csr {
            counts: vec![0; n_rows],
            rowptr: Vec::new(),
            exids: Vec::new(),
            segs: Vec::new(),
            multi: Vec::new(),
            touched: Vec::new(),
            bins: Vec::new(),
            part_rows: Vec::new(),
            part_ends: Vec::new(),
        }
    }

    /// Build from `(row, example)` pairs given as a row per `(example, mask)` cell of `rows`, `stride` per example.
    /// Each of `parts` threads bins its slice of the examples by row range, then each range counts and fills from the bins in example order, so every row's examples stay ascending whatever `parts` is.
    fn build(
        &mut self,
        rows: &[u32],
        n_ex: usize,
        stride: usize,
        n_masks: usize,
        row_off: impl Fn(usize) -> u32 + Sync,
        parts: usize,
    ) {
        let parts = parts.max(1);
        let span = self.counts.len().div_ceil(parts);
        self.bins.resize_with(parts * parts, Vec::new);
        self.part_rows.resize_with(parts, Vec::new);
        self.part_ends.resize_with(parts, Vec::new);
        let per_ex = n_ex.div_ceil(parts).max(1);
        std::thread::scope(|scope| {
            for (t, bins) in self.bins.chunks_mut(parts).enumerate() {
                let row_off = &row_off;
                scope.spawn(move || {
                    for b in bins.iter_mut() {
                        b.clear();
                    }
                    for e in t * per_ex..((t + 1) * per_ex).min(n_ex) {
                        let off = row_off(e);
                        for &f in &rows[e * stride..e * stride + n_masks] {
                            let r = f + off;
                            bins[r as usize / span].push((r as u64) << 32 | e as u64);
                        }
                    }
                });
            }
        });
        let bins = &self.bins;
        std::thread::scope(|scope| {
            for (((b, cnt), touched), ends) in self
                .counts
                .chunks_mut(span)
                .enumerate()
                .zip(self.part_rows.iter_mut())
                .zip(self.part_ends.iter_mut())
            {
                scope.spawn(move || {
                    let lo = b * span;
                    for t in 0..parts {
                        for &p in &bins[t * parts + b] {
                            cnt[(p >> 32) as usize - lo] += 1;
                        }
                    }
                    touched.clear();
                    ends.clear();
                    let mut total = 0u32;
                    for (i, c) in cnt.iter_mut().enumerate() {
                        if *c == 0 {
                            continue;
                        }
                        touched.push((lo + i) as u32);
                        total += *c;
                        ends.push(total);
                        *c = total - *c;
                    }
                });
            }
        });
        self.touched.clear();
        self.rowptr.clear();
        self.rowptr.push(0);
        let mut bases = Vec::with_capacity(parts);
        let mut total = 0u32;
        for (rows, ends) in self.part_rows.iter().zip(&self.part_ends) {
            bases.push(total as usize);
            self.touched.extend_from_slice(rows);
            self.rowptr.extend(ends.iter().map(|&e| total + e));
            total += ends.last().copied().unwrap_or(0);
        }
        self.segs.clear();
        self.multi.clear();
        let mut n_part = 0u32;
        for (t, w) in self.rowptr.windows(2).enumerate() {
            let (lo, hi) = (w[0], w[1]);
            if hi - lo <= SEG {
                self.segs.extend_from_slice(&[t as u32, lo, hi, NO_PART]);
                continue;
            }
            let first = n_part;
            for a in (lo..hi).step_by(SEG as usize) {
                self.segs
                    .extend_from_slice(&[t as u32, a, hi.min(a + SEG), n_part]);
                n_part += 1;
            }
            self.multi.extend_from_slice(&[t as u32, first, n_part]);
        }
        self.exids.resize(total as usize, 0);
        std::thread::scope(|scope| {
            let mut rest = &mut self.exids[..];
            for (b, (cnt, touched)) in self
                .counts
                .chunks_mut(span)
                .zip(self.part_rows.iter())
                .enumerate()
            {
                let end = bases.get(b + 1).copied().unwrap_or(total as usize);
                let (mine, tail) = rest.split_at_mut(end - bases[b]);
                rest = tail;
                scope.spawn(move || {
                    let lo = b * span;
                    for t in 0..parts {
                        for &p in &bins[t * parts + b] {
                            let c = &mut cnt[(p >> 32) as usize - lo];
                            mine[*c as usize] = p as u32;
                            *c += 1;
                        }
                    }
                    for &r in touched {
                        cnt[r as usize - lo] = 0;
                    }
                });
            }
        });
    }

    fn n_segs(&self) -> usize {
        self.segs.len() / 4
    }

    fn n_multi(&self) -> usize {
        self.multi.len() / 3
    }

    fn n_touched(&self) -> usize {
        self.touched.len()
    }
}

/// One batch's inputs, prepared on the CPU.
struct Batch {
    n: usize,
    inp: Vec<u32>,
    stage_off: Vec<u32>,
    ft: Csr,
    pa: Csr,
}

struct Binds {
    factor: wgpu::BindGroup,
    fwd: wgpu::BindGroup,
    dense_fb: wgpu::BindGroup,
    dense_t: wgpu::BindGroup,
    row_ft: wgpu::BindGroup,
    fin_ft: wgpu::BindGroup,
    row_pa: wgpu::BindGroup,
    fin_pa: wgpu::BindGroup,
    bias: wgpu::BindGroup,
    dense_tiled: wgpu::BindGroup,
    dense: wgpu::BindGroup,
    fin: wgpu::BindGroup,
    stamp_ft: wgpu::BindGroup,
    stamp_pa: wgpu::BindGroup,
    fold: [wgpu::BindGroup; 3],
    fold_rows: [wgpu::BindGroup; 2],
    step_dense: wgpu::BindGroup,
}

#[derive(Clone, Copy)]
struct Sizes {
    n: usize,
    chunks: usize,
    dense_wg: usize,
}

#[derive(Clone, Copy)]
struct Steps {
    la_fold: bool,
    la_prime: bool,
}

struct Kernel {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

/// Per-kernel GPU time under `KUROOBI_GPU_PROF=1`: every `prof_every()`th batch runs each kernel in its own pass bracketed by timestamps and is drained on the spot, so the sampled batches cost a little extra and the rest run untouched.
struct Prof {
    qs: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    rb: wgpu::Buffer,
    period_ns: f32,
    /// Summed nanoseconds per kernel and how many samples each has.
    acc: [f64; PROF_N],
    samples: [u32; PROF_N],
}

/// Low bits of a batch-order key that hold the example's position in the minibatch.
const KEY_EX_BITS: u32 = 20;

/// Sampling interval in batches; `KUROOBI_GPU_PROF=<n>` overrides it.
fn prof_every() -> u32 {
    static EVERY: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        std::env::var("KUROOBI_GPU_PROF")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n| n > 1)
            .unwrap_or(32)
    })
}
const PROF_NAMES: [&str; PROF_N] = [
    "gather",
    "row_ft",
    "row_pa",
    "fin_ft",
    "fin_pa",
    "bias_part",
    "dense_tiled",
    "dense_grad",
    "finalize",
    "step_ft",
    "step_pa",
    "step_dense",
    "step_ft_la",
    "step_pa_la",
    "step_dense_la",
    "dense_fb",
];
const PROF_N: usize = 16;
/// Pass index of the first step kernel, and the offset to its Lookahead-sync twin.
const PROF_STEP: usize = 9;
const UNTIMED: usize = PROF_N;
const PROF_LA: usize = 3;

pub struct GpuTrainer<D: Dims = MainDims> {
    dims: std::marker::PhantomData<D>,
    device: wgpu::Device,
    heads_only: bool,
    prof: Option<Prof>,
    queue: wgpu::Queue,
    k_gather: Kernel,
    k_dense_fb: Kernel,
    k_dense_t: Kernel,
    b_dense_t: wgpu::Buffer,
    /// `K_ROW_STEP` for the accumulator, then the phase-adaptive table.
    k_row_step: [Kernel; 2],
    k_row_finish: Kernel,
    k_bias_part: Kernel,
    k_dense_tiled: Kernel,
    k_dense_grad: Kernel,
    k_finalize: Kernel,
    k_stamp_rows: Kernel,
    k_la_fold: Kernel,
    /// Full fold, then the rows-only fold.
    k_fold_pairs: [Kernel; 2],
    k_pack16: Kernel,
    k_fold_rows: Kernel,
    k_step_dense: Kernel,
    k_factor: Kernel,
    factors: Factors,
    /// Adam moments and the latest step of the shared read-out; zero and unused without `factors.heads`.
    b_factor: [wgpu::Buffer; 3],
    /// Force the dense step (measurement; see the dispatch).
    /// Seconds spent building the CSRs (measurement).
    n_masks: usize,
    nfb: usize,
    ft_rows: usize,
    pa_rows: usize,
    batch: usize,

    b_ft: wgpu::Buffer,
    /// Adam's moments of `b_ft`, bfloat16 `m | v << 16` per cell.
    b_ft_mv: wgpu::Buffer,
    b_pa: wgpu::Buffer,
    /// Half-precision copies of `b_ft`/`b_pa` the forward pass reads, a word per column pair (h, h + width / 2).
    b_ft16: wgpu::Buffer,
    b_pa16: wgpu::Buffer,
    b_pa_mv: wgpu::Buffer,
    b_dense: wgpu::Buffer,
    b_dense_m: wgpu::Buffer,
    b_dense_v: wgpu::Buffer,
    la_slow: [wgpu::Buffer; 3],
    b_inp: wgpu::Buffer,
    b_rec: wgpu::Buffer,
    b_gq: wgpu::Buffer,
    b_stage_off: wgpu::Buffer,
    b_ft_segs: wgpu::Buffer,
    b_ft_multi: wgpu::Buffer,
    b_ft_part: wgpu::Buffer,
    b_ft_exids: wgpu::Buffer,
    b_ft_touch: wgpu::Buffer,
    b_ft_last: wgpu::Buffer,
    b_ft_sq: wgpu::Buffer,
    b_pa_segs: wgpu::Buffer,
    b_pa_multi: wgpu::Buffer,
    b_pa_part: wgpu::Buffer,
    b_pa_exids: wgpu::Buffer,
    b_pa_touch: wgpu::Buffer,
    b_pa_last: wgpu::Buffer,
    b_pa_sq: wgpu::Buffer,
    b_part: wgpu::Buffer,
    b_sqe: wgpu::Buffer,
    b_dense_grad: wgpu::Buffer,
    b_dense_sq: wgpu::Buffer,
    b_step: wgpu::Buffer,
    b_stats: wgpu::Buffer,
    /// Staging for every read-back, `RB_CHUNK` at a time.
    rb: wgpu::Buffer,
    u_fwd: wgpu::Buffer,
    u_row_ft: wgpu::Buffer,
    u_row_pa: wgpu::Buffer,
    u_bias: wgpu::Buffer,
    u_dense: wgpu::Buffer,
    u_fin: wgpu::Buffer,
    u_fin_ft: wgpu::Buffer,
    u_fin_pa: wgpu::Buffer,
    u_step_ft: wgpu::Buffer,
    u_step_pa: wgpu::Buffer,
    /// The fold sweeps whole tables, so it cannot share the step's sizes.
    u_fold_ft: wgpu::Buffer,
    u_fold_pa: wgpu::Buffer,
    u_fold_dense: wgpu::Buffer,
    u_step_dense: wgpu::Buffer,

    beta1: f32,
    beta2: f32,
    eps: f32,
    t: u32,
    la_k: u32,
    la_alpha: f32,
    la_step: u32,
    la_primed: bool,
    /// The step of this trainer's last fold; before the first, a fold covers every row (it also turns a loaded -0.0 into +0.0, as every later full fold would).
    la_folded_at: Option<u32>,
    pending: std::collections::VecDeque<wgpu::SubmissionIndex>,
    /// Prepared on a worker thread while the GPU runs; three so the worker never waits on the submit loop.
    batches: Vec<Batch>,
    scratch: Vec<u32>,
}

fn block_on<F: std::future::Future>(fut: F) -> F::Output {
    use std::task::{Context, Poll, Waker};
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    let mut fut = std::pin::pin!(fut);
    loop {
        if let Poll::Ready(v) = fut.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::yield_now();
    }
}

fn dispatch_dims(n_wg: usize) -> (u32, u32) {
    let n = n_wg.max(1) as u32;
    let x = n.min(MAX_WG);
    (x, n.div_ceil(x))
}

fn u32s(v: &[u32]) -> &[u8] {
    bytemuck::cast_slice(v)
}

impl<D: Dims> GpuTrainer<D> {
    pub fn new(
        nn: &NnueOf<D>,
        batch: usize,
        adam: &AdamState,
        lookahead: (u32, f32),
        factors: Factors,
    ) -> Self {
        const {
            assert!(
                D::SKIP <= WG && WG.is_multiple_of(D::ACC) && WG.is_multiple_of(D::PA),
                "a workgroup holds a whole number of rows of either table"
            );
            assert!(
                D::PA.is_multiple_of(2),
                "the half-precision copies pack column pairs"
            );
            assert!(
                D::L1.is_multiple_of(4)
                    && D::L2.is_multiple_of(4)
                    && D::SKIP.is_multiple_of(4)
                    && D::R_DPA.is_multiple_of(4)
                    && D::PA.is_multiple_of(8)
                    && D::R_XIN.is_multiple_of(4)
                    && D::R_A1.is_multiple_of(4)
                    && D::R_V2.is_multiple_of(4)
                    && D::R_DL1.is_multiple_of(4),
                "K_DENSE_FB reads and writes these in vec4s"
            );
        }
        assert_eq!(nn.pa.len(), D::PA_BUCKETS * nn.n_features * D::PA);

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .expect("no GPU adapter");
        let info = adapter.get_info();
        let limits = adapter.limits();
        eprintln!(
            "gpu: {} ({:?}), max buffer {} MB, max binding {} MB",
            info.name,
            info.backend,
            limits.max_buffer_size >> 20,
            limits.max_storage_buffer_binding_size >> 20
        );
        let want_prof = std::env::var_os("KUROOBI_GPU_PROF").is_some();
        let ts = wgpu::Features::TIMESTAMP_QUERY;
        let with_ts = want_prof && adapter.features().contains(ts);
        if want_prof && !with_ts {
            eprintln!("gpu: no timestamp queries on this adapter; kernel times unavailable");
        }
        assert!(
            adapter.features().contains(wgpu::Features::SUBGROUP),
            "the kernels reduce with subgroup operations, which this adapter lacks"
        );
        let mut features = wgpu::Features::SUBGROUP;
        if with_ts {
            features |= ts;
        }
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("nnue_train"),
            required_features: features,
            required_limits: limits.clone(),
            ..Default::default()
        }))
        .expect("GPU device");

        let pre = prelude::<D>();
        let make = |src: &str, label: &str| -> Kernel {
            let module = unsafe {
                device.create_shader_module_trusted(
                    wgpu::ShaderModuleDescriptor {
                        label: Some(label),
                        source: wgpu::ShaderSource::Wgsl(format!("{pre}{src}").into()),
                    },
                    wgpu::ShaderRuntimeChecks::unchecked(),
                )
            };
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
            let layout = pipeline.get_bind_group_layout(0);
            Kernel { pipeline, layout }
        };
        let k_gather = make(K_GATHER, "gather");
        let k_dense_t = make(&format!("{T_LAYOUT}{K_DENSE_T}"), "dense_t");
        let k_dense_fb = make(&format!("{T_LAYOUT}{K_DENSE_FB}"), "dense_fb");
        let row_step_src = |w: usize| {
            format!(
                "const PER: u32 = {}u;\nconst W: u32 = {w}u;\nconst TREE: bool = {};\n{ADAM_FNS}{K_ROW_STEP}",
                WG / (w / 4),
                w / 4 < 64
            )
        };
        let k_row_step = [
            make(&row_step_src(D::ACC), "row_step_ft"),
            make(&row_step_src(D::PA), "row_step_pa"),
        ];
        let k_row_finish = make(&format!("{ADAM_FNS}{K_ROW_FINISH}"), "row_finish");
        let k_bias_part = make(K_BIAS_PART, "bias_part");
        let k_dense_tiled = make(K_DENSE_TILED, "dense_tiled");
        let k_dense_grad = make(K_DENSE_GRAD, "dense_grad");
        let k_finalize = make(K_FINALIZE, "finalize");
        let k_stamp_rows = make(K_STAMP_ROWS, "stamp_rows");
        let k_la_fold = make(K_LA_FOLD, "la_fold");
        let fold_pairs = |rows: bool, pack: bool| {
            make(
                &format!(
                    "const ROWS: bool = {rows};\nconst PACK: bool = {pack};\n{K_LA_FOLD_PAIRS}"
                ),
                "la_fold_pairs",
            )
        };
        let k_fold_pairs = [fold_pairs(false, false), fold_pairs(true, false)];
        let k_fold_rows = make(K_LA_FOLD_ROWS, "la_fold_rows");
        let k_pack16 = fold_pairs(false, true);
        let k_step_dense = make(K_STEP_DENSE, "step_dense");
        let k_factor = make(K_FACTOR, "factor");

        let n_masks = nn.n_masks;
        let nfb = nn.n_features;
        let ft_rows = nn.ft.len() / D::ACC;
        let pa_rows = nn.pa.len() / D::PA;
        let st = wgpu::BufferUsages::STORAGE;
        let upload = |label: &str, data: &[f32], usage: wgpu::BufferUsages| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(data),
                usage,
            })
        };
        let upload_u32 = |label: &str, data: &[u32], usage: wgpu::BufferUsages| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(data),
                usage,
            })
        };
        let zeros = |label: &str, n: usize, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (n.max(1) * 4) as u64,
                usage,
                mapped_at_creation: false,
            })
        };
        let so = net_so(nn);
        assert_eq!(
            so.iter().map(|t| t.len()).sum::<usize>() + nn.ft_bias.len() + nn.pa_bias.len(),
            D::N_DENSE
        );
        let dense = pack_dense::<D, _>(&so, &nn.ft_bias, &nn.pa_bias);

        let wu = st | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let b_ft = upload("ft", &nn.ft, wu);
        let b_pa = upload("pa", &nn.pa, wu);
        let b_ft16 = zeros("ft16", nn.ft.len() / 2, st);
        let b_pa16 = zeros("pa16", nn.pa.len() / 2, st);
        let b_dense = upload("dense", &dense, wu);
        let sr = st | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let upload_mv = |label: &str, m: &[f32], v: &[f32]| {
            let b = zeros(label, m.len(), sr);
            const PER: usize = 16 << 20;
            for (i, (m, v)) in m.chunks(PER).zip(v.chunks(PER)).enumerate() {
                let words: Vec<u32> = m.iter().zip(v).map(|(&m, &v)| pack_mv(m, v)).collect();
                queue.write_buffer(&b, (i * PER * 4) as u64, bytemuck::cast_slice(&words));
                queue.submit([]);
            }
            b
        };
        let b_ft_mv = upload_mv("ft_mv", &adam.m_ft, &adam.v_ft);
        let b_pa_mv = upload_mv("pa_mv", &adam.m_pa, &adam.v_pa);
        let b_dense_m = upload(
            "dense_m",
            &pack_dense::<D, _>(&adam.m_so, &adam.m_ft_bias, &adam.m_pa_bias),
            sr,
        );
        let b_dense_v = upload(
            "dense_v",
            &pack_dense::<D, _>(&adam.v_so, &adam.v_ft_bias, &adam.v_pa_bias),
            sr,
        );
        let mut la_primed = false;
        let la_slow = if lookahead.0 > 0 {
            let dst = st | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
            let held: Option<(&[f32], &[f32], Vec<f32>)> = match &adam.la_slow[..] {
                // `NnueOf::trainable_tables` order.
                [ft, ft_bias, pa, pa_bias, so @ ..] => {
                    Some((ft, pa, pack_dense::<D, _>(so, ft_bias, pa_bias)))
                }
                // Checkpoints from before the GPU's state took the CPU's shape.
                [ft, pa, dense] => Some((ft, pa, dense.clone())),
                _ => None,
            };
            let held = held.filter(|(ft, pa, dense)| {
                ft.len() == nn.ft.len() && pa.len() == nn.pa.len() && dense.len() == D::N_DENSE
            });
            la_primed = held.is_some();
            if let Some((ft, pa, dense)) = held {
                [
                    upload("ft_slow", ft, dst),
                    upload("pa_slow", pa, dst),
                    upload("dense_slow", &dense, dst),
                ]
            } else {
                [
                    zeros("ft_slow", nn.ft.len(), dst),
                    zeros("pa_slow", nn.pa.len(), dst),
                    zeros("dense_slow", D::N_DENSE, dst),
                ]
            }
        } else {
            [
                zeros("ft_slow", 1, st),
                zeros("pa_slow", 1, st),
                zeros("dense_slow", 1, st),
            ]
        };

        let in_stride = n_masks + 3;
        let max_occ = batch * n_masks;
        let ft_touch_max = ft_rows.min(max_occ);
        let pa_touch_max = pa_rows.min(max_occ);
        let sd = st | wgpu::BufferUsages::COPY_DST;
        let b_inp = zeros("inp", batch * in_stride, sd);
        let b_rec = zeros("rec", batch * D::REC, st);
        let b_gq = zeros("gq", batch * (D::ACC + D::PA) / 4, st);
        let b_stage_off = zeros("stage_off", SO_STAGES + 1, sd);
        let b_dense_t = zeros("dense_t", SO_STAGES * D::T_STAGE * 4, st);
        let seg_max = |touch_max: usize| touch_max + max_occ / SEG as usize;
        let part_max = 2 * max_occ / SEG as usize;
        let b_ft_segs = zeros("ft_segs", 4 * seg_max(ft_touch_max), sd);
        let b_ft_multi = zeros("ft_multi", 3 * part_max, sd);
        let b_ft_part = zeros("ft_part", part_max * D::ACC, st);
        let b_ft_exids = zeros("ft_exids", max_occ, sd);
        let b_ft_touch = zeros("ft_touch", ft_touch_max, sd);
        let b_ft_last = upload_u32("ft_last", &adam.ft_last, sd | wgpu::BufferUsages::COPY_SRC);
        let b_ft_sq = zeros("ft_sq", ft_touch_max, st);
        let b_pa_segs = zeros("pa_segs", 4 * seg_max(pa_touch_max), sd);
        let b_pa_multi = zeros("pa_multi", 3 * part_max, sd);
        let b_pa_part = zeros("pa_part", part_max * D::PA, st);
        let b_pa_exids = zeros("pa_exids", max_occ, sd);
        let b_pa_touch = zeros("pa_touch", pa_touch_max, sd);
        let b_pa_last = upload_u32("pa_last", &adam.pa_last, sd | wgpu::BufferUsages::COPY_SRC);
        let b_pa_sq = zeros("pa_sq", pa_touch_max, st);
        let n_chunks_max = batch.div_ceil(CHUNK);
        let b_part = zeros("part", n_chunks_max * D::PART, st);
        let b_sqe = zeros("sqe", n_chunks_max, st);
        let b_dense_grad = zeros("dense_grad", D::N_DENSE, st);
        let b_dense_sq = zeros("dense_sq", D::N_DENSE.div_ceil(WG), st);
        // The row kernels read the factor the step before left (`AdamState::clip`); K_FINALIZE then overwrites it for the dense step.
        let b_step = upload(
            "step",
            &[adam.clip, 0.0, 0.0, 0.0],
            st | wgpu::BufferUsages::COPY_SRC,
        );
        let b_stats = zeros(
            "stats",
            4,
            st | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        );
        let uni = || {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("params"),
                size: (N_PARAMS * 4) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: RB_CHUNK as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let moment = |label: &str, held: &[f32]| {
            if factors.heads && held.len() == D::FACTOR_LEN {
                upload(label, held, st | wgpu::BufferUsages::COPY_SRC)
            } else {
                zeros(label, D::FACTOR_LEN, st | wgpu::BufferUsages::COPY_SRC)
            }
        };
        let b_factor = [
            moment("factor_m", &adam.m_factor),
            moment("factor_v", &adam.v_factor),
            zeros("factor_step", D::FACTOR_LEN, st),
        ];

        let mk_batch = || Batch {
            n: 0,
            inp: vec![0; batch * in_stride],
            stage_off: vec![0; SO_STAGES + 1],
            ft: Csr::new(ft_rows),
            pa: Csr::new(pa_rows),
        };
        let (u_fwd, u_row_ft, u_row_pa, u_fin_ft, u_fin_pa, u_bias, u_dense, u_fin) =
            (uni(), uni(), uni(), uni(), uni(), uni(), uni(), uni());
        let (u_step_ft, u_step_pa, u_step_dense) = (uni(), uni(), uni());
        let (u_fold_ft, u_fold_pa, u_fold_dense) = (uni(), uni(), uni());
        let prof = with_ts.then(|| {
            let n = 2 * PROF_N as u32;
            Prof {
                qs: device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("prof"),
                    ty: wgpu::QueryType::Timestamp,
                    count: n,
                }),
                resolve: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("prof_resolve"),
                    size: 8 * n as u64,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }),
                rb: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("prof_rb"),
                    size: 8 * n as u64,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                period_ns: queue.get_timestamp_period(),
                acc: [0.0; PROF_N],
                samples: [0; PROF_N],
            }
        });
        let me = GpuTrainer {
            dims: std::marker::PhantomData,
            device,
            prof,
            queue,
            k_gather,
            k_dense_fb,
            k_dense_t,
            b_dense_t,
            k_row_step,
            k_row_finish,
            k_bias_part,
            k_dense_tiled,
            k_dense_grad,
            k_finalize,
            k_stamp_rows,
            k_la_fold,
            k_fold_pairs,
            k_pack16,
            k_fold_rows,
            k_step_dense,
            k_factor,
            factors,
            b_factor,
            n_masks,
            nfb,
            ft_rows,
            pa_rows,
            batch,
            b_ft,
            b_ft_mv,
            b_pa,
            b_ft16,
            b_pa16,
            b_pa_mv,
            b_dense,
            b_dense_m,
            b_dense_v,
            la_slow,
            b_inp,
            b_rec,
            b_gq,
            b_stage_off,
            b_ft_segs,
            b_ft_multi,
            b_ft_part,
            b_ft_exids,
            b_ft_touch,
            b_ft_last,
            b_ft_sq,
            b_pa_segs,
            b_pa_multi,
            b_pa_part,
            b_pa_exids,
            b_pa_touch,
            b_pa_last,
            b_pa_sq,
            b_part,
            b_sqe,
            b_dense_grad,
            b_dense_sq,
            b_step,
            b_stats,
            rb,
            u_fwd,
            u_row_ft,
            u_row_pa,
            u_bias,
            u_dense,
            u_fin,
            u_fin_ft,
            u_fin_pa,
            u_step_ft,
            heads_only: false,
            u_step_pa,
            u_fold_ft,
            u_fold_pa,
            u_fold_dense,
            u_step_dense,
            beta1: adam.beta1,
            beta2: adam.beta2,
            eps: adam.eps,
            t: adam.t,
            la_k: lookahead.0,
            la_alpha: lookahead.1,
            la_step: adam.la_step,
            la_primed,
            la_folded_at: None,
            pending: Default::default(),
            batches: (0..3).map(|_| mk_batch()).collect(),
            scratch: vec![0; batch * in_stride],
        };
        me.pack_copies();
        me
    }

    /// Fill the half-precision copies from the tables, once; the step and fold kernels keep them in step after.
    fn pack_copies(&self) {
        let mut enc = self.device.create_command_encoder(&Default::default());
        let tables = [
            (
                &self.b_ft,
                &self.b_ft_mv,
                &self.b_ft_last,
                &self.b_ft16,
                self.ft_rows,
                D::ACC,
            ),
            (
                &self.b_pa,
                &self.b_pa_mv,
                &self.b_pa_last,
                &self.b_pa16,
                self.pa_rows,
                D::PA,
            ),
        ];
        let mut keep = Vec::new();
        for (w, unused, last, w16, rows, width) in tables {
            let u = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("params"),
                    contents: &Params {
                        n_items: (rows * width) as u32,
                        width: width as u32,
                        ..Default::default()
                    }
                    .bytes(),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let bg = self.bind(&self.k_pack16, &[w, unused, last, &u, w16]);
            let mut pass = enc.begin_compute_pass(&Default::default());
            let (x, y) = dispatch_dims((rows * width / 2).div_ceil(WG));
            pass.set_pipeline(&self.k_pack16.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(x, y, 1);
            drop(pass);
            keep.push(u);
        }
        self.queue.submit([enc.finish()]);
    }

    /// Steps only the per-stage head and the phase-adaptive layer; the transformer and its bias stay as loaded.
    pub fn set_heads_only(&mut self, on: bool) {
        self.heads_only = on;
    }

    fn bind(&self, k: &Kernel, bufs: &[&wgpu::Buffer]) -> wgpu::BindGroup {
        let entries: Vec<wgpu::BindGroupEntry> = bufs
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &k.layout,
            entries: &entries,
        })
    }

    /// Fill `b` from `examples`: symmetry draw, feature rows, stage sort, both CSRs. Returns the seconds the CSRs took.
    #[allow(clippy::too_many_arguments)]
    fn prepare(
        nn: &NnueOf<D>,
        examples: &[Example],
        b: &mut Batch,
        scratch: &mut [u32],
        (nm, nfb): (usize, u32),
        threads: usize,
        sym: SymPlan,
        bno: u64,
    ) -> f64 {
        let n = examples.len();
        let stride = nm + 3;
        let scratch = &mut scratch[..n * stride];
        let threads = threads.max(1);
        let per = n.div_ceil(threads).max(1);
        assert!(n <= 1 << KEY_EX_BITS, "minibatch over {}", 1 << KEY_EX_BITS);
        let mut keys = vec![0u128; n];
        std::thread::scope(|scope| {
            for (ti, ((exs, out), ks)) in examples
                .chunks(per)
                .zip(scratch.chunks_mut(per * stride))
                .zip(keys.chunks_mut(per))
                .enumerate()
            {
                scope.spawn(move || {
                    let mut rs = sym.stream((ti as u64 + 1) * 0x1000 + bno + 1);
                    for (i, ((ex, o), k)) in
                        exs.iter().zip(out.chunks_mut(stride)).zip(ks).enumerate()
                    {
                        let ex = sym.apply(ex, &mut rs);
                        let board = ex.board();
                        let stage = crate::nnue::stage(&board);
                        let ix = nn.indices(ex.black, ex.white);
                        let f = nn.features_black(&ix);
                        o[..nm].copy_from_slice(&f[..nm]);
                        o[nm] = stage as u32;
                        o[nm + 1] = mob_unit(NnueOf::<D>::mob_index(&board)).to_bits();
                        o[nm + 2] = ex.score.to_bits();
                        let e = (ti * per + i) as u128;
                        *k = (so_stage(stage) as u128) << (KEY_EX_BITS + 96)
                            | u128::from(o[0]) << (KEY_EX_BITS + 64)
                            | u128::from(o[1]) << (KEY_EX_BITS + 32)
                            | u128::from(o[2]) << KEY_EX_BITS
                            | e;
                    }
                });
            }
        });
        b.n = n;
        let mut cnt = [0u32; SO_STAGES + 1];
        for k in &keys {
            cnt[(k >> (KEY_EX_BITS + 96)) as usize + 1] += 1;
        }
        for s in 0..SO_STAGES {
            cnt[s + 1] += cnt[s];
        }
        b.stage_off.copy_from_slice(&cnt);
        let mut order = vec![0u128; n];
        let mut fill = cnt;
        for &k in &keys {
            let s = (k >> (KEY_EX_BITS + 96)) as usize;
            order[fill[s] as usize] = k;
            fill[s] += 1;
        }
        // Stages never straddle a chunk, so sorting each chunk sorts the whole.
        let mut cuts = vec![0usize];
        for &at in &cnt[1..SO_STAGES] {
            let at = at as usize;
            if at >= cuts.last().unwrap() + per && at < n {
                cuts.push(at);
            }
        }
        cuts.push(n);
        let scratch = &*scratch;
        std::thread::scope(|scope| {
            let mut rest = &mut order[..];
            let mut out = &mut b.inp[..n * stride];
            for w in cuts.windows(2) {
                let (ks, r) = rest.split_at_mut(w[1] - w[0]);
                let (os, ro) = out.split_at_mut((w[1] - w[0]) * stride);
                rest = r;
                out = ro;
                scope.spawn(move || {
                    ks.sort_unstable();
                    for (k, o) in ks.iter().zip(os.chunks_mut(stride)) {
                        let e = (*k as usize) & ((1 << KEY_EX_BITS) - 1);
                        o.copy_from_slice(&scratch[e * stride..e * stride + stride]);
                    }
                });
            }
        });
        let inp = &b.inp[..n * stride];
        let t_csr = std::time::Instant::now();
        let (ft, pa) = (&mut b.ft, &mut b.pa);
        std::thread::scope(|scope| {
            scope.spawn(|| ft.build(inp, n, stride, nm, |_| 0, CSR_PARTS));
            pa.build(
                inp,
                n,
                stride,
                nm,
                |e| D::pa_bucket(inp[e * stride + nm] as usize) as u32 * nfb,
                CSR_PARTS,
            );
        });
        t_csr.elapsed().as_secs_f64()
    }

    /// Upload `b` and record one optimizer step.
    fn submit(&mut self, b: &Batch, lr: f32, wd: f32) -> wgpu::SubmissionIndex {
        let n = b.n;
        let stride = self.n_masks + 3;
        let q = &self.queue;
        q.write_buffer(&self.b_inp, 0, u32s(&b.inp[..n * stride]));
        q.write_buffer(&self.b_stage_off, 0, u32s(&b.stage_off));
        q.write_buffer(&self.b_ft_segs, 0, u32s(&b.ft.segs));
        q.write_buffer(&self.b_ft_multi, 0, u32s(&b.ft.multi));
        q.write_buffer(&self.b_ft_exids, 0, u32s(&b.ft.exids));
        q.write_buffer(&self.b_ft_touch, 0, u32s(&b.ft.touched));
        q.write_buffer(&self.b_pa_segs, 0, u32s(&b.pa.segs));
        q.write_buffer(&self.b_pa_multi, 0, u32s(&b.pa.multi));
        q.write_buffer(&self.b_pa_exids, 0, u32s(&b.pa.exids));
        q.write_buffer(&self.b_pa_touch, 0, u32s(&b.pa.touched));

        self.t += 1;
        let mut la_prime = false;
        let mut la_fold = false;
        if self.la_k > 0 {
            self.la_step = self.la_step.wrapping_add(1);
            if self.la_step.is_multiple_of(self.la_k) {
                la_prime = !self.la_primed;
                la_fold = self.la_primed;
                self.la_primed = true;
            }
        }
        let n_chunks = n.div_ceil(CHUNK);
        let n_dense_wg = self.upload_uniforms(b, lr, wd, la_fold);
        let bg = self.binds();
        let dims = Sizes {
            n,
            chunks: n_chunks,
            dense_wg: n_dense_wg,
        };
        let steps = Steps { la_fold, la_prime };
        self.encode(b, &bg, dims, steps)
    }

    fn upload_uniforms(&self, b: &Batch, lr: f32, wd: f32, la_fold: bool) -> usize {
        let n = b.n;
        let q = &self.queue;
        let bc1 = 1.0 - self.beta1.powi(self.t as i32);
        let bc2s = (1.0 - self.beta2.powi(self.t as i32)).sqrt();
        let scale = 1.0 / n as f32;
        let n_chunks = n.div_ceil(CHUNK);
        let base = Params {
            n_ex: n as u32,
            n_masks: self.n_masks as u32,
            nfb: self.nfb as u32,
            n_chunks: n_chunks as u32,
            scale,
            lr,
            wd,
            bc1,
            bc2s,
            b1: self.beta1,
            b2: self.beta2,
            eps: self.eps,
            t_now: self.t,
            ..Default::default()
        };
        q.write_buffer(&self.u_fwd, 0, &base.bytes());
        q.write_buffer(
            &self.u_row_ft,
            0,
            &Params {
                n_items: b.ft.n_segs() as u32,
                width: D::ACC as u32,
                rec_off: 0,
                flags: self.heads_only as u32,
                ..base
            }
            .bytes(),
        );
        q.write_buffer(
            &self.u_fin_ft,
            0,
            &Params {
                n_items: b.ft.n_multi() as u32,
                width: D::ACC as u32,
                flags: self.heads_only as u32,
                ..base
            }
            .bytes(),
        );
        q.write_buffer(
            &self.u_row_pa,
            0,
            &Params {
                n_items: b.pa.n_segs() as u32,
                width: D::PA as u32,
                rec_off: (D::ACC / 4) as u32,
                ..base
            }
            .bytes(),
        );
        q.write_buffer(
            &self.u_fin_pa,
            0,
            &Params {
                n_items: b.pa.n_multi() as u32,
                width: D::PA as u32,
                ..base
            }
            .bytes(),
        );
        q.write_buffer(&self.u_bias, 0, &base.bytes());
        q.write_buffer(&self.u_dense, 0, &base.bytes());
        let n_dense_wg = D::N_DENSE.div_ceil(WG);
        q.write_buffer(
            &self.u_fin,
            0,
            &Params {
                n_a: b.ft.n_touched() as u32,
                n_b: b.pa.n_touched() as u32,
                n_c: n_dense_wg as u32,
                ..base
            }
            .bytes(),
        );
        let step_base = Params {
            flags: 0,
            alpha: self.la_alpha,
            t_now: self.t,
            ..base
        };
        let (ft_items, pa_items) = (b.ft.n_touched() * D::ACC, b.pa.n_touched() * D::PA);
        q.write_buffer(
            &self.u_step_ft,
            0,
            &Params {
                n_items: ft_items as u32,
                width: D::ACC as u32,
                ..step_base
            }
            .bytes(),
        );
        q.write_buffer(
            &self.u_step_pa,
            0,
            &Params {
                n_items: pa_items as u32,
                width: D::PA as u32,
                ..step_base
            }
            .bytes(),
        );
        q.write_buffer(
            &self.u_step_dense,
            0,
            &Params {
                flags: if self.heads_only { 2 } else { 0 },
                ..step_base
            }
            .bytes(),
        );
        if la_fold {
            for (u, n, w) in [
                (&self.u_fold_ft, self.ft_rows * D::ACC, D::ACC),
                (&self.u_fold_pa, self.pa_rows * D::PA, D::PA),
                (&self.u_fold_dense, D::N_DENSE, 1),
            ] {
                q.write_buffer(
                    u,
                    0,
                    &Params {
                        n_items: n as u32,
                        width: w as u32,
                        n_a: self.la_folded_at.unwrap_or(0),
                        ..step_base
                    }
                    .bytes(),
                );
            }
        }
        n_dense_wg
    }

    fn binds(&self) -> Binds {
        Binds {
            dense_t: self.bind(&self.k_dense_t, &[&self.b_dense, &self.b_dense_t]),
            dense_fb: self.bind(
                &self.k_dense_fb,
                &[
                    &self.b_inp,
                    &self.b_stage_off,
                    &self.b_dense_t,
                    &self.b_rec,
                    &self.u_fwd,
                    &self.b_gq,
                ],
            ),
            fwd: self.bind(
                &self.k_gather,
                &[
                    &self.b_inp,
                    &self.b_ft16,
                    &self.b_pa16,
                    &self.b_dense,
                    &self.b_rec,
                    &self.u_fwd,
                ],
            ),
            row_ft: self.bind(
                &self.k_row_step[0],
                &[
                    &self.b_gq,
                    &self.b_ft_segs,
                    &self.b_ft_exids,
                    &self.b_ft_touch,
                    &self.b_ft,
                    &self.b_ft_mv,
                    &self.b_ft_last,
                    &self.b_step,
                    &self.b_ft16,
                    &self.b_ft_sq,
                    &self.b_ft_part,
                    &self.u_row_ft,
                ],
            ),
            fin_ft: self.bind(
                &self.k_row_finish,
                &[
                    &self.b_ft_multi,
                    &self.b_ft_part,
                    &self.b_ft_touch,
                    &self.b_ft,
                    &self.b_ft_mv,
                    &self.b_ft_last,
                    &self.b_step,
                    &self.b_ft16,
                    &self.b_ft_sq,
                    &self.u_fin_ft,
                ],
            ),
            row_pa: self.bind(
                &self.k_row_step[1],
                &[
                    &self.b_gq,
                    &self.b_pa_segs,
                    &self.b_pa_exids,
                    &self.b_pa_touch,
                    &self.b_pa,
                    &self.b_pa_mv,
                    &self.b_pa_last,
                    &self.b_step,
                    &self.b_pa16,
                    &self.b_pa_sq,
                    &self.b_pa_part,
                    &self.u_row_pa,
                ],
            ),
            fin_pa: self.bind(
                &self.k_row_finish,
                &[
                    &self.b_pa_multi,
                    &self.b_pa_part,
                    &self.b_pa_touch,
                    &self.b_pa,
                    &self.b_pa_mv,
                    &self.b_pa_last,
                    &self.b_step,
                    &self.b_pa16,
                    &self.b_pa_sq,
                    &self.u_fin_pa,
                ],
            ),
            bias: self.bind(
                &self.k_bias_part,
                &[
                    &self.b_rec,
                    &self.b_inp,
                    &self.b_part,
                    &self.b_sqe,
                    &self.u_bias,
                    &self.b_gq,
                ],
            ),
            dense_tiled: self.bind(
                &self.k_dense_tiled,
                &[
                    &self.b_rec,
                    &self.b_stage_off,
                    &self.b_dense_grad,
                    &self.u_dense,
                ],
            ),
            dense: self.bind(
                &self.k_dense_grad,
                &[
                    &self.b_rec,
                    &self.b_stage_off,
                    &self.b_part,
                    &self.b_dense_grad,
                    &self.b_dense_sq,
                    &self.u_dense,
                ],
            ),
            fin: self.bind(
                &self.k_finalize,
                &[
                    &self.b_ft_sq,
                    &self.b_pa_sq,
                    &self.b_dense_sq,
                    &self.b_sqe,
                    &self.b_step,
                    &self.b_stats,
                    &self.u_fin,
                ],
            ),
            stamp_ft: self.bind(
                &self.k_stamp_rows,
                &[&self.b_ft_touch, &self.b_ft_last, &self.u_step_ft],
            ),
            stamp_pa: self.bind(
                &self.k_stamp_rows,
                &[&self.b_pa_touch, &self.b_pa_last, &self.u_step_pa],
            ),
            fold: [
                self.bind(
                    &self.k_fold_pairs[0],
                    &[
                        &self.b_ft,
                        &self.la_slow[0],
                        &self.b_ft_last,
                        &self.u_fold_ft,
                        &self.b_ft16,
                    ],
                ),
                self.bind(
                    &self.k_fold_pairs[0],
                    &[
                        &self.b_pa,
                        &self.la_slow[1],
                        &self.b_pa_last,
                        &self.u_fold_pa,
                        &self.b_pa16,
                    ],
                ),
                self.bind(
                    &self.k_la_fold,
                    &[&self.b_dense, &self.la_slow[2], &self.u_fold_dense],
                ),
            ],
            fold_rows: [
                self.bind(
                    &self.k_fold_pairs[1],
                    &[
                        &self.b_ft,
                        &self.la_slow[0],
                        &self.b_ft_last,
                        &self.u_fold_ft,
                        &self.b_ft16,
                    ],
                ),
                self.bind(
                    &self.k_fold_rows,
                    &[
                        &self.b_pa,
                        &self.la_slow[1],
                        &self.b_pa_last,
                        &self.u_fold_pa,
                        &self.b_pa16,
                    ],
                ),
            ],
            step_dense: self.bind(
                &self.k_step_dense,
                &[
                    &self.b_dense,
                    &self.b_dense_m,
                    &self.b_dense_v,
                    &self.b_dense_grad,
                    &self.b_step,
                    &self.u_step_dense,
                    &self.b_factor[2],
                ],
            ),
            factor: self.bind(
                &self.k_factor,
                &[
                    &self.b_dense_grad,
                    &self.b_step,
                    &self.b_factor[0],
                    &self.b_factor[1],
                    &self.b_factor[2],
                    &self.u_step_dense,
                ],
            ),
        }
    }

    fn encode(
        &mut self,
        b: &Batch,
        bg: &Binds,
        Sizes {
            n,
            chunks: n_chunks,
            dense_wg: n_dense_wg,
        }: Sizes,
        Steps { la_fold, la_prime }: Steps,
    ) -> wgpu::SubmissionIndex {
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("step"),
            });
        let sampled = self.prof.is_some() && self.t.is_multiple_of(prof_every());
        let qs = self.prof.as_ref().map(|p| &p.qs);
        let timestamps = |i: usize| {
            qs.filter(|_| sampled)
                .map(|qs| wgpu::ComputePassTimestampWrites {
                    query_set: qs,
                    beginning_of_pass_write_index: Some(2 * i as u32),
                    end_of_pass_write_index: Some(2 * i as u32 + 1),
                })
        };
        {
            let mut shared = (!sampled).then(|| {
                enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("step"),
                    timestamp_writes: None,
                })
                .forget_lifetime()
            });
            let mut run = |i: usize, k: &Kernel, bg: &wgpu::BindGroup, n_wg: usize| {
                if let Some(p) = shared.as_mut() {
                    let (x, y) = dispatch_dims(n_wg);
                    p.set_pipeline(&k.pipeline);
                    p.set_bind_group(0, bg, &[]);
                    p.dispatch_workgroups(x, y, 1);
                    return;
                }
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: PROF_NAMES.get(i).copied(),
                    timestamp_writes: PROF_NAMES.get(i).and_then(|_| timestamps(i)),
                });
                let (x, y) = dispatch_dims(n_wg);
                pass.set_pipeline(&k.pipeline);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(x, y, 1);
            };
            run(0, &self.k_gather, &bg.fwd, n);
            run(
                UNTIMED,
                &self.k_dense_t,
                &bg.dense_t,
                (SO_STAGES * D::T_STAGE).div_ceil(WG),
            );
            run(
                PROF_N - 1,
                &self.k_dense_fb,
                &bg.dense_fb,
                n.div_ceil(64) + SO_STAGES,
            );
            run(
                1,
                &self.k_row_step[0],
                &bg.row_ft,
                b.ft.n_segs().div_ceil(WG / (D::ACC / 4)),
            );
            run(
                2,
                &self.k_row_step[1],
                &bg.row_pa,
                b.pa.n_segs().div_ceil(WG / (D::PA / 4)),
            );
            if b.ft.n_multi() > 0 {
                run(3, &self.k_row_finish, &bg.fin_ft, b.ft.n_multi());
            }
            if b.pa.n_multi() > 0 {
                run(4, &self.k_row_finish, &bg.fin_pa, b.pa.n_multi());
            }
            run(5, &self.k_bias_part, &bg.bias, n_chunks);
            run(
                6,
                &self.k_dense_tiled,
                &bg.dense_tiled,
                ((D::D_L1B - D::D_L1W) / DENSE_TILE.0 + (D::D_L2B - D::D_L2W) / DENSE_TILE.1)
                    .div_ceil(64),
            );
            run(7, &self.k_dense_grad, &bg.dense, n_dense_wg);
            run(8, &self.k_finalize, &bg.fin, 1);
            let st = PROF_STEP + if la_fold { PROF_LA } else { 0 };
            if !self.heads_only {
                let n_wg = b.ft.n_touched().div_ceil(WG);
                run(UNTIMED, &self.k_stamp_rows, &bg.stamp_ft, n_wg);
            }
            let n_wg = b.pa.n_touched().div_ceil(WG);
            run(UNTIMED, &self.k_stamp_rows, &bg.stamp_pa, n_wg);
            if self.factors.heads {
                run(
                    UNTIMED,
                    &self.k_factor,
                    &bg.factor,
                    D::FACTOR_LEN.div_ceil(WG),
                );
            }
            run(st + 2, &self.k_step_dense, &bg.step_dense, n_dense_wg);
            if la_fold {
                let (k, ft, pa) = if self.la_folded_at.is_some() {
                    (&self.k_fold_pairs[1], &bg.fold_rows[0], &bg.fold_rows[1])
                } else {
                    (&self.k_fold_pairs[0], &bg.fold[0], &bg.fold[1])
                };
                run(st, k, ft, (self.ft_rows * D::ACC / 2).div_ceil(WG));
                // The phase-adaptive table is mostly rows not stepped since the last fold: those are skipped a row at a time.
                if self.la_folded_at.is_some() {
                    run(st + 1, &self.k_fold_rows, pa, self.pa_rows.div_ceil(64));
                } else {
                    run(st + 1, k, pa, (self.pa_rows * D::PA / 2).div_ceil(WG));
                }
                run(st + 2, &self.k_la_fold, &bg.fold[2], n_dense_wg);
            }
        }
        if la_prime {
            let fast = [&self.b_ft, &self.b_pa, &self.b_dense];
            for (f, s) in fast.iter().zip(self.la_slow.iter()) {
                enc.copy_buffer_to_buffer(f, 0, s, 0, None);
            }
        }
        if sampled {
            let p = self.prof.as_ref().unwrap();
            let n = 2 * PROF_N as u32;
            enc.resolve_query_set(&p.qs, 0..n, &p.resolve, 0);
            enc.copy_buffer_to_buffer(&p.resolve, 0, &p.rb, 0, None);
        }
        let idx = self.queue.submit([enc.finish()]);
        if la_fold {
            self.la_folded_at = Some(self.t);
        }
        if sampled {
            self.pending.push_back(idx.clone());
            self.drain(0);
            self.take_prof_sample(la_fold);
            for (name, c) in [("ft", &b.ft), ("pa", &b.pa)] {
                let lens = c.rowptr.windows(2).map(|w| w[1] - w[0]);
                let (mut mx, mut over) = (0, 0usize);
                for l in lens {
                    mx = mx.max(l);
                    over += (l > 1024) as usize;
                }
                eprintln!(
                    "gpu prof: {name} rows touched {} max len {mx} rows>1024 {over}",
                    c.n_touched()
                );
            }
        }
        idx
    }

    /// Read the sampled batch's timestamps into the running sums.
    fn take_prof_sample(&mut self, la_fold: bool) {
        let p = self.prof.as_mut().unwrap();
        let bytes = 8 * 2 * PROF_N as u64;
        let (tx, rx) = mpsc::channel();
        p.rb.slice(..bytes)
            .map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .expect("GPU wait");
        rx.recv().expect("map callback").expect("map");
        let mut ts = [0u64; 2 * PROF_N];
        {
            let view = p.rb.slice(..bytes).get_mapped_range();
            ts.copy_from_slice(bytemuck::cast_slice(&view));
        }
        p.rb.unmap();
        for i in 0..PROF_N {
            if (PROF_STEP..PROF_STEP + 2 * PROF_LA).contains(&i)
                && (i >= PROF_STEP + PROF_LA) != la_fold
            {
                continue;
            }
            p.acc[i] += ts[2 * i + 1].wrapping_sub(ts[2 * i]) as f64 * p.period_ns as f64;
            p.samples[i] += 1;
        }
    }

    /// Print and reset the per-kernel means (ms per batch).
    fn report_prof(&mut self) {
        let Some(p) = self.prof.as_mut() else { return };
        let mut line = String::from("gpu kernels ms/batch:");
        let mut total = 0.0;
        for (i, &n) in p.samples.iter().enumerate() {
            if n == 0 {
                continue;
            }
            let ms = p.acc[i] / n as f64 / 1e6;
            let k = self.la_k.max(1) as f64;
            let per_batch = if (PROF_STEP + PROF_LA..PROF_STEP + 2 * PROF_LA).contains(&i) {
                ms / k
            } else if (PROF_STEP..PROF_STEP + PROF_LA).contains(&i) && self.la_k > 0 {
                ms * (k - 1.0) / k
            } else {
                ms
            };
            total += per_batch;
            line += &format!(" {} {:.2}", PROF_NAMES[i], ms);
        }
        line += &format!("  (sum per batch {total:.2}, {} samples)", p.samples[0]);
        eprintln!("{line}");
        p.acc = [0.0; PROF_N];
        p.samples = [0; PROF_N];
    }

    /// Wait until at most `keep` submissions are still in flight.
    fn drain(&mut self, keep: usize) {
        while self.pending.len() > keep {
            let idx = self.pending.pop_front().unwrap();
            self.device
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(idx),
                    timeout: None,
                })
                .expect("GPU wait");
        }
    }

    pub fn train_shard(
        &mut self,
        nn: &NnueOf<D>,
        examples: &[Example],
        threads: usize,
        lr_for_step: &mut impl FnMut() -> f32,
        wd: f32,
        sym: SymPlan,
    ) -> f64 {
        self.queue.write_buffer(&self.b_stats, 0, &[0u8; 16]);
        let prof = std::env::var_os("KUROOBI_GPU_PROF").is_some();
        let t_all = std::time::Instant::now();
        let (mut t_wait, mut t_prep, mut t_submit, mut t_csr) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let shape = (self.n_masks, self.nfb as u32);
        let batch = self.batch;
        let mut scratch = std::mem::take(&mut self.scratch);
        let pool = std::mem::take(&mut self.batches);
        let (full_tx, full_rx) = mpsc::sync_channel::<(Batch, f64, f64)>(pool.len());
        let (free_tx, free_rx) = mpsc::channel::<Batch>();
        for b in pool {
            free_tx.send(b).expect("batch pool");
        }
        let (scratch, free_rx) = std::thread::scope(|scope| {
            let worker = scope.spawn(move || {
                for (bno, chunk) in examples.chunks(batch).enumerate() {
                    let Ok(mut b) = free_rx.recv() else { break };
                    let t = std::time::Instant::now();
                    let csr = Self::prepare(
                        nn,
                        chunk,
                        &mut b,
                        &mut scratch,
                        shape,
                        threads,
                        sym,
                        bno as u64,
                    );
                    if full_tx.send((b, t.elapsed().as_secs_f64(), csr)).is_err() {
                        break;
                    }
                }
                (scratch, free_rx)
            });
            for (b, prep, csr) in full_rx.iter() {
                t_prep += prep;
                t_csr += csr;
                let t0 = std::time::Instant::now();
                self.drain(1);
                let t1 = std::time::Instant::now();
                let lr = lr_for_step();
                let idx = self.submit(&b, lr, wd);
                t_wait += (t1 - t0).as_secs_f64();
                t_submit += t1.elapsed().as_secs_f64();
                self.pending.push_back(idx);
                free_tx.send(b).expect("batch pool");
            }
            worker.join().expect("prepare worker")
        });
        self.scratch = scratch;
        self.batches = free_rx.try_iter().collect();
        let t0 = std::time::Instant::now();
        self.drain(0);
        t_wait += t0.elapsed().as_secs_f64();
        if prof {
            eprintln!(
                "gpu prof: total {:.2}s = wait {t_wait:.2}s submit {t_submit:.2}s; prep on the worker {t_prep:.2}s (csr {t_csr:.2}s)",
                t_all.elapsed().as_secs_f64(),
            );
            self.report_prof();
        }
        let mut out = [0f32; 4];
        self.read_back(&self.b_stats, &mut out);
        out[0] as f64
    }

    fn read_back<T: bytemuck::Pod>(&self, src: &wgpu::Buffer, out: &mut [T]) {
        let out: &mut [u8] = bytemuck::cast_slice_mut(out);
        for (i, part) in out.chunks_mut(RB_CHUNK).enumerate() {
            let bytes = part.len() as u64;
            let mut enc = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("readback"),
                });
            enc.copy_buffer_to_buffer(src, (i * RB_CHUNK) as u64, &self.rb, 0, bytes);
            let idx = self.queue.submit([enc.finish()]);
            let (tx, rx) = mpsc::channel();
            self.rb
                .slice(..bytes)
                .map_async(wgpu::MapMode::Read, move |r| {
                    let _ = tx.send(r);
                });
            self.device
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(idx),
                    timeout: None,
                })
                .expect("GPU wait");
            rx.recv().expect("map callback").expect("map");
            part.copy_from_slice(&self.rb.slice(..bytes).get_mapped_range());
            self.rb.unmap();
        }
    }

    /// Bring the optimizer's own state back, not just the weights.
    pub fn download_state(&mut self, nn: &mut NnueOf<D>, adam: &mut AdamState) {
        self.download(nn);
        for (src, m, v) in [
            (&self.b_ft_mv, &mut adam.m_ft, &mut adam.v_ft),
            (&self.b_pa_mv, &mut adam.m_pa, &mut adam.v_pa),
        ] {
            self.read_back(src, v);
            for (m, v) in m.iter_mut().zip(v.iter_mut()) {
                (*m, *v) = unpack_mv(v.to_bits());
            }
        }
        let mut step = [0f32; 4];
        self.read_back(&self.b_step, &mut step);
        adam.clip = step[0];
        self.read_back(&self.b_ft_last, &mut adam.ft_last);
        self.read_back(&self.b_pa_last, &mut adam.pa_last);
        let mut d = vec![0f32; D::N_DENSE];
        for (src, so, bias_ft, bias_pa) in [
            (
                &self.b_dense_m,
                &mut adam.m_so,
                &mut adam.m_ft_bias,
                &mut adam.m_pa_bias,
            ),
            (
                &self.b_dense_v,
                &mut adam.v_so,
                &mut adam.v_ft_bias,
                &mut adam.v_pa_bias,
            ),
        ] {
            self.read_back(src, &mut d);
            unpack_dense::<D>(&d, so.iter_mut().map(|t| &mut t[..]), bias_ft, bias_pa);
        }
        let n = if self.factors.heads { D::FACTOR_LEN } else { 0 };
        for (src, held) in [
            (&self.b_factor[0], &mut adam.m_factor),
            (&self.b_factor[1], &mut adam.v_factor),
        ] {
            held.resize(n, 0.0);
            if n > 0 {
                self.read_back(src, held);
            }
        }
        // The previous epoch's tables are refilled rather than allocated again.
        let mut held = std::mem::take(&mut adam.la_slow);
        // Before the first sync there is nothing to keep: the buffers are still zero.
        if self.la_primed {
            let mut table = |i: usize, n: usize| {
                let mut v = held.get_mut(i).map(std::mem::take).unwrap_or_default();
                v.resize(n, 0.0);
                v
            };
            let mut ft = table(0, nn.ft.len());
            let mut pa = table(2, nn.pa.len());
            self.read_back(&self.la_slow[0], &mut ft);
            self.read_back(&self.la_slow[1], &mut pa);
            self.read_back(&self.la_slow[2], &mut d);
            adam.la_slow = vec![
                ft,
                d[D::D_FTB..D::D_PAB].to_vec(),
                pa,
                d[D::D_PAB..D::N_DENSE].to_vec(),
            ];
            adam.la_slow
                .extend(D::so_ranges().map(|(lo, hi)| d[lo..hi].to_vec()));
        }
        adam.t = self.t;
        adam.la_step = self.la_step;
    }

    pub fn download(&mut self, nn: &mut NnueOf<D>) {
        self.drain(0);
        self.read_back(&self.b_ft, &mut nn.ft);
        self.read_back(&self.b_pa, &mut nn.pa);
        let mut dense = vec![0f32; D::N_DENSE];
        self.read_back(&self.b_dense, &mut dense);
        let so = [
            &mut nn.so_l1_w[..],
            &mut nn.so_l1_b[..],
            &mut nn.so_l2_w[..],
            &mut nn.so_l2_b[..],
            &mut nn.so_out_w[..],
            &mut nn.so_out_b[..],
        ];
        unpack_dense::<D>(&dense, so, &mut nn.ft_bias, &mut nn.pa_bias);
    }
}

/// Adam's two moments of one cell as `K_ROW_STEP` keeps them: bfloat16 `m` low, `v` high, rounded to nearest here.
fn pack_mv(m: f32, v: f32) -> u32 {
    let bf = |x: f32| {
        let b = x.to_bits();
        (b + 0x7fff + ((b >> 16) & 1)) >> 16
    };
    bf(m) | bf(v) << 16
}

fn unpack_mv(w: u32) -> (f32, f32) {
    (f32::from_bits(w << 16), f32::from_bits(w & 0xffff_0000))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nnue::{AdamState, GradSink, Nnue};
    use crate::trainer::{Example, SymPlan};

    /// A deterministic batch: positions from one played-out game, scored by a cheap function of the board so the target is fixed.
    fn batch(n: usize) -> Vec<Example> {
        let mut out = Vec::new();
        let mut b = crate::board::Board::new();
        let mut rs = 0x2545_F491_4F6C_DD1Du64;
        while out.len() < n {
            if b.movable() == 0 {
                b.pass();
                if b.movable() == 0 {
                    b = crate::board::Board::new();
                    continue;
                }
            }
            out.push(Example {
                black: b.black,
                white: b.white,
                score: ((b.black.count_ones() as i32 - b.white.count_ones() as i32) as f32) * 0.5,
            });
            let mv = b.movable();
            let k = (crate::trainer::xorshift64star(&mut rs) >> 59) % mv.count_ones() as u64;
            let mut m = mv;
            for _ in 0..k {
                m &= m - 1;
            }
            let p = crate::position::Position::from_index(m.trailing_zeros()).unwrap();
            b.make_move(p).unwrap();
        }
        out
    }

    /// One CPU minibatch, the way `nnue_train`'s `train_pass_minibatch` does it: gradients into sinks, then one `apply_adamw_batch`.
    fn cpu_step(nn: &mut Nnue, adam: &mut AdamState, exs: &[Example], lr: f32, wd: f32) {
        let mut sink = GradSink::new(1);
        sink.clear();
        for ex in exs {
            let board = ex.board();
            let stage = crate::nnue::stage(&board);
            let ix = nn.indices(ex.black, ex.white);
            nn.grad_black_into(&ix, stage, Nnue::mob_index(&board), ex.score, &mut sink);
        }
        let mut sinks = [sink];
        nn.apply_adamw_batch(&mut sinks, adam, lr, wd, 1.0 / exs.len() as f32);
    }

    fn agree_over(chunks: &[&[Example]], lr: f32, wd: f32, la: (u32, f32)) -> (f32, f32) {
        let pats = crate::nnue::test_patterns();
        let mut a = Nnue::new(pats);
        a.init_weights();
        let mut b = Nnue::new(pats);
        b.init_weights();
        let mut ad_a = AdamState::new(&a);
        let ad_b = AdamState::new(&b);
        if la.0 > 0 {
            ad_a.set_lookahead(la.0, la.1);
        }

        let batch = chunks.iter().map(|c| c.len()).max().unwrap_or(1);
        let mut g = GpuTrainer::new(&b, batch, &ad_b, la, Factors::default());
        let mut lr_fn = || lr;
        let plain = SymPlan {
            seed: 0,
            fixed: None,
        };
        for c in chunks {
            cpu_step(&mut a, &mut ad_a, c, lr, wd);
            g.train_shard(&b, c, 1, &mut lr_fn, wd, plain);
        }
        g.download(&mut b);
        let worst = |x: &[f32], y: &[f32]| {
            x.iter()
                .zip(y.iter())
                .map(|(p, q)| (p - q).abs())
                .fold(0.0f32, f32::max)
        };
        (worst(&a.ft, &b.ft), worst(&a.pa, &b.pa))
    }

    /// The GPU rounds each example's row gradient to 8 bits stochastically; the error adds up over steps.
    const MULTI_STEP_TOL: f32 = 0.1;

    /// One test on the GPU at a time.
    fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
        static L: std::sync::Mutex<()> = std::sync::Mutex::new(());
        L.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A row that sits out a batch must come back where the CPU has it.
    #[test]
    #[ignore = "requires a GPU"]
    fn a_row_that_sat_out_a_batch_catches_up() {
        let _gpu = gpu_lock();
        let exs = batch(6144);
        let (a, b) = (&exs[..2048], &exs[2048..4096]);
        let (lr, wd) = (0.001f32, 0.01f32);
        let (ft, pa) = agree_over(&[a, b, a], lr, wd, (0, 0.0));
        let tol = lr * MULTI_STEP_TOL;
        assert!(
            ft <= tol,
            "ft diverges by {ft} after a gap (tolerance {tol})"
        );
        assert!(
            pa <= tol,
            "pa diverges by {pa} after a gap (tolerance {tol})"
        );
    }

    /// A lookahead run must carry on from the state another left, the CPU's or the GPU's.
    #[test]
    #[ignore = "requires a GPU"]
    fn a_lookahead_run_carries_on_across_devices() {
        let _gpu = gpu_lock();
        let exs = batch(8192);
        let (a, b) = (&exs[..2048], &exs[2048..4096]);
        let (lr, wd, la) = (0.001f32, 0.01f32, (2u32, 0.5f32));
        let fresh = || {
            let mut nn = Nnue::new(crate::nnue::test_patterns());
            nn.init_weights();
            let mut ad = AdamState::new(&nn);
            ad.set_lookahead(la.0, la.1);
            (nn, ad)
        };
        let gpu = |nn: &mut Nnue, ad: &mut AdamState, chunks: &[&[Example]]| {
            let mut g = GpuTrainer::new(nn, 2048, ad, la, Factors::default());
            let plain = SymPlan {
                seed: 0,
                fixed: None,
            };
            for c in chunks {
                g.train_shard(nn, c, 1, &mut || lr, wd, plain);
            }
            g.download_state(nn, ad);
            nn.settle_adam(ad, lr, wd);
        };
        let cpu = |nn: &mut Nnue, ad: &mut AdamState, chunks: &[&[Example]]| {
            for c in chunks {
                cpu_step(nn, ad, c, lr, wd);
            }
            nn.settle_adam(ad, lr, wd);
        };
        let (mut want, mut ad) = fresh();
        cpu(&mut want, &mut ad, &[a, b, a, b]);
        assert_eq!(ad.la_slow.len(), 10);

        let mut short = fresh();
        gpu(&mut short.0, &mut short.1, &[a]);
        assert!(short.1.la_slow.is_empty(), "nothing has been synced yet");

        for first_on_gpu in [true, false] {
            let (mut nn, mut ad) = fresh();
            if first_on_gpu {
                gpu(&mut nn, &mut ad, &[a, b]);
                cpu(&mut nn, &mut ad, &[a, b]);
            } else {
                cpu(&mut nn, &mut ad, &[a, b]);
                gpu(&mut nn, &mut ad, &[a, b]);
            }
            let worst = |x: &[f32], y: &[f32]| {
                x.iter()
                    .zip(y)
                    .map(|(p, q)| (p - q).abs())
                    .fold(0.0f32, f32::max)
            };
            for (x, y) in [
                (&nn.ft, &want.ft),
                (&nn.pa, &want.pa),
                (&nn.so_l1_w, &want.so_l1_w),
                (&nn.ft_bias, &want.ft_bias),
            ] {
                let d = worst(x, y);
                assert!(
                    d <= lr * MULTI_STEP_TOL,
                    "first on gpu {first_on_gpu}: off by {d}"
                );
            }
        }
    }

    /// A lookahead sync must land where the CPU's does.
    #[test]
    #[ignore = "requires a GPU"]
    fn a_lookahead_sync_lands_where_the_cpu_puts_it() {
        let _gpu = gpu_lock();
        let exs = batch(8192);
        let (a, b) = (&exs[..2048], &exs[2048..4096]);
        let (lr, wd) = (0.001f32, 0.01f32);
        let (ft, pa) = agree_over(&[a, b, a, b], lr, wd, (2, 0.5));
        let tol = lr * MULTI_STEP_TOL;
        assert!(
            ft <= tol,
            "ft diverges by {ft} across a sync (tolerance {tol})"
        );
        assert!(
            pa <= tol,
            "pa diverges by {pa} across a sync (tolerance {tol})"
        );
    }

    /// After training with the shared read-out, the folded weights must evaluate on the CPU to what the GPU computes.
    #[test]
    #[ignore = "requires a GPU"]
    fn folded_factors_evaluate_as_trained() {
        let _gpu = gpu_lock();
        let pats = crate::nnue::test_patterns();
        let exs = batch(4096);
        let mut nn = Nnue::new(pats);
        nn.init_weights();
        let ad = AdamState::new(&nn);
        let factors = Factors { heads: true };
        let mut g = GpuTrainer::new(&nn, 2048, &ad, (0, 0.0), factors);
        let plain = SymPlan {
            seed: 0,
            fixed: None,
        };
        let mut lr_fn = || 0.001f32;
        for _ in 0..3 {
            g.train_shard(&nn, &exs, 1, &mut lr_fn, 0.0, plain);
        }
        g.download(&mut nn);
        let mut zero = || 0.0f32;
        let gpu_sq = g.train_shard(&nn, &exs[..2048], 1, &mut zero, 0.0, plain);
        let cpu_sq: f64 = exs[..2048]
            .iter()
            .map(|ex| {
                let board = ex.board();
                let ix = nn.indices(ex.black, ex.white);
                let e = nn.eval_indices(&board, &ix) - ex.score;
                f64::from(e * e)
            })
            .sum();
        let rel = (gpu_sq - cpu_sq).abs() / cpu_sq;
        assert!(rel < 1e-3, "gpu {gpu_sq} cpu {cpu_sq}");
    }

    /// A trainer rebuilt from the state another left must go on as that one would have.
    #[test]
    #[ignore = "requires a GPU"]
    fn a_resumed_trainer_takes_the_steps_the_first_would_have() {
        let _gpu = gpu_lock();
        let exs = batch(4096);
        let factors = Factors { heads: true };
        let plain = SymPlan {
            seed: 0,
            fixed: None,
        };
        let mut lr_fn = || 0.001f32;
        let mut nn = Nnue::new(crate::nnue::test_patterns());
        nn.init_weights();
        let mut ad = AdamState::new(&nn);
        let mut first = GpuTrainer::new(&nn, 2048, &ad, (0, 0.0), factors);
        first.train_shard(&nn, &exs, 1, &mut lr_fn, 0.01, plain);
        first.download_state(&mut nn, &mut ad);
        assert!(ad.v_factor.iter().any(|&v| v > 0.0), "nothing was trained");
        let mut resumed = GpuTrainer::new(&nn, 2048, &ad, (0, 0.0), factors);
        let (mut a, mut b) = (
            Nnue::new(crate::nnue::test_patterns()),
            Nnue::new(crate::nnue::test_patterns()),
        );
        first.train_shard(&nn, &exs, 1, &mut lr_fn, 0.01, plain);
        resumed.train_shard(&nn, &exs, 1, &mut lr_fn, 0.01, plain);
        first.download(&mut a);
        resumed.download(&mut b);
        let worst = a
            .so_out_w
            .iter()
            .zip(&b.so_out_w)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(worst <= 1e-6, "the read-out diverges by {worst}");
    }

    #[test]
    #[ignore = "requires a GPU"]
    fn gpu_and_cpu_take_the_same_step() {
        let _gpu = gpu_lock();
        let pats = crate::nnue::test_patterns();
        let exs = batch(4096);
        let (lr, wd) = (0.001f32, 0.01f32);

        let mut a = Nnue::new(pats);
        a.init_weights();
        let mut b = Nnue::new(pats);
        b.init_weights();
        assert_eq!(a.ft, b.ft, "init_weights must be deterministic");

        let mut ad_a = AdamState::new(&a);
        let ad_b = AdamState::new(&b);

        cpu_step(&mut a, &mut ad_a, &exs, lr, wd);

        let mut g = GpuTrainer::new(&b, exs.len(), &ad_b, (0, 0.0), Factors::default());
        let mut lr_fn = || lr;
        g.train_shard(
            &b,
            &exs,
            1,
            &mut lr_fn,
            wd,
            SymPlan {
                seed: 0,
                fixed: None,
            },
        );
        g.download(&mut b);

        let tol = lr * 0.05;
        let mut worst = 0.0f32;
        let mut at = 0usize;
        for (i, (x, y)) in a.ft.iter().zip(b.ft.iter()).enumerate() {
            let d = (x - y).abs();
            if d > worst {
                worst = d;
                at = i;
            }
        }
        assert!(
            worst <= tol,
            "ft diverges by {worst} at cell {at} (tolerance {tol})"
        );
    }
}
