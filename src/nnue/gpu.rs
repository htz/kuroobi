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
    const R_XIN: usize = Self::R_DPA + Self::PA;
    const R_A1: usize = Self::R_XIN + Self::L1_IN;
    const R_V2: usize = Self::R_A1 + Self::L1 * 2;
    const R_DL1: usize = Self::R_V2 + Self::L2;
    const R_DL2: usize = Self::R_DL1 + Self::L1;
    const R_ERR: usize = Self::R_DL2 + Self::L2;
    const R_SQ: usize = Self::R_ERR + 1;
    const REC: usize = (Self::R_SQ + 1).div_ceil(16) * 16;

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
/// The middle layers' threads per output: L2's 256 threads split each L2 lane QL2 ways, dA1's each A1 lane QA1 ways,
/// in contiguous runs where the widths divide (MID_CONTIG) and strided otherwise.
const QL2: u32 = 256u / L2;
const QA1: u32 = 256u / (L1 * 2u);
const MID_CONTIG: bool = {mid_contig};
const PARTN: u32 = {partn}u;
const HH: u32 = {h}u;
const PAD: u32 = {pad}u;
const PAB: u32 = {pab}u;
const SKIP: u32 = {skip}u;
const L1: u32 = {l1}u;
const L1IN: u32 = {l1in}u;
const L2: u32 = {l2}u;
const OUTIN: u32 = {outin}u;
const NST: u32 = {nst}u;
const REC: u32 = {rec}u;
const R_DRAW: u32 = {r_draw}u;
const R_DPA: u32 = {r_dpa}u;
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
    /// The optimizer step this batch is; `K_STEP_SPARSE` replays the gap between it and each row's `last`.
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
        mid_contig =
            (D::L1 * 2).is_multiple_of(256 / D::L2) && D::L2.is_multiple_of(256 / (D::L1 * 2)),
        partn = (D::L1 * 32).max(256),
        rec = D::REC,
        r_draw = D::R_DRAW,
        r_dpa = D::R_DPA,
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

/// Forward and backward for one example per workgroup.
const K_FWD_BWD: &str = r#"
@group(0) @binding(0) var<storage, read> inp: array<u32>;
@group(0) @binding(1) var<storage, read> ft: array<f32>;
@group(0) @binding(2) var<storage, read> pa: array<f32>;
@group(0) @binding(3) var<storage, read> dense: array<f32>;
@group(0) @binding(4) var<storage, read_write> rec: array<f32>;
@group(0) @binding(5) var<uniform> P: Params;

var<workgroup> raw: array<f32, ACC>;
var<workgroup> xin: array<f32, SKIP>;
var<workgroup> paz: array<f32, PAD>;
var<workgroup> l1: array<f32, L1>;
var<workgroup> a1: array<f32, L1 * 2u>;
var<workgroup> l2: array<f32, L2>;
var<workgroup> v2: array<f32, L2>;
var<workgroup> dl2: array<f32, L2>;
var<workgroup> da1: array<f32, L1 * 2u>;
var<workgroup> dl1: array<f32, L1>;
var<workgroup> part: array<f32, PARTN>;
var<workgroup> sh_err: f32;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(workgroup_id) wg: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(subgroup_id) sg_id: u32,
        @builtin(subgroup_invocation_id) sg_inv: u32,
        @builtin(num_subgroups) n_sg: u32) {
    let ex = linear_wg(wg, nwg);
    if (ex >= P.n_ex) {
        return;
    }
    let h = lid.x;
    let ib = ex * (P.n_masks + 3u);
    let stage = inp[ib + P.n_masks];
    let mob = bitcast<f32>(inp[ib + P.n_masks + 1u]);
    let tgt = bitcast<f32>(inp[ib + P.n_masks + 2u]);
    let st = min(stage, NST - 1u);
    let bucket = min(stage / (NST / PAB), PAB - 1u);
    let rb = ex * REC;

    if (h < ACC) {
    var s = dense[D_FTB + h];
    var m = 0u;
    for (; m + 8u <= P.n_masks; m += 8u) {
        let r0 = ft[inp[ib + m + 0u] * ACC + h];
        let r1 = ft[inp[ib + m + 1u] * ACC + h];
        let r2 = ft[inp[ib + m + 2u] * ACC + h];
        let r3 = ft[inp[ib + m + 3u] * ACC + h];
        let r4 = ft[inp[ib + m + 4u] * ACC + h];
        let r5 = ft[inp[ib + m + 5u] * ACC + h];
        let r6 = ft[inp[ib + m + 6u] * ACC + h];
        let r7 = ft[inp[ib + m + 7u] * ACC + h];
        s += r0; s += r1; s += r2; s += r3; s += r4; s += r5; s += r6; s += r7;
    }
    for (; m < P.n_masks; m++) {
        s += ft[inp[ib + m] * ACC + h];
    }
    raw[h] = s;
    }
    if (h < PAD) {
        var z = dense[D_PAB + bucket * PAD + h];
        let base = bucket * P.nfb;
        {
            var m = 0u;
            for (; m + 8u <= P.n_masks; m += 8u) {
                let r0 = pa[(base + inp[ib + m + 0u]) * PAD + h];
                let r1 = pa[(base + inp[ib + m + 1u]) * PAD + h];
                let r2 = pa[(base + inp[ib + m + 2u]) * PAD + h];
                let r3 = pa[(base + inp[ib + m + 3u]) * PAD + h];
                let r4 = pa[(base + inp[ib + m + 4u]) * PAD + h];
                let r5 = pa[(base + inp[ib + m + 5u]) * PAD + h];
                let r6 = pa[(base + inp[ib + m + 6u]) * PAD + h];
                let r7 = pa[(base + inp[ib + m + 7u]) * PAD + h];
                z += r0; z += r1; z += r2; z += r3; z += r4; z += r5; z += r6; z += r7;
            }
            for (; m < P.n_masks; m++) {
                z += pa[(base + inp[ib + m]) * PAD + h];
            }
        }
        paz[h] = z;
    }
    workgroupBarrier();
    if (h < HH) {
        let a = clamp(raw[h], 0.0, 1.0);
        let b = clamp(raw[h + HH], 0.0, 1.0);
        xin[h] = clamp(a * b * ACT_SCALE, 0.0, 1.0);
    }
    if (h < PAD) {
        let zc = clamp(paz[h], 0.0, 1.0);
        xin[HH + h] = zc * zc * ACT_SCALE;
    }
    workgroupBarrier();
    var xh = 0.0;
    if (h < SKIP) {
        xh = xin[h];
    }
    for (var i = 0u; i < L1; i++) {
        var wv = 0.0;
        if (h < SKIP) {
            wv = dense[D_L1W + (st * L1 + i) * L1IN + h];
        }
        let p = subgroupAdd(wv * xh);
        if (sg_inv == 0u) {
            part[i * NSG_MAX + sg_id] = p;
        }
    }
    workgroupBarrier();
    if (h < L1) {
        var x = dense[D_L1B + st * L1 + h];
        for (var g = 0u; g < n_sg; g++) {
            x += part[h * NSG_MAX + g];
        }
        x += dense[D_L1W + (st * L1 + h) * L1IN + SKIP] * mob;
        l1[h] = x;
        a1[h] = clamp(x * x * ACT_SCALE, 0.0, 1.0);
        a1[L1 + h] = clamp(x, 0.0, 1.0);
    }
    workgroupBarrier();
    {
        let o = h % L2;
        let q = h / L2;
        if (MID_CONTIG) {
            let row = D_L2W + (st * L2 + o) * (L1 * 2u) + q * (L1 * 2u / QL2);
            var x = 0.0;
            for (var i = 0u; i < L1 * 2u / QL2; i++) {
                x += dense[row + i] * a1[q * (L1 * 2u / QL2) + i];
            }
            part[q * L2 + o] = x;
        } else if (q < QL2) {
            let row = D_L2W + (st * L2 + o) * (L1 * 2u);
            var x = 0.0;
            for (var i = q; i < L1 * 2u; i += QL2) {
                x += dense[row + i] * a1[i];
            }
            part[q * L2 + o] = x;
        }
    }
    workgroupBarrier();
    if (h < L2) {
        var x = dense[D_L2B + st * L2 + h];
        for (var q = 0u; q < QL2; q++) {
            x += part[q * L2 + h];
        }
        l2[h] = x;
        let c = clamp(x, 0.0, 1.0);
        v2[h] = c * c * ACT_SCALE;
    }
    workgroupBarrier();
    let ow = D_OW + st * OUTIN;
    var t = 0.0;
    if (h < SKIP) {
        t = dense[ow + L2 + h] * xin[h];
    }
    if (h < L2) {
        t += dense[ow + h] * v2[h];
    }
    let ts = subgroupAdd(t);
    if (sg_inv == 0u) {
        part[sg_id] = ts;
    }
    workgroupBarrier();
    if (h == 0u) {
        var sum = 0.0;
        for (var g = 0u; g < n_sg; g++) {
            sum += part[g];
        }
        let unit = dense[D_OB + st] + sum;
        let ed = unit * SO_SCORE - tgt;
        sh_err = 2.0 * ed / SO_SCORE;
        rec[rb + R_ERR] = sh_err;
        rec[rb + R_SQ] = ed * ed;
    }
    workgroupBarrier();
    let err = sh_err;

    if (h < L2) {
        let dv2 = err * dense[ow + h];
        var d = 0.0;
        if (l2[h] > 0.0 && l2[h] < 1.0) {
            d = dv2 * 2.0 * l2[h] * ACT_SCALE;
        }
        dl2[h] = d;
    }
    workgroupBarrier();
    {
        let i = h % (L1 * 2u);
        let q = h / (L1 * 2u);
        if (MID_CONTIG) {
            var d = 0.0;
            for (var j = q * (L2 / QA1); j < (q + 1u) * (L2 / QA1); j++) {
                d += dl2[j] * dense[D_L2W + (st * L2 + j) * (L1 * 2u) + i];
            }
            part[q * (L1 * 2u) + i] = d;
        } else if (q < QA1) {
            var d = 0.0;
            for (var j = q; j < L2; j += QA1) {
                d += dl2[j] * dense[D_L2W + (st * L2 + j) * (L1 * 2u) + i];
            }
            part[q * (L1 * 2u) + i] = d;
        }
    }
    workgroupBarrier();
    if (h < L1 * 2u) {
        var d = 0.0;
        for (var q = 0u; q < QA1; q++) {
            d += part[q * (L1 * 2u) + h];
        }
        da1[h] = d;
    }
    workgroupBarrier();
    if (h < L1) {
        let x = l1[h];
        let sq = x * x * ACT_SCALE;
        var d = 0.0;
        if (sq > 0.0 && sq < 1.0) {
            d += da1[h] * 2.0 * x * ACT_SCALE;
        }
        if (x > 0.0 && x < 1.0) {
            d += da1[L1 + h];
        }
        dl1[h] = d;
    }
    workgroupBarrier();
    var dx = 0.0;
    if (h < SKIP) {
        dx = err * dense[ow + L2 + h];
        for (var i = 0u; i < L1; i++) {
            dx += dl1[i] * dense[D_L1W + (st * L1 + i) * L1IN + h];
        }
    }
    if (h < HH) {
        let a = raw[h];
        let b = raw[h + HH];
        let ca = clamp(a, 0.0, 1.0);
        let cb = clamp(b, 0.0, 1.0);
        let acc = ca * cb * ACT_SCALE;
        var dacc = 0.0;
        if (acc > 0.0 && acc < 1.0) {
            dacc = dx;
        }
        var d0 = 0.0;
        var d1 = 0.0;
        if (a > 0.0 && a < 1.0) {
            d0 = dacc * cb * ACT_SCALE;
        }
        if (b > 0.0 && b < 1.0) {
            d1 = dacc * ca * ACT_SCALE;
        }
        rec[rb + R_DRAW + h] = bitcast<f32>(pack2x16float(vec2<f32>(d0, d1)));
    } else if (h < HH + PAD) {
        let j = h - HH;
        let z = paz[j];
        var d = 0.0;
        if (z > 0.0 && z < 1.0) {
            d = dx * 2.0 * z * ACT_SCALE;
        }
        rec[rb + R_DPA + j] = d;
    }
    if (h < SKIP) {
        rec[rb + R_XIN + h] = xin[h];
    }
    if (h == 0u) {
        rec[rb + R_XIN + SKIP] = mob;
    }
    if (h < L1 * 2u) {
        rec[rb + R_A1 + h] = a1[h];
    }
    if (h < L2) {
        rec[rb + R_V2 + h] = v2[h];
        rec[rb + R_DL2 + h] = dl2[h];
    }
    if (h < L1) {
        rec[rb + R_DL1 + h] = dl1[h];
    }
}
"#;

/// `PER` row segments per workgroup (one or more, by the row's width): each sums the lane gradients of up to `SEG` examples that used the row (CSR order).
const K_ROW_GRAD: &str = r#"
@group(0) @binding(0) var<storage, read> rec: array<f32>;
@group(0) @binding(1) var<storage, read> segs: array<u32>;
@group(0) @binding(2) var<storage, read> exids: array<u32>;
@group(0) @binding(3) var<storage, read_write> grad: array<f32>;
@group(0) @binding(4) var<storage, read_write> sq: array<f32>;
@group(0) @binding(5) var<storage, read_write> part: array<f32>;
@group(0) @binding(6) var<uniform> P: Params;

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(workgroup_id) wg: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(subgroup_id) sg_id: u32,
        @builtin(subgroup_invocation_id) sg_inv: u32,
        @builtin(num_subgroups) n_sg: u32) {
    let sub = lid.x / W;
    let h = lid.x - sub * W;
    let t = linear_wg(wg, nwg) * PER + sub;
    let live = t < P.n_items;
    var row = 0u;
    var pi = NO_PART;
    var g = 0.0;
    if (live) {
        row = segs[4u * t];
        let lo = segs[4u * t + 1u];
        let hi = segs[4u * t + 2u];
        pi = segs[4u * t + 3u];
        let half = W / 2u;
        let slot = h % half;
        let lo_half = h < half;
        var s = 0.0;
        if (PACKED) {
            var e = lo;
            for (; e + 4u <= hi; e += 4u) {
                let x0 = exids[e];
                let x1 = exids[e + 1u];
                let x2 = exids[e + 2u];
                let x3 = exids[e + 3u];
                let v0 = unpack2x16float(bitcast<u32>(rec[x0 * REC + P.rec_off + slot]));
                let v1 = unpack2x16float(bitcast<u32>(rec[x1 * REC + P.rec_off + slot]));
                let v2 = unpack2x16float(bitcast<u32>(rec[x2 * REC + P.rec_off + slot]));
                let v3 = unpack2x16float(bitcast<u32>(rec[x3 * REC + P.rec_off + slot]));
                s += select(v0.y, v0.x, lo_half);
                s += select(v1.y, v1.x, lo_half);
                s += select(v2.y, v2.x, lo_half);
                s += select(v3.y, v3.x, lo_half);
            }
            for (; e < hi; e++) {
                let v = unpack2x16float(bitcast<u32>(rec[exids[e] * REC + P.rec_off + slot]));
                s += select(v.y, v.x, lo_half);
            }
        } else {
            var e = lo;
            for (; e + 4u <= hi; e += 4u) {
                let x0 = exids[e];
                let x1 = exids[e + 1u];
                let x2 = exids[e + 2u];
                let x3 = exids[e + 3u];
                let v0 = rec[x0 * REC + P.rec_off + h];
                let v1 = rec[x1 * REC + P.rec_off + h];
                let v2 = rec[x2 * REC + P.rec_off + h];
                let v3 = rec[x3 * REC + P.rec_off + h];
                s += v0; s += v1; s += v2; s += v3;
            }
            for (; e < hi; e++) {
                s += rec[exids[e] * REC + P.rec_off + h];
            }
        }
        if (pi != NO_PART) {
            part[pi * W + h] = s;
        } else {
            g = s * P.scale;
            grad[row * W + h] = g;
        }
    }
    if (PER == 1u && (!live || pi != NO_PART)) {
        return;
    }
    if (TREE) {
        red[lid.x] = g * g;
        workgroupBarrier();
        for (var v = W / 2u; v > 0u; v = v / 2u) {
            if (h < v) {
                red[lid.x] += red[lid.x + v];
            }
            workgroupBarrier();
        }
        if (h == 0u && live && pi == NO_PART) {
            sq[row] = red[lid.x];
        }
    } else {
        let gs = subgroupAdd(g * g);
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
            sq[row] = sum;
        }
    }
}
"#;

/// One long row per workgroup: add up the partial sums its segments left.
const K_ROW_FINISH: &str = r#"
@group(0) @binding(0) var<storage, read> multi: array<u32>;
@group(0) @binding(1) var<storage, read> part: array<f32>;
@group(0) @binding(2) var<storage, read_write> grad: array<f32>;
@group(0) @binding(3) var<storage, read_write> sq: array<f32>;
@group(0) @binding(4) var<uniform> P: Params;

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
    let row = multi[3u * t];
    let plo = multi[3u * t + 1u];
    let phi = multi[3u * t + 2u];
    var g = 0.0;
    if (h < P.width) {
        var s = 0.0;
        for (var p = plo; p < phi; p++) {
            s += part[p * P.width + h];
        }
        g = s * P.scale;
        grad[row * P.width + h] = g;
    }
    let gs = subgroupAdd(g * g);
    if (sg_inv == 0u) {
        red[sg_id] = gs;
    }
    workgroupBarrier();
    if (h == 0u) {
        var sum = 0.0;
        for (var i = 0u; i < n_sg; i++) {
            sum += red[i];
        }
        sq[row] = sum;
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
            let v = unpack2x16float(bitcast<u32>(rec[e * REC + R_DRAW + slot]));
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
            sb[b] += rec[e * REC + R_DPA + h];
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
const K_DENSE_GRAD: &str = r#"
@group(0) @binding(0) var<storage, read> rec: array<f32>;
@group(0) @binding(1) var<storage, read> stage_off: array<u32>;
@group(0) @binding(2) var<storage, read> part: array<f32>;
@group(0) @binding(3) var<storage, read_write> grad: array<f32>;
@group(0) @binding(4) var<storage, read_write> sq: array<f32>;
@group(0) @binding(5) var<uniform> P: Params;

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(workgroup_id) wg: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let w = linear_wg(wg, nwg);
    let e = w * 256u + lid.x;
    var g = 0.0;
    if (e < N_DENSE) {
        var s = 0.0;
        if (e < D_L1B) {
            let r = e - D_L1W;
            let st = r / (L1 * L1IN);
            let rr = r - st * (L1 * L1IN);
            let i = rr / L1IN;
            let k = rr - i * L1IN;
            for (var x = stage_off[st]; x < stage_off[st + 1u]; x++) {
                s += rec[x * REC + R_DL1 + i] * rec[x * REC + R_XIN + k];
            }
        } else if (e < D_L2W) {
            let r = e - D_L1B;
            let st = r / L1;
            let i = r - st * L1;
            for (var x = stage_off[st]; x < stage_off[st + 1u]; x++) {
                s += rec[x * REC + R_DL1 + i];
            }
        } else if (e < D_L2B) {
            let r = e - D_L2W;
            let st = r / (L2 * L1 * 2u);
            let rr = r - st * (L2 * L1 * 2u);
            let j = rr / (L1 * 2u);
            let i = rr - j * (L1 * 2u);
            for (var x = stage_off[st]; x < stage_off[st + 1u]; x++) {
                s += rec[x * REC + R_DL2 + j] * rec[x * REC + R_A1 + i];
            }
        } else if (e < D_OW) {
            let r = e - D_L2B;
            let st = r / L2;
            let j = r - st * L2;
            for (var x = stage_off[st]; x < stage_off[st + 1u]; x++) {
                s += rec[x * REC + R_DL2 + j];
            }
        } else if (e < D_OB) {
            let r = e - D_OW;
            let st = r / OUTIN;
            let q = r - st * OUTIN;
            if (q < L2) {
                for (var x = stage_off[st]; x < stage_off[st + 1u]; x++) {
                    s += rec[x * REC + R_ERR] * rec[x * REC + R_V2 + q];
                }
            } else {
                for (var x = stage_off[st]; x < stage_off[st + 1u]; x++) {
                    s += rec[x * REC + R_ERR] * rec[x * REC + R_XIN + q - L2];
                }
            }
        } else if (e < D_FTB) {
            let st = e - D_OB;
            for (var x = stage_off[st]; x < stage_off[st + 1u]; x++) {
                s += rec[x * REC + R_ERR];
            }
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
    var s = 0.0;
    for (var i = h; i < P.n_a; i += 256u) {
        s += sq_a[i];
    }
    for (var i = h; i < P.n_b; i += 256u) {
        s += sq_b[i];
    }
    for (var i = h; i < P.n_c; i += 256u) {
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
    for (var i = h; i < P.n_chunks; i += 256u) {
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

/// AdamW over every cell of a sparse table; a row the batch touched reads its gradient through `slot`, every other row steps with a zero gradient -- decay and momentum still move it, as in a dense optimizer.
const K_STEP_ROWS: &str = r#"
@group(0) @binding(0) var<storage, read_write> w: array<f32>;
@group(0) @binding(1) var<storage, read_write> m: array<f32>;
@group(0) @binding(2) var<storage, read_write> v: array<f32>;
@group(0) @binding(3) var<storage, read> slot: array<u32>;
@group(0) @binding(4) var<storage, read> grad: array<f32>;
@group(0) @binding(5) var<storage, read> step: array<f32>;
@group(0) @binding(6) var<storage, read_write> slow: array<f32>;
@group(0) @binding(7) var<uniform> P: Params;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(workgroup_id) wg: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = linear_wg(wg, nwg) * 256u + lid.x;
    if (i >= P.n_items) {
        return;
    }
    let row = i / P.width;
    let h = i - row * P.width;
    let s = slot[row];
    var g = 0.0;
    if (s > 0u) {
        g = grad[(s - 1u) * P.width + h] * step[0];
    }
    let mm = P.b1 * m[i] + (1.0 - P.b1) * g;
    let vv = P.b2 * v[i] + (1.0 - P.b2) * g * g;
    m[i] = mm;
    v[i] = vv;
    var nw = w[i] * (1.0 - P.wd * P.lr) - (P.lr / P.bc1) * mm / (sqrt(vv) / P.bc2s + P.eps);
    if ((P.flags & 1u) != 0u) {
        let s = slow[i] + P.alpha * (nw - slow[i]);
        slow[i] = s;
        nw = s;
    }
    w[i] = nw;
}
"#;

/// AdamW over the rows this batch touched, catching each up over the steps since it last moved.
const K_STEP_SPARSE: &str = r#"
@group(0) @binding(0) var<storage, read_write> w: array<f32>;
@group(0) @binding(1) var<storage, read_write> m: array<f32>;
@group(0) @binding(2) var<storage, read_write> v: array<f32>;
@group(0) @binding(3) var<storage, read> touched: array<u32>;
@group(0) @binding(4) var<storage, read> grad: array<f32>;
@group(0) @binding(5) var<storage, read> step: array<f32>;
@group(0) @binding(6) var<storage, read> last: array<u32>;
@group(0) @binding(7) var<uniform> P: Params;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(workgroup_id) wg: vec3<u32>,
        @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = linear_wg(wg, nwg) * 256u + lid.x;
    if (i >= P.n_items) {
        return;
    }
    let idx = i / P.width;          // position in the touched list
    let h = i - idx * P.width;
    let row = touched[idx];
    let cell = row * P.width + h;

    var mm = m[cell];
    var vv = v[cell];
    var ww = w[cell];

    let lastv = last[row];
    var miss = 0u;
    if (P.t_now > lastv + 1u) {
        miss = P.t_now - lastv - 1u;
    }
    var k = 0u;
    loop {
        if (k >= miss || abs(mm) <= 1e-12) { break; }
        k = k + 1u;
        let st = f32(lastv + k);
        let bc1 = 1.0 - pow(P.b1, st);
        let bc2s = sqrt(1.0 - pow(P.b2, st));
        mm = mm * P.b1;
        vv = vv * P.b2;
        ww = ww * (1.0 - P.wd * P.lr) - (P.lr / bc1) * mm / (sqrt(vv) / bc2s + P.eps);
    }
    if (k < miss && P.wd != 0.0) {
        ww = ww * pow(1.0 - P.wd * P.lr, f32(miss - k));
    }

    let g = grad[idx * P.width + h] * step[0];
    mm = P.b1 * mm + (1.0 - P.b1) * g;
    vv = P.b2 * vv + (1.0 - P.b2) * g * g;
    m[cell] = mm;
    v[cell] = vv;
    w[cell] = ww * (1.0 - P.wd * P.lr) - (P.lr / P.bc1) * mm / (sqrt(vv) / P.bc2s + P.eps);
}
"#;

/// Runs after `K_STEP_SPARSE`: stamping inside it races with the row's other cells still reading `last`.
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
@group(0) @binding(5) var<storage, read_write> slow: array<f32>;
@group(0) @binding(6) var<uniform> P: Params;
@group(0) @binding(7) var<storage, read> fd: array<f32>;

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
    if ((P.flags & 1u) != 0u) {
        let s = slow[i] + P.alpha * (nw - slow[i]);
        slow[i] = s;
        nw = s;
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

/// A CSR over one sparse table for one batch: which rows the batch touched, and which examples touched each.
struct Csr {
    counts: Vec<u32>,
    rowptr: Vec<u32>,
    exids: Vec<u32>,
    /// Row segments of at most `SEG` examples, four words each: touched row, span start and end in `exids`, and the partial-sum slot or `NO_PART` when the row is one segment.
    segs: Vec<u32>,
    /// Rows of more than one segment, three words each: touched row and its partial-sum slot range.
    multi: Vec<u32>,
    /// `slot[row]` is one past the row's index in the touched list, zero for an untouched row.
    slot: Vec<u32>,
    /// The inverse of `slot`: `touched[slot[row] - 1] == row`.
    touched: Vec<u32>,
}

impl Csr {
    fn new(n_rows: usize) -> Csr {
        Csr {
            counts: vec![0; n_rows],
            rowptr: Vec::new(),
            exids: Vec::new(),
            segs: Vec::new(),
            multi: Vec::new(),
            slot: vec![0; n_rows],
            touched: Vec::new(),
        }
    }

    /// Build from `(row, example)` pairs given as a row per `(example, mask)` cell of `rows`, `stride` per example.
    fn build(
        &mut self,
        rows: &[u32],
        n_ex: usize,
        stride: usize,
        n_masks: usize,
        row_off: impl Fn(usize) -> u32,
    ) {
        for &r in &self.touched {
            self.counts[r as usize] = 0;
        }
        for e in 0..n_ex {
            let off = row_off(e);
            for m in 0..n_masks {
                self.counts[(rows[e * stride + m] + off) as usize] += 1;
            }
        }
        self.rowptr.clear();
        self.rowptr.push(0);
        let mut total = 0u32;
        let mut t = 0u32;
        self.touched.clear();
        for r in 0..self.counts.len() {
            let c = self.counts[r];
            if c == 0 {
                self.slot[r] = 0;
                continue;
            }
            t += 1;
            self.slot[r] = t;
            self.touched.push(r as u32);
            total += c;
            self.rowptr.push(total);
            self.counts[r] = total - c;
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
        for e in 0..n_ex {
            let off = row_off(e);
            for m in 0..n_masks {
                let r = (rows[e * stride + m] + off) as usize;
                let k = self.counts[r] as usize;
                self.exids[k] = e as u32;
                self.counts[r] += 1;
            }
        }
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
    row_ft: wgpu::BindGroup,
    fin_ft: wgpu::BindGroup,
    row_pa: wgpu::BindGroup,
    fin_pa: wgpu::BindGroup,
    bias: wgpu::BindGroup,
    dense: wgpu::BindGroup,
    fin: wgpu::BindGroup,
    step_ft: wgpu::BindGroup,
    step_pa: wgpu::BindGroup,
    sparse_ft: wgpu::BindGroup,
    sparse_pa: wgpu::BindGroup,
    stamp_ft: wgpu::BindGroup,
    stamp_pa: wgpu::BindGroup,
    fold: [wgpu::BindGroup; 3],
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
    dense_now: bool,
    la_fold: bool,
    la_prime: bool,
}

struct Kernel {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

/// Per-kernel GPU time under `KUROOBI_GPU_PROF=1`: every `PROF_EVERY`th batch runs each kernel in its own pass bracketed by timestamps and is drained on the spot, so the sampled batches cost a little extra and the rest run untouched.
struct Prof {
    qs: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    rb: wgpu::Buffer,
    period_ns: f32,
    /// Summed nanoseconds per kernel and how many samples each has.
    acc: [f64; PROF_N],
    samples: [u32; PROF_N],
}

const PROF_EVERY: u32 = 32;
const PROF_NAMES: [&str; PROF_N] = [
    "fwd_bwd",
    "row_ft",
    "row_pa",
    "fin_ft",
    "fin_pa",
    "bias_part",
    "dense_grad",
    "finalize",
    "step_ft",
    "step_pa",
    "step_dense",
    "step_ft_la",
    "step_pa_la",
    "step_dense_la",
];
const PROF_N: usize = 14;
/// Pass index of the first step kernel, and the offset to its Lookahead-sync twin.
const PROF_STEP: usize = 8;
const UNTIMED: usize = PROF_N;
const PROF_LA: usize = 3;

pub struct GpuTrainer<D: Dims = MainDims> {
    dims: std::marker::PhantomData<D>,
    device: wgpu::Device,
    heads_only: bool,
    prof: Option<Prof>,
    queue: wgpu::Queue,
    k_fwd_bwd: Kernel,
    k_row_grad: Kernel,
    k_row_grad_pair: Kernel,
    k_row_finish: Kernel,
    k_bias_part: Kernel,
    k_dense_grad: Kernel,
    k_finalize: Kernel,
    k_step_rows: Kernel,
    k_step_sparse: Kernel,
    k_stamp_rows: Kernel,
    k_la_fold: Kernel,
    k_step_dense: Kernel,
    k_factor: Kernel,
    factors: Factors,
    /// Adam moments and the latest step of the shared read-out; zero and unused without `factors.heads`.
    b_factor: [wgpu::Buffer; 3],
    /// Force the dense step (measurement; see the dispatch).
    dense_step: bool,
    /// Seconds spent building the CSRs (measurement).
    t_csr: f64,

    n_masks: usize,
    nfb: usize,
    ft_rows: usize,
    pa_rows: usize,
    batch: usize,

    b_ft: wgpu::Buffer,
    b_ft_m: wgpu::Buffer,
    b_ft_v: wgpu::Buffer,
    b_pa: wgpu::Buffer,
    b_pa_m: wgpu::Buffer,
    b_pa_v: wgpu::Buffer,
    b_dense: wgpu::Buffer,
    b_dense_m: wgpu::Buffer,
    b_dense_v: wgpu::Buffer,
    la_slow: [wgpu::Buffer; 3],
    b_inp: wgpu::Buffer,
    b_rec: wgpu::Buffer,
    b_stage_off: wgpu::Buffer,
    b_ft_segs: wgpu::Buffer,
    b_ft_multi: wgpu::Buffer,
    b_ft_part: wgpu::Buffer,
    b_ft_exids: wgpu::Buffer,
    b_ft_slot: wgpu::Buffer,
    b_ft_touch: wgpu::Buffer,
    b_ft_last: wgpu::Buffer,
    b_ft_grad: wgpu::Buffer,
    b_ft_sq: wgpu::Buffer,
    b_pa_segs: wgpu::Buffer,
    b_pa_multi: wgpu::Buffer,
    b_pa_part: wgpu::Buffer,
    b_pa_exids: wgpu::Buffer,
    b_pa_slot: wgpu::Buffer,
    b_pa_touch: wgpu::Buffer,
    b_pa_last: wgpu::Buffer,
    b_pa_grad: wgpu::Buffer,
    b_pa_sq: wgpu::Buffer,
    b_part: wgpu::Buffer,
    b_sqe: wgpu::Buffer,
    b_dense_grad: wgpu::Buffer,
    b_dense_sq: wgpu::Buffer,
    b_step: wgpu::Buffer,
    b_stats: wgpu::Buffer,
    b_stats_read: wgpu::Buffer,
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
    rb_ft: wgpu::Buffer,
    rb_pa: wgpu::Buffer,
    rb_dense: wgpu::Buffer,

    beta1: f32,
    beta2: f32,
    eps: f32,
    t: u32,
    la_k: u32,
    la_alpha: f32,
    la_step: u32,
    la_primed: bool,
    pending: std::collections::VecDeque<wgpu::SubmissionIndex>,
    batches: [Batch; 2],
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
                D::L2 <= WG && D::L1 * 2 <= WG,
                "fwd_bwd gives each middle-layer lane a thread"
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
        let k_fwd_bwd = make(K_FWD_BWD, "fwd_bwd");
        let row_grad_src = |w: usize, packed: bool| {
            format!(
                "const PER: u32 = {}u;\nconst W: u32 = {w}u;\nconst PACKED: bool = {packed};\nconst TREE: bool = {};\n{K_ROW_GRAD}",
                WG / w,
                w < 64
            )
        };
        let k_row_grad = make(&row_grad_src(D::ACC, true), "row_grad");
        let k_row_grad_pair = make(&row_grad_src(D::PA, false), "row_grad_pair");
        let k_row_finish = make(K_ROW_FINISH, "row_finish");
        let k_bias_part = make(K_BIAS_PART, "bias_part");
        let k_dense_grad = make(K_DENSE_GRAD, "dense_grad");
        let k_finalize = make(K_FINALIZE, "finalize");
        let k_step_rows = make(K_STEP_ROWS, "step_rows");
        let k_step_sparse = make(K_STEP_SPARSE, "step_sparse");
        let k_stamp_rows = make(K_STAMP_ROWS, "stamp_rows");
        let k_la_fold = make(K_LA_FOLD, "la_fold");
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
        let mut dense = Vec::with_capacity(D::N_DENSE);
        dense.extend_from_slice(&nn.so_l1_w);
        dense.extend_from_slice(&nn.so_l1_b);
        dense.extend_from_slice(&nn.so_l2_w);
        dense.extend_from_slice(&nn.so_l2_b);
        dense.extend_from_slice(&nn.so_out_w);
        dense.extend_from_slice(&nn.so_out_b);
        dense.extend_from_slice(&nn.ft_bias);
        dense.extend_from_slice(&nn.pa_bias);
        assert_eq!(dense.len(), D::N_DENSE);

        let wu = st | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let b_ft = upload("ft", &nn.ft, wu);
        let b_pa = upload("pa", &nn.pa, wu);
        let b_dense = upload("dense", &dense, wu);
        let sr = st | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let b_ft_m = upload("ft_m", &adam.m_ft, sr);
        let b_ft_v = upload("ft_v", &adam.v_ft, sr);
        let b_pa_m = upload("pa_m", &adam.m_pa, sr);
        let b_pa_v = upload("pa_v", &adam.v_pa, sr);
        let pack = |so: &[Vec<f32>], bft: &[f32], bpa: &[f32]| {
            let mut v: Vec<f32> = Vec::with_capacity(D::N_DENSE);
            for t in so {
                v.extend_from_slice(t);
            }
            v.extend_from_slice(bft);
            v.extend_from_slice(bpa);
            v.resize(D::N_DENSE, 0.0);
            v
        };
        let b_dense_m = upload(
            "dense_m",
            &pack(&adam.m_so, &adam.m_ft_bias, &adam.m_pa_bias),
            sr,
        );
        let b_dense_v = upload(
            "dense_v",
            &pack(&adam.v_so, &adam.v_ft_bias, &adam.v_pa_bias),
            sr,
        );
        let mut la_primed = false;
        let la_slow = if lookahead.0 > 0 {
            let dst = st | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
            let (ft, pa, dense) = match &adam.la_slow[..] {
                // `NnueOf::trainable_tables` order.
                [ft, ft_bias, pa, pa_bias, so @ ..] => {
                    (ft.clone(), pa.clone(), pack(so, ft_bias, pa_bias))
                }
                // Checkpoints from before the GPU's state took the CPU's shape.
                [ft, pa, dense] => (ft.clone(), pa.clone(), dense.clone()),
                _ => Default::default(),
            };
            la_primed =
                ft.len() == nn.ft.len() && pa.len() == nn.pa.len() && dense.len() == D::N_DENSE;
            if la_primed {
                [
                    upload("ft_slow", &ft, dst),
                    upload("pa_slow", &pa, dst),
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
        let b_stage_off = zeros("stage_off", SO_STAGES + 1, sd);
        let seg_max = |touch_max: usize| touch_max + max_occ / SEG as usize;
        let part_max = 2 * max_occ / SEG as usize;
        let b_ft_segs = zeros("ft_segs", 4 * seg_max(ft_touch_max), sd);
        let b_ft_multi = zeros("ft_multi", 3 * part_max, sd);
        let b_ft_part = zeros("ft_part", part_max * D::ACC, st);
        let b_ft_exids = zeros("ft_exids", max_occ, sd);
        let b_ft_slot = zeros("ft_slot", ft_rows, sd);
        let b_ft_touch = zeros("ft_touch", ft_touch_max, sd);
        let b_ft_last = upload_u32("ft_last", &adam.ft_last, sd | wgpu::BufferUsages::COPY_SRC);
        let b_ft_grad = zeros("ft_grad", ft_touch_max * D::ACC, st);
        let b_ft_sq = zeros("ft_sq", ft_touch_max, st);
        let b_pa_segs = zeros("pa_segs", 4 * seg_max(pa_touch_max), sd);
        let b_pa_multi = zeros("pa_multi", 3 * part_max, sd);
        let b_pa_part = zeros("pa_part", part_max * D::PA, st);
        let b_pa_exids = zeros("pa_exids", max_occ, sd);
        let b_pa_slot = zeros("pa_slot", pa_rows, sd);
        let b_pa_touch = zeros("pa_touch", pa_touch_max, sd);
        let b_pa_last = upload_u32("pa_last", &adam.pa_last, sd | wgpu::BufferUsages::COPY_SRC);
        let b_pa_grad = zeros("pa_grad", pa_touch_max * D::PA, st);
        let b_pa_sq = zeros("pa_sq", pa_touch_max, st);
        let n_chunks_max = batch.div_ceil(CHUNK);
        let b_part = zeros("part", n_chunks_max * D::PART, st);
        let b_sqe = zeros("sqe", n_chunks_max, st);
        let b_dense_grad = zeros("dense_grad", D::N_DENSE, st);
        let b_dense_sq = zeros("dense_sq", D::N_DENSE.div_ceil(WG), st);
        let b_step = zeros("step", 4, st);
        let b_stats = zeros(
            "stats",
            4,
            st | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        );
        let b_stats_read = zeros(
            "stats_read",
            4,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );
        let uni = || {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("params"),
                size: (N_PARAMS * 4) as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let rb = |label: &str, n: usize| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (n * 4) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let rb_ft = rb("rb_ft", nn.ft.len());
        let rb_pa = rb("rb_pa", nn.pa.len());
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
        let rb_dense = rb("rb_dense", D::N_DENSE);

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
        GpuTrainer {
            dims: std::marker::PhantomData,
            device,
            prof,
            queue,
            k_fwd_bwd,
            k_row_grad,
            k_row_grad_pair,
            k_row_finish,
            k_bias_part,
            k_dense_grad,
            k_finalize,
            k_step_rows,
            k_step_sparse,
            k_stamp_rows,
            k_la_fold,
            k_step_dense,
            k_factor,
            factors,
            b_factor,
            dense_step: std::env::var_os("KUROOBI_GPU_DENSE_STEP").is_some(),
            t_csr: 0.0,
            n_masks,
            nfb,
            ft_rows,
            pa_rows,
            batch,
            b_ft,
            b_ft_m,
            b_ft_v,
            b_pa,
            b_pa_m,
            b_pa_v,
            b_dense,
            b_dense_m,
            b_dense_v,
            la_slow,
            b_inp,
            b_rec,
            b_stage_off,
            b_ft_segs,
            b_ft_multi,
            b_ft_part,
            b_ft_exids,
            b_ft_slot,
            b_ft_touch,
            b_ft_last,
            b_ft_grad,
            b_ft_sq,
            b_pa_segs,
            b_pa_multi,
            b_pa_part,
            b_pa_exids,
            b_pa_slot,
            b_pa_touch,
            b_pa_last,
            b_pa_grad,
            b_pa_sq,
            b_part,
            b_sqe,
            b_dense_grad,
            b_dense_sq,
            b_step,
            b_stats,
            b_stats_read,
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
            rb_ft,
            rb_pa,
            rb_dense,
            beta1: adam.beta1,
            beta2: adam.beta2,
            eps: adam.eps,
            t: adam.t,
            la_k: lookahead.0,
            la_alpha: lookahead.1,
            la_step: adam.la_step,
            la_primed,
            pending: Default::default(),
            batches: [mk_batch(), mk_batch()],
            scratch: vec![0; batch * in_stride],
        }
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

    /// Fill `batches[slot]` from `examples`: symmetry draw, feature rows, stage sort, both CSRs.
    fn prepare(
        &mut self,
        nn: &NnueOf<D>,
        examples: &[Example],
        slot: usize,
        threads: usize,
        sym: SymPlan,
        bno: u64,
    ) {
        let n = examples.len();
        let nm = self.n_masks;
        let stride = nm + 3;
        let scratch = &mut self.scratch[..n * stride];
        let threads = threads.max(1);
        let per = n.div_ceil(threads).max(1);
        std::thread::scope(|scope| {
            for (ti, (exs, out)) in examples
                .chunks(per)
                .zip(scratch.chunks_mut(per * stride))
                .enumerate()
            {
                scope.spawn(move || {
                    let mut rs = sym.stream((ti as u64 + 1) * 0x1000 + bno + 1);
                    for (ex, o) in exs.iter().zip(out.chunks_mut(stride)) {
                        let ex = sym.apply(ex, &mut rs);
                        let board = ex.board();
                        let stage = crate::nnue::stage(&board);
                        let ix = nn.indices(ex.black, ex.white);
                        let f = nn.features_black(&ix);
                        o[..nm].copy_from_slice(&f[..nm]);
                        o[nm] = stage as u32;
                        o[nm + 1] = mob_unit(NnueOf::<D>::mob_index(&board)).to_bits();
                        o[nm + 2] = ex.score.to_bits();
                    }
                });
            }
        });
        let b = &mut self.batches[slot];
        b.n = n;
        let mut cnt = [0u32; SO_STAGES + 1];
        for e in 0..n {
            cnt[so_stage(scratch[e * stride + nm] as usize) + 1] += 1;
        }
        for s in 0..SO_STAGES {
            cnt[s + 1] += cnt[s];
        }
        b.stage_off.copy_from_slice(&cnt);
        let mut order: Vec<u32> = (0..n as u32).collect();
        order.sort_unstable_by_key(|&e| {
            let o = e as usize * stride;
            (
                so_stage(scratch[o + nm] as usize) as u32,
                scratch[o],
                scratch[o + 1],
                scratch[o + 2],
            )
        });
        for (k, &e) in order.iter().enumerate() {
            let e = e as usize;
            b.inp[k * stride..k * stride + stride]
                .copy_from_slice(&scratch[e * stride..e * stride + stride]);
        }
        let inp = &b.inp[..n * stride];
        let t_csr = std::time::Instant::now();
        let nfb = self.nfb as u32;
        let (ft, pa) = (&mut b.ft, &mut b.pa);
        std::thread::scope(|scope| {
            scope.spawn(|| ft.build(inp, n, stride, nm, |_| 0));
            pa.build(inp, n, stride, nm, |e| {
                D::pa_bucket(inp[e * stride + nm] as usize) as u32 * nfb
            });
        });
        if std::env::var_os("KUROOBI_GPU_PROF").is_some() {
            self.t_csr += t_csr.elapsed().as_secs_f64();
        }
    }

    /// Upload `batches[slot]` and record one optimizer step.
    fn submit(&mut self, slot: usize, lr: f32, wd: f32) -> wgpu::SubmissionIndex {
        let b = &self.batches[slot];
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
        let (n_dense_wg, dense_now) = self.upload_uniforms(slot, lr, wd, la_fold);
        let bg = self.binds();
        let dims = Sizes {
            n,
            chunks: n_chunks,
            dense_wg: n_dense_wg,
        };
        let steps = Steps {
            dense_now,
            la_fold,
            la_prime,
        };
        self.encode(slot, &bg, dims, steps)
    }

    fn upload_uniforms(&self, slot: usize, lr: f32, wd: f32, la_fold: bool) -> (usize, bool) {
        let b = &self.batches[slot];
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
            ..Default::default()
        };
        q.write_buffer(&self.u_fwd, 0, &base.bytes());
        q.write_buffer(
            &self.u_row_ft,
            0,
            &Params {
                n_items: b.ft.n_segs() as u32,
                width: D::ACC as u32,
                rec_off: D::R_DRAW as u32,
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
                rec_off: D::R_DPA as u32,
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
        let dense_now = self.dense_step;
        if dense_now {
            q.write_buffer(&self.b_ft_slot, 0, u32s(&b.ft.slot));
            q.write_buffer(&self.b_pa_slot, 0, u32s(&b.pa.slot));
        }
        let (ft_items, pa_items) = if dense_now {
            (self.ft_rows * D::ACC, self.pa_rows * D::PA)
        } else {
            (b.ft.n_touched() * D::ACC, b.pa.n_touched() * D::PA)
        };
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
                        ..step_base
                    }
                    .bytes(),
                );
            }
        }
        (n_dense_wg, dense_now)
    }

    fn binds(&self) -> Binds {
        Binds {
            fwd: self.bind(
                &self.k_fwd_bwd,
                &[
                    &self.b_inp,
                    &self.b_ft,
                    &self.b_pa,
                    &self.b_dense,
                    &self.b_rec,
                    &self.u_fwd,
                ],
            ),
            row_ft: self.bind(
                &self.k_row_grad,
                &[
                    &self.b_rec,
                    &self.b_ft_segs,
                    &self.b_ft_exids,
                    &self.b_ft_grad,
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
                    &self.b_ft_grad,
                    &self.b_ft_sq,
                    &self.u_fin_ft,
                ],
            ),
            row_pa: self.bind(
                &self.k_row_grad_pair,
                &[
                    &self.b_rec,
                    &self.b_pa_segs,
                    &self.b_pa_exids,
                    &self.b_pa_grad,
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
                    &self.b_pa_grad,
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
            step_ft: self.bind(
                &self.k_step_rows,
                &[
                    &self.b_ft,
                    &self.b_ft_m,
                    &self.b_ft_v,
                    &self.b_ft_slot,
                    &self.b_ft_grad,
                    &self.b_step,
                    &self.la_slow[0],
                    &self.u_step_ft,
                ],
            ),
            step_pa: self.bind(
                &self.k_step_rows,
                &[
                    &self.b_pa,
                    &self.b_pa_m,
                    &self.b_pa_v,
                    &self.b_pa_slot,
                    &self.b_pa_grad,
                    &self.b_step,
                    &self.la_slow[1],
                    &self.u_step_pa,
                ],
            ),
            sparse_ft: self.bind(
                &self.k_step_sparse,
                &[
                    &self.b_ft,
                    &self.b_ft_m,
                    &self.b_ft_v,
                    &self.b_ft_touch,
                    &self.b_ft_grad,
                    &self.b_step,
                    &self.b_ft_last,
                    &self.u_step_ft,
                ],
            ),
            sparse_pa: self.bind(
                &self.k_step_sparse,
                &[
                    &self.b_pa,
                    &self.b_pa_m,
                    &self.b_pa_v,
                    &self.b_pa_touch,
                    &self.b_pa_grad,
                    &self.b_step,
                    &self.b_pa_last,
                    &self.u_step_pa,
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
                    &self.k_la_fold,
                    &[&self.b_ft, &self.la_slow[0], &self.u_fold_ft],
                ),
                self.bind(
                    &self.k_la_fold,
                    &[&self.b_pa, &self.la_slow[1], &self.u_fold_pa],
                ),
                self.bind(
                    &self.k_la_fold,
                    &[&self.b_dense, &self.la_slow[2], &self.u_fold_dense],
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
                    &self.la_slow[2],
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
        slot: usize,
        bg: &Binds,
        Sizes {
            n,
            chunks: n_chunks,
            dense_wg: n_dense_wg,
        }: Sizes,
        Steps {
            dense_now,
            la_fold,
            la_prime,
        }: Steps,
    ) -> wgpu::SubmissionIndex {
        let b = &self.batches[slot];
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("step"),
            });
        let sampled = self.prof.is_some() && self.t.is_multiple_of(PROF_EVERY);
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
            run(0, &self.k_fwd_bwd, &bg.fwd, n);
            run(
                1,
                &self.k_row_grad,
                &bg.row_ft,
                b.ft.n_segs().div_ceil(WG / D::ACC),
            );
            run(
                2,
                &self.k_row_grad_pair,
                &bg.row_pa,
                b.pa.n_segs().div_ceil(WG / D::PA),
            );
            if b.ft.n_multi() > 0 {
                run(3, &self.k_row_finish, &bg.fin_ft, b.ft.n_multi());
            }
            if b.pa.n_multi() > 0 {
                run(4, &self.k_row_finish, &bg.fin_pa, b.pa.n_multi());
            }
            run(5, &self.k_bias_part, &bg.bias, n_chunks);
            run(6, &self.k_dense_grad, &bg.dense, n_dense_wg);
            run(7, &self.k_finalize, &bg.fin, 1);
            let st = PROF_STEP + if la_fold { PROF_LA } else { 0 };
            if dense_now {
                if !self.heads_only {
                    run(
                        st,
                        &self.k_step_rows,
                        &bg.step_ft,
                        (self.ft_rows * D::ACC).div_ceil(WG),
                    );
                }
                run(
                    st + 1,
                    &self.k_step_rows,
                    &bg.step_pa,
                    (self.pa_rows * D::PA).div_ceil(WG),
                );
            } else {
                if !self.heads_only {
                    run(
                        st,
                        &self.k_step_sparse,
                        &bg.sparse_ft,
                        (b.ft.n_touched() * D::ACC).div_ceil(WG),
                    );
                }
                run(
                    st + 1,
                    &self.k_step_sparse,
                    &bg.sparse_pa,
                    (b.pa.n_touched() * D::PA).div_ceil(WG),
                );
                if !self.heads_only {
                    let n_wg = b.ft.n_touched().div_ceil(WG);
                    run(UNTIMED, &self.k_stamp_rows, &bg.stamp_ft, n_wg);
                }
                let n_wg = b.pa.n_touched().div_ceil(WG);
                run(UNTIMED, &self.k_stamp_rows, &bg.stamp_pa, n_wg);
            }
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
                run(
                    st,
                    &self.k_la_fold,
                    &bg.fold[0],
                    (self.ft_rows * D::ACC).div_ceil(WG),
                );
                run(
                    st + 1,
                    &self.k_la_fold,
                    &bg.fold[1],
                    (self.pa_rows * D::PA).div_ceil(WG),
                );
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
        if sampled {
            self.pending.push_back(idx.clone());
            self.drain(0);
            self.take_prof_sample(la_fold);
            for (name, c) in [
                ("ft", &self.batches[slot].ft),
                ("pa", &self.batches[slot].pa),
            ] {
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
            if i >= PROF_STEP && (i >= PROF_STEP + PROF_LA) != la_fold {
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
            let per_batch = if i >= PROF_STEP + PROF_LA {
                ms / k
            } else if i >= PROF_STEP && self.la_k > 0 {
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
        let mut slot = 0;
        let prof = std::env::var_os("KUROOBI_GPU_PROF").is_some();
        let t_all = std::time::Instant::now();
        let (mut t_wait, mut t_prep, mut t_submit) = (0.0f64, 0.0f64, 0.0f64);
        for (bno, chunk) in examples.chunks(self.batch).enumerate() {
            let t0 = std::time::Instant::now();
            self.drain(1);
            let t1 = std::time::Instant::now();
            self.prepare(nn, chunk, slot, threads, sym, bno as u64);
            let t2 = std::time::Instant::now();
            let lr = lr_for_step();
            let idx = self.submit(slot, lr, wd);
            let t3 = std::time::Instant::now();
            t_wait += (t1 - t0).as_secs_f64();
            t_prep += (t2 - t1).as_secs_f64();
            t_submit += (t3 - t2).as_secs_f64();
            self.pending.push_back(idx);
            slot ^= 1;
        }
        let t0 = std::time::Instant::now();
        self.drain(0);
        t_wait += t0.elapsed().as_secs_f64();
        if prof {
            eprintln!(
                "gpu prof: total {:.2}s = wait {t_wait:.2}s prep {t_prep:.2}s (csr {:.2}s) submit {t_submit:.2}s",
                t_all.elapsed().as_secs_f64(),
                self.t_csr
            );
            self.t_csr = 0.0;
            self.report_prof();
        }
        let mut out = [0f32; 4];
        self.read_back(&self.b_stats, &self.b_stats_read, &mut out);
        out[0] as f64
    }

    fn read_back(&self, src: &wgpu::Buffer, staging: &wgpu::Buffer, out: &mut [f32]) {
        let bytes = (out.len() * 4) as u64;
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("readback"),
            });
        enc.copy_buffer_to_buffer(src, 0, staging, 0, bytes);
        let idx = self.queue.submit([enc.finish()]);
        let (tx, rx) = mpsc::channel();
        staging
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
        {
            let view = staging.slice(..bytes).get_mapped_range();
            out.copy_from_slice(bytemuck::cast_slice(&view));
        }
        staging.unmap();
    }

    fn read_back_u32(&self, src: &wgpu::Buffer, out: &mut [u32]) {
        let bytes = (out.len() * 4) as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("u32 readback"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_buffer_to_buffer(src, 0, &staging, 0, bytes);
        let idx = self.queue.submit([enc.finish()]);
        let (tx, rx) = mpsc::channel();
        staging
            .slice(..bytes)
            .map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
        let _ = self.device.poll(wgpu::PollType::Wait {
            submission_index: Some(idx),
            timeout: None,
        });
        let _ = rx.recv();
        out.copy_from_slice(bytemuck::cast_slice(
            &staging.slice(..bytes).get_mapped_range(),
        ));
        staging.unmap();
    }

    /// Bring the optimizer's own state back, not just the weights.
    pub fn download_state(&mut self, nn: &mut NnueOf<D>, adam: &mut AdamState) {
        self.download(nn);
        self.read_back(&self.b_ft_m, &self.rb_ft, &mut adam.m_ft);
        self.read_back(&self.b_ft_v, &self.rb_ft, &mut adam.v_ft);
        self.read_back(&self.b_pa_m, &self.rb_pa, &mut adam.m_pa);
        self.read_back(&self.b_pa_v, &self.rb_pa, &mut adam.v_pa);
        self.read_back_u32(&self.b_ft_last, &mut adam.ft_last);
        self.read_back_u32(&self.b_pa_last, &mut adam.pa_last);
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
            self.read_back(src, &self.rb_dense, &mut d);
            for (t, (lo, hi)) in D::so_ranges().into_iter().enumerate() {
                so[t].copy_from_slice(&d[lo..hi]);
            }
            bias_ft.copy_from_slice(&d[D::D_FTB..D::D_PAB]);
            bias_pa.copy_from_slice(&d[D::D_PAB..D::N_DENSE]);
        }
        let n = if self.factors.heads { D::FACTOR_LEN } else { 0 };
        for (src, held) in [
            (&self.b_factor[0], &mut adam.m_factor),
            (&self.b_factor[1], &mut adam.v_factor),
        ] {
            held.resize(n, 0.0);
            if n > 0 {
                self.read_back(src, &self.rb_dense, held);
            }
        }
        adam.la_slow.clear();
        // Before the first sync there is nothing to keep: the buffers are still zero.
        if self.la_primed {
            let mut ft = vec![0f32; nn.ft.len()];
            let mut pa = vec![0f32; nn.pa.len()];
            self.read_back(&self.la_slow[0], &self.rb_ft, &mut ft);
            self.read_back(&self.la_slow[1], &self.rb_pa, &mut pa);
            self.read_back(&self.la_slow[2], &self.rb_dense, &mut d);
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
        self.read_back(&self.b_ft, &self.rb_ft, &mut nn.ft);
        self.read_back(&self.b_pa, &self.rb_pa, &mut nn.pa);
        let mut dense = vec![0f32; D::N_DENSE];
        self.read_back(&self.b_dense, &self.rb_dense, &mut dense);
        nn.so_l1_w.copy_from_slice(&dense[D::D_L1W..D::D_L1B]);
        nn.so_l1_b.copy_from_slice(&dense[D::D_L1B..D::D_L2W]);
        nn.so_l2_w.copy_from_slice(&dense[D::D_L2W..D::D_L2B]);
        nn.so_l2_b.copy_from_slice(&dense[D::D_L2B..D::D_OW]);
        nn.so_out_w.copy_from_slice(&dense[D::D_OW..D::D_OB]);
        nn.so_out_b.copy_from_slice(&dense[D::D_OB..D::D_FTB]);
        nn.ft_bias.copy_from_slice(&dense[D::D_FTB..D::D_PAB]);
        nn.pa_bias.copy_from_slice(&dense[D::D_PAB..D::N_DENSE]);
    }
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
            rs ^= rs >> 12;
            rs ^= rs << 25;
            rs ^= rs >> 27;
            let k = (rs.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 59) % mv.count_ones() as u64;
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
        let tol = lr * 0.05;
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
                assert!(d <= lr * 0.05, "first on gpu {first_on_gpu}: off by {d}");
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
        let tol = lr * 0.05;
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
