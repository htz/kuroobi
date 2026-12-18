//! The x86-64 kernels: AVX2, with AVX-VNNI or AVX-512 where the CPU has them, asked at run time because the
//! shipped build assumes only AVX2.
//!
//! The layers read unsigned inputs (`x`, not `x - 128`), so their biases are the plain ones.

use super::{
    so_stage, Aligned, Dims, MainDims, Nnue, StackQ, H, OUT_IN, PA_DIMS, ROW_CLAMP, SO_L1, SO_L2,
    SO_SKIP, SO_STAGES,
};
use crate::nnue::{ACC_DIMS, PA_BUCKETS};
use crate::pattern_index::MAX_MASKS;
use std::arch::x86_64::*;
use std::mem::MaybeUninit;

/// Lanes of a position's sums: the transformer's, then its bucket's phase lanes.
const SUMS: usize = ACC_DIMS + PA_DIMS;
const L1_IN: usize = SO_SKIP + 8;
const L2_IN: usize = SO_L1 * 2;
/// `vpmaddubsw` adds two products of an input up to 255 in 16 bits, so a pair's weights may sum to this.
const PAIR_MAX: i32 = 128;

#[inline(always)]
fn has_avx512() -> bool {
    is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("avx512bw")
}

#[inline(always)]
fn has_avxvnni() -> bool {
    is_x86_feature_detected!("avxvnni")
}

/// Which four inputs `vpackuswb` puts in dword `q` of its output when a register has `lanes` 16 B lanes: it
/// interleaves its two operands lane by lane.
#[inline(always)]
const fn packed_chunk(q: usize, lanes: usize) -> usize {
    let v = 4 * lanes;
    q / v * v + q % v / 4 * 2 + q % 2 + q % 4 / 2 * 2 * lanes
}

/// What a layer's weights lose to [`PAIR_MAX`], added back one by one: 14 of 188,160 pairs in the shipped network.
struct Excess {
    input: u16,
    out: u16,
    weight: i32,
}

/// The layers' weights and biases as only these kernels read them.
#[derive(Default)]
pub(super) struct Extra {
    /// Per bucket, the transformer's biases and then the bucket's.
    bias: Aligned<i16>,
    l1_b: Aligned<i32>,
    l2_b: Aligned<i32>,
    out_b: Vec<i32>,
    /// `l1_w` and `l2_w` within [`PAIR_MAX`], and per stage what that took off.
    l1_w: Aligned<i8>,
    l1_excess: Vec<Vec<Excess>>,
    l2_w: Aligned<i8>,
    l2_excess: Vec<Vec<Excess>>,
}

impl Extra {
    pub(super) fn of<D: Dims>(q: &StackQ<D>) -> Extra {
        let plain = |b: &[i32], w: &[i8], n_out: usize| -> Aligned<i32> {
            let per_stage = w.len() / SO_STAGES;
            let mut out = Aligned::new(b.len());
            for (i, (o, &b)) in out.iter_mut().zip(b).enumerate() {
                let w = &w[i / n_out * per_stage..][..per_stage];
                let own = w.chunks(4).skip(i % n_out).step_by(n_out).flatten();
                *o = b - 128 * own.map(|&w| w as i32).sum::<i32>();
            }
            out
        };
        let bounded = |w: &[i8], n_out: usize| -> (Aligned<i8>, Vec<Vec<Excess>>) {
            let per_stage = w.len() / SO_STAGES;
            let mut out: Aligned<i8> = w.iter().copied().collect();
            let excess = out
                .chunks_mut(per_stage)
                .map(|stage| {
                    let mut list = Vec::new();
                    for (p, pair) in stage.chunks_mut(2).enumerate() {
                        let sum = pair[0] as i32 + pair[1] as i32;
                        let over = sum - sum.clamp(-PAIR_MAX, PAIR_MAX);
                        if over != 0 {
                            pair[0] = (pair[0] as i32 - over) as i8;
                            list.push(Excess {
                                input: (p / 2 / n_out * 4 + p % 2 * 2) as u16,
                                out: (p / 2 % n_out) as u16,
                                weight: over,
                            });
                        }
                    }
                    list
                })
                .collect();
            (out, excess)
        };
        let (l1_w, l1_excess) = bounded(&q.l1_w, D::L1);
        let (l2_w, l2_excess) = bounded(&q.l2_w, D::L2);
        let out_b = q.out_b.iter().zip(q.out_w.chunks(D::OUT_IN));
        Extra {
            bias: (0..D::PA_BUCKETS)
                .flat_map(|b| q.ft_bias.iter().chain(&q.pa_bias[b * D::PA..][..D::PA]))
                .copied()
                .collect(),
            l1_b: plain(&q.l1_b, &q.l1_w, D::L1),
            l2_b: plain(&q.l2_b, &q.l2_w, D::L2),
            out_b: out_b
                .map(|(&b, w)| b - 128 * w.iter().map(|&w| w as i32).sum::<i32>())
                .collect(),
            l1_w,
            l1_excess,
            l2_w,
            l2_excess,
        }
    }
}

#[repr(align(64))]
struct Sums(MaybeUninit<[i16; SUMS]>);

/// Where a position's rows are: the transformer's table and the phase table of its bucket.
#[derive(Clone, Copy)]
struct Tables {
    ft: *const i16,
    pa: *const i16,
}

impl Tables {
    /// Lane `i` of row `r`, counted across both tables.
    #[inline(always)]
    unsafe fn at(self, r: u32, i: usize) -> *const i16 {
        if i < ACC_DIMS {
            self.ft.add(r as usize * ACC_DIMS + i)
        } else {
            self.pa.add(r as usize * PA_DIMS + i - ACC_DIMS)
        }
    }

    /// Starts the page walk and the first line of each row; asking for all twelve lines was no faster.
    #[inline(always)]
    unsafe fn prefetch(self, rows: &[u32]) {
        for &r in rows {
            crate::prefetch::l1(self.at(r, 0));
            crate::prefetch::l1(self.at(r, ACC_DIMS));
        }
    }
}

/// The rows summed onto `from`, both tables in one pass.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn sum_avx512(t: Tables, from: *const i16, rows: &[u32]) -> [__m512i; SUMS / 32] {
    let load = |p: *const i16| _mm512_loadu_si512(p as *const __m512i);
    let mut acc = std::array::from_fn(|i| load(from.add(i * 32)));
    t.prefetch(rows);
    for &r in rows {
        for (i, a) in acc.iter_mut().enumerate() {
            *a = _mm512_add_epi16(*a, load(t.at(r, i * 32)));
        }
    }
    acc
}

/// [`sum_avx512`], eight registers of the lanes at a time.
#[inline(always)]
unsafe fn sum_avx2(t: Tables, from: *const i16, rows: &[u32]) -> Sums {
    let load = |p: *const i16| _mm256_loadu_si256(p as *const __m256i);
    let mut sums = Sums(MaybeUninit::uninit());
    let to = sums.0.as_mut_ptr() as *mut i16;
    t.prefetch(rows);
    for part in (0..SUMS).step_by(128) {
        let mut acc: [__m256i; 8] = std::array::from_fn(|i| load(from.add(part + i * 16)));
        for &r in rows {
            let row = t.at(r, part);
            for (i, a) in acc.iter_mut().enumerate() {
                *a = _mm256_add_epi16(*a, load(row.add(i * 16)));
            }
        }
        for (i, &a) in acc.iter().enumerate() {
            _mm256_store_si256(to.add(part + i * 16) as *mut __m256i, a);
        }
    }
    sums
}

#[inline(always)]
fn mob_input(mob: usize) -> i32 {
    (mob as i32 * 7).min(255)
}

/// `L1`'s input `i`, as the kernels compute it.
fn input(sums: &[i16; SUMS], i: usize, mob: usize) -> i32 {
    let v = |i: usize| sums[i].clamp(0, ROW_CLAMP) as i32;
    match i {
        _ if i < H => (v(i) * v(i + H)) >> 10,
        _ if i < SO_SKIP => (v(i + H) * v(i + H)) >> 10,
        SO_SKIP => mob_input(mob),
        _ => 0,
    }
}

impl StackQ<MainDims> {
    #[inline(always)]
    fn start(&self, stage: usize) -> *const i16 {
        debug_assert!(self.x86.bias.len() == PA_BUCKETS * SUMS);
        unsafe {
            self.x86
                .bias
                .as_ptr()
                .add(MainDims::pa_bucket(stage) * SUMS)
        }
    }

    #[inline(always)]
    fn at(&self, net: &Nnue, stage: usize) -> Tables {
        let (ft, pa) = self.tables(net, stage);
        Tables {
            ft: ft.as_ptr(),
            pa: pa.as_ptr(),
        }
    }

    #[inline(always)]
    pub(super) fn read_out_x86(
        &self,
        net: &Nnue,
        rows: &[u32; MAX_MASKS],
        stage: usize,
        mob: usize,
    ) -> i32 {
        let (t, from, st) = (self.at(net, stage), self.start(stage), so_stage(stage));
        unsafe {
            let rows = rows.get_unchecked(..net.n_masks);
            if has_avx512() {
                return self.eval_avx512(t, from, rows, st, mob);
            }
            let sums = sum_avx2(t, from, rows);
            if has_avxvnni() {
                self.layers_avxvnni(&sums, st, mob)
            } else {
                self.layers_avx2::<false>(&sums, st, mob)
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    unsafe fn eval_avx512(
        &self,
        t: Tables,
        from: *const i16,
        rows: &[u32],
        st: usize,
        mob: usize,
    ) -> i32 {
        let sums = sum_avx512(t, from, rows);
        let load = |p: *const i16, r: usize| _mm512_loadu_si512(p.add(r * 32) as *const __m512i);
        let (zero, clamp) = (_mm512_setzero_si512(), _mm512_set1_epi16(ROW_CLAMP));
        let clamped = |r: usize| _mm512_min_epi16(_mm512_max_epi16(sums[r], zero), clamp);
        // `((a << 5) * b) >> 15` as the high half of `(a << 6) * b`: at most 254.
        let product = |a: __m512i, b: __m512i| _mm512_mulhi_epi16(_mm512_slli_epi16::<6>(a), b);
        let x: [__m512i; SO_SKIP / 32] = std::array::from_fn(|r| {
            let b = clamped(r + H / 32);
            product(if r < H / 32 { clamped(r) } else { b }, b)
        });

        // `L1`: four inputs against all sixteen outputs per `vpdpbusd`, in eight chains.
        let w1 = self.l1_w.as_ptr().add(st * L1_IN * SO_L1) as *const __m512i;
        let mut acc = [zero; 8];
        acc[0] = _mm512_dpbusd_epi32(
            _mm512_loadu_si512(self.x86.l1_b.as_ptr().add(st * SO_L1) as *const __m512i),
            _mm512_set1_epi32(mob_input(mob)),
            _mm512_loadu_si512(w1.add(SO_SKIP / 4)),
        );
        for k in 0..SO_SKIP / 64 {
            let b = _mm512_packus_epi16(x[2 * k], x[2 * k + 1]);
            // Spread in registers: broadcasting 4 B at a time from a stored register cost 6% of the search.
            let lanes = [
                _mm512_shuffle_i32x4::<0x00>(b, b),
                _mm512_shuffle_i32x4::<0x55>(b, b),
                _mm512_shuffle_i32x4::<0xAA>(b, b),
                _mm512_shuffle_i32x4::<0xFF>(b, b),
            ];
            for (l, &v) in lanes.iter().enumerate() {
                let dwords = [
                    _mm512_shuffle_epi32::<0x00>(v),
                    _mm512_shuffle_epi32::<0x55>(v),
                    _mm512_shuffle_epi32::<0xAA>(v),
                    _mm512_shuffle_epi32::<0xFF>(v),
                ];
                for (j, &xv) in dwords.iter().enumerate() {
                    let q = k * 16 + l * 4 + j;
                    let w = _mm512_loadu_si512(w1.add(packed_chunk(q, 4)));
                    acc[q % 8] = _mm512_dpbusd_epi32(acc[q % 8], xv, w);
                }
            }
        }
        for i in [4, 2, 1] {
            for j in 0..i {
                acc[j] = _mm512_add_epi32(acc[j], acc[j + i]);
            }
        }
        // Squared, then plain, eight of each per 16 B lane.
        let s = _mm512_cvtsepi32_epi16(acc[0]);
        let a1 = _mm512_castsi256_si512(_mm256_packus_epi16(
            _mm256_srli_epi16::<4>(_mm256_mulhi_epi16(s, s)),
            _mm256_srai_epi16::<6>(s),
        ));

        // `L2`: four registers of sixteen outputs, two chains each.
        let w2 = self.l2_w.as_ptr().add(st * L2_IN * SO_L2) as *const __m512i;
        let b2 = self.x86.l2_b.as_ptr().add(st * SO_L2) as *const __m512i;
        let mut acc2 = [zero; 8];
        for (j, a) in acc2[..4].iter_mut().enumerate() {
            *a = _mm512_loadu_si512(b2.add(j));
        }
        for q in 0..L2_IN / 4 {
            let xv = _mm512_permutexvar_epi32(_mm512_set1_epi32(q as i32), a1);
            let w = w2.add(packed_chunk(q, 2) * 4);
            for j in 0..4 {
                let a = &mut acc2[q % 2 * 4 + j];
                *a = _mm512_dpbusd_epi32(*a, xv, _mm512_loadu_si512(w.add(j)));
            }
        }
        let in_order = _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7);
        let y: [__m512i; SO_L2 / 32] = std::array::from_fn(|r| {
            let v = _mm512_packs_epi32(
                _mm512_add_epi32(acc2[2 * r], acc2[2 * r + 4]),
                _mm512_add_epi32(acc2[2 * r + 1], acc2[2 * r + 5]),
            );
            let v = _mm512_permutexvar_epi64(in_order, v);
            let v = _mm512_min_epi16(_mm512_max_epi16(v, zero), _mm512_set1_epi16(255 << 6));
            _mm512_srli_epi16::<4>(_mm512_mulhi_epi16(v, v))
        });

        let ow = self.out_w.as_ptr().add(st * OUT_IN);
        let mut o = [zero; 2];
        for (g, &v) in y.iter().chain(&x).enumerate() {
            o[g % 2] = _mm512_dpwssd_epi32(o[g % 2], v, load(ow, g));
        }
        _mm512_reduce_add_epi32(_mm512_add_epi32(o[0], o[1])) + self.x86.out_b[st]
    }

    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn layers_avxvnni(&self, sums: &Sums, st: usize, mob: usize) -> i32 {
        self.layers_avx2::<true>(sums, st, mob)
    }

    /// The layers as [`StackQ::eval_avx512`] runs them, in 32 B registers, with or without `vpdpbusd`.
    #[inline(always)]
    unsafe fn layers_avx2<const VNNI: bool>(&self, sums: &Sums, st: usize, mob: usize) -> i32 {
        let sums = sums.0.as_ptr() as *const i16;
        let load = |p: *const i16, r: usize| _mm256_loadu_si256(p.add(r * 16) as *const __m256i);
        let loadi = |p: *const i32, r: usize| _mm256_loadu_si256(p.add(r * 8) as *const __m256i);
        let (zero, ones) = (_mm256_setzero_si256(), _mm256_set1_epi16(1));
        let clamp = _mm256_set1_epi16(ROW_CLAMP);
        let dot = |a: __m256i, x: __m256i, w: *const __m256i| {
            let w = _mm256_loadu_si256(w);
            if VNNI {
                _mm256_dpbusd_avx_epi32(a, x, w)
            } else {
                _mm256_add_epi32(a, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w), ones))
            }
        };
        let dwords = |v: __m256i| {
            [
                _mm256_shuffle_epi32::<0x00>(v),
                _mm256_shuffle_epi32::<0x55>(v),
                _mm256_shuffle_epi32::<0xAA>(v),
                _mm256_shuffle_epi32::<0xFF>(v),
            ]
        };
        let lanes = |b: __m256i| {
            [
                _mm256_permute2x128_si256::<0x00>(b, b),
                _mm256_permute2x128_si256::<0x11>(b, b),
            ]
        };
        let in_order = |v: __m256i| _mm256_permute4x64_epi64::<0b11_01_10_00>(v);

        let ow = self.out_w.as_ptr().add(st * OUT_IN);
        let clamped = |r: usize| _mm256_min_epi16(_mm256_max_epi16(load(sums, r), zero), clamp);
        let mut out = zero;
        let mut x = |r: usize| {
            let b = clamped(r + H / 16);
            let a = if r < H / 16 { clamped(r) } else { b };
            let x = _mm256_mulhi_epi16(_mm256_slli_epi16::<6>(a), b);
            out = _mm256_add_epi32(out, _mm256_madd_epi16(x, load(ow, SO_L2 / 16 + r)));
            x
        };
        let mut bytes = [zero; SO_SKIP / 32];
        for (k, b) in bytes.iter_mut().enumerate() {
            *b = _mm256_packus_epi16(x(2 * k), x(2 * k + 1));
        }

        // `L1`: four inputs against eight of the sixteen outputs per step, in four chains.
        let l1_w = if VNNI { &self.l1_w } else { &self.x86.l1_w };
        let w1 = l1_w.as_ptr().add(st * L1_IN * SO_L1) as *const __m256i;
        let b1 = self.x86.l1_b.as_ptr().add(st * SO_L1);
        let mob_in = _mm256_set1_epi32(mob_input(mob));
        let mut acc = [zero; 8];
        for (h, a) in acc[..2].iter_mut().enumerate() {
            *a = dot(loadi(b1, h), mob_in, w1.add(SO_SKIP / 2 + h));
        }
        for (k, &b) in bytes.iter().enumerate() {
            for (l, &v) in lanes(b).iter().enumerate() {
                for (j, &xv) in dwords(v).iter().enumerate() {
                    let w = w1.add(packed_chunk(k * 8 + l * 4 + j, 2) * 2);
                    acc[2 * j] = dot(acc[2 * j], xv, w);
                    acc[2 * j + 1] = dot(acc[2 * j + 1], xv, w.add(1));
                }
            }
        }
        for i in [4, 2] {
            for j in 0..i {
                acc[j] = _mm256_add_epi32(acc[j], acc[j + i]);
            }
        }
        if !VNNI && !self.x86.l1_excess.get_unchecked(st).is_empty() {
            let sums = &*(sums as *const [i16; SUMS]);
            let mut fix = [0i32; SO_L1];
            for e in &self.x86.l1_excess[st] {
                fix[e.out as usize] += e.weight * input(sums, e.input as usize, mob);
            }
            acc[0] = _mm256_add_epi32(acc[0], loadi(fix.as_ptr(), 0));
            acc[1] = _mm256_add_epi32(acc[1], loadi(fix.as_ptr(), 1));
        }
        // Squared, then plain, eight of each per 16 B lane.
        let s = in_order(_mm256_packs_epi32(acc[0], acc[1]));
        let a1 = _mm256_packus_epi16(
            _mm256_srli_epi16::<4>(_mm256_mulhi_epi16(s, s)),
            _mm256_srai_epi16::<6>(s),
        );

        // `L2`: eight registers of eight outputs each.
        let l2_w = if VNNI { &self.l2_w } else { &self.x86.l2_w };
        let w2 = l2_w.as_ptr().add(st * L2_IN * SO_L2) as *const __m256i;
        let b2 = self.x86.l2_b.as_ptr().add(st * SO_L2);
        let mut acc: [__m256i; SO_L2 / 8] = std::array::from_fn(|j| loadi(b2, j));
        for (l, &v) in lanes(a1).iter().enumerate() {
            for (j, &xv) in dwords(v).iter().enumerate() {
                let w = w2.add(packed_chunk(l * 4 + j, 2) * 8);
                for (o, a) in acc.iter_mut().enumerate() {
                    *a = dot(*a, xv, w.add(o));
                }
            }
        }
        if !VNNI && !self.x86.l2_excess.get_unchecked(st).is_empty() {
            let mut inputs = [0u8; L2_IN];
            _mm256_storeu_si256(inputs.as_mut_ptr() as *mut __m256i, in_order(a1));
            let mut fix = [0i32; SO_L2];
            for e in &self.x86.l2_excess[st] {
                fix[e.out as usize] += e.weight * inputs[e.input as usize] as i32;
            }
            for (j, a) in acc.iter_mut().enumerate() {
                *a = _mm256_add_epi32(*a, loadi(fix.as_ptr(), j));
            }
        }
        for r in 0..SO_L2 / 16 {
            let v = in_order(_mm256_packs_epi32(acc[2 * r], acc[2 * r + 1]));
            let v = _mm256_min_epi16(_mm256_max_epi16(v, zero), _mm256_set1_epi16(255 << 6));
            let y = _mm256_srli_epi16::<4>(_mm256_mulhi_epi16(v, v));
            out = _mm256_add_epi32(out, _mm256_madd_epi16(y, load(ow, r)));
        }
        let h = _mm_add_epi32(
            _mm256_castsi256_si128(out),
            _mm256_extracti128_si256::<1>(out),
        );
        let h = _mm_add_epi32(h, _mm_shuffle_epi32::<0b01_00_11_10>(h));
        let h = _mm_add_epi32(h, _mm_shuffle_epi32::<0b10_11_00_01>(h));
        _mm_cvtsi128_si32(h) + self.x86.out_b[st]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Board;
    use crate::nnue::stack_q::tests::walk_game;
    use crate::pattern::KUROOBI_PATTERNS_UNTIED;

    /// Weights far past a trained network's, so that many pairs exceed [`PAIR_MAX`] and every clamp is reached.
    fn heavy() -> Nnue {
        let mut nn = Nnue::new(KUROOBI_PATTERNS_UNTIED);
        nn.init_weights();
        for w in nn.ft.iter_mut().chain(&mut nn.pa) {
            *w *= 4.0;
        }
        for w in nn.so_l1_w.iter_mut().chain(&mut nn.so_l2_w) {
            *w *= 20.0;
        }
        nn.quantize();
        nn
    }

    #[test]
    fn every_kernel_matches_scalar() {
        let nn = heavy();
        let q = &nn.sq;
        assert!(q.x86.l1_excess.iter().all(|l| !l.is_empty()));
        assert!(q.x86.l2_excess.iter().all(|l| !l.is_empty()));
        walk_game(|board: &Board, ply| {
            let rows = nn.features_player(&nn.indices(board.black, board.white), board.player());
            let (stage, mob) = (crate::nnue::stage(board), Nnue::mob_index(board));
            let (st, t) = (so_stage(stage), q.at(&nn, stage));
            let (ft, pa) = q.tables(&nn, stage);
            let want = q.eval_scalar(ft, pa, &rows, nn.n_masks, st, stage, mob);
            let rows = &rows[..nn.n_masks];
            unsafe {
                let s = &sum_avx2(t, q.start(stage), rows);
                assert_eq!(q.layers_avx2::<false>(s, st, mob), want, "AVX2, ply {ply}");
                if has_avxvnni() {
                    assert_eq!(q.layers_avxvnni(s, st, mob), want, "AVX-VNNI, ply {ply}");
                }
                if has_avx512() {
                    let v = q.eval_avx512(t, q.start(stage), rows, st, mob);
                    assert_eq!(v, want, "AVX-512, ply {ply}");
                }
            }
        });
    }
}
