//! The endgame network: what the solver orders moves and screens cuts with at 30 empties and fewer.
//!
//! One table row of `WIDTH` per pattern index, in one of three ten-ply buckets, summed, clamped and squared, and read
//! out by one set of weights per ply.

use crate::aligned::Aligned;
use crate::color::Color;
use crate::pattern::{fingerprint, KUROOBI_PATTERNS_UNTIED};
use crate::pattern_index::{PatternIndexer, PatternIndices, MAX_MASKS};
use crate::weights_file::{bad, check_stamp, read_array, read_words, write_stamp, write_words};
use std::io::Write;
use std::path::Path;

pub const WIDTH: usize = 128;
/// The network reads positions with this many empties or fewer, and at least one.
pub const MAX_EMPTIES: u8 = 30;
pub const PLIES: usize = MAX_EMPTIES as usize;
pub const BUCKETS: usize = 3;
const BUCKET_PLIES: usize = PLIES / BUCKETS;
/// Every pattern has one mask.
const MASKS: usize = MAX_MASKS;
/// An accumulator of this much is an activation of one.
pub const ONE: f32 = 255.0;
/// The read-out's fixed point: `ONE` times `ONE` activations sum in 1/4 units, and weights carry `OUT_SCALE`.
pub const OUT_SCALE: f32 = 1024.0 / (ONE * ONE) * 2048.0;
const SUM_SHIFT: u32 = 11;
/// A value is in 1/256 disc.
pub const DISC: f32 = 256.0;
const MAGIC: &[u8; 8] = b"KUROENDG";

/// The network as trained, in f32.
#[derive(Clone)]
pub struct EndNetWeights {
    /// `BUCKETS` * [`rows`] * `WIDTH`.
    pub rows: Vec<f32>,
    /// `BUCKETS` * `WIDTH`.
    pub bias: Vec<f32>,
    /// `PLIES` * `WIDTH`, by ply from 30 empties down.
    pub out: Vec<f32>,
    pub out_bias: Vec<f32>,
}

/// Rows in one bucket's table.
pub fn rows() -> usize {
    KUROOBI_PATTERNS_UNTIED.iter().map(|p| p.table_size()).sum()
}

/// Row tables and read-outs in the integers the search runs.
pub struct EndNet {
    indexer: PatternIndexer,
    offset: [u32; MASKS],
    rows: usize,
    table: Table,
    bias: Vec<i16>,
    out: Vec<i16>,
    out_bias: Vec<i32>,
}

/// On 128 bytes, so no row straddles one more line than its width asks for.
type Table = Aligned<i8, 128>;

fn round_to<T: TryFrom<i64>>(x: f32, max: f32) -> T {
    let v = x.round().clamp(-max, max) as i64;
    T::try_from(v).unwrap_or_else(|_| unreachable!("clamped to the type's range"))
}

impl EndNet {
    pub fn from_weights(w: &EndNetWeights) -> EndNet {
        EndNet::assemble(
            w.rows.iter().map(|x| round_to(x * ONE, 127.0)).collect(),
            w.bias.iter().map(|x| round_to(x * ONE, 32767.0)).collect(),
            w.out
                .iter()
                .map(|x| round_to(x * OUT_SCALE, 32767.0))
                .collect(),
            w.out_bias
                .iter()
                .map(|x| round_to(x * DISC * 2048.0, 2e9))
                .collect(),
        )
    }

    fn assemble(table: Table, bias: Vec<i16>, out: Vec<i16>, out_bias: Vec<i32>) -> EndNet {
        let mut offset = [0u32; MASKS];
        let mut at = 0usize;
        for (o, p) in offset.iter_mut().zip(KUROOBI_PATTERNS_UNTIED) {
            *o = at as u32;
            at += p.table_size();
        }
        EndNet {
            indexer: PatternIndexer::new(KUROOBI_PATTERNS_UNTIED),
            offset,
            rows: at,
            table,
            bias,
            out,
            out_bias,
        }
    }

    #[cfg(test)]
    pub fn zeroed() -> EndNet {
        EndNet::assemble(
            Table::new(BUCKETS * rows() * WIDTH),
            vec![0; BUCKETS * WIDTH],
            vec![0; PLIES * WIDTH],
            vec![0; PLIES],
        )
    }

    pub fn indexer(&self) -> &PatternIndexer {
        &self.indexer
    }

    /// The expected final disc difference in 1/256 disc for the side to move.
    #[inline(always)]
    pub fn eval_raw(&self, ix: &PatternIndices, player: Color, empties: u8) -> i32 {
        debug_assert!((1..=MAX_EMPTIES).contains(&empties));
        let ply = (MAX_EMPTIES - empties) as usize;
        let lanes = ix.view(player);
        let base = ply / BUCKET_PLIES;
        #[cfg(target_arch = "aarch64")]
        let sum = unsafe { self.sum_neon(lanes, base, ply) };
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
        let sum = unsafe { self.sum_avx512(lanes, base, ply) };
        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "avx2",
            not(target_feature = "avx512bw")
        ))]
        let sum = unsafe { self.sum_avx2(lanes, base, ply) };
        #[cfg(not(any(
            target_arch = "aarch64",
            all(target_arch = "x86_64", target_feature = "avx2")
        )))]
        let sum = self.sum_scalar(lanes, base, ply);
        sum.wrapping_add(self.out_bias[ply]) >> SUM_SHIFT
    }

    #[inline(always)]
    fn row(&self, bucket: usize, lane: usize, index: u16) -> usize {
        (bucket * self.rows + self.offset[lane] as usize + index as usize) * WIDTH
    }

    #[cfg(any(
        test,
        not(any(
            target_arch = "aarch64",
            all(target_arch = "x86_64", target_feature = "avx2")
        ))
    ))]
    fn sum_scalar(&self, lanes: &[u16], bucket: usize, ply: usize) -> i32 {
        let mut acc = [0i16; WIDTH];
        acc.copy_from_slice(&self.bias[bucket * WIDTH..(bucket + 1) * WIDTH]);
        let table = &self.table;
        for (lane, &i) in lanes.iter().enumerate() {
            let at = self.row(bucket, lane, i);
            for (a, &w) in acc.iter_mut().zip(&table[at..at + WIDTH]) {
                *a += i16::from(w);
            }
        }
        let out = &self.out[ply * WIDTH..(ply + 1) * WIDTH];
        let mut sum = 0i32;
        for (&a, &w) in acc.iter().zip(out) {
            let c = i32::from(a).clamp(0, 255);
            sum = sum.wrapping_add(((c * c) >> 2) * i32::from(w));
        }
        sum
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn sum_neon(&self, lanes: &[u16], bucket: usize, ply: usize) -> i32 {
        use core::arch::aarch64::*;
        const R: usize = WIDTH / 16;
        let table = self.table.as_ptr();
        let bias = self.bias.as_ptr().add(bucket * WIDTH);
        let mut lo = [vdupq_n_s16(0); R];
        let mut hi = [vdupq_n_s16(0); R];
        for i in 0..R {
            lo[i] = vld1q_s16(bias.add(16 * i));
            hi[i] = vld1q_s16(bias.add(16 * i + 8));
        }
        for lane in (0..MASKS).step_by(2) {
            let a = table.add(self.row(bucket, lane, *lanes.get_unchecked(lane)));
            let b = table.add(self.row(bucket, lane + 1, *lanes.get_unchecked(lane + 1)));
            for i in 0..R {
                let x = vld1q_s8(a.add(16 * i));
                let y = vld1q_s8(b.add(16 * i));
                lo[i] = vaddq_s16(lo[i], vaddl_s8(vget_low_s8(x), vget_low_s8(y)));
                hi[i] = vaddq_s16(hi[i], vaddl_high_s8(x, y));
            }
        }
        let out = self.out.as_ptr().add(ply * WIDTH);
        let (zero, top) = (vdupq_n_s16(0), vdupq_n_s16(255));
        let (mut s0, mut s1) = (vdupq_n_s32(0), vdupq_n_s32(0));
        for i in 0..R {
            for (k, half) in [lo[i], hi[i]].into_iter().enumerate() {
                let c = vreinterpretq_u16_s16(vminq_s16(vmaxq_s16(half, zero), top));
                let sq = vreinterpretq_s16_u16(vshrq_n_u16::<2>(vmulq_u16(c, c)));
                let w = vld1q_s16(out.add(16 * i + 8 * k));
                s0 = vmlal_s16(s0, vget_low_s16(sq), vget_low_s16(w));
                s1 = vmlal_high_s16(s1, sq, w);
            }
        }
        vaddvq_s32(vaddq_s32(s0, s1))
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    #[inline(always)]
    unsafe fn sum_avx512(&self, lanes: &[u16], bucket: usize, ply: usize) -> i32 {
        use core::arch::x86_64::*;
        const R: usize = WIDTH / 32;
        let table = self.table.as_ptr();
        let bias = self.bias.as_ptr().add(bucket * WIDTH);
        let mut acc = [_mm512_setzero_si512(); R];
        for (i, a) in acc.iter_mut().enumerate() {
            *a = _mm512_loadu_si512(bias.add(32 * i) as *const __m512i);
        }
        for lane in 0..MASKS {
            let r = table.add(self.row(bucket, lane, *lanes.get_unchecked(lane)));
            for (i, a) in acc.iter_mut().enumerate() {
                let x = _mm256_loadu_si256(r.add(32 * i) as *const __m256i);
                *a = _mm512_add_epi16(*a, _mm512_cvtepi8_epi16(x));
            }
        }
        let out = self.out.as_ptr().add(ply * WIDTH);
        let (zero, top) = (_mm512_setzero_si512(), _mm512_set1_epi16(255));
        let mut sum = _mm512_setzero_si512();
        for (i, a) in acc.iter().enumerate() {
            let c = _mm512_min_epi16(_mm512_max_epi16(*a, zero), top);
            let sq = _mm512_srli_epi16::<2>(_mm512_mullo_epi16(c, c));
            let w = _mm512_loadu_si512(out.add(32 * i) as *const __m512i);
            sum = _mm512_add_epi32(sum, _mm512_madd_epi16(sq, w));
        }
        _mm512_reduce_add_epi32(sum)
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(target_feature = "avx512bw")
    ))]
    #[inline(always)]
    unsafe fn sum_avx2(&self, lanes: &[u16], bucket: usize, ply: usize) -> i32 {
        use core::arch::x86_64::*;
        const R: usize = WIDTH / 16;
        let table = self.table.as_ptr();
        let bias = self.bias.as_ptr().add(bucket * WIDTH);
        let mut acc = [_mm256_setzero_si256(); R];
        for (i, a) in acc.iter_mut().enumerate() {
            *a = _mm256_loadu_si256(bias.add(16 * i) as *const __m256i);
        }
        for lane in 0..MASKS {
            let r = table.add(self.row(bucket, lane, *lanes.get_unchecked(lane)));
            for (i, a) in acc.iter_mut().enumerate() {
                let x = _mm_loadu_si128(r.add(16 * i) as *const __m128i);
                *a = _mm256_add_epi16(*a, _mm256_cvtepi8_epi16(x));
            }
        }
        let out = self.out.as_ptr().add(ply * WIDTH);
        let (zero, top) = (_mm256_setzero_si256(), _mm256_set1_epi16(255));
        let mut sum = _mm256_setzero_si256();
        for (i, a) in acc.iter().enumerate() {
            let c = _mm256_min_epi16(_mm256_max_epi16(*a, zero), top);
            let sq = _mm256_srli_epi16::<2>(_mm256_mullo_epi16(c, c));
            let w = _mm256_loadu_si256(out.add(16 * i) as *const __m256i);
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(sq, w));
        }
        let q = _mm_add_epi32(
            _mm256_castsi256_si128(sum),
            _mm256_extracti128_si256::<1>(sum),
        );
        let d = _mm_add_epi32(q, _mm_shuffle_epi32::<0b01_00_11_10>(q));
        let s = _mm_add_epi32(d, _mm_shuffle_epi32::<0b10_11_00_01>(d));
        _mm_cvtsi128_si32(s)
    }

    pub fn write_to(&self, f: &mut impl Write) -> std::io::Result<()> {
        write_stamp(f, MAGIC, fingerprint(KUROOBI_PATTERNS_UNTIED))?;
        for n in [WIDTH, self.rows, BUCKETS, PLIES] {
            f.write_all(&(n as u32).to_le_bytes())?;
        }
        write_words(f, &self.table, i8::to_le_bytes)?;
        for v in [&self.bias, &self.out] {
            write_words(f, v, i16::to_le_bytes)?;
        }
        write_words(f, &self.out_bias, i32::to_le_bytes)?;
        Ok(())
    }

    pub fn load(path: &Path) -> std::io::Result<EndNet> {
        let f = &mut *crate::weights_file::open(path)?;
        let magic = read_array(f)?;
        if &magic == b"KUROEND1" {
            return Err(bad("an older weights format"));
        }
        if &magic != MAGIC {
            return Err(bad("not an endgame network"));
        }
        check_stamp(f, fingerprint(KUROOBI_PATTERNS_UNTIED))?;
        for want in [WIDTH, rows(), BUCKETS, PLIES] {
            if u32::from_le_bytes(read_array(f)?) as usize != want {
                return Err(bad("the network's shape differs"));
            }
        }
        let mut table = Table::new(BUCKETS * rows() * WIDTH);
        read_words(f, &mut table, i8::from_le_bytes)?;
        let mut bias = vec![0; BUCKETS * WIDTH];
        read_words(f, &mut bias, i16::from_le_bytes)?;
        let mut out = vec![0; PLIES * WIDTH];
        read_words(f, &mut out, i16::from_le_bytes)?;
        let mut out_bias = vec![0; PLIES];
        read_words(f, &mut out_bias, i32::from_le_bytes)?;
        Ok(EndNet::assemble(table, bias, out, out_bias))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Board;
    use crate::position::Position;

    fn rng(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    fn random_net(seed: u64) -> EndNet {
        let mut s = seed;
        let mut v = |n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|_| ((rng(&mut s) % 2001) as f32 / 1000.0 - 1.0) * scale)
                .collect()
        };
        EndNet::from_weights(&EndNetWeights {
            rows: v(BUCKETS * rows() * WIDTH, 0.4),
            bias: v(BUCKETS * WIDTH, 0.5),
            out: v(PLIES * WIDTH, 8.0),
            out_bias: v(PLIES, 10.0),
        })
    }

    /// Positions along random games, with their indices kept up to date by `apply`.
    fn walk(mut f: impl FnMut(&Board, &PatternIndices, &PatternIndexer)) {
        let ixr = PatternIndexer::new(KUROOBI_PATTERNS_UNTIED);
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..40 {
            let mut b = Board::new();
            let mut ix = ixr.init(b.black, b.white);
            loop {
                let m = b.movable();
                if m == 0 {
                    b.pass();
                    if b.movable() == 0 {
                        break;
                    }
                    continue;
                }
                let mut mm = m;
                for _ in 0..rng(&mut s) % u64::from(m.count_ones()) {
                    mm &= mm - 1;
                }
                let pos = Position(mm.trailing_zeros() as u8);
                let mover = b.player();
                let flipped = b.make_move_bits(pos);
                ixr.apply(&mut ix, pos, flipped, mover);
                f(&b, &ix, &ixr);
            }
        }
    }

    #[test]
    fn the_vector_sum_matches_the_scalar_one() {
        let net = random_net(3);
        walk(|b, ix, _| {
            let e = b.empty_count();
            if !(1..=MAX_EMPTIES).contains(&e) {
                return;
            }
            let ply = (MAX_EMPTIES - e) as usize;
            for player in [Color::Black, Color::White] {
                let lanes = ix.view(player);
                let sum = net.sum_scalar(lanes, ply / BUCKET_PLIES, ply);
                let want = sum.wrapping_add(net.out_bias[ply]) >> SUM_SHIFT;
                assert_eq!(net.eval_raw(ix, player, e), want);
            }
        });
    }

    #[test]
    fn the_colours_exchanged_read_the_same() {
        let net = random_net(5);
        walk(|b, ix, ixr| {
            let e = b.empty_count();
            if (1..=MAX_EMPTIES).contains(&e) {
                let other = ixr.init(b.white, b.black);
                assert_eq!(
                    net.eval_raw(ix, Color::Black, e),
                    net.eval_raw(&other, Color::White, e)
                );
            }
        });
    }

    #[test]
    fn a_written_network_loads_back() {
        let net = random_net(9);
        let path = std::env::temp_dir().join(format!("endnet-{}.bin", std::process::id()));
        net.write_to(&mut std::fs::File::create(&path).unwrap())
            .unwrap();
        let back = EndNet::load(&path).unwrap();
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[12] ^= 1;
        std::fs::write(&path, bytes).unwrap();
        let other = EndNet::load(&path).err().unwrap().to_string();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(other, "trained on another pattern set");
        walk(|b, ix, _| {
            let e = b.empty_count();
            if (1..=MAX_EMPTIES).contains(&e) {
                assert_eq!(
                    net.eval_raw(ix, Color::Black, e),
                    back.eval_raw(ix, Color::Black, e)
                );
            }
        });
    }
}
