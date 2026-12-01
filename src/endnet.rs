//! The endgame network: what the solver orders moves and screens cuts with at 30 empties and fewer.
//!
//! One table row of `WIDTH` per pattern index, in one of three ten-ply buckets, summed, clamped and squared, and read
//! out by one set of weights per ply, plus a per-ply weight on the mover's weighted mobility.

use crate::color::Color;
use crate::pattern::NNUE_PATTERNS;
use crate::position::Position;
use std::io::{Read, Write};
use std::path::Path;

pub const WIDTH: usize = 128;
/// The network reads positions with this many empties or fewer, and at least one.
pub const MAX_EMPTIES: u8 = 30;
pub const PLIES: usize = MAX_EMPTIES as usize;
pub const BUCKETS: usize = 3;
const BUCKET_PLIES: usize = PLIES / BUCKETS;
pub const MASKS: usize = 32;
/// Every pattern has one mask, and the two halves of the lanes read the board from Black's side and White's.
const LANES: usize = 2 * MASKS;
/// An accumulator of this much is an activation of one.
pub const ONE: f32 = 255.0;
/// The read-out's fixed point: `ONE` times `ONE` activations sum in 1/4 units, and weights carry `OUT_SCALE`.
pub const OUT_SCALE: f32 = 1024.0 / (ONE * ONE) * 2048.0;
const SUM_SHIFT: u32 = 11;
/// A value is in 1/256 disc.
pub const DISC: f32 = 256.0;
const MAGIC: &[u8; 8] = b"KUROEND1";

/// The pattern indices of a position, from Black's side in the first half and White's in the second.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct EndIndices {
    idx: [u16; LANES],
}

impl EndIndices {
    pub const ZERO: EndIndices = EndIndices { idx: [0; LANES] };
}

/// Keeps [`EndIndices`] up to date as moves are played.
pub struct EndIndexer {
    /// A square's digit weight in each lane, 0 where the lane's pattern does not hold it.
    weight: Vec<[u16; LANES]>,
}

impl Default for EndIndexer {
    fn default() -> Self {
        Self::new()
    }
}

impl EndIndexer {
    pub fn new() -> EndIndexer {
        let mut weight = vec![[0u16; LANES]; 64];
        for (lane, mask) in NNUE_PATTERNS.iter().flat_map(|p| p.masks).enumerate() {
            for (j, &sq) in mask.iter().rev().enumerate() {
                weight[sq as usize][lane] = 3u16.pow(j as u32);
                weight[sq as usize][lane + MASKS] = 3u16.pow(j as u32);
            }
        }
        EndIndexer { weight }
    }

    pub fn init(&self, black: u64, white: u64) -> EndIndices {
        let mut ix = EndIndices::ZERO;
        for (sq, weight) in self.weight.iter().enumerate() {
            let (b, w) = match ((black >> sq) & 1, (white >> sq) & 1) {
                (1, _) => (0, 1),
                (_, 1) => (1, 0),
                _ => (2, 2),
            };
            for (lane, (i, w3)) in ix.idx.iter_mut().zip(weight).enumerate() {
                *i += w3 * if lane < MASKS { b } else { w };
            }
        }
        ix
    }

    #[inline]
    pub fn apply(&self, ix: &mut EndIndices, pos: Position, flipped: u64, mover: Color) {
        // A digit is 0 for the reader's own disc, 1 for the other's and 2 for an empty square.
        let black = mover.index() as u16;
        let place = [black.wrapping_sub(2), (1 - black).wrapping_sub(2)];
        let flip = [(2 * black).wrapping_sub(1), 1u16.wrapping_sub(2 * black)];
        #[cfg(target_arch = "aarch64")]
        unsafe {
            self.apply_neon(ix, pos.index(), flipped, place, flip)
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        unsafe {
            self.apply_avx2(ix, pos.index(), flipped, place, flip)
        }
        #[cfg(not(any(
            target_arch = "aarch64",
            all(target_arch = "x86_64", target_feature = "avx2")
        )))]
        self.apply_scalar(ix, pos.index(), flipped, place, flip)
    }

    #[cfg(any(
        test,
        not(any(
            target_arch = "aarch64",
            all(target_arch = "x86_64", target_feature = "avx2")
        ))
    ))]
    fn apply_scalar(
        &self,
        ix: &mut EndIndices,
        pos: u8,
        flipped: u64,
        place: [u16; 2],
        flip: [u16; 2],
    ) {
        let mut add = |sq: usize, diff: [u16; 2]| {
            for lane in 0..LANES {
                let d = diff[lane / MASKS];
                ix.idx[lane] = ix.idx[lane].wrapping_add(self.weight[sq][lane].wrapping_mul(d));
            }
        };
        add(pos as usize, place);
        let mut f = flipped;
        while f != 0 {
            add(f.trailing_zeros() as usize, flip);
            f &= f - 1;
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn apply_neon(
        &self,
        ix: &mut EndIndices,
        pos: u8,
        flipped: u64,
        place: [u16; 2],
        flip: [u16; 2],
    ) {
        use core::arch::aarch64::*;
        const V: usize = LANES / 8;
        let dst = ix.idx.as_mut_ptr();
        let mut acc = [vdupq_n_u16(0); V];
        for (i, a) in acc.iter_mut().enumerate() {
            *a = vld1q_u16(dst.add(8 * i));
        }
        let add = |acc: &mut [uint16x8_t; V], sq: usize, diff: [u16; 2]| {
            let row = self.weight.get_unchecked(sq).as_ptr();
            for (i, a) in acc.iter_mut().enumerate() {
                *a = vmlaq_n_u16(*a, vld1q_u16(row.add(8 * i)), diff[i / (V / 2)]);
            }
        };
        add(&mut acc, pos as usize, place);
        let mut f = flipped;
        while f != 0 {
            add(&mut acc, f.trailing_zeros() as usize, flip);
            f &= f - 1;
        }
        for (i, a) in acc.iter().enumerate() {
            vst1q_u16(dst.add(8 * i), *a);
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline(always)]
    unsafe fn apply_avx2(
        &self,
        ix: &mut EndIndices,
        pos: u8,
        flipped: u64,
        place: [u16; 2],
        flip: [u16; 2],
    ) {
        use core::arch::x86_64::*;
        const V: usize = LANES / 16;
        let dst = ix.idx.as_mut_ptr() as *mut __m256i;
        let mut acc = [_mm256_setzero_si256(); V];
        for (i, a) in acc.iter_mut().enumerate() {
            *a = _mm256_loadu_si256(dst.add(i));
        }
        let add = |acc: &mut [__m256i; V], sq: usize, diff: [u16; 2]| {
            let row = self.weight.get_unchecked(sq).as_ptr() as *const __m256i;
            for (i, a) in acc.iter_mut().enumerate() {
                let d = _mm256_set1_epi16(diff[i / (V / 2)] as i16);
                *a = _mm256_add_epi16(*a, _mm256_mullo_epi16(_mm256_loadu_si256(row.add(i)), d));
            }
        };
        add(&mut acc, pos as usize, place);
        let mut f = flipped;
        while f != 0 {
            add(&mut acc, f.trailing_zeros() as usize, flip);
            f &= f - 1;
        }
        for (i, a) in acc.iter().enumerate() {
            _mm256_storeu_si256(dst.add(i), *a);
        }
    }
}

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
    pub mobility: Vec<f32>,
}

/// The read-outs' bucket for a position.
pub fn bucket(empties: u8) -> usize {
    (MAX_EMPTIES - empties) as usize / BUCKET_PLIES
}

/// What [`EndNetWeights::mobility`] multiplies: the mover's legal moves, corners counted twice.
pub fn mobility_input(player: u64, opponent: u64) -> i32 {
    const CORNERS: u64 = 0x8100_0000_0000_0081;
    let m = crate::bitboard::mobility(player, opponent, !(player | opponent));
    (m.count_ones() + (m & CORNERS).count_ones()) as i32
}

/// The table rows Black, to move on `(black, white)`, reads within its bucket.
pub fn feature_rows(indexer: &EndIndexer, black: u64, white: u64) -> [usize; MASKS] {
    let ix = indexer.init(black, white);
    let mut at = 0usize;
    let mut out = [0usize; MASKS];
    for ((o, i), p) in out.iter_mut().zip(ix.idx).zip(NNUE_PATTERNS) {
        *o = at + i as usize;
        at += p.table_size();
    }
    out
}

/// Rows in one bucket's table.
pub fn rows() -> usize {
    NNUE_PATTERNS.iter().map(|p| p.table_size()).sum()
}

impl EndNetWeights {
    fn parts(&self) -> [&Vec<f32>; 5] {
        [
            &self.rows,
            &self.bias,
            &self.out,
            &self.out_bias,
            &self.mobility,
        ]
    }

    /// Writes the f32 weights, which training goes on from.
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let tmp = path.with_extension("tmp");
        let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
        for x in self.parts().into_iter().flatten() {
            f.write_all(&x.to_le_bytes())?;
        }
        f.into_inner().map_err(|e| e.into_error())?.sync_all()?;
        std::fs::rename(&tmp, path)
    }

    pub fn load(path: &Path) -> std::io::Result<EndNetWeights> {
        let data = std::fs::read(path)?;
        let sizes = [
            BUCKETS * rows() * WIDTH,
            BUCKETS * WIDTH,
            PLIES * WIDTH,
            PLIES,
            PLIES,
        ];
        if data.len() != 4 * sizes.iter().sum::<usize>() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "not an endgame network's f32 weights",
            ));
        }
        let mut it = data.as_chunks().0.iter().map(|c| f32::from_le_bytes(*c));
        let mut take = |n: usize| -> Vec<f32> { it.by_ref().take(n).collect() };
        Ok(EndNetWeights {
            rows: take(sizes[0]),
            bias: take(sizes[1]),
            out: take(sizes[2]),
            out_bias: take(sizes[3]),
            mobility: take(sizes[4]),
        })
    }

    /// The NNUE's phase tables of the last 30 plies, with no read-out yet.
    pub fn from_phase_tables(tables: &[f32], bias: &[f32]) -> EndNetWeights {
        let (n, w) = (rows(), WIDTH);
        EndNetWeights {
            rows: tables[BUCKETS * n * w..].to_vec(),
            bias: bias[BUCKETS * w..].to_vec(),
            out: vec![0.0; PLIES * w],
            out_bias: vec![0.0; PLIES],
            mobility: vec![0.0; PLIES],
        }
    }
}

/// Row tables and read-outs in the integers the search runs.
pub struct EndNet {
    indexer: EndIndexer,
    offset: [u32; MASKS],
    rows: usize,
    table: AlignedBytes,
    bias: Vec<i16>,
    out: Vec<i16>,
    out_bias: Vec<i32>,
    mobility: Vec<i32>,
}

/// Bytes starting on a cache line, so no row straddles one more line than its width asks for.
struct AlignedBytes {
    buf: Vec<i8>,
    start: usize,
}

impl AlignedBytes {
    fn new(data: &[i8]) -> AlignedBytes {
        let mut buf = vec![0i8; data.len() + 127];
        let start = buf.as_ptr().align_offset(128);
        buf[start..start + data.len()].copy_from_slice(data);
        AlignedBytes { buf, start }
    }

    #[inline(always)]
    fn as_ptr(&self) -> *const i8 {
        unsafe { self.buf.as_ptr().add(self.start) }
    }

    fn data(&self, len: usize) -> &[i8] {
        &self.buf[self.start..self.start + len]
    }
}

fn round_to<T: TryFrom<i64>>(x: f32, max: f32) -> T {
    let v = x.round().clamp(-max, max) as i64;
    T::try_from(v).unwrap_or_else(|_| unreachable!("clamped to the type's range"))
}

impl EndNet {
    pub fn from_weights(w: &EndNetWeights) -> EndNet {
        let table: Vec<i8> = w.rows.iter().map(|x| round_to(x * ONE, 127.0)).collect();
        EndNet::assemble(
            &table,
            w.bias.iter().map(|x| round_to(x * ONE, 32767.0)).collect(),
            w.out
                .iter()
                .map(|x| round_to(x * OUT_SCALE, 32767.0))
                .collect(),
            w.out_bias
                .iter()
                .map(|x| round_to(x * DISC * 2048.0, 2e9))
                .collect(),
            w.mobility
                .iter()
                .map(|x| round_to(x * DISC * 2048.0, 2e9))
                .collect(),
        )
    }

    fn assemble(
        table: &[i8],
        bias: Vec<i16>,
        out: Vec<i16>,
        out_bias: Vec<i32>,
        mobility: Vec<i32>,
    ) -> EndNet {
        let mut offset = [0u32; MASKS];
        let mut at = 0usize;
        for (o, p) in offset.iter_mut().zip(NNUE_PATTERNS) {
            *o = at as u32;
            at += p.table_size();
        }
        EndNet {
            indexer: EndIndexer::new(),
            offset,
            rows: at,
            table: AlignedBytes::new(table),
            bias,
            out,
            out_bias,
            mobility,
        }
    }

    #[cfg(test)]
    pub fn zeroed() -> EndNet {
        EndNet::assemble(
            &vec![0; BUCKETS * rows() * WIDTH],
            vec![0; BUCKETS * WIDTH],
            vec![0; PLIES * WIDTH],
            vec![0; PLIES],
            vec![0; PLIES],
        )
    }

    pub fn indexer(&self) -> &EndIndexer {
        &self.indexer
    }

    /// The expected final disc difference in 1/256 disc for the side to move, with `mobility` its weighted mobility.
    #[inline(always)]
    pub fn eval_raw(&self, ix: &EndIndices, black: bool, empties: u8, mobility: i32) -> i32 {
        debug_assert!((1..=MAX_EMPTIES).contains(&empties));
        let ply = (MAX_EMPTIES - empties) as usize;
        let lanes = if black {
            &ix.idx[..MASKS]
        } else {
            &ix.idx[MASKS..]
        };
        let base = ply / BUCKET_PLIES;
        #[cfg(target_arch = "aarch64")]
        let sum = unsafe { self.sum_neon(lanes, base, ply) };
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        let sum = unsafe { self.sum_avx2(lanes, base, ply) };
        #[cfg(not(any(
            target_arch = "aarch64",
            all(target_arch = "x86_64", target_feature = "avx2")
        )))]
        let sum = self.sum_scalar(lanes, base, ply);
        let head = self.out_bias[ply] + self.mobility[ply] * mobility;
        sum.wrapping_add(head) >> SUM_SHIFT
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
        let table = self.table.data(self.table_len());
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

    fn table_len(&self) -> usize {
        BUCKETS * self.rows * WIDTH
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

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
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

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let tmp = path.with_extension("tmp");
        {
            let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
            f.write_all(MAGIC)?;
            for n in [WIDTH, self.rows, BUCKETS, PLIES] {
                f.write_all(&(n as u32).to_le_bytes())?;
            }
            let table: Vec<u8> = self
                .table
                .data(self.table_len())
                .iter()
                .map(|&x| x as u8)
                .collect();
            f.write_all(&table)?;
            for v in [&self.bias, &self.out] {
                for x in v {
                    f.write_all(&x.to_le_bytes())?;
                }
            }
            for v in [&self.out_bias, &self.mobility] {
                for x in v {
                    f.write_all(&x.to_le_bytes())?;
                }
            }
            let f = f.into_inner().map_err(|e| e.into_error())?;
            f.sync_all()?;
        }
        std::fs::rename(&tmp, path)
    }

    pub fn load(path: &Path) -> std::io::Result<EndNet> {
        let bad = |what: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, what);
        let mut f = std::io::BufReader::new(std::fs::File::open(path)?);
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(bad("not an endgame network"));
        }
        for want in [WIDTH, rows(), BUCKETS, PLIES] {
            let mut b = [0u8; 4];
            f.read_exact(&mut b)?;
            if u32::from_le_bytes(b) as usize != want {
                return Err(bad("the network's shape differs"));
            }
        }
        let bytes = |f: &mut dyn Read, n: usize| -> std::io::Result<Vec<u8>> {
            let mut v = vec![0u8; n];
            f.read_exact(&mut v)?;
            Ok(v)
        };
        let i16s = |v: Vec<u8>| -> Vec<i16> {
            v.as_chunks()
                .0
                .iter()
                .map(|c| i16::from_le_bytes(*c))
                .collect()
        };
        let i32s = |v: Vec<u8>| -> Vec<i32> {
            v.as_chunks()
                .0
                .iter()
                .map(|c| i32::from_le_bytes(*c))
                .collect()
        };
        let table: Vec<i8> = bytes(&mut f, BUCKETS * rows() * WIDTH)?
            .into_iter()
            .map(|x| x as i8)
            .collect();
        let bias = i16s(bytes(&mut f, 2 * BUCKETS * WIDTH)?);
        let out = i16s(bytes(&mut f, 2 * PLIES * WIDTH)?);
        let out_bias = i32s(bytes(&mut f, 4 * PLIES)?);
        let mobility = i32s(bytes(&mut f, 4 * PLIES)?);
        Ok(EndNet::assemble(&table, bias, out, out_bias, mobility))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Board;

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
            mobility: v(PLIES, 0.5),
        })
    }

    /// Positions along random games, with their indices kept up to date by `apply`.
    fn walk(mut f: impl FnMut(&Board, &EndIndices, &EndIndexer)) {
        let ixr = EndIndexer::new();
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
    fn applied_indices_match_a_fresh_board() {
        walk(|b, ix, ixr| assert_eq!(*ix, ixr.init(b.black, b.white)));
    }

    #[test]
    fn the_vector_apply_matches_the_scalar_one() {
        let ixr = EndIndexer::new();
        let mut s = 7u64;
        for _ in 0..200 {
            let mut a = EndIndices::ZERO;
            let mut b = EndIndices::ZERO;
            let (pos, flipped) = ((rng(&mut s) % 64) as u8, rng(&mut s) & rng(&mut s));
            for (mover, black) in [(Color::Black, 0u16), (Color::White, 1)] {
                let place = [black.wrapping_sub(2), (1 - black).wrapping_sub(2)];
                let flip = [(2 * black).wrapping_sub(1), 1u16.wrapping_sub(2 * black)];
                ixr.apply(&mut a, Position(pos), flipped, mover);
                ixr.apply_scalar(&mut b, pos, flipped, place, flip);
                assert_eq!(a, b);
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
            for black in [true, false] {
                let lanes = if black {
                    &ix.idx[..MASKS]
                } else {
                    &ix.idx[MASKS..]
                };
                let sum = net.sum_scalar(lanes, ply / BUCKET_PLIES, ply);
                let want = sum.wrapping_add(net.out_bias[ply] + net.mobility[ply] * 5) >> SUM_SHIFT;
                assert_eq!(net.eval_raw(ix, black, e, 5), want);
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
                    net.eval_raw(ix, true, e, 3),
                    net.eval_raw(&other, false, e, 3)
                );
            }
        });
    }

    #[test]
    fn a_saved_network_loads_back() {
        let net = random_net(9);
        let path = std::env::temp_dir().join(format!("endnet-{}.bin", std::process::id()));
        net.save(&path).unwrap();
        let back = EndNet::load(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        walk(|b, ix, _| {
            let e = b.empty_count();
            if (1..=MAX_EMPTIES).contains(&e) {
                assert_eq!(net.eval_raw(ix, true, e, 2), back.eval_raw(ix, true, e, 2));
            }
        });
    }
}
