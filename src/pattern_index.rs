//! Incremental (differential) pattern-index maintenance.

use crate::color::Color;
use crate::pattern::Pattern;
use crate::position::Position;

pub const MAX_MASKS: usize = 80;
const _: () = assert!(MAX_MASKS.is_multiple_of(16));

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct PatternIndices {
    idx: [u16; MAX_MASKS],
}

impl PatternIndices {
    pub const ZERO: PatternIndices = PatternIndices {
        idx: [0u16; MAX_MASKS],
    };

    #[inline]
    pub fn raw(&self) -> &[u16; MAX_MASKS] {
        &self.idx
    }
}

pub struct PatternIndexer {
    patterns: &'static [Pattern],
    n_masks: usize,
    mask_pattern: [u8; MAX_MASKS],
    dense_pow3: Vec<[u16; MAX_MASKS]>,
    swap_tables: [Vec<u16>; 11],
}

#[inline]
fn absolute_digit(black: u64, white: u64, sq: u8) -> u16 {
    let bit = 1u64 << sq;
    if black & bit != 0 {
        0
    } else if white & bit != 0 {
        1
    } else {
        2
    }
}

impl PatternIndexer {
    pub fn new(patterns: &'static [Pattern]) -> PatternIndexer {
        let n_masks: usize = patterns.iter().map(|p| p.masks.len()).sum();
        assert!(n_masks <= MAX_MASKS, "pattern library exceeds MAX_MASKS");

        let mut mask_pattern = [0u8; MAX_MASKS];
        let mut dense_pow3 = vec![[0u16; MAX_MASKS]; 64];
        let mut mask_id = 0usize;
        for (pi, p) in patterns.iter().enumerate() {
            for mask in p.masks {
                mask_pattern[mask_id] = pi as u8;
                for (j, &sq) in mask.iter().enumerate() {
                    dense_pow3[sq as usize][mask_id] = 3u16.pow((p.size - 1 - j) as u32);
                }
                mask_id += 1;
            }
        }

        let mut swap_tables: [Vec<u16>; 11] = Default::default();
        for p in patterns {
            let size = p.size;
            if !swap_tables[size].is_empty() {
                continue;
            }
            let table_size = p.table_size();
            let mut table = vec![0u16; table_size];
            for (idx, slot) in table.iter_mut().enumerate() {
                let mut swapped = 0usize;
                let mut rest = idx;
                let mut pow = 1usize;
                for _ in 0..size {
                    let digit = rest % 3;
                    rest /= 3;
                    let flipped = if digit == 2 { 2 } else { 1 - digit };
                    swapped += flipped * pow;
                    pow *= 3;
                }
                *slot = swapped as u16;
            }
            swap_tables[size] = table;
        }

        PatternIndexer {
            patterns,
            n_masks,
            mask_pattern,
            dense_pow3,
            swap_tables,
        }
    }

    pub fn init(&self, black: u64, white: u64) -> PatternIndices {
        let mut indices = PatternIndices::ZERO;
        let mut mask_id = 0usize;
        for p in self.patterns {
            for mask in p.masks {
                let mut index = 0u16;
                for &sq in *mask {
                    index = index * 3 + absolute_digit(black, white, sq);
                }
                indices.idx[mask_id] = index;
                mask_id += 1;
            }
        }
        indices
    }

    #[inline]
    pub fn apply(&self, indices: &mut PatternIndices, pos: Position, flipped: u64, mover: Color) {
        let mover_digit = mover.index() as u16;
        let mover_diff = mover_digit.wrapping_sub(2);
        let flip_diff = mover_digit.wrapping_sub(1 - mover_digit);
        #[cfg(target_arch = "aarch64")]
        unsafe {
            self.apply_neon(indices, pos.index(), mover_diff, flipped, flip_diff)
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        unsafe {
            self.apply_avx2(indices, pos.index(), mover_diff, flipped, flip_diff)
        }
        #[cfg(not(any(
            target_arch = "aarch64",
            all(target_arch = "x86_64", target_feature = "avx2")
        )))]
        {
            self.update_square(indices, pos.index(), mover_diff);
            let mut f = flipped;
            while f != 0 {
                let sq = f.trailing_zeros() as u8;
                f &= f - 1;
                self.update_square(indices, sq, flip_diff);
            }
        }
    }

    /// The indices stay in vector registers, eight masks each, across every square the move changes.
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    unsafe fn apply_neon(
        &self,
        indices: &mut PatternIndices,
        pos: u8,
        mover_diff: u16,
        flipped: u64,
        flip_diff: u16,
    ) {
        use core::arch::aarch64::*;
        const V: usize = MAX_MASKS / 8;
        let dst = indices.idx.as_mut_ptr();
        let mut acc = [vdupq_n_u16(0); V];
        for (i, a) in acc.iter_mut().enumerate() {
            *a = vld1q_u16(dst.add(8 * i));
        }
        let row = self.dense_pow3.get_unchecked(pos as usize).as_ptr();
        for (i, a) in acc.iter_mut().enumerate() {
            *a = vmlaq_n_u16(*a, vld1q_u16(row.add(8 * i)), mover_diff);
        }
        let mut f = flipped;
        while f != 0 {
            let sq = f.trailing_zeros() as usize;
            f &= f - 1;
            let row = self.dense_pow3.get_unchecked(sq).as_ptr();
            for (i, a) in acc.iter_mut().enumerate() {
                *a = vmlaq_n_u16(*a, vld1q_u16(row.add(8 * i)), flip_diff);
            }
        }
        for (i, a) in acc.iter().enumerate() {
            vst1q_u16(dst.add(8 * i), *a);
        }
    }

    /// [`PatternIndexer::apply_neon`] with sixteen masks per register.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[inline]
    unsafe fn apply_avx2(
        &self,
        indices: &mut PatternIndices,
        pos: u8,
        mover_diff: u16,
        flipped: u64,
        flip_diff: u16,
    ) {
        use core::arch::x86_64::*;
        const V: usize = MAX_MASKS / 16;
        let dst = indices.idx.as_mut_ptr() as *mut __m256i;
        let mut acc = [_mm256_setzero_si256(); V];
        for (i, a) in acc.iter_mut().enumerate() {
            *a = _mm256_loadu_si256(dst.add(i));
        }
        let mul_add = |acc: &mut [__m256i; V], sq: usize, diff: u16| {
            let row = self.dense_pow3.get_unchecked(sq).as_ptr() as *const __m256i;
            let d = _mm256_set1_epi16(diff as i16);
            for (i, a) in acc.iter_mut().enumerate() {
                *a = _mm256_add_epi16(*a, _mm256_mullo_epi16(_mm256_loadu_si256(row.add(i)), d));
            }
        };
        mul_add(&mut acc, pos as usize, mover_diff);
        let mut f = flipped;
        while f != 0 {
            let sq = f.trailing_zeros() as usize;
            f &= f - 1;
            mul_add(&mut acc, sq, flip_diff);
        }
        for (i, a) in acc.iter().enumerate() {
            _mm256_storeu_si256(dst.add(i), *a);
        }
    }

    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", target_feature = "avx2")
    )))]
    #[inline]
    fn update_square(&self, indices: &mut PatternIndices, sq: u8, digit_diff: u16) {
        let row = unsafe { self.dense_pow3.get_unchecked(sq as usize) };
        for (slot, &p) in indices.idx.iter_mut().zip(row.iter()) {
            *slot = slot.wrapping_add(digit_diff.wrapping_mul(p));
        }
    }

    #[inline]
    pub fn mask_patterns(&self) -> &[u8] {
        &self.mask_pattern[..self.n_masks]
    }

    pub fn n_masks(&self) -> usize {
        self.n_masks
    }

    pub fn eval_sum_flat(
        &self,
        indices: &PatternIndices,
        player: Color,
        flat: &[f32],
        mask_off: &[u32],
    ) -> f32 {
        let mut score = 0.0f32;
        unsafe {
            if player == Color::Black {
                for m in 0..self.n_masks {
                    let off = *mask_off.get_unchecked(m) as usize;
                    score += *flat.get_unchecked(off + *indices.idx.get_unchecked(m) as usize);
                }
            } else {
                for m in 0..self.n_masks {
                    let pi = *self.mask_pattern.get_unchecked(m) as usize;
                    let swap = self.swap_tables.get_unchecked(self.patterns[pi].size);
                    let idx = *swap.get_unchecked(*indices.idx.get_unchecked(m) as usize);
                    let off = *mask_off.get_unchecked(m) as usize;
                    score += *flat.get_unchecked(off + idx as usize);
                }
            }
        }
        score
    }

    /// The colour-swapped position's rows: `mask_off[m]` plus mask `m`'s index after [`Self::swapped_index`].
    #[inline]
    pub fn swapped_rows(&self, indices: &PatternIndices, mask_off: &[u32]) -> [u32; MAX_MASKS] {
        let mut f = [0u32; MAX_MASKS];
        unsafe {
            for m in 0..self.n_masks {
                let pi = *self.mask_pattern.get_unchecked(m) as usize;
                let swap = self
                    .swap_tables
                    .get_unchecked(self.patterns.get_unchecked(pi).size);
                let idx = *swap.get_unchecked(*indices.idx.get_unchecked(m) as usize);
                *f.get_unchecked_mut(m) = *mask_off.get_unchecked(m) + idx as u32;
            }
        }
        f
    }

    pub fn eval_sum_i8(&self, indices: &PatternIndices, flat: &[i8], mask_off: &[u32]) -> i32 {
        let mut score = 0i32;
        unsafe {
            for m in 0..self.n_masks {
                let off = *mask_off.get_unchecked(m) as usize;
                score += *flat.get_unchecked(off + *indices.idx.get_unchecked(m) as usize) as i32;
            }
        }
        score
    }

    pub fn swapped_index(&self, m: usize, idx: usize) -> usize {
        let pi = self.mask_pattern[m] as usize;
        self.swap_tables[self.patterns[pi].size][idx] as usize
    }

    /// Where each mask's table starts when the patterns' tables are laid end to end.
    pub fn mask_offsets(&self) -> Vec<u32> {
        let mut pattern_off = Vec::with_capacity(self.patterns.len());
        let mut off = 0u32;
        for p in self.patterns {
            pattern_off.push(off);
            off += p.table_size() as u32;
        }
        self.mask_patterns()
            .iter()
            .map(|&pi| pattern_off[pi as usize])
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Board;
    use crate::pattern::{NNUE_PATTERNS, NNUE_TIED_PATTERNS};

    fn reference_indices(patterns: &[Pattern], b: &Board, player: Color) -> Vec<usize> {
        patterns
            .iter()
            .flat_map(|p| p.indices(b.black, b.white, player).collect::<Vec<_>>())
            .collect()
    }

    fn indexer_view(ix: &PatternIndexer, indices: &PatternIndices, player: Color) -> Vec<usize> {
        (0..ix.n_masks)
            .map(|m| {
                let idx = indices.idx[m] as usize;
                if player == Color::Black {
                    idx
                } else {
                    ix.swapped_index(m, idx)
                }
            })
            .collect()
    }

    fn deterministic_game(seed: u64) -> Vec<(Board, Position, u64, Color)> {
        let mut board = Board::new();
        let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let mut moves = Vec::new();
        loop {
            let mob = board.movable();
            if mob == 0 {
                let mut p = board;
                p.pass();
                if p.movable() == 0 {
                    break;
                }
                board = p;
                continue;
            }
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let nth = (state >> 33) % mob.count_ones() as u64;
            let pos = Position(crate::bitboard::iter_bits(mob).nth(nth as usize).unwrap());
            let before = board;
            let mover = board.player();
            let flipped = board.make_move_bits(pos);
            moves.push((before, pos, flipped, mover));
        }
        moves
    }

    #[test]
    fn test_init_matches_reference_both_sets() {
        for patterns in [NNUE_PATTERNS, NNUE_TIED_PATTERNS] {
            let ix = PatternIndexer::new(patterns);
            let b = Board::new();
            let indices = ix.init(b.black, b.white);
            for player in [Color::Black, Color::White] {
                assert_eq!(
                    indexer_view(&ix, &indices, player),
                    reference_indices(patterns, &b, player),
                );
            }
        }
    }

    #[test]
    fn test_apply_tracks_full_games() {
        for patterns in [NNUE_PATTERNS, NNUE_TIED_PATTERNS] {
            let ix = PatternIndexer::new(patterns);
            for seed in 1..=5u64 {
                let game = deterministic_game(seed);
                let first = &game[0].0;
                let mut indices = ix.init(first.black, first.white);
                for (before, pos, flipped, mover) in &game {
                    ix.apply(&mut indices, *pos, *flipped, *mover);
                    let mut after = *before;
                    after.make_move_bits(*pos);
                    for player in [Color::Black, Color::White] {
                        assert_eq!(
                            indexer_view(&ix, &indices, player),
                            reference_indices(patterns, &after, player),
                            "seed {seed}: divergence after move {pos:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_swap_tables_are_involutions() {
        let ix = PatternIndexer::new(NNUE_TIED_PATTERNS);
        for (size, table) in ix.swap_tables.iter().enumerate() {
            for (idx, &swapped) in table.iter().enumerate() {
                assert_eq!(
                    table[swapped as usize] as usize, idx,
                    "size {size}: swap must be an involution"
                );
            }
        }
    }
}
