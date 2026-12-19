//! Incremental (differential) pattern-index maintenance.

use crate::color::Color;
use crate::pattern::Pattern;
use crate::position::Position;

pub const MAX_MASKS: usize = 32;

/// The index of each mask as each side reads it: a digit is 0 for the reader's disc, 1 for the other's, 2 for an
/// empty square. Both are kept up to date: cheaper than a table lookup per mask at every evaluation.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PatternIndices {
    black: [u16; MAX_MASKS],
    white: [u16; MAX_MASKS],
}

impl PatternIndices {
    pub const ZERO: PatternIndices = PatternIndices {
        black: [0; MAX_MASKS],
        white: [0; MAX_MASKS],
    };

    #[inline(always)]
    pub fn view(&self, player: Color) -> &[u16; MAX_MASKS] {
        match player {
            Color::Black => &self.black,
            Color::White => &self.white,
        }
    }
}

pub struct PatternIndexer {
    patterns: &'static [Pattern],
    n_masks: usize,
    /// A square's digit weight in each mask, 0 where the mask does not hold it.
    weight: Box<[[u16; MAX_MASKS]; 64]>,
}

impl PatternIndexer {
    pub fn new(patterns: &'static [Pattern]) -> PatternIndexer {
        let n_masks: usize = patterns.iter().map(|p| p.masks.len()).sum();
        assert!(n_masks <= MAX_MASKS, "pattern library exceeds MAX_MASKS");
        let mut weight = Box::new([[0u16; MAX_MASKS]; 64]);
        for (m, mask) in patterns.iter().flat_map(|p| p.masks).enumerate() {
            for (j, &sq) in mask.iter().rev().enumerate() {
                weight[sq as usize][m] = 3u16.pow(j as u32);
            }
        }
        PatternIndexer {
            patterns,
            n_masks,
            weight,
        }
    }

    pub fn init(&self, black: u64, white: u64) -> PatternIndices {
        let mut ix = PatternIndices::ZERO;
        for (sq, weight) in self.weight.iter().enumerate() {
            let (b, w) = match ((black >> sq) & 1, (white >> sq) & 1) {
                (1, _) => (0, 1),
                (_, 1) => (1, 0),
                _ => (2, 2),
            };
            for (m, p) in weight.iter().enumerate() {
                ix.black[m] += p * b;
                ix.white[m] += p * w;
            }
        }
        ix
    }

    /// The mover's indices lose two digit weights at `pos` and one at each flip; the other side's lose one at `pos`
    /// and gain one at each flip.
    #[inline(always)]
    pub fn apply(&self, ix: &mut PatternIndices, pos: Position, flipped: u64, mover: Color) {
        let (own, other) = match mover {
            Color::Black => (&mut ix.black, &mut ix.white),
            Color::White => (&mut ix.white, &mut ix.black),
        };
        let place = &self.weight[pos.index() as usize];
        let mut turned = [0u16; MAX_MASKS];
        let mut f = flipped;
        while f != 0 {
            let row = &self.weight[f.trailing_zeros() as usize];
            f &= f - 1;
            for (t, p) in turned.iter_mut().zip(row) {
                *t = t.wrapping_add(*p);
            }
        }
        for m in 0..MAX_MASKS {
            let (p, t) = (place[m], turned[m]);
            own[m] = own[m].wrapping_sub(p.wrapping_add(p).wrapping_add(t));
            other[m] = other[m].wrapping_sub(p).wrapping_add(t);
        }
    }

    pub fn n_masks(&self) -> usize {
        self.n_masks
    }

    /// Where each mask's table starts when the patterns' tables are laid end to end.
    pub fn mask_offsets(&self) -> Vec<u32> {
        let mut at = 0u32;
        let mut offsets = Vec::with_capacity(self.n_masks);
        for p in self.patterns {
            offsets.extend(p.masks.iter().map(|_| at));
            at += p.table_size() as u32;
        }
        offsets
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Board;
    use crate::pattern::{KUROOBI_PATTERNS, KUROOBI_PATTERNS_UNTIED};

    fn reference_indices(patterns: &[Pattern], b: &Board, player: Color) -> Vec<usize> {
        patterns
            .iter()
            .flat_map(|p| p.indices(b.black, b.white, player).collect::<Vec<_>>())
            .collect()
    }

    fn indexer_view(ix: &PatternIndexer, indices: &PatternIndices, player: Color) -> Vec<usize> {
        let view = &indices.view(player)[..ix.n_masks];
        view.iter().map(|&i| i as usize).collect()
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
        for patterns in [KUROOBI_PATTERNS, KUROOBI_PATTERNS_UNTIED] {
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
        for patterns in [KUROOBI_PATTERNS, KUROOBI_PATTERNS_UNTIED] {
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
}
