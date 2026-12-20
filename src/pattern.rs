//! KUROOBI's pattern set, read with symmetric masks sharing a table or with every mask its own.

use crate::color::Color;

#[rustfmt::skip]
pub mod sq {
    pub const A1: u8 = 0;  pub const A2: u8 = 1;  pub const A3: u8 = 2;  pub const A4: u8 = 3;
    pub const A5: u8 = 4;  pub const A6: u8 = 5;  pub const A7: u8 = 6;  pub const A8: u8 = 7;
    pub const B1: u8 = 8;  pub const B2: u8 = 9;  pub const B3: u8 = 10; pub const B4: u8 = 11;
    pub const B5: u8 = 12; pub const B6: u8 = 13; pub const B7: u8 = 14; pub const B8: u8 = 15;
    pub const C1: u8 = 16; pub const C2: u8 = 17; pub const C3: u8 = 18; pub const C4: u8 = 19;
    pub const C5: u8 = 20; pub const C6: u8 = 21; pub const C7: u8 = 22; pub const C8: u8 = 23;
    pub const D1: u8 = 24; pub const D2: u8 = 25; pub const D3: u8 = 26; pub const D4: u8 = 27;
    pub const D5: u8 = 28; pub const D6: u8 = 29; pub const D7: u8 = 30; pub const D8: u8 = 31;
    pub const E1: u8 = 32; pub const E2: u8 = 33; pub const E3: u8 = 34; pub const E4: u8 = 35;
    pub const E5: u8 = 36; pub const E6: u8 = 37; pub const E7: u8 = 38; pub const E8: u8 = 39;
    pub const F1: u8 = 40; pub const F2: u8 = 41; pub const F3: u8 = 42; pub const F4: u8 = 43;
    pub const F5: u8 = 44; pub const F6: u8 = 45; pub const F7: u8 = 46; pub const F8: u8 = 47;
    pub const G1: u8 = 48; pub const G2: u8 = 49; pub const G3: u8 = 50; pub const G4: u8 = 51;
    pub const G5: u8 = 52; pub const G6: u8 = 53; pub const G7: u8 = 54; pub const G8: u8 = 55;
    pub const H1: u8 = 56; pub const H2: u8 = 57; pub const H3: u8 = 58; pub const H4: u8 = 59;
    pub const H5: u8 = 60; pub const H6: u8 = 61; pub const H7: u8 = 62; pub const H8: u8 = 63;
}

use sq::*;

#[derive(Debug, Clone, Copy)]
pub struct Pattern {
    pub name: &'static str,
    pub size: usize,
    pub masks: &'static [&'static [u8]],
}

impl Pattern {
    pub fn table_size(&self) -> usize {
        3usize.pow(self.size as u32)
    }

    fn mask_index(mask: &[u8], black: u64, white: u64, player: Color) -> usize {
        let player_bb = [black, white][player.index()];
        let opponent_bb = [black, white][player.opponent().index()];

        let mut index = 0usize;
        for &s in mask {
            let bit = 1u64 << s;
            let digit = if player_bb & bit != 0 {
                0
            } else if opponent_bb & bit != 0 {
                1
            } else {
                2
            };
            index = index * 3 + digit;
        }
        index
    }

    pub fn indices(
        &self,
        black: u64,
        white: u64,
        player: Color,
    ) -> impl Iterator<Item = usize> + '_ {
        self.masks
            .iter()
            .map(move |mask| Self::mask_index(mask, black, white, player))
    }
}

/// KUROOBI's pattern set: eight shapes in their orientations, symmetric masks sharing a table.
pub const KUROOBI_PATTERNS: &[Pattern] = &[
    Pattern {
        name: "Corner4x2",
        size: 8,
        masks: &[
            &[A1, B1, C1, D1, A2, B2, C2, D2],
            &[H1, G1, F1, E1, H2, G2, F2, E2],
            &[A8, B8, C8, D8, A7, B7, C7, D7],
            &[H8, G8, F8, E8, H7, G7, F7, E7],
            &[A1, A2, A3, A4, B1, B2, B3, B4],
            &[H1, H2, H3, H4, G1, G2, G3, G4],
            &[A8, A7, A6, A5, B8, B7, B6, B5],
            &[H8, H7, H6, H5, G8, G7, G6, G5],
        ],
    },
    Pattern {
        name: "EdgeX",
        size: 10,
        masks: &[
            &[A1, B1, C1, D1, E1, F1, G1, H1, B2, G2],
            &[A8, B8, C8, D8, E8, F8, G8, H8, B7, G7],
            &[A1, A2, A3, A4, A5, A6, A7, A8, B2, B7],
            &[H1, H2, H3, H4, H5, H6, H7, H8, G2, G7],
        ],
    },
    Pattern {
        name: "Corner3x3",
        size: 9,
        masks: &[
            &[A1, B1, C1, A2, B2, C2, A3, B3, C3],
            &[H1, G1, F1, H2, G2, F2, H3, G3, F3],
            &[A8, B8, C8, A7, B7, C7, A6, B6, C6],
            &[H8, G8, F8, H7, G7, F7, H6, G6, F6],
        ],
    },
    Pattern {
        name: "Diag8",
        size: 8,
        masks: &[
            &[A1, B2, C3, D4, E5, F6, G7, H8],
            &[H1, G2, F3, E4, D5, C6, B7, A8],
        ],
    },
    Pattern {
        name: "Diag7",
        size: 7,
        masks: &[
            &[B1, C2, D3, E4, F5, G6, H7],
            &[G1, F2, E3, D4, C5, B6, A7],
            &[B8, C7, D6, E5, F4, G3, H2],
            &[G8, F7, E6, D5, C4, B3, A2],
        ],
    },
    Pattern {
        name: "Bell",
        size: 10,
        masks: &[
            &[D1, E1, C2, D2, E2, F2, C3, D3, E3, F3],
            &[D8, E8, C7, D7, E7, F7, C6, D6, E6, F6],
            &[A4, A5, B3, B4, B5, B6, C3, C4, C5, C6],
            &[H4, H5, G3, G4, G5, G6, F3, F4, F5, F6],
        ],
    },
    Pattern {
        name: "Center4x2",
        size: 8,
        masks: &[
            &[C4, D4, E4, F4, C5, D5, E5, F5],
            &[D3, D4, D5, D6, E3, E4, E5, E6],
        ],
    },
    Pattern {
        name: "Diag6",
        size: 6,
        masks: &[
            &[C1, D2, E3, F4, G5, H6],
            &[F1, E2, D3, C4, B5, A6],
            &[C8, D7, E6, F5, G4, H3],
            &[F8, E7, D6, C5, B4, A3],
        ],
    },
];

/// `KUROOBI_PATTERNS` with every mask its own table (641,520 rows), in the same mask order.
pub const KUROOBI_PATTERNS_UNTIED: &[Pattern] = &untie::<32>(KUROOBI_PATTERNS);

/// Names a pattern set by its tables' masks, square by square in order: weights trained on one read garbage on another.
pub fn fingerprint(patterns: &[Pattern]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64; // FNV-1a
    let mut put = |b: u8| h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    for p in patterns {
        put(p.masks.len() as u8);
        for mask in p.masks {
            put(mask.len() as u8);
            mask.iter().for_each(|&sq| put(sq));
        }
    }
    h
}

const fn untie<const N: usize>(patterns: &'static [Pattern]) -> [Pattern; N] {
    let mut out = [patterns[0]; N];
    let mut n = 0;
    let mut p = 0;
    while p < patterns.len() {
        let mut m = 0;
        while m < patterns[p].masks.len() {
            out[n] = Pattern {
                name: patterns[p].name,
                size: patterns[p].size,
                masks: std::slice::from_ref(&patterns[p].masks[m]),
            };
            n += 1;
            m += 1;
        }
        p += 1;
    }
    assert!(n == N, "N must be the number of masks");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Board;

    #[test]
    fn test_pattern_counts() {
        assert_eq!(KUROOBI_PATTERNS.len(), 8);
        let rows: usize = KUROOBI_PATTERNS_UNTIED.iter().map(|p| p.table_size()).sum();
        assert_eq!(rows, 641_520);
    }

    #[test]
    fn a_fingerprint_tells_sets_of_the_same_size_apart() {
        const A: &[Pattern] = &[Pattern {
            name: "a",
            size: 3,
            masks: &[&[A1, B1, C1], &[A8, B8, C8]],
        }];
        const ORDER: &[Pattern] = &[Pattern {
            name: "a",
            size: 3,
            masks: &[&[A1, C1, B1], &[A8, B8, C8]],
        }];
        const UNTIED: &[Pattern] = &untie::<2>(A);
        let f = fingerprint(A);
        assert_ne!(f, fingerprint(ORDER));
        assert_ne!(f, fingerprint(UNTIED));
    }

    #[test]
    fn test_untied_set_keeps_the_mask_order() {
        let flat = |ps: &[Pattern]| {
            ps.iter()
                .flat_map(|p| p.masks.iter().map(|m| m.to_vec()))
                .collect::<Vec<_>>()
        };
        assert_eq!(flat(KUROOBI_PATTERNS_UNTIED), flat(KUROOBI_PATTERNS));
    }

    #[test]
    fn test_mask_sizes_match_declared_size() {
        for p in KUROOBI_PATTERNS.iter().chain(KUROOBI_PATTERNS_UNTIED) {
            assert!(!p.masks.is_empty(), "{}: needs at least one mask", p.name);
            for (i, mask) in p.masks.iter().enumerate() {
                assert_eq!(
                    mask.len(),
                    p.size,
                    "{} mask {} has {} squares, declared size {}",
                    p.name,
                    i,
                    mask.len(),
                    p.size
                );
            }
        }
    }

    #[test]
    fn test_no_duplicate_squares_within_mask() {
        for p in KUROOBI_PATTERNS.iter().chain(KUROOBI_PATTERNS_UNTIED) {
            for (i, mask) in p.masks.iter().enumerate() {
                let mut seen = 0u64;
                for &s in mask.iter() {
                    assert!(s < 64, "{} mask {}: square {} out of range", p.name, i, s);
                    let bit = 1u64 << s;
                    assert_eq!(
                        seen & bit,
                        0,
                        "{} mask {}: duplicate square {}",
                        p.name,
                        i,
                        s
                    );
                    seen |= bit;
                }
            }
        }
    }

    #[test]
    fn test_empty_board_index_is_all_twos() {
        for p in KUROOBI_PATTERNS.iter().chain(KUROOBI_PATTERNS_UNTIED) {
            for mask in p.masks.iter() {
                let idx = Pattern::mask_index(mask, 0, 0, Color::Black);
                assert_eq!(idx, p.table_size() - 1, "{}: empty-board index", p.name);
            }
        }
    }

    #[test]
    fn test_mask_index_respects_order_and_colors() {
        let black = 1u64 << sq::A1;
        let white = 1u64 << sq::B1;
        let mask: &[u8] = &[sq::A1, sq::B1];
        assert_eq!(Pattern::mask_index(mask, black, white, Color::Black), 1);
        assert_eq!(Pattern::mask_index(mask, black, white, Color::White), 3);
    }

    #[test]
    fn test_center_pattern_sees_initial_pieces() {
        let b = Board::new();
        let center = &KUROOBI_PATTERNS_UNTIED[26];
        assert_eq!(center.masks[0], &[C4, D4, E4, F4, C5, D5, E5, F5]);
        for idx in center.indices(b.black, b.white, b.player()) {
            assert_ne!(
                idx,
                center.table_size() - 1,
                "the centre mask must see the starting discs"
            );
        }
    }

    #[test]
    fn test_player_perspective_flips_digits() {
        let b = Board::new();
        let center = &KUROOBI_PATTERNS_UNTIED[26];
        let black_view: Vec<usize> = center.indices(b.black, b.white, Color::Black).collect();
        let white_view: Vec<usize> = center.indices(b.black, b.white, Color::White).collect();
        assert_ne!(
            black_view, white_view,
            "swapping perspective must swap player/opponent digits"
        );
    }
}
