//! Stable-disc computation for endgame pruning.

const RANK0: u64 = 0x0101_0101_0101_0101;
const INTERIOR: u64 = 0x007e_7e7e_7e7e_7e00;

const D9_L1: u64 = 0x0101_0101_0101_01FF;
const D9_L2: u64 = 0x0303_0303_0303_FFFF;
const D9_L4: u64 = 0x0F0F_0F0F_FFFF_FFFF;
const D9_R1: u64 = 0xFF80_8080_8080_8080;
const D9_R2: u64 = 0xFFFF_C0C0_C0C0_C0C0;
const D9_R4: u64 = 0xFFFF_FFFF_F0F0_F0F0;
const D7_L1: u64 = 0x8080_8080_8080_80FF;
const D7_L2: u64 = 0xC0C0_C0C0_C0C0_FFFF;
const D7_L4: u64 = 0xF0F0_F0F0_FFFF_FFFF;
const D7_R1: u64 = 0xFF01_0101_0101_0101;
const D7_R2: u64 = 0xFFFF_0303_0303_0303;
const D7_R4: u64 = 0xFFFF_FFFF_0F0F_0F0F;

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx512vl")))]
#[inline(always)]
fn full_diagonals(occ: u64) -> (u64, u64) {
    let mut fwd = occ;
    fwd &= D9_R1 | (fwd >> 9);
    fwd &= D9_R2 | (fwd >> 18);
    fwd &= D9_R4 | (fwd >> 36);
    let mut back = occ;
    back &= D9_L1 | (back << 9);
    back &= D9_L2 | (back << 18);
    back &= D9_L4 | (back << 36);
    let full_d9 = fwd & back;

    let mut fwd = occ;
    fwd &= D7_R1 | (fwd >> 7);
    fwd &= D7_R2 | (fwd >> 14);
    fwd &= D7_R4 | (fwd >> 28);
    let mut back = occ;
    back &= D7_L1 | (back << 7);
    back &= D7_L2 | (back << 14);
    back &= D7_L4 | (back << 28);
    let full_d7 = fwd & back;

    (full_d9, full_d7)
}

/// Both diagonals side by side. Compiled for plain AVX2 this is slower than the scalar form.
#[cfg(all(target_arch = "x86_64", target_feature = "avx512vl"))]
#[inline(always)]
fn full_diagonals(occ: u64) -> (u64, u64) {
    use core::arch::x86_64::*;
    unsafe {
        let two = |d9: u64, d7: u64| _mm_set_epi64x(d7 as i64, d9 as i64);
        let o = _mm_set1_epi64x(occ as i64);
        let down = |x, by, edge| _mm_and_si128(x, _mm_or_si128(edge, _mm_srlv_epi64(x, by)));
        let up = |x, by, edge| _mm_and_si128(x, _mm_or_si128(edge, _mm_sllv_epi64(x, by)));
        let mut fwd = down(o, two(9, 7), two(D9_R1, D7_R1));
        fwd = down(fwd, two(18, 14), two(D9_R2, D7_R2));
        fwd = down(fwd, two(36, 28), two(D9_R4, D7_R4));
        let mut back = up(o, two(9, 7), two(D9_L1, D7_L1));
        back = up(back, two(18, 14), two(D9_L2, D7_L2));
        back = up(back, two(36, 28), two(D9_L4, D7_L4));
        let full = _mm_and_si128(fwd, back);
        (
            _mm_cvtsi128_si64(full) as u64,
            _mm_extract_epi64::<1>(full) as u64,
        )
    }
}

#[inline]
fn full_lines(occ: u64) -> (u64, u64, u64, u64) {
    let mut h = occ;
    h &= h.rotate_right(8);
    h &= h.rotate_right(16);
    h &= h.rotate_left(32);
    let full_h = h;

    let mut v = occ & (occ >> 4) & 0x0F0F_0F0F_0F0F_0F0F;
    v &= v >> 2;
    v &= v >> 1;
    let full_v = (v & RANK0) * 0xFF;

    let (full_d9, full_d7) = full_diagonals(occ);
    (full_h, full_v, full_d9, full_d7)
}

const fn place_1d(mover: u8, other: u8, s: u8) -> (u8, u8) {
    let mut flipped = 0u8;
    let mut run = 0u8;
    let mut i = s;
    while i > 0 {
        i -= 1;
        let b = 1u8 << i;
        if other & b != 0 {
            run |= b;
        } else {
            if mover & b != 0 {
                flipped |= run;
            }
            break;
        }
    }
    run = 0;
    i = s;
    while i < 7 {
        i += 1;
        let b = 1u8 << i;
        if other & b != 0 {
            run |= b;
        } else {
            if mover & b != 0 {
                flipped |= run;
            }
            break;
        }
    }
    (mover | (1 << s) | flipped, other & !flipped)
}

/// Indexed by `own << 8 | opp` for one edge line: the discs of `own` no play can flip.
#[repr(align(64))]
struct EdgeTable([u8; 65536]);

static EDGE_TABLE: EdgeTable = EdgeTable(build_edge_table());

const fn build_edge_table() -> [u8; 65536] {
    let mut stable = [0u8; 65536];
    let mut own = 0usize;
    while own < 256 {
        let mut opp = 0usize;
        while opp < 256 {
            if own & opp == 0 {
                stable[(own << 8) | opp] = own as u8;
            }
            opp += 1;
        }
        own += 1;
    }
    loop {
        let mut changed = false;
        let mut own = 0usize;
        while own < 256 {
            let mut opp = 0usize;
            while opp < 256 {
                if own & opp != 0 {
                    opp += 1;
                    continue;
                }
                let idx = (own << 8) | opp;
                let mut s_mask = stable[idx];
                if s_mask == 0 {
                    opp += 1;
                    continue;
                }
                let empty = !(own | opp) as u8;
                let mut e = empty;
                while e != 0 {
                    let sq = e.trailing_zeros() as u8;
                    e &= e - 1;
                    let (no, nx) = place_1d(own as u8, opp as u8, sq);
                    s_mask &= stable[((no as usize) << 8) | nx as usize];
                    let (po, px) = place_1d(opp as u8, own as u8, sq);
                    s_mask &= px & stable[((px as usize) << 8) | po as usize];
                    if s_mask == 0 {
                        break;
                    }
                }
                if s_mask != stable[idx] {
                    stable[idx] = s_mask;
                    changed = true;
                }
                opp += 1;
            }
            own += 1;
        }
        if !changed {
            break;
        }
    }
    stable
}

const GATHER_MAGIC: u64 = 0x0102_0408_1020_4080;
#[inline]
fn gather_rank(x: u64, r: u32) -> u8 {
    (((x >> r) & RANK0).wrapping_mul(GATHER_MAGIC) >> 56) as u8
}

/// Corners come from the file lookups, so only the six inner bits are spread.
#[inline]
fn scatter_inner(mask: u8, r: u32) -> u64 {
    ((mask as u64 & 0x7e).wrapping_mul(0x0000_0408_1020_4080) & 0x0001_0101_0101_0100) << r
}

fn edge_stable(own: u64, opp: u64) -> u64 {
    let t = &EDGE_TABLE.0;
    let mut stable = 0u64;
    for r in [0u32, 7] {
        let o = gather_rank(own, r);
        let x = gather_rank(opp, r);
        stable |= scatter_inner(t[((o as usize) << 8) | x as usize], r);
    }
    for f in [0u32, 7] {
        let o = ((own >> (8 * f)) & 0xFF) as usize;
        let x = ((opp >> (8 * f)) & 0xFF) as usize;
        stable |= (t[(o << 8) | x] as u64) << (8 * f);
    }
    stable
}

/// Interior discs on four full lines are stable outright.
#[inline(always)]
fn seed(own: u64, lines: (u64, u64, u64, u64)) -> u64 {
    let (full_h, full_v, full_d9, full_d7) = lines;
    own & INTERIOR & full_h & full_v & full_d9 & full_d7
}

/// One propagation step: an interior disc is stable once every line through it is full or blocked by a stable neighbour.
#[inline(always)]
fn grow(stable: u64, interior: u64, lines: (u64, u64, u64, u64)) -> u64 {
    let (full_h, full_v, full_d9, full_d7) = lines;
    let safe_h = full_h | (stable << 8) | (stable >> 8);
    let safe_v = full_v | (stable << 1) | (stable >> 1);
    let safe_d9 = full_d9 | (stable << 9) | (stable >> 9);
    let safe_d7 = full_d7 | (stable << 7) | (stable >> 7);
    stable | (interior & safe_h & safe_v & safe_d9 & safe_d7)
}

#[inline]
pub fn stable_count_at_least(own: u64, opp: u64, need: u32) -> u32 {
    let lines = full_lines(own | opp);
    let interior = own & INTERIOR;
    let mut stable = edge_stable(own, opp) | seed(own, lines);
    loop {
        let c = stable.count_ones();
        if c >= need {
            return c;
        }
        let next = grow(stable, interior, lines);
        if next == stable {
            return c;
        }
        stable = next;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Board;
    use crate::position::Position;

    const RANK7: u64 = 0x8080_8080_8080_8080;

    fn stable_discs(own: u64, opp: u64) -> u64 {
        let lines = full_lines(own | opp);
        let mut stable = edge_stable(own, opp) | seed(own, lines);
        loop {
            let next = grow(stable, own & INTERIOR, lines);
            if next == stable {
                return stable;
            }
            stable = next;
        }
    }

    #[test]
    fn rank_gather_scatter_match_the_bit_loops() {
        fn gather_ref(x: u64, r: u32) -> u8 {
            let mut out = 0u8;
            for f in 0..8 {
                if x & (1u64 << (f * 8 + r)) != 0 {
                    out |= 1 << f;
                }
            }
            out
        }
        fn scatter_ref(mask: u8, r: u32) -> u64 {
            let mut out = 0u64;
            for f in 0..8 {
                if mask & (1 << f) != 0 {
                    out |= 1u64 << (f * 8 + r);
                }
            }
            out
        }
        for r in 0..8u32 {
            for m in 0..=255u8 {
                assert_eq!(scatter_inner(m, r), scatter_ref(m & 0x7e, r), "m={m} r={r}");
            }
        }
        for r in 0..8u32 {
            for b in 0..64 {
                let x = 1u64 << b;
                assert_eq!(gather_rank(x, r), gather_ref(x, r), "b={b} r={r}");
            }
        }
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..20_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            for r in 0..8u32 {
                assert_eq!(gather_rank(x, r), gather_ref(x, r), "x={x:#018x} r={r}");
            }
        }
    }

    fn full_diags_ref(occ: u64) -> (u64, u64) {
        let mut d9 = [0u64; 15];
        let mut d7 = [0u64; 15];
        for sq in 0..64u32 {
            let (file, rank) = (sq / 8, sq % 8);
            d9[(rank + 7 - file) as usize] |= 1u64 << sq;
            d7[(rank + file) as usize] |= 1u64 << sq;
        }
        let (mut f9, mut f7) = (0u64, 0u64);
        for i in 0..15 {
            if occ & d9[i] == d9[i] {
                f9 |= d9[i];
            }
            if occ & d7[i] == d7[i] {
                f7 |= d7[i];
            }
        }
        (f9, f7)
    }

    #[test]
    fn full_line_cascade_matches_definition() {
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for i in 0..200_000 {
            let occ = match i % 4 {
                0 => next(),
                1 => next() & next(),
                2 => next() | next(),
                _ => !(next() & next() & next()),
            };
            let (_, _, d9, d7) = full_lines(occ);
            assert_eq!((d9, d7), full_diags_ref(occ), "occ = {occ:#018x}");
        }
        for occ in [0u64, !0u64, RANK0, RANK7, 0xFF, 0xFF00_0000_0000_0000] {
            let (_, _, d9, d7) = full_lines(occ);
            assert_eq!((d9, d7), full_diags_ref(occ), "occ = {occ:#018x}");
        }
    }

    fn play_random(mut board: Board, mut state: u64, plies: usize) -> Board {
        for _ in 0..plies {
            let moves = board.movable();
            if moves == 0 {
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
            let nth = (state >> 33) % moves.count_ones() as u64;
            let sq = crate::bitboard::iter_bits(moves).nth(nth as usize).unwrap();
            board.make_move_bits(Position(sq));
        }
        board
    }

    fn random_position(seed: u64, plies: usize) -> Board {
        let state = seed
            .wrapping_mul(2862933555777941757)
            .wrapping_add(3037000493);
        play_random(Board::new(), state, plies)
    }

    fn random_playout(board: Board, seed: u64) -> Board {
        let state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        play_random(board, state, usize::MAX)
    }

    #[test]
    fn test_empty_and_initial_have_no_stable() {
        assert_eq!(stable_discs(0, 0), 0);
        let b = Board::new();
        assert_eq!(stable_discs(b.black, b.white), 0);
        assert_eq!(stable_discs(b.white, b.black), 0);
    }

    #[test]
    fn test_corner_is_stable() {
        let own = 1u64; // A1
        assert_eq!(stable_discs(own, 0), own);
    }

    #[test]
    fn test_full_board_all_stable() {
        let own = 0xAAAA_5555_F0F0_0F0Fu64;
        let opp = !own;
        assert_eq!(stable_discs(own, opp), own);
        assert_eq!(stable_discs(opp, own), opp);
    }

    #[test]
    fn test_stable_discs_never_flip_in_playouts() {
        for seed in 1..=30u64 {
            let board = random_position(seed, 20 + (seed as usize % 30));
            for (own, opp, own_is_black) in [
                (board.black, board.white, true),
                (board.white, board.black, false),
            ] {
                let stable = stable_discs(own, opp);
                assert_eq!(stable_count_at_least(own, opp, 65), stable.count_ones());
                if stable == 0 {
                    continue;
                }
                for playout_seed in 1..=10u64 {
                    let end = random_playout(board, seed * 1000 + playout_seed);
                    let end_own = if own_is_black { end.black } else { end.white };
                    assert_eq!(
                        stable & end_own,
                        stable,
                        "seed {seed}/{playout_seed}: a 'stable' disc flipped"
                    );
                }
            }
        }
    }
}
