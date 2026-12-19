//! What the integration tests and the benchmarks share.
#![allow(dead_code)]

use kuroobi::{Board, Position};

const KIFU: &str = "e6f4c3d6f6e7f5g5e3g4c7d3f3c4c6c5b4b6d7b5c2a3f8e8d8c8b8d2g3e2\
                    a6c1d1e1f2f1f7h3a5a7a8b7g2g8h8g1b3a4a2b2a1b1g7g6h6h7h5h4h2h1";

/// The position of one whole recorded game at `empties` empties.
pub fn game_at(empties: u8) -> Board {
    let mut board = Board::new();
    for mv in KIFU.chars().collect::<Vec<_>>().chunks(2) {
        if board.empty_count() == empties {
            break;
        }
        let pos = Position::from_file_rank(mv[0] as u8 - b'a', mv[1] as u8 - b'1').unwrap();
        if board.movable() == 0 {
            board.pass();
        }
        board.make_move_bits(pos);
    }
    board
}

/// A fixed position of a seeded game with `empties` empties, or its end if that comes first.
pub fn position_with_empties(empties: u8, seed: u64) -> Board {
    let mut board = Board::new();
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    while board.empty_count() > empties {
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
        let count = moves.count_ones() as u64;
        let mut nth = (state >> 33) % count;
        let mut m = moves;
        while nth > 0 {
            m &= m - 1;
            nth -= 1;
        }
        let pos = Position::from_index(m.trailing_zeros()).unwrap();
        board.make_move_bits(pos);
    }
    board
}

/// Move paths of `depth` plies; a pass costs none.
pub fn perft(board: &Board, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }

    let moves = board.movable();
    if moves == 0 {
        let mut passed = *board;
        passed.pass();
        if passed.movable() == 0 {
            return 1; // game over
        }
        return perft(&passed, depth);
    }

    let mut nodes = 0u64;
    let mut m = moves;
    while m != 0 {
        let bit = m.trailing_zeros();
        m &= m - 1;
        let pos = Position::from_index(bit).unwrap();
        let mut next = *board;
        next.make_move_bits(pos);
        nodes += perft(&next, depth - 1);
    }
    nodes
}
