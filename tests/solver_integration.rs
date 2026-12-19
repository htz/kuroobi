//! Endgame-solver integration tests: deeper positions and self-consistency.

use kuroobi::{Board, Position, Solver};

mod common;
use common::position_with_empties;

fn negamax(board: &Board, passed: bool) -> i32 {
    let moves = board.movable();
    if moves == 0 {
        if passed {
            return board.score();
        }
        let mut b = *board;
        b.pass();
        return -negamax(&b, true);
    }
    let mut best = i32::MIN;
    let mut m = moves;
    while m != 0 {
        let bit = m.trailing_zeros();
        m &= m - 1;
        let mut child = *board;
        child.make_move_bits(Position::from_index(bit).unwrap());
        best = best.max(-negamax(&child, false));
    }
    best
}

#[test]
fn solver_exact_matches_bruteforce_across_seeds() {
    for seed in 1..=6u64 {
        let board = position_with_empties(8, seed);
        if board.is_game_over() {
            continue;
        }
        let expected = negamax(&board, false);
        let mut solver = Solver::new(16);
        let got = solver.solve(&board);
        assert_eq!(
            got.value,
            expected,
            "seed {seed}: perfect solve mismatch at {} empties",
            board.empty_count()
        );
    }
}

#[test]
fn solver_deep_endgame_16_empties() {
    let board = position_with_empties(16, 42);
    assert!(!board.is_game_over());

    let mut solver = Solver::new(18);
    let perfect = solver.solve(&board);
    assert!(perfect.nodes > 0);
    let best = perfect.best_move.expect("legal move must exist");
    assert!(board.movable() & best.to_bit() != 0);

    assert!(perfect.value.abs() <= 64);

    let mut child = board;
    child.make_move_bits(best);
    let reply = solver.solve(&child);
    assert_eq!(
        -reply.value, perfect.value,
        "value must be consistent one ply deeper (PV consistency)"
    );
}

/// White to move with b1, c1 and h8 empty; after h8 black cannot move and white plays on.
fn black_must_pass() -> Board {
    let rows = [
        "O--OOOOO", "XXXXXOXX", "XXOXOXXX", "XOXOXXOX", "OOOXOXOX", "OXXXXOXX", "OXXXXXXX",
        "XXXXXXX-",
    ];
    let mut b = Board::from_string(&(rows.concat() + " O")).unwrap();
    b.make_move(Position::from_kifu("h8").unwrap()).unwrap();
    b
}

#[test]
fn solver_passes_for_a_side_without_moves() {
    let board = black_must_pass();
    assert_eq!(board.movable(), 0);
    let expected = negamax(&board, false);
    assert_eq!(expected, -2);
    let mut solver = Solver::new(16);
    assert_eq!(solver.solve(&board).value, expected);

    let mut over = board;
    over.pass();
    for p in ["b1", "c1"] {
        if over.check(Position::from_kifu(p).unwrap()) {
            over.make_move(Position::from_kifu(p).unwrap()).unwrap();
        }
    }
    while !over.is_game_over() {
        let m = over.movable();
        if m == 0 {
            over.pass();
            continue;
        }
        over.make_move_bits(Position::from_index(m.trailing_zeros()).unwrap());
    }
    assert_eq!(solver.solve(&over).value, over.score());
}

/// A wiped-out position solved right after two others: the last narrowing window used to be (-64, -64),
/// which read whatever the earlier solves had left in the table (-54 here instead of -64).
#[test]
fn solver_needs_no_window_below_minus_64() {
    let earlier = [
        "OOOOOOOO-OXXXXOXXOOXXOXXXOXOOOXXXXXOOOXXXXOXXOXX--XXXX-X-XXXXXX- X",
        "XXXXXXXXOOOOOOXOOOXOOXOOOXOXXXOOOOOXXXOOOOXOOXOO--OOOO-O-OOOOOO- X",
    ];
    let target =
        Board::from_string("O-XXXXX--OXOOOOO-XOOOOOOXOOOOOOOXOOOOOOOXOOOOOOOXOOOOOOOOOOOOOOO X")
            .unwrap();
    let expected = negamax(&target, false);
    assert_eq!(expected, -64);
    let mut solver = Solver::new(12);
    for b in earlier {
        solver.solve(&Board::from_string(b).unwrap());
    }
    assert_eq!(solver.solve(&target).value, expected);
}
