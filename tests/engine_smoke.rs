//! Smoke tests for the engine session layer.

use kuroobi::engine::{Engine, EngineConfig};
use kuroobi::{Board, Position};

const KIFU: &str = "e6f4c3d6f6e7f5g5e3g4c7d3f3c4c6c5b4b6d7b5c2a3f8e8d8c8b8d2g3e2\
                    a6c1d1e1f2f1f7h3a5a7a8b7g2g8h8g1b3a4a2b2a1b1g7g6h6h7h5h4h2h1";

fn replay_until_empties(kifu: &str, empties: u8) -> Board {
    let b0: Vec<char> = kifu.chars().collect();
    let mut board = Board::new();
    for mv in b0.chunks(2) {
        if board.empty_count() == empties {
            break;
        }
        let file = mv[0] as u8 - b'a';
        let rank = mv[1] as u8 - b'1';
        let pos = Position::from_file_rank(file, rank).expect("record coordinates");
        if board.movable() == 0 {
            board.pass();
        }
        board.make_move_bits(pos);
    }
    board
}

#[test]
#[ignore = "requires real files in weights/ (not in git)"]
fn choose_and_analyze_on_opening() {
    let cfg = EngineConfig {
        depth: 8,
        solve_empties: 12,
        threads: 2,
        ..Default::default()
    };
    let mut engine = Engine::new(cfg).expect("engine init");

    let board = Board::new();
    let mv = engine.choose(&board);
    assert!(mv.pos.is_some(), "the opening has legal moves");
    assert!(!mv.exact, "60 empties is not in the solve region");
    assert!(mv.value.abs() < 64.0);

    let mut hints = Vec::new();
    engine.analyze_deepening(&board, 6, |_, pass, _| {
        hints = pass.to_vec();
        false
    });
    assert_eq!(hints.len(), 4, "the opening has 4 legal moves");
}

#[test]
#[ignore = "requires real files in weights/ (not in git)"]
fn deepening_solves_when_depth_reaches_the_end() {
    let cfg = EngineConfig {
        depth: 8,
        solve_empties: 2,
        threads: 1,
        ..Default::default()
    };
    let mut engine = Engine::new(cfg).expect("engine init");

    let board = replay_until_empties(KIFU, 10);
    assert_eq!(board.empty_count(), 10, "measuring at 10 empties");
    assert!(board.movable() != 0, "the mover has legal moves");

    let mut last_depth = 0;
    let mut exact_at = None;
    engine.analyze_deepening(&board, 1, |depth, hints, _nodes| {
        last_depth = depth;
        if exact_at.is_none() && hints.iter().all(|(_, e)| e.exact) {
            exact_at = Some(depth);
        }
        true // never stop: it exits itself once everything solves
    });

    let d = exact_at.expect("deepening must eventually solve");
    assert!(d <= 9, "a 9-empties child must solve by depth 9 (got {d})");
    assert_eq!(last_depth, d, "deepening stops once everything solves");
}

#[test]
#[ignore = "requires real files in weights/ (not in git)"]
fn the_midgame_deadline_is_honoured() {
    let cfg = EngineConfig {
        depth: 60,
        solve_empties: 12,
        threads: 4,
        ..Default::default()
    };
    let mut engine = Engine::new(cfg).expect("engine init");

    let board = replay_until_empties(KIFU, 44);
    assert_eq!(board.empty_count(), 44);

    let cap = std::time::Duration::from_secs(5);
    let t0 = std::time::Instant::now();
    let mv = engine.choose_within(&board, Some(t0 + cap));
    let took = t0.elapsed();

    assert!(mv.pos.is_some(), "no move returned");
    assert!(
        took < cap * 3,
        "took {1:.1}s against a {0:.1}s deadline",
        cap.as_secs_f32(),
        took.as_secs_f32()
    );
}

#[test]
#[ignore = "requires real files in weights/ (not in git)"]
fn the_deadline_holds_when_two_engines_share_the_machine() {
    let cap = std::time::Duration::from_secs(5);
    let handles: Vec<_> = (0..2)
        .map(|i| {
            std::thread::spawn(move || {
                let cfg = EngineConfig {
                    depth: 60,
                    solve_empties: 12,
                    threads: 4,
                    ..Default::default()
                };
                let mut engine = Engine::new(cfg).expect("engine init");
                let board = replay_until_empties(KIFU, 44 - i);
                let mut worst = std::time::Duration::ZERO;
                let mut ok = true;
                for _ in 0..6 {
                    let t0 = std::time::Instant::now();
                    let mv = engine.choose_within(&board, Some(t0 + cap));
                    ok &= mv.pos.is_some();
                    worst = worst.max(t0.elapsed());
                }
                (ok, worst)
            })
        })
        .collect();
    for h in handles {
        let (got, took) = h.join().expect("search thread");
        assert!(got, "no move returned");
        assert!(
            took < cap * 2,
            "took {1:.1}s against a {0:.1}s deadline (two boards)",
            cap.as_secs_f32(),
            took.as_secs_f32()
        );
    }
}

#[test]
#[ignore = "requires real files in weights/ (not in git)"]
fn a_search_that_cannot_finish_is_still_cut() {
    let cfg = EngineConfig {
        depth: 60,
        solve_empties: 12,
        threads: 8,
        ..Default::default()
    };
    let mut engine = Engine::new(cfg).expect("engine init");
    let board = replay_until_empties(KIFU, 43);
    let cap = std::time::Duration::from_secs(10);
    let t0 = std::time::Instant::now();
    let mv = engine.choose_within(&board, Some(t0 + cap));
    let took = t0.elapsed();
    assert!(mv.pos.is_some(), "no move returned");
    assert!(
        took < cap * 2,
        "took {1:.1}s against a {0:.1}s deadline",
        cap.as_secs_f32(),
        took.as_secs_f32()
    );
}

#[test]
#[ignore = "requires real files in weights/ (not in git)"]
fn the_deadline_holds_for_a_single_engine() {
    let cfg = EngineConfig {
        depth: 60,
        solve_empties: 12,
        threads: 4,
        ..Default::default()
    };
    let mut engine = Engine::new(cfg).expect("engine init");
    let board = replay_until_empties(KIFU, 44);
    let cap = std::time::Duration::from_secs(5);
    let mut worst = std::time::Duration::ZERO;
    for _ in 0..6 {
        let t0 = std::time::Instant::now();
        let mv = engine.choose_within(&board, Some(t0 + cap));
        assert!(mv.pos.is_some());
        worst = worst.max(t0.elapsed());
    }
    assert!(
        worst < cap * 2,
        "worst {1:.1}s against a {0:.1}s deadline (single board)",
        cap.as_secs_f32(),
        worst.as_secs_f32()
    );
}

#[test]
#[ignore = "requires real files in weights/ (not in git)"]
fn the_deadline_cuts_the_endgame_solver() {
    let cfg = EngineConfig {
        depth: 60,
        solve_empties: 26,
        threads: 4,
        ..Default::default()
    };
    let mut engine = Engine::new(cfg).expect("engine init");
    let board = replay_until_empties(KIFU, 26);
    assert_eq!(board.empty_count(), 26);
    let cap = std::time::Duration::from_secs(2);
    let t0 = std::time::Instant::now();
    let mv = engine.choose_within(&board, Some(t0 + cap));
    let took = t0.elapsed();
    assert!(mv.pos.is_some(), "no move returned");
    assert!(
        took < cap * 3,
        "took {1:.1}s against a {0:.1}s deadline",
        cap.as_secs_f32(),
        took.as_secs_f32()
    );
}

/// f8 leaves white without a move: both the midgame pass (depth 1) and the solved one must value it, not report 0.
#[test]
#[ignore = "requires real files in weights/ (not in git)"]
fn a_move_that_makes_the_opponent_pass_is_valued() {
    let rows = [
        "-XXXXXXX", "O-XXXXXX", "O-OXXOXX", "OOOXXXXX", "OOXOXXXX", "OOOXOXXX", "OOOOOOXX",
        "OOOOO-XX",
    ];
    let board = Board::from_string(&(rows.concat() + " X")).unwrap();
    let f8 = Position::from_kifu("f8").unwrap();
    let mut engine = Engine::new(EngineConfig {
        threads: 1,
        use_book: false,
        ..Default::default()
    })
    .expect("engine init");
    let mut by_depth = Vec::new();
    engine.analyze_deepening(&board, 1, |d, pass, _| {
        let h = pass.iter().find(|(p, _)| *p == f8).expect("f8 is legal").1;
        by_depth.push((d, h.value, h.exact));
        d < 3
    });
    let (_, midgame, exact) = by_depth[0];
    assert!(!exact);
    assert!(
        midgame > 0.0,
        "depth 1 must see black playing on after the pass, got {midgame}"
    );
    let (_, solved, exact) = *by_depth.last().unwrap();
    assert!(exact);
    assert_eq!(solved, 24.0);

    let mut after = board;
    after.make_move(f8).unwrap();
    assert_eq!(engine.eval_position(&after, 12).value, -24.0);
}
