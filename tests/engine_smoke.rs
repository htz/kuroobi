//! Smoke tests for the engine session layer.

use kuroobi::engine::{Engine, EngineConfig};
use kuroobi::{Board, Position};

mod common;
use common::game_at;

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

    let board = game_at(10);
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

    let board = game_at(44);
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
                let board = game_at(44 - i);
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
    let board = game_at(43);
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
    let board = game_at(44);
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
    let board = game_at(26);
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
