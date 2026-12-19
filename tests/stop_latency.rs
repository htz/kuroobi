//! Wall time from raising the stop handle to the search returning.

use std::time::{Duration, Instant};

use kuroobi::engine::{Engine, EngineConfig};

mod common;
use common::game_at;

const LIMIT: Duration = Duration::from_millis(300);

const MIDGAME_LIMIT: Duration = Duration::from_millis(2500);

const STOP_AFTER: Duration = Duration::from_millis(300);

#[test]
#[ignore = "requires real files in weights/ (not in git)"]
fn midgame_search_stops_promptly() {
    let cfg = EngineConfig {
        depth: 40,
        solve_empties: 8, // shallow so it cannot escape into a solve
        threads: 8,
        ..Default::default()
    };
    let mut engine = Engine::new(cfg).expect("engine init");
    let board = game_at(44);
    let stop = engine.stop_handle();

    std::thread::spawn(move || {
        std::thread::sleep(STOP_AFTER);
        stop.stop();
    });
    let t0 = Instant::now();
    engine.eval_position(&board, 40);
    let took = t0.elapsed();
    let after_stop = took.saturating_sub(STOP_AFTER);
    assert!(took >= STOP_AFTER, "the search ended before the stop");
    println!("midgame: {after_stop:?} after stop");
    assert!(
        after_stop < MIDGAME_LIMIT,
        "midgame took {after_stop:?} after stop"
    );
}

#[test]
#[ignore = "requires real files in weights/ (not in git)"]
fn endgame_solve_stops_promptly() {
    let cfg = EngineConfig {
        depth: 12,
        solve_empties: 30, // puts 30 empties into the (long) solve
        threads: 8,
        ..Default::default()
    };
    let mut engine = Engine::new(cfg).expect("engine init");
    let board = game_at(30);
    let stop = engine.stop_handle();

    std::thread::spawn(move || {
        std::thread::sleep(STOP_AFTER);
        stop.stop();
    });
    let t0 = Instant::now();
    let mv = engine.eval_position(&board, 12);
    let took = t0.elapsed();
    let after_stop = took.saturating_sub(STOP_AFTER);
    println!("solve: {after_stop:?} after stop");
    assert!(after_stop < LIMIT, "solve took {after_stop:?} after stop");
    assert!(
        mv.cut && !mv.exact,
        "a stopped solve is no exact value: {mv:?}"
    );
}
