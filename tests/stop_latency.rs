//! Wall time from raising the stop handle to the search returning.

use std::time::{Duration, Instant};

use kuroobi::engine::{Engine, EngineConfig};

mod common;
use common::game_at;

const LIMIT: Duration = Duration::from_millis(300);

const MIDGAME_LIMIT: Duration = Duration::from_millis(2500);

#[test]
#[ignore = "requires real files in weights/ (not in git)"]
fn midgame_search_stops_promptly() {
    let cfg = EngineConfig {
        depth: 24,
        solve_empties: 8, // shallow so it cannot escape into a solve
        threads: 8,
        ..Default::default()
    };
    let mut engine = Engine::new(cfg).expect("engine init");
    let board = game_at(30);
    let stop = engine.stop_handle();

    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_secs(2));
        stop.stop();
    });
    let t0 = Instant::now();
    engine.eval_position(&board, 24);
    let took = t0.elapsed();
    let after_stop = took.saturating_sub(Duration::from_secs(2));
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
        solve_empties: 30, // puts 26 empties into the (long) solve
        threads: 8,
        ..Default::default()
    };
    let mut engine = Engine::new(cfg).expect("engine init");
    let board = game_at(26);
    let stop = engine.stop_handle();

    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_secs(2));
        stop.stop();
    });
    let t0 = Instant::now();
    engine.eval_position(&board, 12);
    let took = t0.elapsed();
    let after_stop = took.saturating_sub(Duration::from_secs(2));
    println!("solve: {after_stop:?} after stop");
    assert!(after_stop < LIMIT, "solve took {after_stop:?} after stop");
}
