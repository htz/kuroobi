//! Runs the engine as the app does, for the profile its handed-out build is optimized with: games at
//! fixed levels and on a clock, live analysis, evaluations along a game and solves of 10 to 30 empties.
//! Built beside the app from the same dependency graph, so the profile's names are the app's.
//!   usage: kuroobi-pgo <weights dir> <obf file>
use kuroobi::engine::{Engine, EngineConfig};
use kuroobi::{Board, Color};
use std::time::{Duration, Instant};

fn main() {
    let mut args = std::env::args().skip(1);
    let (Some(weights), Some(obf)) = (args.next(), args.next()) else {
        eprintln!("usage: kuroobi-pgo <weights dir> <obf file>");
        std::process::exit(2);
    };
    let weights = std::path::PathBuf::from(weights);
    let problems: Vec<Board> = std::fs::read_to_string(&obf)
        .unwrap_or_else(|e| fail(&format!("{obf}: {e}")))
        .lines()
        .filter_map(|l| Board::from_string(l.get(..66)?).ok())
        .collect();
    let mut engine = Engine::new(EngineConfig {
        eval: weights.join("eval.zst"),
        endgame: weights.join("endgame.zst"),
        threads: std::thread::available_parallelism().map_or(1, |n| n.get()),
        use_book: false,
        ..Default::default()
    })
    .unwrap_or_else(|e| fail(&e));

    let t0 = Instant::now();
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    for (game, (depth, solve)) in [(10, 18), (12, 20), (14, 22), (16, 22)]
        .iter()
        .cycle()
        .take(8)
        .enumerate()
    {
        engine.clear_tables();
        engine.set_levels(*depth, *solve);
        let line = play(&mut engine, opening(&mut seed), None);
        if game % 2 == 0 {
            for board in line.iter().step_by(4) {
                engine.eval_position(board, 14);
            }
        }
    }
    report("levels", t0);

    let t0 = Instant::now();
    for _ in 0..3 {
        engine.clear_tables();
        play(
            &mut engine,
            opening(&mut seed),
            Some(Duration::from_secs(20)),
        );
    }
    report("clock", t0);

    let t0 = Instant::now();
    for _ in 0..6 {
        let board = opening_at(&mut seed, 24);
        let start = Instant::now();
        engine.analyze_deepening(&board, 1, |depth, _, _| {
            depth < 16 && start.elapsed() < Duration::from_secs(4)
        });
    }
    report("analysis", t0);

    let t0 = Instant::now();
    engine.set_levels(60, 30);
    for board in problems
        .iter()
        .filter(|b| b.empty_count() <= 24 || b.empty_count() % 4 == 0)
    {
        engine.clear_tables();
        engine.choose(board);
    }
    report("solve", t0);
}

/// Plays a game out from `board`, on a clock of `clock` a side when given; returns the boards it passed.
fn play(engine: &mut Engine, mut board: Board, clock: Option<Duration>) -> Vec<Board> {
    let mut left = [clock.unwrap_or_default(); 2];
    let mut line = vec![board];
    while !board.is_game_over() {
        if board.movable() == 0 {
            board.pass();
            continue;
        }
        let side = usize::from(board.player() == Color::White);
        let t = Instant::now();
        let mv = match clock {
            Some(_) => engine.play_clock(&board, left[side]),
            None => engine.choose(&board),
        };
        left[side] = left[side].saturating_sub(t.elapsed());
        let Some(pos) = mv.pos else {
            fail("no move on a board with moves")
        };
        board.make_move_bits(pos);
        line.push(board);
    }
    line
}

/// A board 8 random moves into a game.
fn opening(seed: &mut u64) -> Board {
    opening_at(seed, 52)
}

/// A board after random moves down to `empties` empties.
fn opening_at(seed: &mut u64, empties: u8) -> Board {
    loop {
        let mut board = Board::new();
        while board.empty_count() > empties && !board.is_game_over() {
            if board.movable() == 0 {
                board.pass();
                continue;
            }
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            let moves: Vec<_> = board.movable_iter().collect();
            board.make_move_bits(moves[(*seed % moves.len() as u64) as usize]);
        }
        if !board.is_game_over() {
            return board;
        }
    }
}

fn report(part: &str, t0: Instant) {
    println!("{part}: {:.0} s", t0.elapsed().as_secs_f64());
}

fn fail(msg: &str) -> ! {
    eprintln!("{msg}");
    std::process::exit(1)
}
