//! Kuroobi for web's engine as plain functions the page calls; `kuroobi_ai.js` wraps them.
//!
//! Numbers only cross the boundary: the page copies the model into memory from [`alloc`],
//! names squares 0..=63 as the engine does, and reads results back one getter at a time.
//! One engine lives per instance, on the thread that loaded the model; built for
//! wasm32-wasip1-threads it searches on `threads` threads the page lends it as workers. It is the
//! app's [`Engine`]: a level, a clock, the book and the study's values are read exactly as there.

use std::cell::RefCell;
use std::sync::Arc;
use std::time::Duration;

use kuroobi::board::Board;
use kuroobi::book::Book;
use kuroobi::color::Color;
use kuroobi::engine::{Engine, EngineAssets, EngineConfig, MoveEval};
use kuroobi::nnue::Nnue;
use kuroobi::pattern::{KUROOBI_PATTERNS, KUROOBI_PATTERNS_UNTIED};

/// 32 MB each; with the model's integer tables an instance stays near 250 MB.
const MIDGAME_TABLE_BITS: u32 = 20;
const SOLVER_TABLE_BITS: u32 = 20;

struct Ai {
    engine: Engine,
    board: Board,
    last: MoveEval,
    nodes: u64,
    analysis: Vec<(i32, f32)>,
}

thread_local! {
    static AI: RefCell<Option<Ai>> = const { RefCell::new(None) };
}

fn with_ai<T>(missing: T, f: impl FnOnce(&mut Ai) -> T) -> T {
    AI.with(|ai| ai.borrow_mut().as_mut().map_or(missing, f))
}

impl Ai {
    /// Runs one search and keeps what it found and the positions it took.
    fn run(&mut self, search: impl FnOnce(&mut Engine, &Board) -> MoveEval) -> MoveEval {
        let before = self.engine.nodes();
        self.last = search(&mut self.engine, &self.board);
        self.nodes = self.engine.nodes() - before;
        self.last
    }
}

fn square(mv: &MoveEval) -> i32 {
    mv.pos.map_or(-1, |p| p.index() as i32)
}

/// Room for `len` bytes the page fills, such as the model; give it back with [`dealloc`].
#[no_mangle]
pub extern "C" fn alloc(len: usize) -> *mut u8 {
    Box::into_raw(vec![0u8; len].into_boxed_slice()).cast()
}

/// # Safety
/// `ptr` and `len` must be what one call of [`alloc`] gave and took.
#[no_mangle]
pub unsafe extern "C" fn dealloc(ptr: *mut u8, len: usize) {
    drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len)));
}

/// Reads the web model (`eval.bin`) and the order network (`endgame.bin`, both `nnue_to_web`'s output;
/// `order_len` 0 orders the whole solve with the model) and makes the engine ready to search on
/// `threads` threads (1 without wasm threads); 0 when it worked.
///
/// # Safety
/// `ptr` must point at `len` readable bytes, and `order_ptr` at `order_len`.
#[no_mangle]
pub unsafe extern "C" fn load_model(
    ptr: *const u8,
    len: usize,
    order_ptr: *const u8,
    order_len: usize,
    threads: u32,
) -> i32 {
    let Ok(nn) = Nnue::read_web(
        KUROOBI_PATTERNS_UNTIED,
        &mut std::slice::from_raw_parts(ptr, len),
    ) else {
        return 1;
    };
    let config = EngineConfig {
        threads: threads.max(1) as usize,
        midgame_hash_bits: MIDGAME_TABLE_BITS,
        solver_hash_bits: SOLVER_TABLE_BITS,
        ..EngineConfig::default()
    };
    let nn = Arc::new(nn);
    let assets = if order_len == 0 {
        EngineAssets::from_nnue(nn)
    } else {
        let mut order = std::slice::from_raw_parts(order_ptr, order_len);
        let Ok(order) = kuroobi::nnue::OrderNnue::read_web(KUROOBI_PATTERNS, &mut order) else {
            return 1;
        };
        EngineAssets::from_nnue_and_order(nn, Arc::new(order))
    };
    let Ok(engine) = Engine::with_assets(assets, config) else {
        return 1;
    };
    let ai = Ai {
        engine,
        board: Board::new(),
        last: MoveEval::default(),
        nodes: 0,
        analysis: Vec::new(),
    };
    AI.with(|slot| *slot.borrow_mut() = Some(ai));
    0
}

/// Reads the web's packed book (`book.bin`, `book_to_web`'s output); 0 when it worked. Until then nothing is played
/// or valued from a book.
///
/// # Safety
/// `ptr` must point at `len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn load_book(ptr: *const u8, len: usize) -> i32 {
    let Ok(book) = Book::read_web(std::slice::from_raw_parts(ptr, len)) else {
        return 1;
    };
    with_ai(1, |ai| {
        ai.engine.set_book(book);
        0
    })
}

/// Whether moves are played from the book (1, as at the start) or always searched (0).
#[no_mangle]
pub extern "C" fn set_use_book(on: u32) {
    with_ai((), |ai| ai.engine.set_use_book(on != 0));
}

/// How far below the best a book move may be and still be picked at random: `discs` at the start, narrowing to
/// none at move 30.
#[no_mangle]
pub extern "C" fn set_book_tolerance(discs: f32) {
    with_ai((), |ai| ai.engine.set_book_tolerance(discs));
}

/// Forgets what earlier games left in the tables.
#[no_mangle]
pub extern "C" fn new_game() {
    with_ai((), |ai| ai.engine.clear_tables());
}

/// The position to think about: the two sides' discs as bits (square `n` is bit `n`) and who moves.
#[no_mangle]
pub extern "C" fn set_position(black: u64, white: u64, black_to_move: u32) {
    with_ai((), |ai| {
        ai.board = Board {
            black,
            white,
            player: if black_to_move != 0 {
                Color::Black
            } else {
                Color::White
            },
            empty_count: 64 - (black | white).count_ones() as u8,
        };
    });
}

/// The move to play with `clock_ms` left on the mover's clock, as a square; -1 when there is none to play.
#[no_mangle]
pub extern "C" fn choose(clock_ms: u32) -> i32 {
    with_ai(-1, |ai| {
        square(&ai.run(|e, b| e.play_clock(b, Duration::from_millis(clock_ms.into()))))
    })
}

/// The time [`choose`] would start its search with at `clock_ms`, in milliseconds; read before it, so a page
/// can show it while the move is being chosen.
#[no_mangle]
pub extern "C" fn clock_budget_ms(clock_ms: u32) -> f64 {
    with_ai(0.0, |ai| {
        let board = ai.board;
        ai.engine
            .clock_budget(&board, Duration::from_millis(clock_ms.into()))
            .as_secs_f64()
            * 1000.0
    })
}

/// The move at a fixed strength, as the app's levels play: a `depth`-deep search, the exact solve
/// once `solve_empties` or fewer squares are left, or just above that at the deeper levels a selective one. -1 when there is none to play.
#[no_mangle]
pub extern "C" fn choose_level(depth: u32, solve_empties: u32) -> i32 {
    with_ai(-1, |ai| {
        ai.engine.set_levels(depth, solve_empties.min(64) as u8);
        square(&ai.run(|e, b| e.choose(b)))
    })
}

/// For study's graph, as the app values a position: from the book while it has the position, solved once `solve_empties` or fewer squares are left,
/// selectively just above that at the deeper levels, else a `depth`-deep search. In discs for the mover; read [`last_exact`], [`last_depth`] and [`last_book`] after it.
#[no_mangle]
pub extern "C" fn evaluate(depth: u32, solve_empties: u32) -> f32 {
    with_ai(0.0, |ai| {
        ai.engine.set_levels(depth, solve_empties.min(64) as u8);
        ai.run(|e, b| match e.book_base_value(b) {
            Some(value) => MoveEval {
                value,
                from_book: true,
                ..Default::default()
            },
            None => e.eval_position(b, depth.max(1)),
        })
        .value
    })
}

/// For study: every legal move valued at `depth` (one more when the game's search ends at the other parity),
/// solved outright when no deeper than that.
/// Returns how many moves were valued; read them with [`analysis_move`] and [`analysis_score`], best first,
/// and the positions it took with [`last_nodes`].
#[no_mangle]
pub extern "C" fn analyze(depth: u32) -> u32 {
    with_ai(0, |ai| {
        let mut out = Vec::new();
        let board = ai.board;
        let before = ai.engine.nodes();
        ai.engine
            .analyze_deepening(&board, depth.max(1), |_, moves, _| {
                out = moves
                    .iter()
                    .map(|(p, m)| (p.index() as i32, m.value))
                    .collect();
                false
            });
        ai.nodes = ai.engine.nodes() - before;
        ai.analysis = out;
        ai.analysis.len() as u32
    })
}

/// For the board's evals, as the app's book has them: the moves the book holds for the position and their values, best
/// first, read as [`analyze`]'s are; 0 when the book does not have the position.
#[no_mangle]
pub extern "C" fn book_moves() -> u32 {
    with_ai(0, |ai| {
        let board = ai.board;
        ai.analysis = ai
            .engine
            .book_node(&board)
            .map(|(moves, _)| {
                moves
                    .iter()
                    .map(|(p, v, _)| (p.index() as i32, *v))
                    .collect()
            })
            .unwrap_or_default();
        ai.analysis.len() as u32
    })
}

/// Asks the thinking to end; it is seen at the next check of the stop.
#[no_mangle]
pub extern "C" fn stop() {
    with_ai((), |ai| ai.engine.stop_handle().stop());
}

/// The address of the flag [`stop`] sets. On shared memory the page sets it directly: the worker running a search
/// reads no messages until the search returns.
#[no_mangle]
pub extern "C" fn stop_flag() -> usize {
    with_ai(0, |ai| ai.engine.stop_handle().flag_ptr() as usize)
}

/// The value of the last search in discs for the mover.
#[no_mangle]
pub extern "C" fn last_score() -> f32 {
    with_ai(0.0, |ai| ai.last.value)
}

/// How deep the last search reached; 0 when it was a solve.
#[no_mangle]
pub extern "C" fn last_depth() -> i32 {
    with_ai(0, |ai| {
        if ai.last.exact {
            0
        } else {
            ai.last.depth as i32
        }
    })
}

/// The time the last [`choose`] was given, in milliseconds; 0 after any other search.
#[no_mangle]
pub extern "C" fn last_budget_ms() -> f64 {
    with_ai(0.0, |ai| {
        ai.last.budget.map_or(0.0, |b| b.as_secs_f64() * 1000.0)
    })
}

/// The positions the last search took, the solve included; a float, as JS reads it.
#[no_mangle]
pub extern "C" fn last_nodes() -> f64 {
    with_ai(0.0, |ai| ai.nodes as f64)
}

/// 1 when the last search solved the position exactly.
#[no_mangle]
pub extern "C" fn last_exact() -> u32 {
    with_ai(0, |ai| u32::from(ai.last.exact))
}

/// 1 when the last move or value came from the book.
#[no_mangle]
pub extern "C" fn last_book() -> u32 {
    with_ai(0, |ai| u32::from(ai.last.from_book))
}

/// The ProbCut confidence (in sigmas) of the last search when it was a selective endgame solve, else 0.
#[no_mangle]
pub extern "C" fn last_selective() -> f32 {
    with_ai(0.0, |ai| {
        let solved_to_end = ai.last.depth >= u32::from(ai.board.empty_count());
        match ai.last.mpc_t {
            Some(t) if !ai.last.exact && solved_to_end => t,
            _ => 0.0,
        }
    })
}

/// The `i`th move of the last [`analyze`] or [`book_moves`] as a square, -1 past the end.
#[no_mangle]
pub extern "C" fn analysis_move(i: u32) -> i32 {
    with_ai(-1, |ai| ai.analysis.get(i as usize).map_or(-1, |m| m.0))
}

/// The value of the `i`th move of the last [`analyze`] or [`book_moves`] in discs for the mover.
#[no_mangle]
pub extern "C" fn analysis_score(i: u32) -> f32 {
    with_ai(0.0, |ai| ai.analysis.get(i as usize).map_or(0.0, |m| m.1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_happens_before_a_model_is_loaded() {
        AI.with(|slot| *slot.borrow_mut() = None);
        assert_eq!(choose(1000), -1);
        assert_eq!(analyze(4), 0);
        assert_eq!(
            unsafe { load_model([0u8; 4].as_ptr(), 4, std::ptr::null(), 0, 1) },
            1
        );
    }
}
