//! Engine session layer shared by the GUI, CLI and protocol frontends.

use std::path::PathBuf;

use crate::book::{Book, BookCandidate};
use crate::clock::ClockSearch;
use crate::midgame::{NnueSearch, SharedTt, StopHandle};
use crate::nnue::Nnue;
use crate::order::OrderEval;
use crate::pattern::KUROOBI_PATTERNS_UNTIED;
use crate::solver::{final_score, EndSolverMode, EndSolverResult, Solver};
use crate::{Board, Position};

/// A search value as discs for the screen, clamped to the board.
pub fn stone_scale(v: f32) -> f32 {
    let v = if v.abs() >= 999.0 { v / 1000.0 } else { v };
    if v.is_finite() {
        v.clamp(-64.0, 64.0)
    } else {
        NON_FINITE_VALUES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        0.0
    }
}

pub static NON_FINITE_VALUES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

const BACKUP_DEPTH: u32 = 60;

const BACKUP_SHARE: f32 = 0.05;

/// From here on the search reads the game out, so the book is not used. Learned entries hold
/// game results, not solves: at 20 empties or fewer, 103 of 1844 entries' best move lost 854 discs.
const BOOK_MIN_EMPTIES: u8 = 28;
/// ProbCut confidences (sigmas) for the 1st..4th empties above a level's solve, solved selectively instead
/// of searched: gendata's schedule (at depth 16 on 21-24 empties, mean error against exact solves 1.31 -> 0.69
/// discs at no more time). Levels at depth 14-22 measured the same way found the empties just above their solve
/// faster and closer this way too.
const SELECTIVE_T: [f32; 4] = [1.1, 0.8, 0.6, 0.4];
/// Below this depth the search beats the selective solve's fixed few milliseconds at every empties.
const SELECTIVE_MIN_DEPTH: u32 = 14;

/// The book's random pick narrows in a straight line from the full tolerance at the start to
/// none at this many empties (move 30): variety belongs to the opening, not the midgame.
const BOOK_VARIETY_ENDS: u8 = 30;

fn book_tolerance_at(tolerance: f32, empties: u8) -> f32 {
    let left = empties.saturating_sub(BOOK_VARIETY_ENDS) as f32;
    tolerance * left / (60 - BOOK_VARIETY_ENDS) as f32
}

#[derive(Clone, Debug)]
pub struct EngineConfig {
    pub depth: u32,
    pub solve_empties: u8,
    pub threads: usize,
    pub mpc: bool,
    pub midgame_hash_bits: u32,
    pub solver_hash_bits: u32,
    pub endgame: PathBuf,
    pub eval: PathBuf,
    pub book: PathBuf,
    pub use_book: bool,
    pub book_tolerance: f32,
}

impl EngineConfig {
    /// The megabytes of transposition tables a game searches with: on a clock, the clock
    /// search's table and the solver's; at a level, the midgame search's and the solver's.
    pub fn table_mb(&self, on_clock: bool) -> f64 {
        let mid = if on_clock {
            crate::clock::table_bytes(self.midgame_hash_bits)
        } else {
            SharedTt::bytes(self.midgame_hash_bits)
        };
        (mid + crate::solver::table_bytes(self.solver_hash_bits)) as f64 / (1u64 << 20) as f64
    }
}

impl Default for EngineConfig {
    fn default() -> Self {
        EngineConfig {
            depth: 12,
            solve_empties: 18,
            threads: 4,
            mpc: true,
            midgame_hash_bits: 22,
            solver_hash_bits: 22,
            endgame: PathBuf::from("weights/endgame.bin"),
            eval: PathBuf::from("weights/eval.bin"),
            book: PathBuf::from("weights/book.txt"),
            use_book: true,
            book_tolerance: 1.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MoveEval {
    pub pos: Option<Position>,
    pub value: f32,
    pub exact: bool,
    pub from_book: bool,
    pub learned: bool,
    pub depth: u32,
    pub cut: bool,
    /// The ProbCut confidence the move was searched at, in sigmas; `None` for the midgame's default.
    pub mpc_t: Option<f32>,
    /// The time a clock move was given; `None` off the clock.
    pub budget: Option<std::time::Duration>,
}

#[derive(Debug, Default)]
pub struct Progress {
    pub kind: std::sync::atomic::AtomicU8,
    pub depth: std::sync::atomic::AtomicU32,
    pub best: std::sync::atomic::AtomicU32,
    pub milli: std::sync::atomic::AtomicI32,
}

impl Progress {
    pub const IDLE: u8 = 0;
    pub const THINK: u8 = 1;
    pub const SOLVE: u8 = 3;

    pub fn set_kind(&self, kind: u8) {
        self.kind.store(kind, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn clear(&self) {
        self.kind
            .store(Self::IDLE, std::sync::atomic::Ordering::Relaxed);
        self.depth.store(0, std::sync::atomic::Ordering::Relaxed);
        self.best.store(64, std::sync::atomic::Ordering::Relaxed);
        self.milli
            .store(i32::MIN, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn reached(&self, depth: u32, best: Option<Position>, value: f32) {
        use std::sync::atomic::Ordering::Relaxed;
        self.depth.store(depth, Relaxed);
        self.best
            .store(best.map(|p| p.index() as u32).unwrap_or(64), Relaxed);
        if value.is_finite() {
            self.milli.store((value * 1000.0) as i32, Relaxed);
        }
    }

    pub fn snapshot(&self) -> (u8, u32, Option<u32>, Option<f32>) {
        use std::sync::atomic::Ordering::Relaxed;
        let b = self.best.load(Relaxed);
        let m = self.milli.load(Relaxed);
        (
            self.kind.load(Relaxed),
            self.depth.load(Relaxed),
            (b < 64).then_some(b),
            (m != i32::MIN).then(|| m as f32 / 1000.0),
        )
    }
}

pub struct Engine {
    order: std::sync::Arc<OrderEval>,
    search: NnueSearch,
    /// Built on the first move played on a clock.
    clock: Option<ClockSearch>,
    nnue: std::sync::Arc<Nnue>,
    solver: Solver,
    config: EngineConfig,
    stop: StopHandle,
    book: Option<std::sync::Arc<Book>>,
    book_rand: u64,
    learned: std::sync::Arc<Book>,
    /// The `learn::learned_gen` the learned book was read at.
    learned_gen: u64,
    book_base: Option<std::sync::Arc<Book>>,
    /// Of the file `book_base` was read from; `None` once [`Engine::set_book`] replaced it.
    book_base_key: Option<FilesKey>,
    learn_path: std::path::PathBuf,
    /// The learned file is there but could not be read: never written over.
    learned_unread: bool,
    /// Nodes outside the midgame search: the solver's and the clock search's.
    other_nodes: u64,
    progress: std::sync::Arc<Progress>,
}

#[derive(Clone)]
pub struct EngineAssets {
    order: std::sync::Arc<OrderEval>,
    nnue: std::sync::Arc<Nnue>,
}

/// The files something was read from: one replaced in place reads anew.
type FilesKey = Vec<(std::path::PathBuf, Option<(std::time::SystemTime, u64)>)>;

fn files_key(paths: &[&std::path::Path]) -> FilesKey {
    paths
        .iter()
        .map(|p| {
            let stamp = std::fs::metadata(p)
                .ok()
                .map(|m| (m.modified().unwrap_or(std::time::UNIX_EPOCH), m.len()));
            (p.to_path_buf(), stamp)
        })
        .collect()
}

/// Assets alive in this process by the files they came from, so engines on the same weights share
/// one copy (the network is over a gigabyte); held weakly, so the last engine dropped frees it.
static SHARED_ASSETS: std::sync::Mutex<Vec<HeldAssets>> = std::sync::Mutex::new(Vec::new());

type HeldAssets = (FilesKey, std::sync::Weak<OrderEval>, std::sync::Weak<Nnue>);

impl EngineAssets {
    /// As [`Self::load`], but the copy another engine of this process already holds when it was
    /// read from the same files.
    pub fn shared(config: &EngineConfig) -> Result<EngineAssets, String> {
        let key = files_key(&[&config.eval, &config.endgame]);
        // Held through a load, so engines started together read the files once.
        let mut held = SHARED_ASSETS.lock().unwrap_or_else(|e| e.into_inner());
        held.retain(|(_, o, n)| o.strong_count() > 0 && n.strong_count() > 0);
        if let Some((o, n)) = held
            .iter()
            .find(|(k, _, _)| *k == key)
            .and_then(|(_, o, n)| Some((o.upgrade()?, n.upgrade()?)))
        {
            return Ok(EngineAssets { order: o, nnue: n });
        }
        let a = EngineAssets::load(config)?;
        held.push((
            key,
            std::sync::Arc::downgrade(&a.order),
            std::sync::Arc::downgrade(&a.nnue),
        ));
        Ok(a)
    }

    pub fn load(config: &EngineConfig) -> Result<EngineAssets, String> {
        let eval = || -> Result<std::sync::Arc<Nnue>, String> {
            let mut nn = Nnue::open(KUROOBI_PATTERNS_UNTIED, &config.eval)
                .map_err(|e| format!("eval {}: {e}", config.eval.display()))?;
            nn.quantize();
            Ok(std::sync::Arc::new(nn))
        };
        #[cfg(feature = "nnue-order")]
        let (nnue, order) = {
            let nnue = eval()?;
            (nnue.clone(), OrderEval::new(nnue))
        };
        #[cfg(not(feature = "nnue-order"))]
        let (nnue, order) = {
            let path = &config.endgame;
            let endgame = || {
                crate::endnet::EndNet::load(path)
                    .map_err(|e| format!("endgame {}: {e}", path.display()))
            };
            #[cfg(not(target_arch = "wasm32"))]
            let (nnue, net) = std::thread::scope(|s| {
                let net = s.spawn(endgame);
                (eval(), net.join().expect("the endgame network's load"))
            });
            #[cfg(target_arch = "wasm32")]
            let (nnue, net) = (eval(), endgame());
            let nnue = nnue?;
            (
                nnue.clone(),
                OrderEval::new(std::sync::Arc::new(net?), nnue),
            )
        };
        Ok(EngineAssets {
            order: std::sync::Arc::new(order),
            nnue,
        })
    }

    /// Assets from a network already in memory, for a build that orders the solve with it (the web's).
    #[cfg(feature = "nnue-order")]
    pub fn from_nnue(nnue: std::sync::Arc<Nnue>) -> EngineAssets {
        EngineAssets {
            order: std::sync::Arc::new(OrderEval::new(nnue.clone())),
            nnue,
        }
    }

    /// Assets that order the solve's last plies with the order network and the rest with `nnue` (the web's).
    #[cfg(feature = "order-nnue")]
    pub fn from_nnue_and_order(
        nnue: std::sync::Arc<Nnue>,
        order: std::sync::Arc<crate::nnue::OrderNnue>,
    ) -> EngineAssets {
        EngineAssets {
            order: std::sync::Arc::new(OrderEval::with_order_nnue(nnue.clone(), order)),
            nnue,
        }
    }
}

/// The ProbCut confidence a level solves `empties` at selectively; `None` where it solves exactly or searches.
fn selective_t(c: &EngineConfig, empties: u8) -> Option<f32> {
    if c.depth < SELECTIVE_MIN_DEPTH || empties <= c.solve_empties {
        return None;
    }
    SELECTIVE_T
        .get(usize::from(empties - c.solve_empties - 1))
        .copied()
}

/// The first depth of the candidates' deepening, from `from_depth` up: each move's search ends at the parity the game's
/// search (clock.rs) ends at, so the values do not swing between odd and even depths from pass to pass.
pub fn first_hint_depth(board: &Board, from_depth: u32) -> u32 {
    let discs = 64 - u32::from(board.empty_count());
    let depth = from_depth.max(1);
    if (depth + discs).is_multiple_of(2) {
        depth + 1
    } else {
        depth
    }
}

/// The next depth of the candidates' deepening, two plies on as the game's search goes, and the solve (`full`, the
/// empties after a move) once that is within five more.
pub fn next_hint_depth(depth: u32, full: u32) -> u32 {
    if depth + 2 < full.saturating_sub(5) {
        depth + 2
    } else {
        full.max(depth + 1)
    }
}

/// `None`, said on stderr, when the file is there but cannot be read.
fn read_book(path: &std::path::Path) -> Option<Book> {
    Book::load_or_new(path)
        .inspect_err(|e| eprintln!("book not used: {e}"))
        .ok()
}

/// Books alive in this process by the files they came from, held weakly: a copy per engine is 20 MB.
static SHARED_BOOKS: std::sync::Mutex<Vec<(FilesKey, std::sync::Weak<Book>)>> =
    std::sync::Mutex::new(Vec::new());

/// The book another engine already holds for `key`, taken before `make` reads the files, or what `make` gives.
fn shared_book(
    key: FilesKey,
    make: impl FnOnce() -> Option<std::sync::Arc<Book>>,
) -> Option<std::sync::Arc<Book>> {
    // Held through the read, so engines started together read the file once.
    let mut held = SHARED_BOOKS.lock().unwrap_or_else(|e| e.into_inner());
    held.retain(|(_, b)| b.strong_count() > 0);
    if let Some(b) = held
        .iter()
        .find(|(k, _)| *k == key)
        .and_then(|(_, b)| b.upgrade())
    {
        return Some(b);
    }
    let book = make()?;
    held.push((key, std::sync::Arc::downgrade(&book)));
    Some(book)
}

/// With nothing learned the book is the base itself, shared rather than copied: the web's takes 50 MB of a page.
fn merged_book(
    base: &Option<std::sync::Arc<Book>>,
    learned: &Book,
) -> Option<std::sync::Arc<Book>> {
    if learned.is_empty() {
        return base.clone();
    }
    let mut book = base.as_deref().cloned().unwrap_or_default();
    crate::learn::merge_learned(&mut book, learned);
    Some(std::sync::Arc::new(book))
}

/// The learned book in `path`, `None` when it cannot be read, and `base` with it merged in. `base_key` is of the
/// file `base` came from, if it came from one.
fn learned_books(
    path: &std::path::Path,
    base: &Option<std::sync::Arc<Book>>,
    base_key: Option<FilesKey>,
) -> (Option<std::sync::Arc<Book>>, Option<std::sync::Arc<Book>>) {
    let key = files_key(&[path]);
    let learned = shared_book(key.clone(), || read_book(path).map(std::sync::Arc::new));
    let merge = || match &learned {
        Some(l) => merged_book(base, l),
        None => base.clone(),
    };
    let book = match base_key {
        Some(b) => shared_book([b, key].concat(), merge),
        None => merge(),
    };
    (learned, book)
}

impl Engine {
    pub fn new(config: EngineConfig) -> Result<Engine, String> {
        let assets = EngineAssets::shared(&config)?;
        Engine::with_assets(assets, config)
    }

    /// Builds an engine on weights already loaded, so many engines share one copy.
    pub fn with_assets(assets: EngineAssets, config: EngineConfig) -> Result<Engine, String> {
        let (order, nn) = (assets.order, assets.nnue);
        let tt = std::sync::Arc::new(SharedTt::new(config.midgame_hash_bits));
        let progress = std::sync::Arc::new(Progress::default());
        let mut search = NnueSearch::new(nn.clone(), tt.clone());
        let nnue = nn.clone();
        search.set_progress(Some(progress.clone()));
        search.threads = config.threads;
        search.mpc = config.mpc;
        let mut solver = Solver::new(config.solver_hash_bits);
        solver.set_nnue(nn, tt);
        solver.set_threads(config.threads);
        let stop = StopHandle::new();
        search.set_stop(Some(stop.clone()));
        solver.set_stop(Some(stop.clone()));
        let learn_path = config.book.with_file_name("book_learn.txt");
        let base_key = files_key(&[&config.book]);
        let book_base = shared_book(base_key.clone(), || {
            read_book(&config.book).map(std::sync::Arc::new)
        })
        .filter(|b| !b.is_empty());
        let learned_gen = crate::learn::learned_gen();
        let (learned, book) = learned_books(&learn_path, &book_base, Some(base_key.clone()));
        let learned_unread = learned.is_none();
        let learned = learned.unwrap_or_default();
        let book_rand = crate::time::seed();
        Ok(Engine {
            order,
            search,
            clock: None,
            nnue,
            solver,
            config,
            stop,
            book,
            book_base,
            book_base_key: Some(base_key),
            book_rand,
            learned,
            learned_gen,
            learn_path,
            learned_unread,
            other_nodes: 0,
            progress,
        })
    }

    fn watch_deadline(
        &self,
        deadline: Option<crate::time::Instant>,
    ) -> Option<std::sync::Arc<std::sync::atomic::AtomicBool>> {
        Some(crate::midgame::watch_deadline(deadline?, self.stop.clone()))
    }

    fn backup_move(
        &mut self,
        board: &Board,
        deadline: crate::time::Instant,
    ) -> (Option<Position>, f32) {
        let now = crate::time::Instant::now();
        let until = now
            + deadline
                .saturating_duration_since(now)
                .mul_f32(BACKUP_SHARE);
        let (pos, value, _) = self
            .search
            .best_move_deadline(board, BACKUP_DEPTH, Some(until));
        // The backup's own deadline trips the shared stop; left set, it kills the solve at once.
        if crate::time::Instant::now() >= until {
            self.stop.reset();
        }
        (pos, value)
    }

    fn stop_watch_done(
        &mut self,
        watcher: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    ) -> bool {
        let Some(done) = watcher else { return false };
        done.store(true, std::sync::atomic::Ordering::Relaxed);
        let cut = self.stop.is_stopped();
        self.stop.reset();
        cut
    }

    /// The backup move comes back only when the deadline cut the solve.
    fn solve_within(
        &mut self,
        board: &Board,
        deadline: Option<crate::time::Instant>,
        kind: u8,
        solve: impl FnOnce(&mut Solver, &OrderEval) -> EndSolverResult,
    ) -> (EndSolverResult, bool, Option<MoveEval>) {
        let backup = deadline.map(|d| self.backup_move(board, d));
        self.progress.set_kind(kind);
        let watcher = self.watch_deadline(deadline);
        let r = solve(&mut self.solver, &self.order);
        self.other_nodes += r.nodes;
        let cut = self.stop_watch_done(watcher);
        let backup = backup
            .filter(|(p, _)| cut && p.is_some())
            .map(|(pos, value)| MoveEval {
                pos,
                value: stone_scale(value),
                depth: BACKUP_DEPTH,
                cut: true,
                ..Default::default()
            });
        (r, cut, backup)
    }

    pub fn nodes(&self) -> u64 {
        self.search.nodes + self.other_nodes
    }

    pub fn book_size(&self) -> usize {
        self.book.as_ref().map_or(0, |b| b.len())
    }

    pub fn learned_size(&self) -> usize {
        self.learned.len()
    }

    /// Reads the learned book again when this process has rewritten it since; another
    /// process's writes are seen only through [`Engine::reload_learned`].
    pub fn refresh_learned(&mut self) {
        if crate::learn::learned_gen() != self.learned_gen {
            self.reload_learned();
        }
    }

    pub fn reload_learned(&mut self) {
        self.learned_gen = crate::learn::learned_gen();
        let (learned, book) = learned_books(
            &self.learn_path,
            &self.book_base,
            self.book_base_key.clone(),
        );
        self.learned_unread = learned.is_none();
        self.learned = learned.unwrap_or_default();
        self.book = book;
    }

    /// Plays from `book` in place of the file the config names, as a page that downloaded it does.
    pub fn set_book(&mut self, book: Book) {
        self.book_base_key = None;
        self.book_base = Some(book)
            .filter(|b| !b.is_empty())
            .map(std::sync::Arc::new);
        self.book = merged_book(&self.book_base, &self.learned);
    }

    pub fn hint_move(&mut self, board: &Board, pos: Position) {
        let h = crate::zobrist::board_hash(board.player_bb(), board.opponent_bb());
        self.search.tt.seed_move(h, pos.index());
        if let Some(c) = self.clock.as_ref() {
            c.seed_move(board, pos);
        }
    }

    pub fn stop_handle(&self) -> StopHandle {
        self.stop.clone()
    }

    pub fn set_use_book(&mut self, on: bool) {
        self.config.use_book = on;
    }

    pub fn set_book_tolerance(&mut self, discs: f32) {
        self.config.book_tolerance = discs.max(0.0);
    }

    pub fn has_book(&self) -> bool {
        self.book.is_some()
    }

    pub fn book_node(&self, board: &Board) -> Option<(Vec<BookCandidate>, bool)> {
        let moves = self.book.as_ref()?.candidates_detailed(board)?;
        Some((moves, self.learned.has(board)))
    }

    pub fn clear_tables(&mut self) {
        self.search.clear();
        self.solver.clear_tables();
        if let Some(c) = self.clock.as_mut() {
            c.new_game();
        }
    }

    fn tt_best(&self, board: &Board) -> Option<Position> {
        let h = crate::zobrist::board_hash(board.player_bb(), board.opponent_bb());
        self.search
            .tt
            .best_move(h)
            .and_then(|i| Position::from_index(i as u32))
    }

    pub fn book_base_value(&self, board: &Board) -> Option<f32> {
        let hints = self
            .book_base
            .as_ref()
            .filter(|_| self.config.use_book)?
            .candidates(board)?;
        hints
            .iter()
            .map(|(_, v)| *v)
            .fold(f32::NEG_INFINITY, f32::max)
            .into()
    }

    pub fn book_entry(&self, board: &Board) -> Option<(f32, bool, u8)> {
        let book = self.book.as_ref()?;
        let value = book.candidates(board)?.first()?.1;
        let depth = book.get_raw(Book::key(board).0).map_or(0, |e| e.depth);
        let learned = self.learned.get_raw(Book::key(board).0).is_some();
        Some((value, learned, depth))
    }

    pub fn set_levels(&mut self, depth: u32, solve_empties: u8) {
        self.config.depth = depth;
        self.config.solve_empties = solve_empties;
    }

    pub fn set_threads(&mut self, n: usize) {
        let n = n.max(1);
        self.config.threads = n;
        self.search.threads = n;
        self.solver.set_threads(n);
        if let Some(c) = self.clock.as_mut() {
            c.set_threads(n);
        }
    }

    pub fn choose(&mut self, board: &Board) -> MoveEval {
        self.choose_within(board, None)
    }

    pub fn progress(&self) -> std::sync::Arc<Progress> {
        self.progress.clone()
    }

    /// A book move, or `None` after seeding the search with the book's best line.
    fn book_move(&mut self, board: &Board) -> Option<MoveEval> {
        if board.empty_count() <= BOOK_MIN_EMPTIES || !self.config.use_book {
            return None;
        }
        self.refresh_learned();
        let book = self.book.as_ref()?;
        let tolerance = book_tolerance_at(self.config.book_tolerance, board.empty_count());
        let hit = if tolerance > 0.0 {
            self.book_rand = self
                .book_rand
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            book.probe_varied(board, tolerance, self.book_rand >> 11)
        } else {
            book.probe(board)
        };
        if let Some((pos, value, _depth)) = hit {
            let learned = self.learned.get_raw(Book::key(board).0).is_some();
            return Some(MoveEval {
                pos: Some(pos),
                value,
                from_book: true,
                learned,
                ..Default::default()
            });
        }
        if let Some(p) = book
            .candidates(board)
            .and_then(|v| v.first().map(|(p, _)| *p))
        {
            self.hint_move(board, p);
        }
        None
    }

    /// A move on a game clock; `clock` is the time this side has left for the rest of the game.
    pub fn play_clock(&mut self, board: &Board, clock: std::time::Duration) -> MoveEval {
        let mv = self.play_clock_search(board, clock);
        self.avoid_demoted(board, mv)
    }

    /// The learned book's best move in place of `mv` when learning demoted `mv` below it, at any
    /// number of empties: a person who memorised the lost game would otherwise win it again. A
    /// solved move stays: learned values are game results, not solves.
    fn avoid_demoted(&mut self, board: &Board, mv: MoveEval) -> MoveEval {
        if !self.config.use_book {
            return mv;
        }
        let Some(pos) = mv.pos else { return mv };
        if mv.exact {
            return mv;
        }
        self.refresh_learned();
        let Some((best_pos, best)) =
            crate::learn::demoted_replacement(&self.learned, self.book_base.as_deref(), board, pos)
        else {
            return mv;
        };
        MoveEval {
            pos: Some(best_pos),
            value: best,
            from_book: true,
            learned: true,
            budget: mv.budget,
            ..Default::default()
        }
    }

    fn play_clock_search(&mut self, board: &Board, clock: std::time::Duration) -> MoveEval {
        self.stop.reset();
        self.progress.clear();
        self.progress.set_kind(Progress::THINK);
        if let Some(mv) = self.book_move(board) {
            return mv;
        }
        if board.is_game_over() {
            return MoveEval {
                value: final_score(board) as f32,
                exact: true,
                ..Default::default()
            };
        }
        let progress = self.progress.clone();
        let clock_search = self.clock_search();
        let t0 = crate::time::Instant::now();
        let c = clock_search.choose(board, clock, |p| {
            progress.reached(p.depth as u32, Some(p.mv), p.score as f32)
        });
        self.other_nodes += c.nodes;
        let mut out = MoveEval {
            pos: c.mv,
            value: c.score as f32,
            depth: c.depth as u32,
            mpc_t: (c.depth > 0).then(|| c.margin as f32 / 2.0),
            budget: Some(c.deadline.saturating_duration_since(t0)),
            ..Default::default()
        };
        if c.solve && !self.stop.is_stopped() && crate::time::Instant::now() < c.deadline {
            self.progress.set_kind(Progress::SOLVE);
            let watcher = self.watch_deadline(Some(c.deadline));
            let r = self
                .solver
                .solve_with_eval(EndSolverMode::Perfect, board, Some(&*self.order));
            self.other_nodes += r.nodes;
            out.cut = self.stop_watch_done(watcher);
            if !out.cut && r.best_move.is_some() {
                out.pos = r.best_move;
                out.value = r.value as f32;
                out.exact = true;
            }
        }
        self.stop.reset();
        out
    }

    /// The time [`Self::play_clock`] would start its search with on `board`; a book move takes none of it.
    pub fn clock_budget(
        &mut self,
        board: &Board,
        clock: std::time::Duration,
    ) -> std::time::Duration {
        self.clock_search().budget(board, clock)
    }

    /// The clock search, built on the first move played on a clock.
    fn clock_search(&mut self) -> &mut ClockSearch {
        let (nnue, bits, threads, stop) = (
            self.nnue.clone(),
            self.config.midgame_hash_bits,
            self.config.threads,
            self.stop.clone(),
        );
        self.clock
            .get_or_insert_with(|| ClockSearch::new(nnue, bits, threads, Some(stop)))
    }

    /// While the opponent thinks on `board`, searches it on the clock search on a budget of `span`
    /// or until stopped, so our reply finds the table warm. Never clears the stop: one set before
    /// this starts ends it at once. Pondering the solve stretch gained nothing (121.8 vs 122.6
    /// ms a move), and the clock search hands the solve over without starting it here.
    pub fn ponder(&mut self, board: &Board, span: std::time::Duration) {
        if board.is_game_over() || self.stop.is_stopped() {
            return;
        }
        self.other_nodes += self.clock_search().ponder(board, span);
    }

    pub fn choose_within(
        &mut self,
        board: &Board,
        deadline: Option<crate::time::Instant>,
    ) -> MoveEval {
        let mv = self.choose_within_search(board, deadline);
        self.avoid_demoted(board, mv)
    }

    fn choose_within_search(
        &mut self,
        board: &Board,
        deadline: Option<crate::time::Instant>,
    ) -> MoveEval {
        self.stop.reset();
        self.progress.clear();
        self.progress.set_kind(Progress::THINK);
        if let Some(mv) = self.book_move(board) {
            return mv;
        }
        let c = &self.config;
        if board.is_game_over() {
            return MoveEval {
                value: final_score(board) as f32,
                exact: true,
                ..Default::default()
            };
        }
        if let Some(t) = selective_t(c, board.empty_count()) {
            let (r, cut, backup) =
                self.solve_within(board, deadline, Progress::SOLVE, |solver, order| {
                    solver.solve_selective(board, t, order)
                });
            if let Some(backup) = backup {
                return backup;
            }
            MoveEval {
                pos: r.best_move,
                value: stone_scale(r.value as f32),
                depth: board.empty_count() as u32,
                cut,
                mpc_t: Some(t),
                ..Default::default()
            }
        } else if board.empty_count() <= c.solve_empties {
            let (r, cut, backup) =
                self.solve_within(board, deadline, Progress::SOLVE, |solver, order| {
                    solver.solve_with_eval(EndSolverMode::Perfect, board, Some(order))
                });
            if cut {
                if let Some((value, pos)) = self.solver.warm_rung.filter(|(_, p)| p.is_some()) {
                    return MoveEval {
                        pos,
                        value: stone_scale(value as f32),
                        cut: true,
                        ..Default::default()
                    };
                }
            }
            if let Some(backup) = backup {
                return backup;
            }
            MoveEval {
                pos: r.best_move,
                value: stone_scale(r.value as f32),
                exact: !cut,
                ..Default::default()
            }
        } else {
            let (pos, value, reached) = self.search.best_move_deadline(board, c.depth, deadline);
            let cut = self.stop.is_stopped();
            self.stop.reset();
            MoveEval {
                pos,
                value: stone_scale(value),
                depth: reached,
                cut,
                ..Default::default()
            }
        }
    }

    /// A selective endgame solve at ProbCut confidence `t` (in sigmas): a final disc difference, not an exact one.
    pub fn solve_selective(&mut self, board: &Board, t: f32) -> MoveEval {
        self.stop.reset();
        self.progress.clear();
        let (r, cut, _) = self.solve_within(board, None, Progress::SOLVE, |solver, order| {
            solver.solve_selective(board, t, order)
        });
        MoveEval {
            pos: r.best_move,
            value: stone_scale(r.value as f32),
            depth: board.empty_count() as u32,
            cut,
            mpc_t: Some(t),
            ..Default::default()
        }
    }

    /// The line the tables still hold after `first`, `None` for a pass; it ends where an entry was overwritten.
    pub fn principal_variation(
        &self,
        board: &Board,
        first: Position,
        len: usize,
    ) -> Vec<Option<Position>> {
        let mut pv = vec![Some(first)];
        let mut b = *board;
        b.make_move_bits(first);
        while pv.len() < len {
            if b.movable() == 0 {
                b.pass();
                if b.movable() == 0 {
                    break;
                }
                pv.push(None);
            }
            let Some(p) = self
                .solver
                .table_move(&b)
                .or_else(|| self.clock.as_ref()?.table_move(&b))
                .or_else(|| self.tt_best(&b))
                .filter(|p| b.movable() >> p.index() & 1 == 1)
            else {
                break;
            };
            b.make_move_bits(p);
            pv.push(Some(p));
        }
        pv
    }

    pub fn learn_start(
        &self,
        start: Option<&str>,
        kifu: &str,
        learn_depth: u32,
    ) -> Result<crate::learn::BackupJob, String> {
        crate::learn::BackupJob::new(start, kifu, learn_depth.min(u8::MAX as u32) as u8)
    }

    pub fn learn_step(
        &mut self,
        job: &mut crate::learn::BackupJob,
        learn_depth: u32,
    ) -> Result<Option<crate::learn::BackupOutcome>, String> {
        use crate::learn::JobStep;
        self.stop.reset();
        let mut base = self
            .book
            .take()
            .map(|b| std::sync::Arc::try_unwrap(b).unwrap_or_else(|a| (*a).clone()))
            .unwrap_or_default();
        let mut learned = std::sync::Arc::unwrap_or_clone(std::mem::take(&mut self.learned));
        let done = match job.next(&mut learned, &mut base) {
            JobStep::Search(b) => {
                let saved_solve = self.config.solve_empties;
                self.config.solve_empties = saved_solve.min(20);
                let v = self.eval_position_inner(&b, learn_depth);
                self.config.solve_empties = saved_solve;
                job.feed(v.value);
                None
            }
            JobStep::Done(out) => Some(out),
        };
        let save = if done.is_some() {
            self.save_learned(&learned)
        } else {
            Ok(())
        };
        if done.is_some() && save.is_ok() {
            self.learned_gen = crate::learn::learned_written();
        }
        self.book = (!base.is_empty()).then(|| std::sync::Arc::new(base));
        self.learned = std::sync::Arc::new(learned);
        save?;
        Ok(done)
    }

    fn save_learned(&self, learned: &Book) -> Result<(), String> {
        let path = self.learn_path.display();
        if self.learned_unread {
            return Err(format!(
                "learned book {path} could not be read; not overwriting it"
            ));
        }
        learned
            .save(&self.learn_path)
            .map_err(|e| format!("saving learned book {path}: {e}"))
    }

    pub fn undo_learn(
        &mut self,
        start: Option<&str>,
        kifu: &str,
        changes: &[crate::learn::BackupChange],
    ) -> Result<usize, String> {
        let learned = std::sync::Arc::make_mut(&mut self.learned);
        let n = crate::learn::undo_backup(learned, start, kifu, changes)?;
        self.save_learned(&self.learned)?;
        self.learned_gen = crate::learn::learned_written();
        self.book = merged_book(&self.book_base, &self.learned);
        Ok(n)
    }

    pub fn eval_position(&mut self, board: &Board, depth: u32) -> MoveEval {
        self.stop.reset();
        self.eval_position_inner(board, depth)
    }

    fn eval_position_inner(&mut self, board: &Board, depth: u32) -> MoveEval {
        if board.is_game_over() {
            return MoveEval {
                value: final_score(board) as f32,
                exact: true,
                ..Default::default()
            };
        }
        if let Some(t) = selective_t(&self.config, board.empty_count()) {
            let r = self.solver.solve_selective(board, t, &self.order);
            return MoveEval {
                pos: r.best_move,
                value: stone_scale(r.value as f32),
                depth: board.empty_count() as u32,
                mpc_t: Some(t),
                ..Default::default()
            };
        }
        if board.empty_count() <= self.config.solve_empties {
            let r = self
                .solver
                .solve_with_eval(EndSolverMode::Perfect, board, Some(&*self.order));
            MoveEval {
                pos: r.best_move,
                value: stone_scale(r.value as f32),
                exact: true,
                ..Default::default()
            }
        } else {
            let (pos, value, reached) = self.search.best_move_deadline(board, depth, None);
            MoveEval {
                pos,
                value: stone_scale(value),
                depth: reached,
                ..Default::default()
            }
        }
    }

    pub fn analyze_deepening(
        &mut self,
        board: &Board,
        from_depth: u32,
        mut on_pass: impl FnMut(u32, &[(Position, MoveEval)], u64) -> bool,
    ) {
        let base_nodes = self.nodes();
        self.stop.reset();
        let full = u32::from(board.empty_count()).saturating_sub(1);
        let mut depth = first_hint_depth(board, from_depth);
        loop {
            let mut out: Vec<(Position, MoveEval)> = Vec::new();
            let mut all_exact = true;
            for pos in board.movable_iter() {
                if self.stop.is_stopped() {
                    self.search.clear();
                    return;
                }
                let mut child = *board;
                child.make_move_bits(pos);
                let ev = if child.is_game_over() {
                    MoveEval {
                        pos: Some(pos),
                        value: -(final_score(&child) as f32),
                        exact: true,
                        ..Default::default()
                    }
                } else if u32::from(child.empty_count()) <= depth {
                    let r = self.solver.solve_with_eval(
                        EndSolverMode::Perfect,
                        &child,
                        Some(&*self.order),
                    );
                    self.other_nodes += r.nodes;
                    MoveEval {
                        pos: Some(pos),
                        value: stone_scale(-(r.value as f32)),
                        exact: true,
                        ..Default::default()
                    }
                } else {
                    all_exact = false;
                    self.search.clear();
                    let (_, v, reached) = self.search.best_move_deadline(&child, depth, None);
                    MoveEval {
                        pos: Some(pos),
                        value: stone_scale(-v),
                        depth: reached + 1, // child at d = d+1 plies from the parent
                        ..Default::default()
                    }
                };
                out.push((pos, ev));
            }
            out.sort_by(|a, b| b.1.value.total_cmp(&a.1.value));
            let go_on = on_pass(depth, &out, self.nodes() - base_nodes);
            if !go_on || all_exact || depth >= 60 {
                break;
            }
            depth = next_hint_depth(depth, full);
        }
        self.search.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engines_on_the_same_book_files_share_one_copy() {
        let dir = std::env::temp_dir().join(format!("kuroobi-books-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (base_file, learned_file) = (dir.join("book.txt"), dir.join("book_learn.txt"));
        let entry = |depth| crate::book::Entry {
            depth,
            complete: true,
            ..Default::default()
        };
        let mut base = Book::new();
        base.insert_raw((1, 2), entry(10));
        base.save(&base_file).unwrap();
        let open = || {
            let key = files_key(&[&base_file]);
            let base = shared_book(key.clone(), || read_book(&base_file).map(Into::into));
            let (_, merged) = learned_books(&learned_file, &base, Some(key));
            (base.unwrap(), merged.unwrap())
        };
        let alone = open();
        assert!(
            std::sync::Arc::ptr_eq(&alone.0, &alone.1),
            "nothing learned"
        );

        let mut learned = Book::new();
        learned.insert_raw((3, 4), entry(20));
        learned.save(&learned_file).unwrap();
        let (a, b) = (open(), open());
        assert!(std::sync::Arc::ptr_eq(&a.0, &alone.0) && std::sync::Arc::ptr_eq(&a.1, &b.1));
        assert_eq!((a.0.len(), a.1.len()), (1, 2));

        learned.insert_raw((5, 6), entry(20));
        learned.save(&learned_file).unwrap();
        assert_eq!(open().1.len(), 3, "a rewritten file is read anew");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_candidates_deepen_two_plies_at_the_game_searchs_parity_then_solve() {
        // The opening: 4 discs, so each move's search ends one ply short of an even root depth, as clock.rs's 6.
        let b = Board::new();
        assert_eq!(first_hint_depth(&b, 1), 1);
        assert_eq!(first_hint_depth(&b, 2), 3);
        let full = u32::from(b.empty_count()) - 1;
        let mut d = first_hint_depth(&b, 1);
        let mut seen = vec![d];
        while d < full {
            d = next_hint_depth(d, full);
            seen.push(d);
        }
        assert_eq!(seen.iter().filter(|&&d| d < full).count(), 27);
        assert!(seen.windows(2).all(|w| w[1] == w[0] + 2 || w[1] == full));
        assert_eq!(seen[seen.len() - 2], 53);
    }

    #[test]
    fn a_level_solves_selectively_just_above_its_solve() {
        let c = |depth, solve_empties| EngineConfig {
            depth,
            solve_empties,
            ..EngineConfig::default()
        };
        assert_eq!(selective_t(&c(16, 20), 20), None);
        assert_eq!(selective_t(&c(16, 20), 21), Some(1.1));
        assert_eq!(selective_t(&c(16, 20), 24), Some(0.4));
        assert_eq!(selective_t(&c(16, 20), 25), None);
        assert_eq!(selective_t(&c(12, 16), 17), None);
    }

    #[test]
    fn book_variety_narrows_to_none_at_move_30() {
        assert_eq!(book_tolerance_at(1.0, 60), 1.0);
        assert!((book_tolerance_at(1.0, 45) - 0.5).abs() < 1e-6);
        assert!((book_tolerance_at(2.0, 45) - 1.0).abs() < 1e-6);
        assert_eq!(book_tolerance_at(1.0, 30), 0.0);
        assert_eq!(book_tolerance_at(1.0, 29), 0.0);
    }

    #[test]
    fn table_megabytes_count_the_tables_a_game_searches_with() {
        let cfg = EngineConfig {
            midgame_hash_bits: 26,
            solver_hash_bits: 26,
            ..Default::default()
        };
        assert_eq!(cfg.table_mb(true), 1024.0 + 2048.0);
        assert_eq!(cfg.table_mb(false), 2048.0 + 2048.0);
    }

    #[test]
    #[ignore = "requires weights/"]
    fn the_principal_variation_is_a_legal_line_from_the_move() {
        let mut engine = Engine::new(EngineConfig {
            use_book: false,
            ..Default::default()
        })
        .expect("engine");
        engine.set_levels(12, 0);
        let board = Board::new();
        let mv = engine.choose_within(&board, None);
        let pv = engine.principal_variation(&board, mv.pos.unwrap(), 8);
        assert_eq!(pv[0], mv.pos);
        assert!(pv.len() >= 4, "{pv:?}");
        let mut b = board;
        for p in pv.into_iter().flatten() {
            if b.movable() == 0 {
                b.pass();
            }
            assert!(b.movable() & p.to_bit() != 0);
            b.make_move_bits(p);
        }
    }

    #[test]
    #[ignore = "requires weights/"]
    fn a_clock_move_is_legal_and_the_end_is_solved_exactly() {
        let mut engine = Engine::new(EngineConfig {
            use_book: false,
            ..Default::default()
        })
        .expect("engine");
        let t0 = crate::time::Instant::now();
        let mv = engine.play_clock(&Board::new(), std::time::Duration::from_secs(60));
        assert!(Board::new().movable() & mv.pos.unwrap().to_bit() != 0);
        assert!(t0.elapsed() < std::time::Duration::from_secs(10));

        let board = Board::from_string(
            "OOOOOOOOXOOXXX--XXOOXOO-XOXOOO--XOOOOX--XOOXOO--XOOOOO--XXXX---- O",
        )
        .unwrap();
        let end = engine.play_clock(&board, std::time::Duration::from_secs(60));
        let mut solver = Solver::new(20);
        let exact = solver.solve(EndSolverMode::Perfect, &board);
        assert!(end.exact);
        assert_eq!(end.value, exact.value as f32);
    }

    #[test]
    #[ignore = "requires weights/"]
    fn dropping_an_engine_frees_the_network() {
        let config = EngineConfig::default();
        let assets = EngineAssets::load(&config).expect("assets");
        let net = assets.nnue.clone();
        let engine = Engine::with_assets(assets, config).expect("engine");
        assert!(
            std::sync::Arc::strong_count(&net) > 1,
            "the engine should hold the network it was given"
        );
        drop(engine);
        assert_eq!(
            std::sync::Arc::strong_count(&net),
            1,
            "dropping the engine must leave no handle behind"
        );
    }

    #[test]
    #[ignore = "requires weights/"]
    fn building_on_loaded_assets_reads_no_files() {
        let assets = EngineAssets::load(&EngineConfig::default()).expect("assets");
        let config = EngineConfig {
            endgame: PathBuf::from("/nonexistent/endgame.bin"),
            eval: PathBuf::from("/nonexistent/eval.bin"),
            ..Default::default()
        };
        Engine::with_assets(assets, config).expect("built without touching disk");
    }
}
