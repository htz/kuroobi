//! The search: on a clock, one alpha-beta search from the first move to the solve; or to a fixed depth.
//! On a clock, iterative deepening by two plies up to the full depth, then the same full-depth search again
//! with ever wider ProbCut margins until only the exact solve is left. Integer disc scores,
//! siblings shared among threads, and a time rule from the clock alone.

use crate::time::Instant;
use std::sync::atomic::Ordering::{Relaxed, SeqCst};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use crate::bitboard;
use crate::fan::{AbortChain, FanList, HasKids, Kids};
use crate::nnue::{MpcSigma, MpcTable, Nnue};
use crate::pattern_index::PatternIndices;
use crate::solver::final_score_bb;
use crate::stop::StopHandle;
use crate::zobrist;
use crate::{Board, Position};

const MIN: i32 = -127;
const MAX: i32 = 127;
const NO_MOVE: u8 = 64;
/// ProbCut probe depth for each search depth (-1: no probe); none from depth 35 up.
pub const PROBE_DEPTH: [i8; 35] = [
    -1, -1, 0, 1, 2, 1, 2, 3, 4, 3, 4, 3, 4, 5, 4, 5, 4, 5, 6, 7, 8, 9, 10, 9, 10, 9, 10, 9, 10, 9,
    10, 9, 10, 9, 10,
];
/// ProbCut margins in half-sigmas, widened one step per full-depth pass; after the last, the solve.
const MARGINS: [i32; 5] = [3, 4, 5, 6, 8];
/// The margin of a search without ProbCut: its entries serve every other search, and none of theirs serve it.
const NO_PROBCUT: i32 = u8::MAX as i32;
/// On the measured table's sigma, for the error probes add inside probes. Drift from the search without
/// ProbCut at depth 17, 25 empties: 0.78 discs at 1.0, 0.66 here, 0.40 at 1.33 for 1.6x the time.
const TABLE_SPREAD: f32 = 1.17;
/// Past this many discs on the board the rest is searched exactly.
const EXACT_DISCS: i32 = 60;
/// Nodes this deep share their siblings after the first, or all of them where every one should fail low.
/// ProbCut probes never share: splitting them made 8 threads search 5-10x one thread's nodes in full-depth passes.
const SPLIT_ALWAYS: i32 = 9;
/// From here up to `SPLIT_ALWAYS` only while a thread has no work; 16 threads, depth 23: 1.22 -> 1.03 s.
const SPLIT_MIN: i32 = 7;
/// From here up only while an awake thread looks for work: waking one costs more than these nodes.
const SPLIT_MIN_WANTED: i32 = 5;
/// Looks for an open node before an idle thread sleeps, some 0.2 ms in all: nodes open every few
/// microseconds and waking a thread costs more than that; with the split depth, 8 threads 8% faster.
const IDLE_LOOKS: u32 = 1000;
const HISTORY_DECAY: i32 = 8;
/// From this depth the opponent's mobility orders the moves, history only breaking ties;
/// band at depth 24, 1 thread: 6.1 -> 5.3 s from depth 3. From 2 instead, 107 positions at depth 20: 5% fewer nodes.
const MOBILITY_ORDER_DEPTH: i32 = 2;
/// From this depth the kid's evaluation joins the key, in mobility units per disc: 5.3 -> 5.0 s.
const EVAL_ORDER_DEPTH: i32 = 10;
const EVAL_ORDER_WEIGHT: f32 = 3.0;
/// One mobility unit of the key; a corner's static bonus is worth one.
const MOBILITY_UNIT: i32 = 1_000_000;
const CORNERS: u64 = 0x8100_0000_0000_0081;
/// From this depth a kid whose table entry already fails high cuts before any search:
/// band at depth 24, 4 runs, 4.95-5.02 -> 4.83-4.97 s, values unchanged.
const ETC_DEPTH: i32 = 6;
const STATIC_BONUS: [i32; 64] = {
    let mut t = [0i32; 64];
    let mut i = 0;
    while i < 64 {
        let (f, r) = (i % 8, i / 8);
        let corner = (f == 0 || f == 7) && (r == 0 || r == 7);
        let near = (f <= 1 || f >= 6) && (r <= 1 || r >= 6);
        t[i] = if corner {
            1_000_000
        } else if near {
            -100_000
        } else {
            0
        };
        i += 1;
    }
    t
};

/// Kept back from the clock for move transmission.
const CLOCK_MARGIN: Duration = Duration::from_secs(2);
const MIN_REMAINING: Duration = Duration::from_millis(200);
/// Budget per move: `BUDGET_SHARE * remaining / max(MOVES_LEFT_FLOOR, PACE_DISCS - discs)`.
const BUDGET_SHARE: f64 = 1.8;
const PACE_DISCS: f64 = 37.0;
const MOVES_LEFT_FLOOR: f64 = 4.8;
const MIN_BUDGET_SECS: f64 = 0.02;
/// The first move searched in a game has an empty table and gets this much more.
const FIRST_MOVE_EXTRA: f64 = 1.2;
const FIRST_MOVE_EXTRA_DISCS: i32 = 40;
/// Past this share of the budget no new pass starts unless the best move just changed.
const SETTLED_SHARE: f64 = 0.5;
/// A move is played at once when every other move fails low at its score minus this many discs.
const SEP_THRESHOLD: i32 = 5;
const SEP_MIN_DEPTH: i32 = 20;
/// Passes in a row that must keep the best move before the separation test runs.
const SEP_STABLE_PASSES: u32 = 2;
/// A move within this many discs of the best makes the position hard, once per move from this many empties.
const EXT_CLOSE: i32 = 1;
const EXT_MIN_EMPTIES: i32 = 38;
/// A hard position adds this many average move shares to its budget, up to half the clock.
const EXT_SHARE: f64 = 1.8;
const EXT_MAX_SHARE_OF_CLOCK: f64 = 0.5;

/// A [`Choice::margin`] in sigmas; `None` for a search without ProbCut.
pub fn margin_sigmas(margin: i32) -> Option<f32> {
    (margin != NO_PROBCUT).then_some(margin as f32 / 2.0)
}

/// The bytes the clock search's table takes at `bits`.
pub fn table_bytes(bits: u32) -> usize {
    (1usize << bits.max(1)) * std::mem::size_of::<(AtomicU64, AtomicU64)>()
}

/// Two-way buckets of (key ^ data, data), so a torn write fails the key check.
struct Table {
    slots: crate::zeroed::ZeroedTable<(AtomicU64, AtomicU64)>,
    mask: usize,
    generation: AtomicU64,
    /// Something was written since the last clear; a table never written needs no clearing,
    /// and clearing it would make the OS map every page of it.
    used: AtomicBool,
}

#[derive(Clone, Copy)]
struct Entry {
    lower: i32,
    upper: i32,
    mv: u8,
    depth: u8,
    margin: u8,
    generation: u8,
}

impl Entry {
    fn pack(self) -> u64 {
        (self.lower as i8 as u8 as u64)
            | (self.upper as i8 as u8 as u64) << 8
            | (self.mv as u64) << 16
            | (self.depth as u64) << 24
            | (self.margin as u64) << 32
            | (self.generation as u64) << 40
            | 1 << 48
    }

    fn unpack(d: u64) -> Entry {
        Entry {
            lower: d as u8 as i8 as i32,
            upper: (d >> 8) as u8 as i8 as i32,
            mv: (d >> 16) as u8,
            depth: (d >> 24) as u8,
            margin: (d >> 32) as u8,
            generation: (d >> 40) as u8,
        }
    }

    /// `new` searched as deep as `self`: both bounds hold, unless they cross and `new` wins.
    /// Band at depth 24: 6.4% fewer nodes, values unchanged.
    fn merged(self, new: Entry) -> Entry {
        let (lower, upper) = (self.lower.max(new.lower), self.upper.min(new.upper));
        if lower > upper {
            return new;
        }
        let mv = if new.mv < NO_MOVE { new.mv } else { self.mv };
        Entry {
            lower,
            upper,
            mv,
            ..new
        }
    }

    /// Replaces `old` for the same position or a same-generation slot.
    fn beats(&self, old: &Entry) -> bool {
        self.depth >= old.depth || self.margin > old.margin
    }
}

impl Table {
    fn new(bits: u32) -> Table {
        let slots = crate::zeroed::ZeroedTable::new(1usize << bits.max(1));
        Table {
            mask: slots.len() - 2,
            slots,
            generation: AtomicU64::new(0),
            used: AtomicBool::new(false),
        }
    }

    fn mark_used(&self) {
        if !self.used.load(Relaxed) {
            self.used.store(true, Relaxed);
        }
    }

    fn clear(&self, threads: usize) {
        if !self.used.swap(false, Relaxed) {
            return;
        }
        let wipe = |slots: &[(AtomicU64, AtomicU64)]| {
            for s in slots {
                s.0.store(0, Relaxed);
                s.1.store(0, Relaxed);
            }
        };
        if threads <= 1 {
            return wipe(&self.slots);
        }
        std::thread::scope(|scope| {
            for slots in self.slots.chunks(self.slots.len().div_ceil(threads)) {
                scope.spawn(move || wipe(slots));
            }
        });
    }

    fn bucket(&self, h: u64) -> &[(AtomicU64, AtomicU64)] {
        let i = (h as usize) & self.mask;
        &self.slots[i..i + 2]
    }

    #[inline]
    fn prefetch(&self, h: u64) {
        crate::prefetch::l2(self.slots.as_ptr().wrapping_add((h as usize) & self.mask));
    }

    fn get(&self, h: u64) -> Option<Entry> {
        self.bucket(h).iter().find_map(|s| {
            let (k, d) = (s.0.load(Relaxed), s.1.load(Relaxed));
            (d != 0 && k ^ d == h).then(|| Entry::unpack(d))
        })
    }

    fn put(&self, h: u64, e: Entry) {
        let e = Entry {
            generation: self.generation.load(Relaxed) as u8,
            ..e
        };
        let write_entry = |s: &(AtomicU64, AtomicU64), e: Entry| {
            let p = e.pack();
            s.1.store(p, Relaxed);
            s.0.store(h ^ p, Relaxed);
        };
        let write = |s: &(AtomicU64, AtomicU64)| write_entry(s, e);
        let bucket = self.bucket(h);
        for s in bucket {
            let (k, d) = (s.0.load(Relaxed), s.1.load(Relaxed));
            if d != 0 && k ^ d == h {
                let old = Entry::unpack(d);
                if old.depth == e.depth && old.margin == e.margin {
                    write_entry(s, old.merged(e));
                } else if e.beats(&old) {
                    write_entry(s, e);
                }
                return;
            }
        }
        for s in bucket {
            let d = s.1.load(Relaxed);
            let old = Entry::unpack(d);
            if d == 0 || old.generation != e.generation || e.beats(&old) {
                write(s);
                return;
            }
        }
    }
}

/// Aligned to keep what every node reads off the cache line of the `Arc`'s counts.
#[repr(align(128))]
struct Shared {
    nn: Arc<Nnue>,
    table: Arc<Table>,
    /// Without a measured table or sigma the model searches without ProbCut.
    sigma: Option<MpcSigma>,
    /// Supersedes `sigma` where the weights carry it.
    table_mpc: Option<MpcTable>,
    /// Set at the deadline or by `stop`: everything unwinds and the pass is dropped.
    timeout: AtomicBool,
    deadline_ns: AtomicU64,
    epoch: Instant,
    stop: Option<StopHandle>,
}

impl Shared {
    fn new(nn: Arc<Nnue>, table: Arc<Table>, stop: Option<StopHandle>) -> Shared {
        Shared {
            sigma: nn.mpc_sigma(),
            table_mpc: nn.mpc_table().cloned(),
            nn,
            table,
            timeout: AtomicBool::new(false),
            deadline_ns: AtomicU64::new(u64::MAX),
            epoch: Instant::now(),
            stop,
        }
    }

    /// A new search until `deadline`, if there is one.
    fn begin(&self, deadline: Option<Instant>) {
        self.table.generation.fetch_add(1, Relaxed);
        self.table.mark_used();
        self.timeout.store(false, Relaxed);
        self.set_deadline(deadline);
    }

    fn set_deadline(&self, deadline: Option<Instant>) {
        let ns = deadline.map_or(u64::MAX, |d| {
            d.saturating_duration_since(self.epoch).as_nanos() as u64
        });
        self.deadline_ns.store(ns, Relaxed);
    }
}

/// The clock left to spend on `b` and the moves it is spread over.
fn pace(b: &Board, clock: Duration) -> (Duration, f64) {
    let discs = 64 - b.empty_count() as i32;
    (
        clock.saturating_sub(CLOCK_MARGIN).max(MIN_REMAINING),
        (PACE_DISCS - discs as f64).max(MOVES_LEFT_FLOOR),
    )
}

const KID_ABORTED: i32 = i32::MIN;

#[inline(always)]
fn kid_board(b: &Board, sq: u8) -> (Board, u64) {
    let mut nb = *b;
    let flipped = nb.make_move_bits(Position(sq));
    (nb, flipped)
}

/// Takes the smallest of the first `n` keys out; its move. Whole vectors, the empty keys included:
/// a branch per key made the game search 5% slower.
#[inline(always)]
fn pick(keys: &mut [i64; 32], n: usize) -> u8 {
    let mut low = [i64::MAX; 8];
    for eight in keys.as_chunks::<8>().0.iter().take(n.div_ceil(8)) {
        for (l, &k) in low.iter_mut().zip(eight) {
            *l = k.min(*l);
        }
    }
    let k = low.into_iter().fold(i64::MAX, i64::min);
    keys[(k >> 8) as usize & 31] = i64::MAX;
    k as u8
}

/// One node's unsearched siblings, open to every idle thread.
struct Fan {
    kids: Kids,
    moves: Vec<u8>,
    sh: Arc<Shared>,
    board: Board,
    acc: PatternIndices,
    alpha: i32,
    /// On a PV node a fail high is re-searched, not a cut, so the others go on.
    pv: bool,
    margin: i32,
    history: [[i32; 64]; 2],
    kid_all: bool,
}

impl HasKids for Fan {
    fn kids(&self) -> &Kids {
        &self.kids
    }
}

impl Fan {
    fn result(&self, k: usize) -> Option<i32> {
        self.kids.result(k).map(|b| b as i32)
    }

    fn search_kid(&self, w: &mut Worker, k: usize) {
        let search = |stop: AbortChain| {
            let pos = Position(self.moves[k]);
            let mut nb = self.board;
            let flipped = nb.make_move_bits(pos);
            let mut child = self.acc;
            w.sh.nn
                .ix_apply(&mut child, pos, flipped, self.board.player());
            let saved = w.stop.replace(stop);
            w.expect_all = self.kid_all;
            let r = w.search(
                &nb,
                &child,
                self.kids.depth() as i32,
                -self.alpha - 1,
                -self.alpha,
                false,
            );
            w.stop = saved;
            r.map_or(KID_ABORTED, |(v, _)| -v) as u32
        };
        let cuts = |bits: u32| bits as i32 > self.alpha && !self.pv;
        self.kids.run(k, search, cuts);
    }

    /// A helper searching this fan's kids, starting from the owner's history.
    fn worker<'a>(&'a self, pool: Option<Arc<Pool>>) -> Worker<'a> {
        Worker {
            sh: &self.sh,
            nodes: 0,
            history: self.history,
            margin: self.margin,
            root_mask: 0,
            root_depth: -1,
            stop: None,
            pool,
            expect_all: false,
            probe: false,
        }
    }

    fn help(&self, pool: &Arc<Pool>) {
        let mut w = self.worker(Some(pool.clone()));
        self.kids.search_free(|k| self.search_kid(&mut w, k));
        self.kids.nodes.fetch_add(w.nodes, Relaxed);
    }

    /// Searched alone: helpers joining the copy's splits wasted their time (depth 22: 4 threads 1.108 -> 1.062 s, 8 threads 0.771 -> 0.696 s).
    fn take_over(&self) -> bool {
        let Some(k) = self.kids.take_over() else {
            return false;
        };
        let mut w = self.worker(None);
        self.search_kid(&mut w, k);
        self.kids.nodes.fetch_add(w.nodes, Relaxed);
        true
    }
}

struct Pool {
    /// What every fan's searches share; the pool outlives them all.
    sh: Arc<Shared>,
    fans: FanList<Fan>,
    m: Mutex<()>,
    cv: Condvar,
    idle: AtomicUsize,
    shutdown: AtomicBool,
}

impl Pool {
    fn start(workers: usize, sh: &Arc<Shared>) -> Arc<Pool> {
        let p = Arc::new(Pool {
            sh: sh.clone(),
            fans: FanList::new(),
            m: Mutex::new(()),
            cv: Condvar::new(),
            idle: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
        });
        for _ in 0..workers {
            let q = p.clone();
            std::thread::spawn(move || q.worker_loop());
        }
        p
    }

    fn open_fan(&self, f: &Arc<Fan>) {
        self.fans.add(f);
        if f.kids.depth() as i32 + 1 >= SPLIT_MIN && self.idle.load(SeqCst) > 0 {
            let _g = self.m.lock().unwrap();
            self.cv.notify_all();
        }
    }

    fn help(self: &Arc<Self>, under: Option<&AbortChain>) -> bool {
        self.fans.help(under, |f| f.help(self))
    }

    fn close_fan(self: &Arc<Self>, f: &Arc<Fan>) {
        self.fans
            .close(f, |under| self.help(Some(under)), || f.take_over());
    }

    fn worker_loop(self: Arc<Self>) {
        while !self.shutdown.load(Relaxed) {
            let seen = self.fans.added();
            if self.help(None) {
                continue;
            }
            let news = || self.fans.added() != seen || self.shutdown.load(Relaxed);
            if self.fans.look(IDLE_LOOKS, news) {
                continue;
            }
            let g = self.m.lock().unwrap();
            self.idle.fetch_add(1, SeqCst);
            if !news() {
                drop(self.cv.wait(g).unwrap());
            }
            self.idle.fetch_sub(1, SeqCst);
        }
    }

    fn stop_all(&self) {
        self.shutdown.store(true, Relaxed);
        let _g = self.m.lock().unwrap();
        self.cv.notify_all();
    }
}

struct Worker<'a> {
    sh: &'a Shared,
    /// The kid this worker searches for a fan, when it does.
    stop: Option<AbortChain>,
    pool: Option<Arc<Pool>>,
    /// The next search's node is expected to fail low on every move; taken at entry.
    expect_all: bool,
    nodes: u64,
    history: [[i32; 64]; 2],
    margin: i32,
    /// Moves searched at the root (all when 0); a narrowed root is not stored, its bound is not the position's.
    root_mask: u64,
    root_depth: i32,
    /// Inside a ProbCut probe's search.
    probe: bool,
}

impl Worker<'_> {
    #[inline]
    fn aborted(&mut self) -> bool {
        if self.sh.timeout.load(Relaxed) {
            return true;
        }
        if self.stop.as_ref().is_some_and(|s| s.stopped()) {
            return true;
        }
        self.late()
    }

    /// The clock and the caller's stop, looked at every 1024 nodes.
    #[inline]
    fn late(&mut self) -> bool {
        if self.nodes & 1023 == 0 {
            let late =
                self.sh.epoch.elapsed().as_nanos() as u64 > self.sh.deadline_ns.load(Relaxed);
            if late || self.sh.stop.as_ref().is_some_and(|s| s.is_stopped()) {
                self.sh.timeout.store(true, Relaxed);
                return true;
            }
        }
        false
    }

    fn eval(&self, b: &Board, acc: &PatternIndices) -> i32 {
        (self.sh.nn.eval_from_indices(acc, b).round() as i32).clamp(-64, 64)
    }

    fn exact(&mut self, p: u64, o: u64, mut alpha: i32, beta: i32, passed: bool) -> i32 {
        let moves = bitboard::mobility(p, o, !(p | o));
        if moves == 0 {
            if passed {
                return final_score_bb(p, o);
            }
            return -self.exact(o, p, -beta, -alpha, true);
        }
        let mut best = MIN;
        let mut m = moves;
        while m != 0 {
            let bit = m.isolate_lowest_one();
            m &= m - 1;
            let f = bitboard::flippable(p, o, bit);
            self.nodes += 1;
            let v = -self.exact(o ^ f, p | f | bit, -beta, -alpha, false);
            if v > best {
                best = v;
                if v > alpha {
                    alpha = v;
                    if alpha >= beta {
                        break;
                    }
                }
            }
        }
        best
    }

    /// Ordering keys for `list`, smallest first, each with its move in the low byte; ties keep the list's order.
    #[inline]
    fn rank(&self, b: &Board, acc: &PatternIndices, list: &[u8], depth: i32, keys: &mut [i64; 32]) {
        let history = &self.history[b.player() as usize & 1];
        for (i, (&m, out)) in list.iter().zip(keys).enumerate() {
            let sq = m as usize & 63;
            let mut key = -(history[sq] + STATIC_BONUS[sq]);
            if depth >= MOBILITY_ORDER_DEPTH {
                key += self.reply_key(b, acc, m, depth);
            }
            *out = (key as i64) << 16 | (i << 8) as i64 | m as i64;
        }
    }

    /// The part of a move's key that needs the position after it.
    fn reply_key(&self, b: &Board, acc: &PatternIndices, m: u8, depth: i32) -> i32 {
        let (nb, flipped) = kid_board(b, m);
        let legal = nb.movable();
        let mobility = (legal.count_ones() + (legal & CORNERS).count_ones()) as i32;
        let mut key = mobility * MOBILITY_UNIT;
        if depth >= EVAL_ORDER_DEPTH {
            let mut child = *acc;
            self.sh
                .nn
                .ix_apply(&mut child, Position(m), flipped, b.player());
            let v = self.sh.nn.eval_from_indices(&child, &nb);
            key += (v * (EVAL_ORDER_WEIGHT * MOBILITY_UNIT as f32)) as i32;
        }
        key
    }

    /// (score, best move), `None` once the search was stopped.
    fn search(
        &mut self,
        b: &Board,
        acc: &PatternIndices,
        depth: i32,
        mut alpha: i32,
        mut beta: i32,
        pv: bool,
    ) -> Option<(i32, u8)> {
        self.nodes += 1;
        let all_node = std::mem::take(&mut self.expect_all);
        if self.aborted() {
            return None;
        }
        let empties = b.empty_count() as i32;
        if 64 - empties > EXACT_DISCS {
            let v = self.exact(b.player_bb(), b.opponent_bb(), alpha, beta, false);
            return Some((v, NO_MOVE));
        }
        let mut moves = b.movable();
        if moves == 0 {
            let mut nb = *b;
            nb.pass();
            if nb.movable() == 0 {
                return Some((final_score_bb(b.player_bb(), b.opponent_bb()), NO_MOVE));
            }
            self.expect_all = !all_node;
            let (v, _) = self.search(&nb, acc, depth, -beta, -alpha, pv)?;
            return Some((-v, NO_MOVE));
        }
        if depth <= 0 {
            return Some((self.eval(b, acc), NO_MOVE));
        }

        // Each move takes a ply off the depth, so only the root is searched at the root depth.
        let narrowed = self.root_mask != 0 && depth == self.root_depth;
        if narrowed {
            moves &= self.root_mask;
        }
        let h = zobrist::board_hash(b.player_bb(), b.opponent_bb());
        let mut tt_move = NO_MOVE;
        let mut tt_depth = -1;
        if let Some(e) = self.sh.table.get(h) {
            tt_move = e.mv;
            tt_depth = e.depth as i32;
            if tt_depth >= depth && e.margin as i32 >= self.margin {
                if e.upper < beta {
                    beta = e.upper;
                    if beta <= alpha {
                        return Some((beta, tt_move));
                    }
                }
                // A lower bound never raises alpha on the PV: the move must be searched to be played.
                if !pv && e.lower > alpha {
                    alpha = e.lower;
                    if alpha >= beta {
                        return Some((alpha, tt_move));
                    }
                }
            }
        }

        let probe = PROBE_DEPTH
            .get(depth as usize)
            .filter(|&&d| d >= 0 && !pv && self.margin != NO_PROBCUT);
        let fit = probe.and_then(|&d1| match (&self.sh.table_mpc, self.sh.sigma) {
            (Some(t), _) => {
                let (mu, sigma) = t.value(empties as u32, depth as u32);
                Some((d1, (mu, sigma * TABLE_SPREAD)))
            }
            (None, Some(s)) => Some((d1, (0.0, s.value(empties as u32, depth as u32, d1 as u32)))),
            (None, None) => None,
        });
        if let Some((d1, (mu, sigma))) = fit {
            let mu = mu.round() as i32;
            let s = ((sigma * self.margin as f32) / 2.0).round().max(1.0) as i32;
            let (lo, hi) = ((alpha - s - mu).max(MIN), (beta + s - mu).min(MAX));
            self.expect_all = all_node;
            let outer = std::mem::replace(&mut self.probe, true);
            let r = self.search(b, acc, d1 as i32, lo, hi, false);
            self.probe = outer;
            let (v, mv) = r?;
            if v >= hi && hi < MAX {
                return Some((beta, mv));
            }
            if v <= lo && lo > MIN {
                return Some((alpha, mv));
            }
            if mv < NO_MOVE && (tt_move >= NO_MOVE || d1 as i32 >= tt_depth) {
                tt_move = mv;
            }
        }

        let mut list = [0u8; 32];
        let mut n = 0usize;
        let mut m = moves;
        while m != 0 {
            list[n] = m.trailing_zeros() as u8;
            m &= m - 1;
            n += 1;
        }
        if !pv && depth >= ETC_DEPTH {
            for &sq in &list[..n] {
                let (nb, _) = kid_board(b, sq);
                let kid = zobrist::board_hash(nb.player_bb(), nb.opponent_bb());
                if let Some(e) = self.sh.table.get(kid) {
                    if e.depth as i32 >= depth - 1
                        && e.margin as i32 >= self.margin
                        && -e.upper >= beta
                    {
                        self.store(h, alpha, beta, -e.upper, sq, depth);
                        return Some((-e.upper, sq));
                    }
                }
            }
        }
        // From `ranked` on the moves go by key, each picked as it is needed.
        let mut ranked = n;
        if tt_move < NO_MOVE && moves >> tt_move & 1 == 1 {
            let i = list[..n].iter().position(|&x| x == tt_move).unwrap();
            list.swap(0, i);
            if n > 3 {
                ranked = 1;
            }
        } else if n > 2 {
            ranked = 0;
        }
        let mut keys = [i64::MAX; 32];

        let mover = b.player();
        let side = mover as usize & 1;
        let alpha0 = alpha;
        let mut best = MIN;
        let mut best_move = NO_MOVE;
        // The kids are leaves outside the exact zone: their values do not depend on the window.
        let leaf_kids = depth == 1 && 64 - (empties - 1) <= EXACT_DISCS;
        let may_split = self.pool.is_some() && depth >= SPLIT_MIN_WANTED && !self.probe;
        let kid_all = !pv && !all_node;
        let mut next: Option<(u8, Board, u64)> = None;
        let mut j = 0usize;
        while j < n {
            if j == ranked {
                self.rank(b, acc, &list[j..n], depth, &mut keys);
                list[j] = pick(&mut keys, n - ranked);
            }
            if may_split && n - j >= 2 && (j >= 1 || (all_node && !pv)) && self.splits_now(depth) {
                if j >= ranked {
                    keys.sort_unstable();
                    for (m, &k) in list[j + 1..n].iter_mut().zip(&keys) {
                        *m = k as u8;
                    }
                }
                let (rest, tried) = (&list[j..n], &list[..j]);
                return self.split(
                    b, acc, h, rest, tried, depth, alpha, alpha0, beta, pv, best, best_move,
                    kid_all,
                );
            }
            let sq = list[j];
            j += 1;
            if j > ranked && j < n {
                list[j] = pick(&mut keys, n - ranked);
            }
            let v = if leaf_kids {
                self.leaf_child(b, acc, sq, alpha, beta, j == 1)?
            } else {
                let (nb, flipped) = match next.take() {
                    Some((s, nb, f)) if s == sq => (nb, f),
                    _ => kid_board(b, sq),
                };
                // The next kid is made now so that its table entry loads while this one is searched.
                if j < n {
                    let (kb, kf) = kid_board(b, list[j]);
                    self.sh
                        .table
                        .prefetch(zobrist::board_hash(kb.player_bb(), kb.opponent_bb()));
                    next = Some((list[j], kb, kf));
                }
                self.child_made(
                    b,
                    acc,
                    sq,
                    nb,
                    flipped,
                    depth,
                    alpha,
                    beta,
                    pv,
                    j == 1,
                    kid_all,
                )?
            };
            if v > best {
                best = v;
                best_move = sq;
                if v > alpha {
                    alpha = v;
                    if alpha >= beta {
                        return self.cut(
                            h,
                            alpha0,
                            beta,
                            depth,
                            side,
                            sq,
                            &list[..j - 1],
                            best,
                            best_move,
                        );
                    }
                }
            }
        }
        self.store(h, alpha0, beta, best, best_move, depth);
        Some((best, best_move))
    }

    /// Whether a node this deep is worth sharing now.
    fn splits_now(&self, depth: i32) -> bool {
        depth >= SPLIT_ALWAYS
            || self.pool.as_ref().is_some_and(|p| {
                p.fans.wanted() || (depth >= SPLIT_MIN && p.idle.load(Relaxed) > 0)
            })
    }

    /// The siblings not searched yet, searched by every idle thread at once; the node's result.
    #[allow(clippy::too_many_arguments)]
    fn split(
        &mut self,
        b: &Board,
        acc: &PatternIndices,
        h: u64,
        rest: &[u8],
        tried: &[u8],
        depth: i32,
        mut alpha: i32,
        alpha0: i32,
        beta: i32,
        pv: bool,
        mut best: i32,
        mut best_move: u8,
        kid_all: bool,
    ) -> Option<(i32, u8)> {
        let pool = self.pool.clone().unwrap();
        let fan = Arc::new(Fan {
            kids: Kids::new(
                rest.len(),
                (depth - 1) as u32,
                AbortChain::child(self.stop.clone()),
            ),
            moves: rest.to_vec(),
            sh: pool.sh.clone(),
            board: *b,
            acc: *acc,
            alpha,
            pv,
            margin: self.margin,
            history: self.history,
            kid_all,
        });
        pool.open_fan(&fan);
        fan.kids.search_free(|k| fan.search_kid(self, k));
        pool.close_fan(&fan);
        self.nodes += fan.kids.nodes.load(Relaxed);
        if self.sh.timeout.load(Relaxed) || self.stop.as_ref().is_some_and(|s| s.stopped()) {
            return None;
        }
        let side = b.player() as usize & 1;
        let mut high = [0u8; 32];
        let mut nh = 0usize;
        for (k, &sq) in rest.iter().enumerate() {
            let Some(g) = fan.result(k).filter(|&g| g != KID_ABORTED) else {
                continue;
            };
            if g > best {
                best = g;
                best_move = sq;
            }
            if g > alpha {
                if !pv {
                    let before = tried.iter().chain(&rest[..k]);
                    return self.cut(h, alpha0, beta, depth, side, sq, before, g, sq);
                }
                high[nh] = k as u8;
                nh += 1;
            }
        }
        for &k in &high[..nh] {
            let sq = rest[k as usize];
            let v = self.child(b, acc, sq, depth, alpha, beta, pv, false, kid_all)?;
            if v > best {
                best = v;
                best_move = sq;
            }
            if v > alpha {
                alpha = v;
                if alpha >= beta {
                    let before = tried.iter().chain(&rest[..k as usize]);
                    return self.cut(h, alpha0, beta, depth, side, sq, before, best, best_move);
                }
            }
        }
        self.store(h, alpha0, beta, best, best_move, depth);
        Some((best, best_move))
    }

    /// Credits the move that cut, debits the moves searched before it, and stores the node's result.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn cut<'t>(
        &mut self,
        h: u64,
        alpha0: i32,
        beta: i32,
        depth: i32,
        side: usize,
        sq: u8,
        before: impl IntoIterator<Item = &'t u8>,
        score: i32,
        mv: u8,
    ) -> Option<(i32, u8)> {
        self.history[side][sq as usize] += depth;
        for &t in before {
            self.history[side][t as usize] -= depth;
        }
        self.store(h, alpha0, beta, score, mv, depth);
        Some((score, mv))
    }

    /// A leaf's value as `search` at depth 0 gives it, counting the same nodes.
    #[inline]
    fn leaf(&mut self, nb: &Board, acc: &PatternIndices) -> Option<i32> {
        self.nodes += 1;
        if self.late() {
            return None;
        }
        if nb.movable() != 0 {
            return Some(self.eval(nb, acc));
        }
        let mut p = *nb;
        p.pass();
        if p.movable() == 0 {
            return Some(final_score_bb(nb.player_bb(), nb.opponent_bb()));
        }
        self.nodes += 1;
        if self.late() {
            return None;
        }
        Some(-self.eval(&p, acc))
    }

    /// [`Worker::child`] for a leaf kid: the null-window search and its re-search give the same value.
    #[inline]
    fn leaf_child(
        &mut self,
        b: &Board,
        acc: &PatternIndices,
        sq: u8,
        alpha: i32,
        beta: i32,
        first: bool,
    ) -> Option<i32> {
        let pos = Position(sq);
        let mut nb = *b;
        let flipped = nb.make_move_bits(pos);
        self.sh.nn.prefetch_eval(&nb);
        let mut child = *acc;
        self.sh.nn.ix_apply(&mut child, pos, flipped, b.player());
        let v = -self.leaf(&nb, &child)?;
        if !first && v > alpha && v < beta {
            self.leaf(&nb, &child)?;
        }
        Some(v)
    }

    /// The first move gets the full window; the rest a null window and a re-search on a fail high.
    #[allow(clippy::too_many_arguments)]
    fn child(
        &mut self,
        b: &Board,
        acc: &PatternIndices,
        sq: u8,
        depth: i32,
        alpha: i32,
        beta: i32,
        pv: bool,
        first: bool,
        kid_all: bool,
    ) -> Option<i32> {
        let (nb, flipped) = kid_board(b, sq);
        self.child_made(
            b, acc, sq, nb, flipped, depth, alpha, beta, pv, first, kid_all,
        )
    }

    /// [`Worker::child`] with the move already made on `nb`.
    #[allow(clippy::too_many_arguments)]
    fn child_made(
        &mut self,
        b: &Board,
        acc: &PatternIndices,
        sq: u8,
        nb: Board,
        flipped: u64,
        depth: i32,
        alpha: i32,
        beta: i32,
        pv: bool,
        first: bool,
        kid_all: bool,
    ) -> Option<i32> {
        let mut child = *acc;
        self.sh
            .nn
            .ix_apply(&mut child, Position(sq), flipped, b.player());
        self.expect_all = kid_all;
        if first {
            return Some(-self.search(&nb, &child, depth - 1, -beta, -alpha, pv)?.0);
        }
        let mut v = -self
            .search(&nb, &child, depth - 1, -alpha - 1, -alpha, false)?
            .0;
        if v > alpha && v < beta {
            // A null-window fail high by one is exactly alpha + 1: re-search from alpha.
            if v == alpha + 1 {
                v = alpha;
            }
            v = -self.search(&nb, &child, depth - 1, -beta, -v, true)?.0;
        }
        Some(v)
    }

    fn store(&self, h: u64, alpha0: i32, beta: i32, score: i32, mv: u8, depth: i32) {
        if self.root_mask != 0 && depth == self.root_depth {
            return;
        }
        let (lower, upper) = if score >= beta {
            (score, 64)
        } else if score > alpha0 {
            (score, score)
        } else {
            (-64, score)
        };
        self.sh.table.put(
            h,
            Entry {
                lower: lower.clamp(-64, 64),
                upper: upper.clamp(-64, 64),
                mv,
                depth: depth.clamp(0, 255) as u8,
                margin: self.margin as u8,
                generation: 0,
            },
        );
    }
}

/// One completed pass, for progress display.
#[derive(Clone, Copy, Debug)]
pub struct Pass {
    pub depth: i32,
    /// ProbCut margin in half-sigmas.
    pub margin: i32,
    pub mv: Position,
    pub score: i32,
}

#[derive(Clone, Copy, Debug)]
pub struct Choice {
    pub mv: Option<Position>,
    pub score: i32,
    pub depth: i32,
    /// The ProbCut margin of the last completed pass, in half-sigmas.
    pub margin: i32,
    /// Only the exact solve is left; the caller runs it until `deadline`.
    pub solve: bool,
    pub deadline: Instant,
    pub nodes: u64,
}

pub struct ClockSearch {
    sh: Arc<Shared>,
    threads: usize,
    /// Threads beyond the first, waiting for fans to help with.
    pool: Option<Arc<Pool>>,
    history: [[i32; 64]; 2],
    /// Index into `MARGINS` (its length: the solve), carried over while searches start at the full depth.
    step: usize,
    first_move: bool,
    probcut: bool,
}

/// Single-threaded null-window searches without ProbCut; no deadline or stop reaches them.
#[derive(Clone)]
pub struct Probe {
    sh: Arc<Shared>,
}

impl Probe {
    pub fn eval(&self, b: &Board) -> f32 {
        let acc = self.sh.nn.indices(b.black, b.white);
        self.sh.nn.eval_from_indices(&acc, b)
    }

    /// Whether `b` is worth `bound` or more at `depth`, and the nodes it took.
    pub fn reaches(&self, b: &Board, depth: i32, bound: i32) -> (bool, u64) {
        let acc = self.sh.nn.indices(b.black, b.white);
        let mut w = Worker {
            sh: &self.sh,
            nodes: 0,
            history: [[0; 64]; 2],
            margin: NO_PROBCUT,
            root_mask: 0,
            root_depth: -1,
            stop: None,
            pool: None,
            expect_all: false,
            probe: true,
        };
        self.sh.table.mark_used();
        let r = w.search(b, &acc, depth, bound - 1, bound, false);
        (r.is_some_and(|(v, _)| v >= bound), w.nodes)
    }
}

impl Drop for ClockSearch {
    fn drop(&mut self) {
        if let Some(p) = self.pool.take() {
            p.stop_all();
        }
    }
}

impl ClockSearch {
    pub fn new(
        nn: Arc<Nnue>,
        table_bits: u32,
        threads: usize,
        stop: Option<StopHandle>,
    ) -> ClockSearch {
        let sh = Arc::new(Shared::new(nn, Arc::new(Table::new(table_bits)), stop));
        ClockSearch {
            pool: (threads > 1).then(|| Pool::start(threads - 1, &sh)),
            sh,
            threads: threads.max(1),
            history: [[0; 64]; 2],
            step: 0,
            first_move: true,
            probcut: true,
        }
    }

    pub fn set_probcut(&mut self, on: bool) {
        self.probcut = on;
    }

    /// Searches without ProbCut on this search's table, for the endgame solver's probes.
    pub fn probe(&self) -> Probe {
        Probe {
            sh: Arc::new(Shared::new(self.sh.nn.clone(), self.sh.table.clone(), None)),
        }
    }

    pub fn set_threads(&mut self, threads: usize) {
        let threads = threads.max(1);
        if threads == self.threads {
            return;
        }
        if let Some(p) = self.pool.take() {
            p.stop_all();
        }
        self.threads = threads;
        self.pool = (threads > 1).then(|| Pool::start(threads - 1, &self.sh));
    }

    pub fn table_move(&self, b: &Board) -> Option<Position> {
        let e = self
            .sh
            .table
            .get(zobrist::board_hash(b.player_bb(), b.opponent_bb()))?;
        (e.mv < NO_MOVE).then_some(Position(e.mv))
    }

    /// Puts `pos` first in the ordering at `b` unless the table already holds a move there.
    pub fn seed_move(&self, b: &Board, pos: Position) {
        let h = zobrist::board_hash(b.player_bb(), b.opponent_bb());
        if self.sh.table.get(h).is_none() {
            self.sh.table.mark_used();
            self.sh.table.put(
                h,
                Entry {
                    lower: -64,
                    upper: 64,
                    mv: pos.index(),
                    depth: 0,
                    margin: 0,
                    generation: 0,
                },
            );
        }
    }

    /// `b`'s value at each of `depths` (ascending), deepened on one table as a game's passes are.
    pub fn values_at(&mut self, b: &Board, depths: &[u32]) -> Vec<Option<i32>> {
        self.new_game();
        self.sh.begin(None);
        depths
            .iter()
            .map(|&d| self.pass(b, d as i32, MIN, MAX, 0).0.map(|(v, _)| v))
            .collect()
    }

    pub fn clear_table(&mut self) {
        self.sh.table.clear(self.threads);
    }

    pub fn new_game(&mut self) {
        self.clear_table();
        self.history = [[0; 64]; 2];
        self.step = 0;
        self.first_move = true;
    }

    fn margin(&self) -> i32 {
        if self.probcut {
            MARGINS[self.step]
        } else {
            NO_PROBCUT
        }
    }

    fn worker(&self, root_depth: i32, margin: i32) -> Worker<'_> {
        Worker {
            sh: &self.sh,
            nodes: 0,
            history: self.history,
            margin,
            root_mask: 0,
            root_depth,
            stop: None,
            pool: None,
            expect_all: false,
            probe: false,
        }
    }

    /// One pass at `depth` over [alpha, beta] on all threads; `None` if it was stopped.
    /// `root_mask` narrows the root moves (0: all of them).
    fn pass(
        &mut self,
        b: &Board,
        depth: i32,
        alpha: i32,
        beta: i32,
        root_mask: u64,
    ) -> (Option<(i32, u8)>, u64) {
        let acc = self.sh.nn.indices(b.black, b.white);
        let mut w = self.worker(depth, self.margin());
        w.root_mask = root_mask;
        w.pool = self.pool.clone();
        let r = w.search(b, &acc, depth, alpha, beta, true);
        let (nodes, history) = (w.nodes, w.history);
        self.history = history;
        (r, nodes)
    }

    fn decay_history(&mut self) {
        for v in self.history.iter_mut().flatten() {
            *v /= HISTORY_DECAY;
        }
    }

    /// Passes at `depth`, the window widened until the value is inside it: the last one's result,
    /// whether it failed low, and the nodes.
    fn widening_pass(
        &mut self,
        b: &Board,
        depth: i32,
        alpha: &mut i32,
        beta: &mut i32,
    ) -> (Option<(i32, u8)>, bool, u64) {
        let (mut result, mut fail_low, mut nodes) = (None, false, 0);
        loop {
            let (r, n) = self.pass(b, depth, *alpha, *beta, 0);
            nodes += n;
            let Some((s, mv)) = r else { break };
            result = Some((s, mv));
            fail_low = s <= *alpha;
            if s > *alpha && s < *beta {
                break;
            }
            *alpha = (*alpha).min(s - 2);
            *beta = (*beta).max(s + 2);
            if s <= MIN + 1 || s >= MAX - 1 {
                (*alpha, *beta) = (MIN, MAX);
            }
        }
        (result, fail_low, nodes)
    }

    /// The move worth `score` where the search scores the last empties without naming one.
    fn exact_move(&self, b: &Board, score: i32) -> Option<Position> {
        b.movable_iter().find(|&pos| {
            let mut kid = *b;
            kid.make_move_bits(pos);
            let mut w = self.worker(0, NO_PROBCUT);
            -w.exact(kid.player_bb(), kid.opponent_bb(), MIN, MAX, false) == score
        })
    }

    /// `b` searched to exactly `depth` plies, deepening two at a time so every pass has its parity.
    /// `depth` in the answer is the last one finished: less when the stop or `deadline` came first.
    /// What the moves on a clock carry over is left as it was.
    pub fn at_depth(
        &mut self,
        b: &Board,
        depth: u32,
        deadline: Option<Instant>,
        on_pass: &mut dyn FnMut(Pass),
    ) -> Choice {
        let t0 = Instant::now();
        let mut out = Choice {
            mv: None,
            score: 0,
            depth: 0,
            margin: self.margin(),
            solve: false,
            deadline: deadline.unwrap_or(t0),
            nodes: 0,
        };
        let moves = b.movable();
        if moves == 0 {
            let mut passed = *b;
            passed.pass();
            if passed.movable() == 0 {
                out.score = final_score_bb(b.player_bb(), b.opponent_bb());
                return out;
            }
            let reply = self.at_depth(&passed, depth, deadline, &mut |_| {});
            return Choice {
                mv: None,
                score: -reply.score,
                ..reply
            };
        }
        let step = std::mem::take(&mut self.step);
        out.margin = self.margin();
        self.sh.begin(deadline);
        self.decay_history();
        let target = (depth as i32).clamp(1, b.empty_count() as i32);
        let half = deadline.map(|d| d.saturating_duration_since(t0).mul_f64(SETTLED_SHARE));
        let (mut alpha, mut beta) = (MIN, MAX);
        let mut d = 2 - target % 2;
        while d <= target && half.is_none_or(|h| out.depth == 0 || t0.elapsed() < h) {
            let (r, _, nodes) = self.widening_pass(b, d, &mut alpha, &mut beta);
            out.nodes += nodes;
            let Some((s, mv)) = r.filter(|_| !self.sh.timeout.load(Relaxed)) else {
                break;
            };
            out.mv = match mv {
                NO_MOVE => self.exact_move(b, s),
                mv => Some(Position(mv)),
            };
            (out.score, out.depth) = (s, d);
            on_pass(Pass {
                depth: d,
                margin: out.margin,
                mv: out.mv.unwrap_or(Position(moves.trailing_zeros() as u8)),
                score: s,
            });
            (alpha, beta) = (s - 2, s + 2);
            d += 2;
        }
        self.step = step;
        out.mv = out
            .mv
            .or_else(|| self.table_move(b))
            .filter(|p| moves >> p.index() & 1 == 1)
            .or(Some(Position(moves.trailing_zeros() as u8)));
        out
    }

    /// Searches the opponent's position `b` while it thinks, until the stop or on a budget of `span`
    /// (more on a game's first move or a hard position), so the table holds what our reply
    /// will search. The margin carried between our own moves and the first move's allowance are left as they were.
    pub fn ponder(&mut self, b: &Board, span: Duration) -> u64 {
        let discs = 64.0 - f64::from(b.empty_count());
        let moves_left = (PACE_DISCS - discs).max(MOVES_LEFT_FLOOR);
        let clock =
            Duration::from_secs_f64(span.as_secs_f64() * moves_left / BUDGET_SHARE) + CLOCK_MARGIN;
        let (step, first_move) = (self.step, self.first_move);
        let nodes = self.choose(b, clock, |_| {}).nodes;
        (self.step, self.first_move) = (step, first_move);
        nodes
    }

    /// The time [`Self::choose`] starts with on `b` with `clock` left; a hard position may extend it.
    pub fn budget(&self, b: &Board, clock: Duration) -> Duration {
        let (remaining, moves_left) = pace(b, clock);
        let discs = 64 - b.empty_count() as i32;
        let extra = if self.first_move && discs < FIRST_MOVE_EXTRA_DISCS {
            FIRST_MOVE_EXTRA
        } else {
            1.0
        };
        Duration::from_secs_f64(
            (BUDGET_SHARE * remaining.as_secs_f64() / moves_left).max(MIN_BUDGET_SECS) * extra,
        )
    }

    /// `clock` is the time left for the whole game; `on_pass` sees every completed pass.
    pub fn choose(&mut self, b: &Board, clock: Duration, mut on_pass: impl FnMut(Pass)) -> Choice {
        let t0 = Instant::now();
        let moves = b.movable();
        let discs = 64 - b.empty_count() as i32;
        let (remaining, moves_left) = pace(b, clock);
        let mut budget = self.budget(b, clock).as_secs_f64();
        self.first_move = false;
        let mut deadline = t0 + Duration::from_secs_f64(budget);
        let mut out = Choice {
            mv: None,
            score: 0,
            depth: 0,
            margin: 0,
            solve: false,
            deadline,
            nodes: 0,
        };
        // No move is a pass (mv None); anything else falls back to the 64th square, which does not exist.
        if moves == 0 {
            return out;
        }
        // A forced move still needs its value (it is reported and graphed), so it gets one pass.
        let forced = moves.count_ones() == 1;
        let sh = self.sh.clone();
        sh.begin(Some(deadline));
        self.decay_history();

        let full = 64 - discs;
        let mut depth = (6 + discs % 2).min(full);
        if depth < full {
            self.step = 0;
        }
        let (mut alpha, mut beta) = (MIN, MAX);
        let mut best = NO_MOVE;
        let mut stable = 0u32;
        let mut hard_checked = false;
        loop {
            if self.step == MARGINS.len() {
                out.solve = true;
                break;
            }
            let (result, fail_low, nodes) = self.widening_pass(b, depth, &mut alpha, &mut beta);
            out.nodes += nodes;
            let timeout = sh.timeout.load(Relaxed);
            let mut changed = false;
            if let Some((s, mv)) = result {
                if !fail_low && !timeout && mv < NO_MOVE && moves >> mv & 1 == 1 {
                    changed = best < NO_MOVE && best != mv;
                    stable = if best == mv { stable + 1 } else { 0 };
                    best = mv;
                    out.score = s;
                    out.depth = depth;
                    out.margin = self.margin();
                    on_pass(Pass {
                        depth,
                        margin: out.margin,
                        mv: Position(mv),
                        score: s,
                    });
                }
                alpha = s - 2;
                beta = s + 2;
            }
            let elapsed = t0.elapsed().as_secs_f64();
            if timeout || elapsed >= budget || (forced && best < NO_MOVE) {
                break;
            }
            if !fail_low && depth >= SEP_MIN_DEPTH && depth < full && moves.count_ones() > 1 {
                let others = moves & !(1u64 << best);
                if stable >= SEP_STABLE_PASSES {
                    let a = out.score - SEP_THRESHOLD;
                    let (r, nodes) = self.pass(b, depth, a, a + 1, others);
                    out.nodes += nodes;
                    if r.is_some_and(|(v, _)| v <= a) {
                        break;
                    }
                }
                if !hard_checked && full >= EXT_MIN_EMPTIES && !sh.timeout.load(Relaxed) {
                    hard_checked = true;
                    let a = out.score - EXT_CLOSE - 1;
                    let (r, nodes) = self.pass(b, depth, a, a + 1, others);
                    out.nodes += nodes;
                    if r.is_some_and(|(v, _)| v > a) {
                        let cap = remaining.as_secs_f64() * EXT_MAX_SHARE_OF_CLOCK;
                        let extra = EXT_SHARE * remaining.as_secs_f64() / moves_left;
                        budget = (budget + extra).min(cap).max(budget);
                        deadline = t0 + Duration::from_secs_f64(budget);
                        out.deadline = deadline;
                        sh.set_deadline(Some(deadline));
                    }
                }
                if sh.timeout.load(Relaxed) {
                    break;
                }
            }
            if !changed && !fail_low && t0.elapsed().as_secs_f64() > budget * SETTLED_SHARE {
                break;
            }
            if depth + 2 < full - 5 {
                depth += 2;
            } else {
                if depth >= full {
                    self.step = (self.step + 1).min(MARGINS.len());
                }
                depth = full;
            }
        }
        if best == NO_MOVE {
            best = moves.trailing_zeros() as u8;
        }
        out.mv = Some(Position(best));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pattern::KUROOBI_PATTERNS_UNTIED;

    fn search() -> ClockSearch {
        let mut nn = Nnue::new(KUROOBI_PATTERNS_UNTIED);
        nn.quantize();
        ClockSearch::new(Arc::new(nn), 16, 1, None)
    }

    #[test]
    fn plays_a_legal_move_within_the_budget() {
        let mut s = search();
        let b = Board::new();
        let t0 = Instant::now();
        let c = s.choose(&b, Duration::from_secs(3), |_| {});
        let mv = c.mv.expect("no move");
        assert_eq!(b.movable() >> mv.index() & 1, 1);
        assert!(t0.elapsed() < Duration::from_secs(1));
    }

    fn lines(n: u64, plies: u32) -> Vec<Board> {
        (0..n)
            .map(|seed| {
                let mut b = Board::new();
                let mut x = seed + 1;
                for _ in 0..plies {
                    if b.movable() == 0 {
                        b.pass();
                    }
                    let moves: Vec<_> = b.movable_iter().collect();
                    if moves.is_empty() {
                        break;
                    }
                    x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                    b.make_move_bits(moves[(x >> 33) as usize % moves.len()]);
                }
                b
            })
            .collect()
    }

    /// The value by definition: every move, no window, no table.
    fn reference(s: &ClockSearch, b: &Board, depth: i32) -> i32 {
        if b.movable() == 0 {
            let mut p = *b;
            p.pass();
            return if p.movable() == 0 {
                final_score_bb(b.player_bb(), b.opponent_bb())
            } else {
                -reference(s, &p, depth)
            };
        }
        if depth <= 0 && 64 - i32::from(b.empty_count()) <= EXACT_DISCS {
            return s.worker(0, 0).eval(b, &s.sh.nn.indices(b.black, b.white));
        }
        b.movable_iter()
            .map(|pos| {
                let mut kid = *b;
                kid.make_move_bits(pos);
                -reference(s, &kid, depth - 1)
            })
            .max()
            .unwrap()
    }

    fn random_net(probcut: bool) -> ClockSearch {
        let mut nn = Nnue::new(KUROOBI_PATTERNS_UNTIED);
        nn.init_weights();
        nn.quantize();
        let mut s = ClockSearch::new(Arc::new(nn), 16, 1, None);
        s.set_probcut(probcut);
        s
    }

    #[test]
    fn a_fixed_depth_is_searched_to_that_depth_and_agrees_with_a_plain_negamax() {
        let mut s = random_net(false);
        for plies in [12, 33, 48, 55, 58] {
            for b in lines(4, plies) {
                for depth in 1..=4 {
                    s.new_game();
                    let c = s.at_depth(&b, depth, None, &mut |_| {});
                    let want = reference(&s, &b, depth as i32);
                    assert_eq!(c.score, want, "depth {depth}: {b:?}");
                    let Some(mv) = c.mv else { continue };
                    assert_eq!(c.depth, (depth as i32).min(i32::from(b.empty_count())));
                    let mut kid = b;
                    kid.make_move(mv).unwrap();
                    assert_eq!(-reference(&s, &kid, depth as i32 - 1), want, "{mv:?}");
                }
            }
        }
    }

    #[test]
    fn a_probe_tells_whether_the_value_reaches_the_bound() {
        let s = random_net(true);
        for b in lines(8, 30).iter().filter(|b| b.movable() != 0) {
            let v = reference(&s, b, 3);
            assert!(s.probe().reaches(b, 3, v).0);
            assert!(!s.probe().reaches(b, 3, v + 1).0);
        }
    }

    #[test]
    fn a_deadline_cuts_a_fixed_depth_to_the_last_one_finished() {
        for threads in [1, 4] {
            let mut s = search();
            s.set_threads(threads);
            let t0 = Instant::now();
            let until = t0 + Duration::from_millis(300);
            let b = lines(1, 12)[0];
            let c = s.at_depth(&b, 40, Some(until), &mut |_| {});
            assert!(t0.elapsed() < Duration::from_secs(2));
            assert!((1..40).contains(&c.depth), "{c:?}");
            assert_eq!(b.movable() >> c.mv.unwrap().index() & 1, 1);
        }
    }

    #[test]
    fn a_forced_move_is_played_with_its_value() {
        let b = Board::from_string(
            "XOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOO- X",
        )
        .unwrap();
        let mut after = b;
        after.make_move(Position(63)).unwrap();
        let mine = after.opponent_bb().count_ones() as i32;
        let theirs = after.player_bb().count_ones() as i32;
        let mut s = search();
        let t0 = Instant::now();
        let c = s.choose(&b, Duration::from_secs(60), |_| {});
        assert_eq!(c.mv.map(|p| p.index()), Some(63));
        // Either scored here or handed to the exact solve, never a bare 0.
        assert!(
            c.solve || (c.depth > 0 && c.score == mine - theirs),
            "{c:?}"
        );
        assert!(t0.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn no_legal_move_is_a_pass() {
        // O to move with the last empty square, which only X can take.
        let b = Board::from_string(
            "XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXO- O",
        )
        .unwrap();
        assert_eq!(b.movable(), 0);
        let mut s = search();
        let c = s.choose(&b, Duration::from_secs(60), |_| {});
        assert_eq!(c.mv, None);
    }

    #[test]
    fn the_last_empties_are_scored_exactly() {
        let b = Board::from_string(
            "OOOOOOOOXOOXXX--XXOOXOO-XOXOOO--XOOOOX--XOOXOO--XOOOOO--XXXX---- O",
        )
        .unwrap();
        let s = search();
        let full = b.empty_count() as i32;
        let acc = s.sh.nn.indices(b.black, b.white);
        let mut w = Worker {
            sh: &s.sh,
            nodes: 0,
            history: [[0; 64]; 2],
            margin: 0,
            root_mask: 0,
            root_depth: 0,
            stop: None,
            pool: None,
            expect_all: false,
            probe: false,
        };
        let (v, _) = w.search(&b, &acc, full, MIN, MAX, true).unwrap();
        let exact = w.exact(b.player_bb(), b.opponent_bb(), MIN, MAX, false);
        assert_eq!(v, exact);
    }

    fn random_position(empties: u8, seed: u64) -> Board {
        let mut b = Board::new();
        let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        while b.empty_count() > empties && !b.is_game_over() {
            let moves = b.movable();
            if moves == 0 {
                b.pass();
                continue;
            }
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let mut m = moves;
            for _ in 0..(state >> 33) % u64::from(moves.count_ones()) {
                m &= m - 1;
            }
            b.make_move_bits(Position::from_index(m.trailing_zeros()).unwrap());
        }
        b
    }

    fn stop_after(stop: &StopHandle, delay: Duration) -> std::thread::JoinHandle<()> {
        let stop = stop.clone();
        std::thread::spawn(move || {
            std::thread::sleep(delay);
            stop.stop();
        })
    }

    /// Without ProbCut the full-depth passes are exact, so a stopped ponder that left anything
    /// wrong in the table shows as a value off the solver's.
    #[test]
    fn replies_after_stopped_ponders_keep_exact_values() {
        let mut solver = crate::Solver::new(18);
        for threads in [1, 4] {
            let stop = StopHandle::new();
            let mut nn = Nnue::new(KUROOBI_PATTERNS_UNTIED);
            nn.quantize();
            let mut s = ClockSearch::new(Arc::new(nn), 16, threads, Some(stop.clone()));
            for seed in 1..=4 {
                let theirs = random_position(14, seed);
                if theirs.movable() == 0 {
                    continue;
                }
                let mut replies = vec![theirs];
                let mut m = theirs.movable();
                while m != 0 {
                    let mut b = theirs;
                    b.make_move_bits(Position::from_index(m.trailing_zeros()).unwrap());
                    m &= m - 1;
                    replies.push(b);
                }
                let replies: Vec<(Board, i32)> = replies
                    .into_iter()
                    .filter(|b| b.movable() != 0)
                    .map(|b| (b, solver.solve(crate::EndSolverMode::Perfect, &b).value))
                    .collect();
                // A later ponder that runs to the end rewrites what an earlier stopped one left,
                // so every stop is checked on a table of its own.
                for k in 0..12 {
                    s.new_game();
                    let t = stop_after(&stop, Duration::from_micros(30 << k));
                    s.ponder(&theirs, Duration::from_secs(60));
                    t.join().unwrap();
                    stop.reset();
                    for &(b, exact) in &replies {
                        let full = b.empty_count() as i32;
                        let mut scores = Vec::new();
                        s.choose(&b, Duration::from_secs(600), |p| {
                            if p.depth == full {
                                scores.push(p.score);
                            }
                        });
                        assert!(!scores.is_empty(), "seed {seed}, {threads} threads");
                        assert!(
                            scores.iter().all(|&v| v == exact),
                            "seed {seed}, {threads} threads, stop {k}: {scores:?} vs {exact}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_stopped_ponder_returns_at_once_and_the_reply_keeps_its_budget() {
        let stop = StopHandle::new();
        let mut nn = Nnue::new(KUROOBI_PATTERNS_UNTIED);
        nn.quantize();
        let mut s = ClockSearch::new(Arc::new(nn), 16, 4, Some(stop.clone()));
        for seed in 1..=4 {
            let theirs = random_position(40, seed);
            // The quickest of a few: other tests on the same cores delay some of them.
            let quickest = (0..5).map(|_| {
                let t = stop_after(&stop, Duration::from_millis(20));
                let t0 = Instant::now();
                s.ponder(&theirs, Duration::from_secs(60));
                let took = t0.elapsed();
                t.join().unwrap();
                stop.reset();
                took
            });
            assert!(
                quickest.min().unwrap() < Duration::from_millis(300),
                "seed {seed}"
            );
            let mut b = theirs;
            b.make_move_bits(Position::from_index(theirs.movable().trailing_zeros()).unwrap());
            let t0 = Instant::now();
            let c = s.choose(&b, Duration::from_secs(3), |_| {});
            assert!(t0.elapsed() < Duration::from_secs(1), "seed {seed}");
            assert_eq!(b.movable() >> c.mv.unwrap().index() & 1, 1);
        }
    }
}
