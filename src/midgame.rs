//! Midgame NNUE search — the engine that plays at a level; games on a clock run clock.rs.

#![allow(clippy::needless_range_loop)]
#![allow(clippy::too_many_arguments)]

use crate::fan::{AbortChain, HasKids, Kids};
use crate::nnue::Nnue;
use crate::pattern_index::PatternIndices;
use crate::zobrist;
use crate::{Board, Position};

const PVS_EPS: f32 = 0.01;

#[inline(always)]
fn is_null_window(alpha: f32, beta: f32) -> bool {
    beta - alpha <= PVS_EPS * 1.5
}

type Kid = (Position, u64, i32);

/// A finished game, scaled far beyond any evaluation.
fn final_value(b: &Board) -> f32 {
    crate::solver::final_score(b) as f32 * 1000.0
}

#[inline]
fn order_key(x: f32) -> i32 {
    let b = x.to_bits() as i32;
    b ^ (((b >> 31) as u32) >> 1) as i32
}

const MAX_KIDS: usize = 34;

/// How often an idle thread looks for work before it sleeps: waking one costs more than most fans take to open.
const IDLE_LOOKS: u32 = 300;

/// From this many helpers two start later depths: 16 threads 5-15% faster, 8 threads no different.
const TWO_AHEAD_WORKERS: usize = 12;

/// Up to `MAX_KIDS` kids, never initialised past the last one pushed: zeroing all of them would cost more than scoring.
struct KidStack<T: Copy> {
    items: [std::mem::MaybeUninit<T>; MAX_KIDS],
    len: usize,
}

impl<T: Copy> KidStack<T> {
    #[inline(always)]
    fn new() -> Self {
        KidStack {
            items: [const { std::mem::MaybeUninit::uninit() }; MAX_KIDS],
            len: 0,
        }
    }

    #[inline(always)]
    fn push(&mut self, t: T) {
        self.items[self.len].write(t);
        self.len += 1;
    }

    #[inline(always)]
    fn as_slice(&self) -> &[T] {
        // Every item below `len` was written by `push`.
        unsafe { std::slice::from_raw_parts(self.items.as_ptr() as *const T, self.len) }
    }
}
const NO_SLOT: u8 = u8::MAX;

const LEAF_RATE_SHIFT: u32 = 4;

/// Corner, box, block, then X and C.
const LEAF_RATE_START: [u16; 64] = {
    let (mut t, mut sq) = ([0; 64], 0);
    while sq < 64 {
        let mut k = 0;
        while k < 4 {
            if STATIC_CELL_PRIORITY[k] >> sq & 1 == 1 {
                t[sq] = [55000, 44000, 33000, 22000][k];
            }
            k += 1;
        }
        sq += 1;
    }
    t
};

const EVAL_ORDER_DEPTH: u32 = 3;

/// Whether two evaluations at once cost less than two in a row, which would waste the second on a cut.
const EVAL_PAIRS: bool = cfg!(all(target_arch = "aarch64", not(feature = "nnue-scalar")));

const ABORTED: f32 = f32::NEG_INFINITY;

const MPC_RELAX_STEP: f32 = 1.18;

/// 2 discs: on 7 contested replays depth 31.00 against 30.71 with it off, same moves; 1 disc bought none.
const DECIDED: f32 = 2.0;

/// On 8 threads 0.3 left too few iterations to check: 0.1 stopped 9 of 20 live positions at 30 s (0.3: 3), same moves.
const DECIDED_AT: f32 = 0.1;

const DECIDED_DEPTH: u32 = 28;

/// Estimating it from the observed growth alone changed nothing (same nodes at 4 / 8 / 16 s).
const NEXT_PASS_FACTOR: f32 = 2.0;

/// Live 5-minute games tore down the unfinished depth on almost every midgame move at a fixed 2x.
const NEXT_PASS_MAX_GROWTH: f32 = 6.0;

/// The next depth's time at the growth the last two depths showed, never below the fixed factor.
fn next_pass_eta(last: std::time::Duration, prev: std::time::Duration) -> std::time::Duration {
    let growth = if prev.is_zero() {
        0.0
    } else {
        last.as_secs_f32() / prev.as_secs_f32()
    };
    last.mul_f32(growth.clamp(NEXT_PASS_FACTOR, NEXT_PASS_MAX_GROWTH))
}

knob!(fn ybwc_min_depth() -> u32 = "YBWC_MIN" or 6);
const ABORT_CHECK_INTERVAL: u64 = 512;

pub const MPC_MIN_DEPTH: u32 = 4;

const MPC_T: f32 = 1.1;

knob!(pub fn mpc_t() -> f32 = "MPC_T" or MPC_T);

const MPC_D0_OFFSET: f32 = 4.0;

const MPC_MAX_LEVEL: u32 = 3;

/// Off in the reduced search when the full one comes within this many plies of the end: left on, it
/// erred 6.4 discs against exact solves at 30 empties.
const MPC_NESTED_GAP: u32 = 6;

fn mpc_pv_factor(dev: u32) -> f32 {
    1.05 / (1.0 + 0.05 * dev as f32)
}

pub fn mpc_reduced_depth(depth: u32) -> u32 {
    2 * (depth / 4) + (depth & 1)
}

const STATIC_CELL_PRIORITY: [u64; 4] = [
    0x8100000000000081, // corner
    0x00003C24243C0000, // box
    0x3C3CC3C3C3C33C3C, // block
    0x42C300000000C342, // X, C
];

const CORNERS: u64 = 0x8100000000000081;

#[inline]
fn potential_mobility(discs: u64, empties: u64) -> u32 {
    let hmask = discs & 0x7E7E7E7E7E7E7E7E;
    let vmask = discs & 0x00FFFFFFFFFFFF00;
    let hvmask = discs & 0x007E7E7E7E7E7E00;
    let res = (hmask << 1)
        | (hmask >> 1)
        | (vmask << 8)
        | (vmask >> 8)
        | (hvmask << 7)
        | (hvmask >> 7)
        | (hvmask << 9)
        | (hvmask >> 9);
    (res & empties).count_ones()
}

knob!(fn smp_min_depth() -> u32 = "SMP_MIN_DEPTH" or 1);
knob!(fn smp_spread() -> u32 = "SMP_SPREAD" or 2);
knob!(fn smp_sharpen_max() -> u32 = "SMP_SHARPEN_MAX" or 2);
knob!(fn smp_max_depth() -> u32 = "SMP_MAX_DEPTH" or 10);

const TT_WAYS: usize = 4;

#[inline]
fn tt_level(depth: u8, relax: u8) -> u32 {
    ((depth as u32) << 8) | relax as u32
}

/// Aligned to keep what every node reads off the cache line of the `Arc`'s counts.
#[repr(align(128))]
pub struct SharedTt {
    buckets: crate::zeroed::ZeroedTable<TtBucket>,
    mask: u64,
    epoch: std::sync::atomic::AtomicU8,
}

#[repr(C, align(64))]
#[derive(Default)]
struct TtBucket([TtSlot; TT_WAYS]);

/// A `TtEntry` in three words, the key mixed with the other two: a read that caught two writes matches no position.
#[derive(Default)]
struct TtSlot([std::sync::atomic::AtomicU64; 3]);

impl TtSlot {
    #[inline(always)]
    fn load(&self) -> TtEntry {
        use std::sync::atomic::Ordering::Relaxed;
        let [k, bounds, meta] = &self.0;
        let (bounds, meta) = (bounds.load(Relaxed), meta.load(Relaxed));
        let [best, best2, depth, flag, relax, epoch, ..] = meta.to_le_bytes();
        TtEntry {
            key: k.load(Relaxed) ^ bounds ^ meta.rotate_left(16),
            lower: f32::from_bits(bounds as u32),
            upper: f32::from_bits((bounds >> 32) as u32),
            best,
            best2,
            depth,
            flag,
            relax,
            epoch,
        }
    }

    #[inline(always)]
    fn store(&self, e: TtEntry) {
        use std::sync::atomic::Ordering::Relaxed;
        let bounds = e.lower.to_bits() as u64 | (e.upper.to_bits() as u64) << 32;
        let meta = u64::from_le_bytes([e.best, e.best2, e.depth, e.flag, e.relax, e.epoch, 0, 0]);
        let [k, b, m] = &self.0;
        k.store(e.key ^ bounds ^ meta.rotate_left(16), Relaxed);
        b.store(bounds, Relaxed);
        m.store(meta, Relaxed);
    }
}

impl SharedTt {
    /// The bytes the table takes at `bits`.
    pub fn bytes(bits: u32) -> usize {
        (1usize << bits.saturating_sub(2)) * std::mem::size_of::<TtBucket>()
    }

    pub fn new(bits: u32) -> SharedTt {
        // All zero is an empty bucket (`TtBucket::default`).
        let buckets = crate::zeroed::ZeroedTable::new(1usize << bits.saturating_sub(2));
        SharedTt {
            mask: (buckets.len() - 1) as u64,
            buckets,
            epoch: std::sync::atomic::AtomicU8::new(1),
        }
    }

    #[inline]
    fn epoch(&self) -> u8 {
        self.epoch.load(std::sync::atomic::Ordering::Relaxed)
    }

    #[inline]
    fn bucket(&self, hash: u64) -> &TtBucket {
        // The mask is the bucket count less one.
        unsafe { self.buckets.get_unchecked((hash & self.mask) as usize) }
    }

    #[inline]
    fn prefetch(&self, hash: u64) {
        crate::prefetch::l2(self.bucket(hash));
    }

    #[inline]
    fn get(&self, hash: u64) -> TtEntry {
        let b = self.bucket(hash);
        let now = self.epoch();
        for slot in b.0.iter() {
            let e = slot.load();
            if e.key == hash && e.flag != 0 && e.epoch == now {
                return e;
            }
        }
        TtEntry::EMPTY
    }

    pub fn best_move(&self, hash: u64) -> Option<u8> {
        let e = self.get(hash);
        (e.flag != 0 && e.best < 64).then_some(e.best)
    }

    pub fn seed_move(&self, hash: u64, best_move: u8) {
        if best_move >= 64 {
            return;
        }
        if self.best_move(hash).is_some() {
            return;
        }
        self.put(hash, 0, 0, f32::INFINITY, f32::NEG_INFINITY, 0.0, best_move);
    }

    #[inline]
    fn put(
        &self,
        hash: u64,
        depth: u8,
        relax: u8,
        alpha: f32,
        beta: f32,
        value: f32,
        best_move: u8,
    ) {
        let level = tt_level(depth, relax);
        let upper = if value < beta { value } else { f32::INFINITY };
        let lower = if value > alpha {
            value
        } else {
            f32::NEG_INFINITY
        };
        let now = self.epoch();
        let bucket = self.bucket(hash);
        for slot in &bucket.0 {
            let mut e = slot.load();
            if e.key == hash && e.flag != 0 && e.epoch == now {
                let slot_level = tt_level(e.depth, e.relax);
                if slot_level > level {
                    return;
                }
                if slot_level == level {
                    if value < beta && value < e.upper {
                        e.upper = value;
                        if value > alpha && value < e.lower {
                            e.lower = value;
                        }
                    }
                    if value > alpha && e.lower < value {
                        e.lower = value;
                        if value < beta && e.upper < value {
                            e.upper = value;
                        }
                    }
                } else {
                    e.lower = lower;
                    e.upper = upper;
                    e.depth = depth;
                    e.relax = relax;
                }
                if value > alpha && best_move < 64 && e.best != best_move {
                    e.best2 = e.best;
                    e.best = best_move;
                }
                slot.store(e);
                return;
            }
        }
        for slot in &bucket.0 {
            let e = slot.load();
            if e.flag == 0 || e.epoch != now || tt_level(e.depth, e.relax) <= level {
                slot.store(TtEntry {
                    key: hash,
                    lower,
                    upper,
                    best: best_move,
                    best2: 64,
                    depth,
                    flag: 1,
                    relax,
                    epoch: now,
                });
                return;
            }
        }
    }

    pub fn clear(&self) {
        let next = self.epoch().wrapping_add(1);
        if next != 0 {
            self.epoch.store(next, std::sync::atomic::Ordering::Relaxed);
            return;
        }
        for slot in self.buckets.iter().flat_map(|b| &b.0) {
            slot.store(TtEntry::EMPTY);
        }
        self.epoch.store(1, std::sync::atomic::Ordering::Relaxed);
    }
}

#[derive(Clone, Copy)]
struct TtEntry {
    key: u64,
    lower: f32,
    upper: f32,
    best: u8,
    best2: u8,
    depth: u8,
    flag: u8,
    relax: u8,
    epoch: u8,
}

impl TtEntry {
    const EMPTY: TtEntry = TtEntry {
        key: 0,
        lower: f32::NEG_INFINITY,
        upper: f32::INFINITY,
        best: 64,
        best2: 64,
        depth: 0,
        flag: 0,
        relax: 0,
        epoch: 0,
    };
}

#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
#[derive(Clone, Default)]
pub struct StopHandle(std::sync::Arc<std::sync::atomic::AtomicBool>);

#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
impl StopHandle {
    pub fn new() -> StopHandle {
        StopHandle(std::sync::Arc::new(std::sync::atomic::AtomicBool::new(
            false,
        )))
    }
    pub fn stop(&self) {
        self.0.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    pub fn reset(&self) {
        self.0.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    /// Where the flag sits, for a page on shared memory to stop a search the worker running it cannot hear.
    pub fn flag_ptr(&self) -> *const std::sync::atomic::AtomicBool {
        std::sync::Arc::as_ptr(&self.0)
    }
    #[inline]
    pub fn is_stopped(&self) -> bool {
        self.0.load(std::sync::atomic::Ordering::Relaxed)
    }
}

#[derive(Default)]
struct Slot {
    done: std::sync::atomic::AtomicBool,
    nodes: std::sync::atomic::AtomicU64,
}

impl Slot {
    fn finish(&self, nodes: u64) {
        use std::sync::atomic::Ordering;
        self.nodes.store(nodes, Ordering::Relaxed);
        self.done.store(true, Ordering::Release);
    }
}

/// One node's unsearched siblings, left open for any idle thread to take.
struct Fan {
    kids: Kids,
    moves: Vec<(Position, u64)>,
    board: Board,
    alpha: f32,
    /// The search each kid starts from: the owner's settings, one deviation deeper.
    proto: NnueSearch,
}

impl HasKids for Fan {
    fn kids(&self) -> &Kids {
        &self.kids
    }
}

impl Fan {
    fn result(&self, k: usize) -> Option<f32> {
        self.kids.result(k).map(f32::from_bits)
    }

    fn search_kid(&self, w: &mut NnueSearch, k: usize) {
        let (pos, flipped) = self.moves[k];
        let search = |stop: AbortChain| {
            let mut child = self.board;
            child.apply_flips(pos, flipped);
            w.abort = Some(stop);
            w.abort_countdown = 1;
            w.expect_all = self.proto.expect_all;
            let mut acc = w.nn.indices(child.black, child.white);
            let (lo, hi) = (-(self.alpha + PVS_EPS), -self.alpha);
            let v = w.negamax(&child, &mut acc, self.kids.depth(), lo, hi);
            self.kids.nodes.fetch_add(
                std::mem::take(&mut w.nodes),
                std::sync::atomic::Ordering::Relaxed,
            );
            v.to_bits()
        };
        // `ABORTED` is written like any value but never cuts: the kid only failed to finish.
        let cuts = |bits: u32| {
            let v = f32::from_bits(bits);
            v != ABORTED && -v > self.alpha
        };
        self.kids.run(k, search, cuts);
    }

    fn help(&self) {
        let mut w = self.proto.clone();
        self.kids.search_free(|k| self.search_kid(&mut w, k));
    }

    /// Searches, alongside its helper, a kid whose helper has not finished; true if there was one.
    fn take_over(&self) -> bool {
        let Some(k) = self.kids.take_over() else {
            return false;
        };
        self.search_kid(&mut self.proto.clone(), k);
        true
    }
}

struct Pool {
    fans: crate::fan::FanList<Fan>,
    q: std::sync::Mutex<std::collections::VecDeque<Box<dyn FnOnce() + Send + 'static>>>,
    cv: std::sync::Condvar,
    idle: std::sync::atomic::AtomicUsize,
    queued: std::sync::atomic::AtomicUsize,
    shutdown: std::sync::atomic::AtomicBool,
}

/// A pool's threads, which end with it.
struct Crew {
    pool: std::sync::Arc<Pool>,
    workers: usize,
}

impl Crew {
    fn start(workers: usize) -> Crew {
        let pool = std::sync::Arc::new(Pool::new());
        for _ in 0..workers {
            let p = pool.clone();
            std::thread::spawn(move || p.worker_loop());
        }
        Crew { pool, workers }
    }
}

impl Drop for Crew {
    fn drop(&mut self) {
        let _q = self.pool.q.lock().unwrap_or_else(|e| e.into_inner());
        self.pool
            .shutdown
            .store(true, std::sync::atomic::Ordering::Relaxed);
        self.pool.cv.notify_all();
    }
}

impl Pool {
    fn new() -> Pool {
        use std::sync::atomic::AtomicUsize;
        Pool {
            q: std::sync::Mutex::new(std::collections::VecDeque::new()),
            cv: std::sync::Condvar::new(),
            fans: crate::fan::FanList::new(),
            idle: AtomicUsize::new(0),
            queued: AtomicUsize::new(0),
            shutdown: std::sync::atomic::AtomicBool::new(false),
        }
    }

    fn push(&self, f: impl FnOnce() + Send + 'static) {
        use std::sync::atomic::Ordering;
        let mut q = self.q.lock().unwrap();
        q.push_back(Box::new(f));
        self.queued.fetch_add(1, Ordering::SeqCst);
        drop(q);
        self.cv.notify_one();
    }

    fn open_fan(&self, f: &std::sync::Arc<Fan>) {
        use std::sync::atomic::Ordering;
        self.fans.add(f);
        if self.idle.load(Ordering::SeqCst) > 0 {
            let _q = self.q.lock().unwrap();
            self.cv.notify_all();
        }
    }

    fn close_fan(&self, f: &std::sync::Arc<Fan>) {
        self.fans
            .close(f, |under| self.help(Some(under)), || f.take_over());
    }

    fn help(&self, under: Option<&AbortChain>) -> bool {
        self.fans.help(under, |f| f.help())
    }

    fn run_one(&self) -> bool {
        use std::sync::atomic::Ordering;
        if self.queued.load(Ordering::Relaxed) == 0 {
            return false;
        }
        let task = {
            let mut q = self.q.lock().unwrap();
            let t = q.pop_front();
            if t.is_some() {
                self.queued.fetch_sub(1, Ordering::Relaxed);
            }
            t
        };
        match task {
            Some(t) => {
                t();
                true
            }
            None => false,
        }
    }

    fn wait(&self, slot: &Slot) {
        use std::sync::atomic::Ordering;
        let mut idle = 0u32;
        while !slot.done.load(Ordering::Acquire) {
            if self.run_one() {
                idle = 0;
                continue;
            }
            idle += 1;
            if idle < 8 {
                std::hint::spin_loop();
            } else {
                // Windows rounds so short a sleep up to a millisecond; the search waited on stops within its next node.
                std::thread::yield_now();
            }
        }
    }

    fn worker_loop(&self) {
        use std::sync::atomic::Ordering;
        while !self.shutdown.load(Ordering::Relaxed) {
            let seen = self.fans.added();
            if self.run_one() || self.help(None) {
                continue;
            }
            let news = || {
                self.fans.added() != seen
                    || self.queued.load(Ordering::SeqCst) > 0
                    || self.shutdown.load(Ordering::Relaxed)
            };
            if self.fans.look(IDLE_LOOKS, news) {
                continue;
            }
            let q = self.q.lock().unwrap();
            self.idle.fetch_add(1, Ordering::SeqCst);
            if !news() {
                drop(self.cv.wait(q).unwrap());
            }
            self.idle.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

/// Trips `stop` once `at` passes; storing `true` in the returned flag ends the watch.
#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
pub fn watch_deadline(
    at: crate::time::Instant,
    stop: StopHandle,
) -> std::sync::Arc<std::sync::atomic::AtomicBool> {
    let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let watching = done.clone();
    std::thread::spawn(move || {
        while !watching.load(std::sync::atomic::Ordering::Relaxed) {
            let now = crate::time::Instant::now();
            if now >= at {
                stop.stop();
                return;
            }
            std::thread::sleep((at - now).min(std::time::Duration::from_millis(20)));
        }
    });
    done
}

#[cfg(all(target_family = "wasm", target_os = "unknown"))]
pub use single_thread_stop::{watch_deadline, StopHandle};

/// A browser runs the search on one thread, so nothing beside it can trip a deadline: the stop checks the clock itself.
#[cfg(all(target_family = "wasm", target_os = "unknown"))]
mod single_thread_stop {
    use crate::time::Instant;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
    use std::sync::{Arc, Mutex};

    /// Checks between clock reads: a JS call each, and a solve asks every `pvs` node.
    const POLLS_PER_READ: u32 = 1024;

    #[derive(Default)]
    struct State {
        stopped: AtomicBool,
        polls: AtomicU32,
        /// The deadline being watched, until its caller sets the flag beside it.
        watch: Mutex<Option<(Instant, Arc<AtomicBool>)>>,
    }

    #[derive(Clone, Default)]
    pub struct StopHandle(Arc<State>);

    impl StopHandle {
        pub fn new() -> StopHandle {
            StopHandle::default()
        }
        pub fn stop(&self) {
            self.0.stopped.store(true, Relaxed);
        }
        pub fn reset(&self) {
            self.0.stopped.store(false, Relaxed);
            *self.0.watch.lock().unwrap() = None;
        }
        pub fn flag_ptr(&self) -> *const AtomicBool {
            &self.0.stopped
        }
        #[inline]
        pub fn is_stopped(&self) -> bool {
            if self.0.stopped.load(Relaxed) {
                return true;
            }
            if !self
                .0
                .polls
                .fetch_add(1, Relaxed)
                .is_multiple_of(POLLS_PER_READ)
            {
                return false;
            }
            let mut watch = self.0.watch.lock().unwrap();
            let Some((at, done)) = watch.as_ref() else {
                return false;
            };
            if done.load(Relaxed) {
                *watch = None;
                return false;
            }
            if Instant::now() < *at {
                return false;
            }
            *watch = None;
            self.0.stopped.store(true, Relaxed);
            true
        }
    }

    /// Trips `stop` once `at` passes; storing `true` in the returned flag ends the watch.
    pub fn watch_deadline(at: Instant, stop: StopHandle) -> Arc<AtomicBool> {
        let done = Arc::new(AtomicBool::new(false));
        *stop.0.watch.lock().unwrap() = Some((at, done.clone()));
        done
    }
}

fn out_of_time(
    deadline: Option<crate::time::Instant>,
    reached: u32,
    last_pass: std::time::Duration,
    prev_pass: std::time::Duration,
) -> bool {
    deadline.is_some_and(|dl| {
        let now = crate::time::Instant::now();
        now >= dl || (reached > 0 && now + next_pass_eta(last_pass, prev_pass) >= dl)
    })
}

#[derive(Clone)]
pub struct NnueSearch {
    pub nn: std::sync::Arc<Nnue>,
    pub tt: std::sync::Arc<SharedTt>,
    pub threads: usize,
    pub nodes: u64,
    pub mpc: bool,
    probcut_level: u32,
    expect_all: bool,
    /// Times the current line left the first-searched move (0 on the principal variation).
    dev: u32,
    abort: Option<AbortChain>,
    stop: Option<StopHandle>,
    root_move: Option<Position>,
    root_hash: u64,
    progress: Option<std::sync::Arc<crate::engine::Progress>>,
    abort_countdown: u64,
    done: Option<std::sync::Arc<std::sync::atomic::AtomicU32>>,
    my_gen: u32,
    /// Set while this search may split.
    pool: Option<std::sync::Arc<Pool>>,
    crew: Option<std::sync::Arc<Crew>>,
    mpc_relax: u32,
    split_min: u32,
    /// By mover and square, how often that move alone cut a depth-1 null-window node it was tried in.
    leaf_rate: [[u16; 64]; 2],
}

impl NnueSearch {
    pub fn new(nn: std::sync::Arc<Nnue>, tt: std::sync::Arc<SharedTt>) -> Self {
        NnueSearch {
            nn,
            tt,
            threads: 1,
            nodes: 0,
            mpc: false,
            probcut_level: 0,
            expect_all: false,
            dev: 0,
            abort: None,
            stop: None,
            root_move: None,
            root_hash: 0,
            progress: None,
            abort_countdown: ABORT_CHECK_INTERVAL,
            done: None,
            my_gen: 0,
            pool: None,
            crew: None,
            mpc_relax: 0,
            split_min: ybwc_min_depth(),
            leaf_rate: [LEAF_RATE_START; 2],
        }
    }

    /// This search's pool, its threads started anew when their number changed.
    fn crew_pool(&mut self, workers: usize) -> Option<std::sync::Arc<Pool>> {
        if self.crew.as_ref().is_none_or(|c| c.workers != workers) {
            self.crew = (workers > 0).then(|| std::sync::Arc::new(Crew::start(workers)));
        }
        self.crew.as_ref().map(|c| c.pool.clone())
    }

    fn worker(&self) -> NnueSearch {
        NnueSearch {
            mpc: self.mpc,
            abort: self.abort.clone(),
            stop: self.stop.clone(),
            done: self.done.clone(),
            my_gen: self.my_gen,
            pool: self.pool.clone(),
            mpc_relax: self.mpc_relax,
            split_min: self.split_min,
            ..NnueSearch::new(self.nn.clone(), self.tt.clone())
        }
    }

    #[inline]
    fn stopped(&self) -> bool {
        self.done
            .as_ref()
            .is_some_and(|g| g.load(std::sync::atomic::Ordering::Relaxed) != self.my_gen)
    }

    #[inline]
    fn should_stop(&mut self) -> bool {
        if self.abort.is_none() && self.stop.is_none() {
            return false;
        }
        self.abort_countdown -= 1;
        if self.abort_countdown != 0 {
            return false;
        }
        self.abort_countdown = ABORT_CHECK_INTERVAL;
        if self.stop.as_ref().is_some_and(|s| s.is_stopped()) {
            return true;
        }
        self.abort.as_ref().is_some_and(|f| f.stopped())
    }

    pub fn set_progress(&mut self, p: Option<std::sync::Arc<crate::engine::Progress>>) {
        self.progress = p;
    }

    pub fn set_stop(&mut self, stop: Option<StopHandle>) {
        self.stop = stop;
    }

    #[inline]
    fn should_stop_or_done(&mut self) -> bool {
        if self.should_stop() {
            return true;
        }
        self.stopped()
    }

    /// A sibling cut keeps what was searched; a teardown does not.
    #[inline]
    fn torn_down(&self) -> bool {
        self.stop.as_ref().is_some_and(|s| s.is_stopped()) || self.stopped()
    }

    pub fn clear(&mut self) {
        self.tt.clear();
        self.leaf_rate = [LEAF_RATE_START; 2];
    }

    pub fn best_move_deadline(
        &mut self,
        b: &Board,
        depth: u32,
        deadline: Option<crate::time::Instant>,
    ) -> (Option<Position>, f32, u32) {
        if b.movable() == 0 {
            // The side to move passes; the game goes on unless the opponent cannot move either.
            let mut passed = *b;
            passed.pass();
            if passed.movable() == 0 {
                return (None, final_value(b), 0);
            }
            let (_, v, reached) = self.best_move_deadline(&passed, depth, deadline);
            return (None, -v, reached);
        }
        let watcher = deadline.and_then(|dl| Some(watch_deadline(dl, self.stop.clone()?)));
        let r = self.iterate(b, depth, deadline);
        if let Some(d) = watcher {
            d.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        r
    }

    fn iterate(
        &mut self,
        b: &Board,
        depth: u32,
        deadline: Option<crate::time::Instant>,
    ) -> (Option<Position>, f32, u32) {
        if self.threads > 1 && depth >= 2 {
            return self.lazy_smp(b, depth, deadline);
        }
        let mut acc = self.nn.indices(b.black, b.white);
        let mut value = f32::NAN;
        let mut best = None;
        let mut last_best = None;
        let mut two_ago = None;
        let mut reached = 0;
        let mut last_pass = std::time::Duration::ZERO;
        let mut prev_pass = std::time::Duration::ZERO;
        let clock = deadline.map(|dl| (crate::time::Instant::now(), dl));
        for d in 1..=depth {
            if out_of_time(deadline, reached, last_pass, prev_pass) {
                break;
            }
            let t0 = crate::time::Instant::now();
            self.root_hash = zobrist::board_hash(b.player_bb(), b.opponent_bb());
            self.root_move = None;
            let v = self.negamax(b, &mut acc, d, f32::NEG_INFINITY, f32::INFINITY);
            if v == ABORTED || self.torn_down() {
                break;
            }
            prev_pass = last_pass;
            last_pass = t0.elapsed();
            value = v;
            best = self.root_move.or_else(|| self.root_best(b, &mut acc));
            reached = d;
            if self.settle(b, &acc, best, last_best, two_ago, d, value, clock) {
                break;
            }
            two_ago = last_best;
            last_best = best;
            if let Some(p) = self.progress.as_ref() {
                p.reached(d, best, v);
            }
        }
        (best.or_else(|| self.root_best(b, &mut acc)), value, reached)
    }

    fn settle(
        &mut self,
        b: &Board,
        acc: &PatternIndices,
        best: Option<Position>,
        last_best: Option<Position>,
        two_ago: Option<Position>,
        depth: u32,
        value: f32,
        clock: Option<(crate::time::Instant, crate::time::Instant)>,
    ) -> bool {
        let Some((start, soft)) = clock else {
            return false;
        };
        let budget = soft.saturating_duration_since(start).as_secs_f32();
        if start.elapsed().as_secs_f32() < budget * DECIDED_AT {
            return false;
        }
        // Live early stops at depth 19 and 25 each lost 2 discs; those at 28-39 lost none.
        let shallow = depth < DECIDED_DEPTH;
        // On live positions the best move alternated every depth from 24 to 29, so two back agrees too.
        !shallow
            && (best == last_best || best == two_ago)
            && self.others_behind(b, acc, best, depth, value, DECIDED) == Some(true)
    }

    /// `None` when torn down: no verdict either way.
    fn others_behind(
        &mut self,
        b: &Board,
        acc: &PatternIndices,
        best: Option<Position>,
        depth: u32,
        value: f32,
        margin: f32,
    ) -> Option<bool> {
        let mut kids: [Kid; MAX_KIDS] = [(Position(0), 0, 0); MAX_KIDS];
        let mut scratch = *acc;
        let n = self.ordered_into(b, &mut scratch, 1, b.movable(), &mut kids, false, 64, 64);
        self.nodes += n as u64;
        let want = depth.saturating_sub(1);
        let bar = value - margin;
        for pos in kids[..n].iter().map(|k| k.0).filter(|p| Some(*p) != best) {
            let mut nb = *b;
            let flipped = nb.make_move_bits(pos);
            let h = zobrist::board_hash(nb.player_bb(), nb.opponent_bb());
            let e = self.tt.get(h);
            let v = if e.key == h
                && e.flag != 0
                && e.lower.is_finite()
                && e.depth as u32 >= want
                && e.relax >= self.mpc_relax as u8
                && -e.lower < bar
            {
                -e.lower
            } else {
                let mut child = *acc;
                self.nn.ix_apply(&mut child, pos, flipped, b.player());
                let raw = self.negamax(&nb, &mut child, want, -bar, -bar + PVS_EPS);
                if raw == ABORTED || self.torn_down() {
                    return None;
                }
                -raw
            };
            if v >= bar {
                return Some(false);
            }
        }
        Some(true)
    }

    fn root_best(&self, b: &Board, acc: &mut PatternIndices) -> Option<Position> {
        let h = zobrist::board_hash(b.player_bb(), b.opponent_bb());
        let e = self.tt.get(h);
        if e.key == h && e.best < 64 {
            return Position::from_index(e.best as u32);
        }
        let mut kids: [Kid; MAX_KIDS] = [(Position(0), 0, 0); MAX_KIDS];
        let n = self.ordered_into(b, acc, 1, b.movable(), &mut kids, false, 64, 64);
        (n > 0).then(|| kids[0].0)
    }

    fn lazy_smp(
        &mut self,
        b: &Board,
        depth: u32,
        deadline: Option<crate::time::Instant>,
    ) -> (Option<Position>, f32, u32) {
        use std::sync::atomic::Ordering;
        let mut nodes = 0;
        let mut acc = self.nn.indices(b.black, b.white);
        let mut value = f32::NAN;
        let mut best = None;
        let mut last_best = None;
        let mut two_ago = None;
        let mut reached = 0;
        let mut last_pass = std::time::Duration::ZERO;
        let mut prev_pass = std::time::Duration::ZERO;
        let clock = deadline.map(|dl| (crate::time::Instant::now(), dl));

        let workers = self.threads - 1;
        let pool = self.crew_pool(workers);
        // Two threads lose to the extra split points one ply down; three and more gain.
        self.split_min = ybwc_min_depth() - u32::from(self.threads >= 3);

        for main_depth in 1..=depth {
            if out_of_time(deadline, reached, last_pass, prev_pass) {
                break;
            }
            let t0 = crate::time::Instant::now();
            let lazy = main_depth >= smp_min_depth() && main_depth <= smp_max_depth();
            let gen = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(main_depth));
            let mut slots = Vec::new();
            let root_task = |mut w: NnueSearch, d: u32| {
                let slot = std::sync::Arc::new(Slot::default());
                w.done = Some(gen.clone());
                w.my_gen = main_depth;
                let task_slot = slot.clone();
                let root = *b;
                pool.as_ref().unwrap().push(move || {
                    let mut wacc = w.nn.indices(root.black, root.white);
                    w.negamax(&root, &mut wacc, d, f32::NEG_INFINITY, f32::INFINITY);
                    task_slot.finish(w.nodes);
                });
                slot
            };
            if pool.is_some() && lazy {
                for idx in 0..workers {
                    let mut w = self.worker();
                    let ahead = (idx as u32 + 1).trailing_zeros() * smp_spread();
                    w.mpc_relax = (idx as u32 / 2).min(smp_sharpen_max());
                    slots.push(root_task(w, (main_depth + ahead).min(depth)));
                }
            } else {
                // One worker starts the next depth and splits it too: 8 threads 29.9 -> 24.9 s; two threads lose, 62.7 -> 64.6 s.
                let ahead = u32::from(workers >= 2) + u32::from(workers >= TWO_AHEAD_WORKERS);
                for d in main_depth + 1..=depth.min(main_depth + ahead) {
                    let mut w = self.worker();
                    w.pool = pool.clone();
                    slots.push(root_task(w, d));
                }
                self.pool = pool.clone();
            }

            self.root_hash = zobrist::board_hash(b.player_bb(), b.opponent_bb());
            self.root_move = None;
            let v = self.negamax(b, &mut acc, main_depth, f32::NEG_INFINITY, f32::INFINITY);
            self.pool = None;

            gen.store(u32::MAX, Ordering::Relaxed);
            for slot in slots {
                pool.as_ref().unwrap().wait(&slot);
                nodes += slot.nodes.load(Ordering::Relaxed);
            }

            if v == ABORTED || self.torn_down() {
                break;
            }
            prev_pass = last_pass;
            last_pass = t0.elapsed();
            value = v;
            best = self.root_move.or_else(|| self.root_best(b, &mut acc));
            reached = main_depth;
            if let Some(p) = self.progress.as_ref() {
                p.reached(main_depth, best, v);
            }
            if self.settle(b, &acc, best, last_best, two_ago, main_depth, value, clock) {
                break;
            }
            two_ago = last_best;
            last_best = best;
        }
        self.nodes += nodes;
        let out = best.or_else(|| self.root_best(b, &mut acc));
        (
            out,
            value,
            reached.max(if deadline.is_none() { depth } else { 0 }),
        )
    }

    fn ordered_into(
        &self,
        b: &Board,
        acc: &mut PatternIndices,
        depth: u32,
        moves: u64,
        out: &mut [Kid; MAX_KIDS],
        null_window: bool,
        tt_move: u8,
        tt_move2: u8,
    ) -> usize {
        let mover = b.player();
        // 0.25 measured: 17/7, the ratio that suits a disc-scaled pattern evaluation, searched 1.5x the nodes.
        let (w_mob, w_pm, w_val) = if null_window {
            (0.25, 0.0, 1.0)
        } else {
            (35.0 / 269.0, 17.0 / 269.0, 1.0)
        };
        let eval_order = depth >= EVAL_ORDER_DEPTH;
        let mut pend = KidStack::<(usize, Board, PatternIndices)>::new();
        let mut keys = [0f32; MAX_KIDS];
        let mut n = 0usize;
        let mut m = moves;
        while m != 0 {
            let pos = Position::from_index(m.trailing_zeros()).unwrap();
            m &= m - 1;
            let mut nb = *b;
            let flipped = nb.make_move_bits(pos);
            let key = if pos.index() == tt_move {
                1.0e9
            } else if pos.index() == tt_move2 {
                1.0e8
            } else {
                let legal = nb.movable();
                let mob = 38.0 - (legal.count_ones() * 2 + (legal & CORNERS).count_ones()) as f32;
                let mut k = mob * w_mob;
                if w_pm != 0.0 {
                    let empties = !(nb.black | nb.white);
                    k += (38.0 - potential_mobility(nb.opponent_bb(), empties) as f32) * w_pm;
                }
                if eval_order {
                    self.nn.prefetch_eval(&nb);
                    let mut child = *acc;
                    self.nn.ix_apply(&mut child, pos, flipped, mover);
                    pend.push((n, nb, child));
                }
                k
            };
            self.tt
                .prefetch(zobrist::board_hash(nb.player_bb(), nb.opponent_bb()));
            keys[n] = key;
            out[n] = (pos, flipped, 0);
            n += 1;
        }
        let pend = pend.as_slice();
        for pair in pend.chunks(2) {
            if let [a, b] = pair {
                let (x, y) = self.nn.eval_pair_from_indices((&a.2, &a.1), (&b.2, &b.1));
                keys[a.0] += -x * w_val;
                keys[b.0] += -y * w_val;
            } else {
                let a = &pair[0];
                keys[a.0] += -self.nn.eval_from_indices(&a.2, &a.1) * w_val;
            }
        }
        for i in 0..n {
            out[i].2 = order_key(keys[i]);
        }
        out[..n].sort_unstable_by_key(|k| core::cmp::Reverse(k.2));
        n
    }

    /// `moves` are `b`'s, never empty.
    fn eval1_nws(&mut self, b: &Board, moves: u64, acc: &PatternIndices, alpha: f32) -> f32 {
        self.nodes += 1;
        let nn = &*self.nn;
        let mover = b.player();
        let rates = &mut self.leaf_rate[mover.index()];
        let mut left = moves;
        let mut next = |rates: &[u16; 64]| {
            let sq = crate::bitboard::iter_bits(left).max_by_key(|&sq| rates[sq as usize])?;
            left &= !(1u64 << sq);
            Some(sq)
        };
        let kid = |sq: u8| {
            let mut nb = *b;
            let flipped = nb.make_move_bits(Position(sq));
            let mut child = *acc;
            nn.ix_apply(&mut child, Position(sq), flipped, mover);
            (nb, child)
        };
        let mut v = f32::NEG_INFINITY;
        // The first child cuts 70% of the time, so it is never scored beside a second.
        let mut paired = false;
        while let Some(sq) = next(rates) {
            let (nb, child) = kid(sq);
            let mate = if paired { next(rates) } else { None };
            let (ga, gb) = match mate {
                Some(sq) => {
                    let (nb2, child2) = kid(sq);
                    let (x, y) = nn.eval_pair_from_indices((&child, &nb), (&child2, &nb2));
                    (-x, Some(-y))
                }
                None => (-nn.eval_from_indices(&child, &nb), None),
            };
            paired = EVAL_PAIRS;
            for (g, sq) in std::iter::once((ga, sq)).chain(gb.zip(mate)) {
                self.nodes += 1;
                let rate = &mut rates[sq as usize];
                if g > alpha {
                    *rate += (u16::MAX - *rate) >> LEAF_RATE_SHIFT;
                } else {
                    *rate -= *rate >> LEAF_RATE_SHIFT;
                }
                if g > v {
                    if g > alpha {
                        return g;
                    }
                    v = g;
                }
            }
        }
        v
    }

    /// Opens the unsettled kids from `from` on to the pool; `None` when fewer than two remain.
    #[allow(clippy::too_many_arguments)]
    fn open_fan(
        &self,
        b: &Board,
        kids: &[Kid],
        settled: &[bool],
        from: usize,
        depth: u32,
        alpha: f32,
        stop: AbortChain,
        kids_all: bool,
        slot_of: &mut [u8; MAX_KIDS],
    ) -> Option<std::sync::Arc<Fan>> {
        let mut moves = Vec::new();
        for j in from..kids.len() {
            if !settled[j] {
                slot_of[j] = moves.len() as u8;
                moves.push((kids[j].0, kids[j].1));
            }
        }
        if moves.len() < 2 {
            *slot_of = [NO_SLOT; MAX_KIDS];
            return None;
        }
        let mut proto = self.worker();
        proto.abort = None;
        proto.dev = self.dev + 1;
        proto.expect_all = kids_all;
        let fan = std::sync::Arc::new(Fan {
            kids: Kids::new(moves.len(), depth, stop),
            moves,
            board: *b,
            alpha,
            proto,
        });
        self.pool.as_ref().unwrap().open_fan(&fan);
        Some(fan)
    }

    /// Pass, or the final score when neither side can move.
    #[inline(always)]
    fn after_pass(
        &mut self,
        b: &Board,
        acc: &mut PatternIndices,
        depth: u32,
        alpha: f32,
        beta: f32,
    ) -> f32 {
        let mut nb = *b;
        nb.pass();
        if nb.movable() == 0 {
            return final_value(b);
        }
        if depth == 0 {
            return self.nn.eval_from_indices(acc, b);
        }
        let raw = self.negamax(&nb, acc, depth, -beta, -alpha);
        if raw == ABORTED {
            ABORTED
        } else {
            -raw
        }
    }

    /// `Some` is an immediate cutoff; also returns the entry's two best moves (64 for none).
    #[inline(always)]
    fn tt_probe(
        &self,
        h: u64,
        depth: u32,
        alpha: &mut f32,
        beta: &mut f32,
    ) -> (Option<f32>, u8, u8) {
        let e = self.tt.get(h);
        if e.key != h || e.flag == 0 {
            return (None, 64, 64);
        }
        let usable = !(self.root_hash != 0 && h == self.root_hash)
            && e.depth as u32 >= depth
            && e.relax >= self.mpc_relax as u8;
        let mut cut = None;
        if usable {
            if e.upper <= *alpha || e.upper == e.lower {
                cut = Some(e.upper);
            } else if *beta <= e.lower {
                cut = Some(e.lower);
            } else {
                if *alpha < e.lower {
                    *alpha = e.lower;
                }
                if e.upper < *beta {
                    *beta = e.upper;
                }
            }
        }
        (cut, e.best, e.best2)
    }

    /// Multi-ProbCut: `Some` is a cutoff, or `ABORTED`.
    #[inline(always)]
    fn mpc_cut(
        &mut self,
        b: &Board,
        acc: &mut PatternIndices,
        depth: u32,
        alpha: f32,
        beta: f32,
    ) -> Option<f32> {
        if !(self.mpc
            && depth >= MPC_MIN_DEPTH
            && self.probcut_level < MPC_MAX_LEVEL
            && alpha.is_finite()
            && beta.is_finite()
            && is_null_window(alpha, beta))
        {
            return None;
        }
        let sigma = self.nn.mpc_sigma()?;
        let pd = mpc_reduced_depth(depth);
        if pd < 1 || pd >= depth {
            return None;
        }
        let mut t = mpc_t() * MPC_RELAX_STEP.powi(self.mpc_relax as i32) * mpc_pv_factor(self.dev);
        if let Some(a) = self.nn.mpc_alpha() {
            let mut o = *b;
            o.pass();
            t *= a.value(
                depth,
                b.empty_count() as u32,
                b.movable_count() as u32,
                o.movable_count() as u32,
            );
        }
        let margin = t * sigma.value(b.empty_count() as u32, depth, pd);
        let d0 = self.nn.eval_from_indices(acc, b);
        let gate = (margin - MPC_D0_OFFSET).max(1.0);
        let (try_high, try_low) = (d0 >= beta + gate, d0 <= alpha - gate);
        if try_high || try_low {
            self.probcut_level += 1;
            let saved_mpc = self.mpc;
            if (b.empty_count() as u32) < depth + MPC_NESTED_GAP {
                self.mpc = false;
            }
            let mut cut = None;
            let mut aborted = false;
            if try_high {
                let hi = beta + margin;
                self.expect_all = false;
                let high = self.negamax(b, acc, pd, hi - PVS_EPS, hi);
                if high == ABORTED {
                    aborted = true;
                } else if high >= hi {
                    cut = Some(beta);
                }
            }
            if !aborted && cut.is_none() && try_low {
                let lo = alpha - margin;
                self.expect_all = true;
                let low = self.negamax(b, acc, pd, lo, lo + PVS_EPS);
                if low == ABORTED {
                    aborted = true;
                } else if low <= lo {
                    cut = Some(alpha);
                }
            }
            self.mpc = saved_mpc;
            self.probcut_level -= 1;
            if aborted {
                return Some(ABORTED);
            }
            if cut.is_some() {
                return cut;
            }
        }
        None
    }

    pub fn negamax(
        &mut self,
        b: &Board,
        acc: &mut PatternIndices,
        depth: u32,
        mut alpha: f32,
        beta: f32,
    ) -> f32 {
        self.nodes += 1;
        let all_node = std::mem::take(&mut self.expect_all);
        if self.should_stop_or_done() {
            return ABORTED;
        }
        let moves = b.movable();
        if moves == 0 {
            self.expect_all = !all_node;
            let v = self.after_pass(b, acc, depth, alpha, beta);
            self.expect_all = false;
            return v;
        }
        if depth == 0 {
            return self.nn.eval_from_indices(acc, b);
        }

        if depth == 1 && is_null_window(alpha, beta) {
            return self.eval1_nws(b, moves, acc, alpha);
        }

        let h = zobrist::board_hash(b.player_bb(), b.opponent_bb());
        let (first_alpha, first_beta) = (alpha, beta);
        let mut beta = beta;
        let (cut, tt_move, tt_move2) = self.tt_probe(h, depth, &mut alpha, &mut beta);
        if let Some(v) = cut {
            return v;
        }

        if let Some(v) = self.mpc_cut(b, acc, depth, alpha, beta) {
            return v;
        }

        let mover = b.player();
        let mut best = f32::NEG_INFINITY;
        let mut best_val = f32::NEG_INFINITY;
        let mut best_move = 64u8;
        let mut moves = moves;

        let narrow = is_null_window(alpha, beta);
        let kids_all = narrow && !all_node;
        let will_split = self.pool.as_ref().is_some_and(|p| {
            depth >= self.split_min || (depth + 1 >= self.split_min && p.fans.wanted())
        });
        // Every move of an expected All node gets searched, so its siblings need not wait for the first.
        let early = will_split && narrow && all_node;

        let mut pre_searched = false;
        if !early
            && tt_move < 64
            && depth >= 2
            && moves.count_ones() > 1
            && moves >> tt_move & 1 == 1
        {
            let pos = Position::from_index(tt_move as u32).unwrap();
            let mut nb = *b;
            let flipped = nb.make_move_bits(pos);
            let mut child = *acc;
            self.nn.ix_apply(&mut child, pos, flipped, mover);
            self.expect_all = kids_all;
            let raw = self.negamax(&nb, &mut child, depth - 1, -beta, -alpha);
            if raw == ABORTED {
                return ABORTED;
            }
            best = -raw;
            best_move = tt_move;
            if best > alpha {
                alpha = best;
            }
            moves &= !(1u64 << tt_move);
            if alpha >= beta || moves == 0 {
                self.tt.put(
                    h,
                    depth as u8,
                    self.mpc_relax as u8,
                    first_alpha,
                    first_beta,
                    best,
                    best_move,
                );
                return best;
            }
            pre_searched = true;
        }
        let null_window = is_null_window(alpha, beta);

        let mut kids: [Kid; MAX_KIDS] = [(Position(0), 0, 0); MAX_KIDS];
        let ordered = depth >= 2 && moves.count_ones() > 1;
        let n_kids = if ordered {
            let first_key = if early { tt_move } else { 64 };
            let keyed = |sq: u8| moves & 1u64.checked_shl(sq as u32).unwrap_or(0);
            let scored = (moves & !keyed(first_key) & !keyed(tt_move2)).count_ones();
            let n = self.ordered_into(
                b,
                acc,
                depth,
                moves,
                &mut kids,
                null_window,
                first_key,
                tt_move2,
            );
            self.nodes += scored as u64;
            n
        } else {
            let mut n = 0usize;
            let mut m = moves;
            while m != 0 {
                let pos = Position::from_index(m.trailing_zeros()).unwrap();
                m &= m - 1;
                let mut nb = *b;
                kids[n] = (pos, nb.make_move_bits(pos), 0);
                n += 1;
            }
            n
        };
        if !ordered && tt_move < 64 {
            if let Some(i) = kids[..n_kids].iter().position(|k| k.0.index() == tt_move) {
                kids.swap(0, i);
            }
        }

        let at_root = self.root_hash != 0 && h == self.root_hash;
        let mut aborted = false;
        let mut settled = [false; MAX_KIDS];
        let mut n_settled = 0usize;
        let mut first = !pre_searched;

        let outer = if will_split { self.abort.clone() } else { None };
        'fanout: loop {
            let mut fan_stop: Option<AbortChain> = None;
            let mut stop_fanout = false;
            let mut fan: Option<std::sync::Arc<Fan>> = None;
            let mut fan_tried = false;
            let mut slot_of = [NO_SLOT; MAX_KIDS];
            let mut research: Vec<usize> = Vec::new();
            let mut next_alpha = alpha;

            for i in 0..n_kids {
                if settled[i] {
                    continue;
                }
                if stop_fanout || fan_stop.as_ref().is_some_and(|f| f.stopped()) {
                    break;
                }
                let (pos, flipped, _) = kids[i];
                let mut nb = *b;
                nb.apply_flips(pos, flipped);

                if first {
                    if early {
                        let stop = AbortChain::child(outer.clone());
                        fan = self.open_fan(
                            b,
                            &kids[..n_kids],
                            &settled,
                            i + 1,
                            depth - 1,
                            alpha,
                            stop.clone(),
                            kids_all,
                            &mut slot_of,
                        );
                        fan_tried = true;
                        if fan.is_some() {
                            fan_stop = Some(stop);
                            self.abort = fan_stop.clone();
                        }
                    }
                    let mut child = *acc;
                    self.nn.ix_apply(&mut child, pos, flipped, mover);
                    self.expect_all = kids_all;
                    let raw = self.negamax(&nb, &mut child, depth - 1, -beta, -alpha);
                    if early {
                        self.abort = outer.clone();
                    }
                    if raw == ABORTED {
                        if !early || self.torn_down() || outer.as_ref().is_some_and(|o| o.stopped())
                        {
                            aborted = true;
                        }
                        break;
                    }
                    first = false;
                    settled[i] = true;
                    n_settled += 1;
                    let v = -raw;
                    if v > best {
                        best = v;
                        best_move = pos.index();
                    }
                    if best > alpha {
                        alpha = best;
                        next_alpha = alpha;
                    }
                    if alpha >= beta {
                        if let Some(f) = &fan_stop {
                            f.raise();
                        }
                        break;
                    }
                    continue;
                }

                if will_split && !fan_tried {
                    let stop = AbortChain::child(outer.clone());
                    fan = self.open_fan(
                        b,
                        &kids[..n_kids],
                        &settled,
                        i,
                        depth - 1,
                        alpha,
                        stop.clone(),
                        kids_all,
                        &mut slot_of,
                    );
                    fan_tried = true;
                    if fan.is_some() {
                        fan_stop = Some(stop);
                    }
                }
                if let Some(f) = fan.as_ref().filter(|_| slot_of[i] != NO_SLOT) {
                    if !f.kids.take(slot_of[i] as usize) {
                        continue;
                    }
                }

                if fan_stop.is_some() {
                    self.abort = fan_stop.clone();
                }
                let mut child = *acc;
                self.nn.ix_apply(&mut child, pos, flipped, mover);
                self.dev += 1;
                self.expect_all = kids_all;
                let raw = self.negamax(&nb, &mut child, depth - 1, -(alpha + PVS_EPS), -alpha);
                self.dev -= 1;
                if fan_stop.is_some() {
                    self.abort = outer.clone();
                }
                if raw == ABORTED {
                    if !will_split
                        || self.torn_down()
                        || outer.as_ref().is_some_and(|o| o.stopped())
                    {
                        aborted = true;
                    }
                    break;
                }
                let g = -raw;
                if g > best {
                    best = g;
                }
                if g > alpha && g > best_val {
                    best_val = g;
                    best_move = pos.index();
                }
                if g > alpha {
                    next_alpha = next_alpha.max(g);
                    stop_fanout = true;
                    if let Some(f) = &fan_stop {
                        f.raise();
                    }
                    research.push(i);
                } else {
                    settled[i] = true;
                    n_settled += 1;
                }
            }

            let helped = fan.take();
            if let Some(f) = &helped {
                self.pool.as_ref().unwrap().close_fan(f);
                self.nodes += f.kids.nodes.load(std::sync::atomic::Ordering::Relaxed);
            }
            for i in 0..n_kids {
                let Some(raw) = helped
                    .as_ref()
                    .filter(|_| slot_of[i] != NO_SLOT)
                    .and_then(|f| f.result(slot_of[i] as usize))
                else {
                    continue;
                };
                if raw == ABORTED || aborted {
                    if raw == ABORTED && self.torn_down() {
                        aborted = true;
                    }
                    continue;
                }
                let g = -raw;
                if g > best {
                    best = g;
                }
                if g > alpha && g > best_val {
                    best_val = g;
                    best_move = kids[i].0.index();
                }
                if g > alpha {
                    next_alpha = next_alpha.max(g);
                    research.push(i);
                } else {
                    settled[i] = true;
                    n_settled += 1;
                }
            }

            if outer.as_ref().is_some_and(|o| o.stopped()) {
                aborted = true;
            }
            if aborted {
                break 'fanout;
            }
            if research.is_empty() {
                break 'fanout;
            }
            if next_alpha >= beta {
                break 'fanout;
            }

            alpha = next_alpha;
            for &i in &research {
                let (pos, flipped, _) = kids[i];
                let mut nb = *b;
                nb.apply_flips(pos, flipped);
                let mut child = *acc;
                self.nn.ix_apply(&mut child, pos, flipped, mover);
                self.dev += 1;
                let raw = self.negamax(&nb, &mut child, depth - 1, -beta, -alpha);
                self.dev -= 1;
                if raw == ABORTED {
                    aborted = true;
                    break 'fanout;
                }
                settled[i] = true;
                n_settled += 1;
                let g = -raw;
                if g > best {
                    best = g;
                }
                if g > best_val {
                    best_val = g;
                    best_move = pos.index();
                }
                if best > alpha {
                    alpha = best;
                    if alpha >= beta {
                        break;
                    }
                }
            }
            if alpha >= beta || n_settled == n_kids {
                break 'fanout;
            }
        }

        // `ABORTED` equals `best`'s start (-inf): storing it would poison the table.
        if aborted || best == ABORTED {
            return ABORTED;
        }

        if at_root && best_move < 64 {
            self.root_move = Position::from_index(best_move as u32);
        }
        self.tt.put(
            h,
            depth as u8,
            self.mpc_relax as u8,
            first_alpha,
            first_beta,
            best,
            best_move,
        );
        best
    }
}

#[cfg(test)]
mod deadline_tests {
    use super::*;

    #[test]
    fn a_changed_thread_count_changes_the_helpers() {
        let mut nn = Nnue::new(crate::nnue::test_patterns());
        nn.quantize();
        let tt = std::sync::Arc::new(SharedTt::new(12));
        let mut s = NnueSearch::new(std::sync::Arc::new(nn), tt);
        for threads in [2, 4, 1, 3] {
            s.threads = threads;
            let (pos, _, reached) = s.best_move_deadline(&Board::new(), 4, None);
            assert!(pos.is_some() && reached == 4);
            if threads > 1 {
                assert_eq!(s.crew.as_ref().map(|c| c.workers), Some(threads - 1));
            }
        }
    }

    #[test]
    fn deadline_cuts_the_search_short() {
        let mut nn0 = Nnue::new(crate::nnue::test_patterns());
        nn0.quantize();
        let nn = std::sync::Arc::new(nn0);
        let tt = std::sync::Arc::new(SharedTt::new(18));
        let mut s = NnueSearch::new(nn, tt);
        s.threads = 1;
        s.set_stop(Some(StopHandle::new()));
        let b = Board::new();
        let t0 = crate::time::Instant::now();
        let dl = t0 + std::time::Duration::from_millis(120);
        let (pos, _v, reached) = s.best_move_deadline(&b, 40, Some(dl));
        let el = t0.elapsed();
        assert!(pos.is_some(), "a move returns even when shallow");
        assert!(reached >= 1, "at least one iteration completes");
        assert!(
            reached < 40,
            "the deadline cuts deepening (reached {reached})"
        );
        assert!(
            el < std::time::Duration::from_secs(3),
            "must not overshoot the deadline by much ({el:?})"
        );
    }

    #[test]
    fn a_cut_search_leaves_no_sentinel_bound() {
        let mut nn0 = Nnue::new(crate::nnue::test_patterns());
        nn0.quantize();
        let nn = std::sync::Arc::new(nn0);
        let tt = std::sync::Arc::new(SharedTt::new(18));
        let mut s = NnueSearch::new(nn, tt);
        s.threads = 4;
        s.set_stop(Some(StopHandle::new()));
        let b = Board::new();
        let dl = crate::time::Instant::now() + std::time::Duration::from_millis(400);
        let (_pos, _v, reached) = s.best_move_deadline(&b, 40, Some(dl));
        assert!(
            reached < 40,
            "the deadline has to bite for this to mean anything"
        );

        let mut boards = vec![b];
        let mut m = b.movable();
        while m != 0 {
            let pos = Position::from_index(m.trailing_zeros()).unwrap();
            m &= m - 1;
            let mut child = b;
            child.make_move_bits(pos);
            boards.push(child);
        }
        for c in boards {
            let e =
                s.tt.get(zobrist::board_hash(c.player_bb(), c.opponent_bb()));
            if e.flag == 0 {
                continue;
            }
            assert!(
                e.upper != f32::NEG_INFINITY && e.lower != f32::INFINITY,
                "stored a sentinel bound: {} .. {}",
                e.lower,
                e.upper
            );
        }
    }

    #[test]
    fn deadline_cuts_the_search_short_in_parallel() {
        let mut nn0 = Nnue::new(crate::nnue::test_patterns());
        nn0.quantize();
        let nn = std::sync::Arc::new(nn0);
        let tt = std::sync::Arc::new(SharedTt::new(18));
        let mut s = NnueSearch::new(nn, tt);
        s.threads = 4;
        s.set_stop(Some(StopHandle::new()));
        let b = Board::new();
        let t0 = crate::time::Instant::now();
        let dl = t0 + std::time::Duration::from_millis(200);
        let (pos, _v, reached) = s.best_move_deadline(&b, 40, Some(dl));
        let el = t0.elapsed();
        assert!(pos.is_some(), "a move returns");
        assert!(
            reached < 40,
            "the deadline cuts deepening (reached {reached})"
        );
        assert!(
            el < std::time::Duration::from_secs(3),
            "parallel search must not overshoot the deadline ({el:?})"
        );
    }
}

#[cfg(test)]
mod seed_tests {
    use super::*;

    #[test]
    fn a_slot_torn_between_two_writes_matches_neither_key() {
        use std::sync::atomic::Ordering::Relaxed;
        let entry = |key, lower, best, depth| TtEntry {
            key,
            lower,
            upper: 7.5,
            best,
            best2: 3,
            depth,
            flag: 1,
            relax: 2,
            epoch: 9,
        };
        let (x, y) = (
            entry(0x1234, -1.0, 19, 8),
            entry(0xABCD_0000_0000_4321, 4.0, 26, 11),
        );
        let (sx, sy) = (TtSlot::default(), TtSlot::default());
        sx.store(x);
        sy.store(y);
        let r = sx.load();
        assert_eq!(
            (r.key, r.lower, r.upper, r.best, r.best2, r.depth, r.flag, r.relax, r.epoch),
            (x.key, x.lower, x.upper, x.best, x.best2, x.depth, x.flag, x.relax, x.epoch)
        );
        for mask in 1..7 {
            let torn = TtSlot::default();
            for i in 0..3 {
                let from = if mask >> i & 1 == 1 { &sx } else { &sy };
                torn.0[i].store(from.0[i].load(Relaxed), Relaxed);
            }
            let k = torn.load().key;
            assert!(k != x.key && k != y.key, "words {mask:03b} read as a key");
        }
    }

    #[test]
    fn a_seeded_move_carries_no_bounds() {
        let tt = SharedTt::new(16);
        let b = Board::new();
        let h = zobrist::board_hash(b.player_bb(), b.opponent_bb());
        assert_eq!(tt.best_move(h), None, "empty at first");

        tt.seed_move(h, 19);
        assert_eq!(tt.best_move(h), Some(19), "the move is stored");
        let e = tt.get(h);
        assert!(
            e.lower.is_infinite() && e.lower < 0.0,
            "lower bound must be -inf"
        );
        assert!(
            e.upper.is_infinite() && e.upper > 0.0,
            "upper bound must be +inf"
        );
        let (alpha, beta) = (-5.0f32, 5.0f32);
        assert!(e.upper > alpha, "would cut on the upper bound");
        assert!(
            beta < e.lower || e.lower.is_infinite(),
            "would cut on the lower bound"
        );
        assert!(e.upper != e.lower, "would be read as exact");
    }

    #[test]
    fn a_seed_never_overwrites_a_real_result() {
        let tt = SharedTt::new(16);
        let b = Board::new();
        let h = zobrist::board_hash(b.player_bb(), b.opponent_bb());
        tt.put(h, 8, 0, -1.0, 1.0, 0.5, 20);
        assert_eq!(tt.best_move(h), Some(20));
        tt.seed_move(h, 19);
        assert_eq!(tt.best_move(h), Some(20), "the real entry was lost");
    }

    #[test]
    fn an_out_of_range_seed_is_ignored() {
        let tt = SharedTt::new(16);
        let b = Board::new();
        let h = zobrist::board_hash(b.player_bb(), b.opponent_bb());
        tt.seed_move(h, 64);
        assert_eq!(tt.best_move(h), None);
    }
}

#[cfg(test)]
mod order_key_tests {
    use super::order_key;

    fn agrees(a: f32, b: f32) -> bool {
        a.total_cmp(&b) == order_key(a).cmp(&order_key(b))
    }

    #[test]
    fn it_matches_total_cmp_on_ordinary_values() {
        let vs = [
            -1.0e9, -269.0, -38.0, -1.0, -0.5, -1e-30, 0.0, 1e-30, 0.5, 1.0, 38.0, 269.0, 1.0e8,
            1.0e9,
        ];
        for &a in &vs {
            for &b in &vs {
                assert!(agrees(a, b), "{a} vs {b}");
            }
        }
    }

    #[test]
    fn it_keeps_the_table_moves_on_top() {
        assert!(order_key(1.0e9) > order_key(1.0e8));
        assert!(order_key(1.0e8) > order_key(269.0));
    }

    #[test]
    fn it_handles_the_sign_boundary() {
        let mut x = -64.0f32;
        while x <= 64.0 {
            let mut y = -64.0f32;
            while y <= 64.0 {
                assert!(agrees(x, y), "{x} vs {y}");
                y += 0.25;
            }
            x += 0.25;
        }
    }

    #[test]
    fn it_matches_on_zeros_and_infinities() {
        let vs = [-0.0f32, 0.0, f32::NEG_INFINITY, f32::INFINITY, -1.0, 1.0];
        for &a in &vs {
            for &b in &vs {
                assert!(agrees(a, b), "{a} vs {b}");
            }
        }
    }
}
