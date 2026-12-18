//! Endgame solver: PVS with a shared transposition table, move ordering, parallel splits, and
//! specialized last-4/3/2/1 fast paths.

// Search functions carry the whole node state as arguments.
#![allow(clippy::too_many_arguments)]

use crate::bitboard;
use crate::board::Board;
use crate::color::Color;
use crate::midgame::StopHandle;
use crate::order::{OrderEval, OrderIndexer, OrderIndices};
use crate::position::Position;
use crate::prefetch::l1 as prefetch;
use crate::zobrist;

const PVS_LIMIT: u8 = 13;
const MOVE_ORDERING_LIMIT: u8 = 7;
/// Null windows from here to `PVS_LIMIT` run in [`Worker::null_window`]; 7 and 8 cost 1.8% on FFO 53-58.
const NULL_WINDOW_MIN_EMPTIES: u8 = 6;
const TT_MIN_EMPTIES: u8 = 11;
/// A null-window node the search expects to visit every child of is ordered by mobility alone when the table holds a
/// move that did not cut it, or when its value is this far under the window.
const EXPECT_ALL_MARGIN: f32 = 10.0;

#[cfg(not(feature = "nnue-order"))]
mod order_tuning {
    /// Measured on FFO 40-59 by time, not nodes: deeper steps cut nodes further but cost more than they save.
    pub const SORT_STEPS: [u8; 3] = [20, 21, 27];
    /// Per lookahead depth: the deeper the value, the less the mobility under it says.
    pub const MOBILITY_ORDER_WEIGHT: [i32; 4] = [24, 16, 10, 15];
    /// Per empty square beside the mover's discs.
    pub const POTENTIAL_ORDER_WEIGHT: i32 = 8;
    pub const CORNER_ORDER_WEIGHT: i32 = 12;
    /// The lookahead's leaves count their mover's mobility too.
    pub const LEAF_MOBILITY_WEIGHT: f32 = 0.5;
    pub const EVAL_ORDER_EMPTIES: u8 = super::PVS_LIMIT;
    /// At this many empties or fewer only the moves mobility puts first are evaluated; every move costs 1% on FFO 53-58.
    pub const FEW_EVALS_MAX_EMPTIES: u8 = 15;
    pub const FEW_EVALS: usize = 3;
}
#[cfg(feature = "nnue-order")]
mod order_tuning {
    pub const SORT_STEPS: [u8; 3] = [17, 20, 29];
    /// Per lookahead depth: the deeper the value, the less the mobility under it says.
    pub const MOBILITY_ORDER_WEIGHT: [i32; 4] = [24, 16, 10, 8];
    /// Per empty square beside the mover's discs.
    pub const POTENTIAL_ORDER_WEIGHT: i32 = 7;
    pub const CORNER_ORDER_WEIGHT: i32 = 8;
    /// The lookahead's leaves count their mover's mobility too.
    pub const LEAF_MOBILITY_WEIGHT: f32 = 1.0;
    pub const EVAL_ORDER_EMPTIES: u8 = 14;
    pub const FEW_EVALS_MAX_EMPTIES: u8 = 0;
    pub const FEW_EVALS: usize = 3;
}
use order_tuning::*;
/// A child's legal set is never all ones, so this marks "not known yet".
const NO_LEGAL_HINT: u64 = u64::MAX;

/// `hint` when the parent passed one, else the mobility computed here.
#[inline(always)]
fn legal_or(hint: u64, player: u64, opponent: u64, empties: u64) -> u64 {
    if hint != NO_LEGAL_HINT {
        debug_assert_eq!(hint, bitboard::mobility(player, opponent, empties));
        hint
    } else {
        bitboard::mobility(player, opponent, empties)
    }
}
const SORT_ALPHA_DELTA: i32 = 12;
const PARALLEL_MIN_EMPTIES: u8 = 16;
/// With a worker asleep, as small solves have, nodes are split down to here: FFO 20-39 on 8 threads takes 12% less time.
const PARALLEL_MIN_EMPTIES_IDLE: u8 = PVS_LIMIT;
/// With this many workers asleep, a cut node's second move is not searched alone first.
const IDLE_FOR_NO_LONE_MOVE: usize = 3;
const SPEC_SPLIT_MAX_EMPTIES: u8 = 24;
const STAB_MIN_EMPTIES: u8 = 4;
const STABILITY_CUT_MARGIN: i32 = 8;
const L4_BITS: u32 = 13;
const L56_BITS: u32 = 14;
const L78_BITS: u32 = 15;
const NULL_WINDOW_BITS: u32 = 14;

/// The exact pass opens one notch around the warm-up score: a wide window lets a wrong first move be searched exactly.
const EXACT_ASPIRATION_WIDTH: i32 = 1;
const VALUED_ASPIRATION_WIDTH: i32 = 6;
#[cfg(not(feature = "nnue-order"))]
const WARM_ASPIRATION_WIDTH: i32 = 2;
#[cfg(feature = "nnue-order")]
const WARM_ASPIRATION_WIDTH: i32 = 6;
#[cfg(not(feature = "nnue-order"))]
const ESTIMATE_DEPTH: u8 = 2;
#[cfg(feature = "nnue-order")]
const ESTIMATE_DEPTH: u8 = 6;
const SELECTIVE_MIN_EMPTIES: u8 = 13;
const SELECTIVE_PASS_MIN_EMPTIES: u8 = 18;
#[cfg(not(feature = "nnue-order"))]
const SELECTIVE_LADDER: [f32; 3] = [1.2, 2.4, 3.6];
#[cfg(feature = "nnue-order")]
const SELECTIVE_LADDER: [f32; 3] = [0.6, 1.1, 1.8];
/// Rungs at least this confident are what a cut solve falls back to.
const WARM_FALLBACK_T: f32 = SELECTIVE_LADDER[2];
const SELECTIVE_GATE_OFFSET: f32 = 4.0;
/// Positions with fewer empties are searched without cuts on every rung, so their bounds hold on the next ones.
const SEED_MIN_EMPTIES: u8 = if PVS_LIMIT > SELECTIVE_MIN_EMPTIES {
    PVS_LIMIT
} else {
    SELECTIVE_MIN_EMPTIES
};
/// A null-window result at `PVS_LIMIT - 1` empties goes to the shared table when it cost this many nodes.
const SHARE_MIN_NODES: u64 = 256;
/// A null window from this many empties up looks in the private cache for a child that already cuts it.
const NULL_WINDOW_ETC_MIN_EMPTIES: u8 = 7;
const VALUE_INF: i32 = i32::MAX / 2;
const ABORTED: i32 = i32::MIN + 1;
const CORNER_MASK: u64 = 0x8100_0000_0000_0081;

pub static CLEAR_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

knob!(fn chaos_every() -> u64 = "SOLVER_CHAOS" or 0);
static ABORT_FIRED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TASK_ABORTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[inline]
pub fn final_score(board: &Board) -> i32 {
    final_score_bb(board.player_bb(), board.opponent_bb())
}

#[inline]
pub(crate) fn final_score_bb(player: u64, opponent: u64) -> i32 {
    let diff = player.count_ones() as i32 - opponent.count_ones() as i32;
    let empties = 64 - (player | opponent).count_ones() as i32;
    match diff.cmp(&0) {
        std::cmp::Ordering::Greater => diff + empties,
        std::cmp::Ordering::Less => diff - empties,
        std::cmp::Ordering::Equal => 0,
    }
}

#[inline]
fn wipeout_score(player: u64, opponent: u64) -> Option<i32> {
    if opponent == 0 {
        return Some(64);
    }
    if player == 0 {
        return Some(-64);
    }
    None
}

/// Narrows `alpha..beta` to a probed bound; `Some` is an immediate return.
#[inline(always)]
fn narrow(alpha: &mut i32, beta: &mut i32, narrowed: &mut bool, lo: i32, hi: i32) -> Option<i32> {
    if lo >= hi {
        return Some(lo);
    }
    if *beta > hi {
        *beta = hi;
        *narrowed = true;
        if *beta <= *alpha {
            return Some(*beta);
        }
    }
    if *alpha < lo {
        *alpha = lo;
        *narrowed = true;
        if *alpha >= *beta {
            return Some(*alpha);
        }
    }
    None
}

#[inline]
fn board_of(player: u64, opponent: u64, to_move: Color) -> Board {
    let (black, white) = if to_move == Color::Black {
        (player, opponent)
    } else {
        (opponent, player)
    };
    Board {
        black,
        white,
        player: to_move,
        empty_count: bitboard::empty_bb(player, opponent).count_ones() as u8,
    }
}

const STABILITY_THRESHOLD: [i32; 64] = [
    99, 99, 99, 99, 6, 8, 10, 12, //
    14, 16, 20, 22, 24, 26, 28, 30, //
    32, 34, 36, 38, 40, 42, 44, 46, //
    48, 48, 50, 50, 52, 52, 54, 54, //
    56, 56, 58, 58, 60, 60, 62, 62, //
    64, 64, 64, 64, 64, 64, 64, 64, //
    99, 99, 99, 99, 99, 99, 99, 99, //
    99, 99, 99, 99, 99, 99, 99, 99,
];

#[inline(always)]
fn stability_cut(player: u64, opponent: u64, empties: u8, alpha: i32) -> Option<i32> {
    if empties < STAB_MIN_EMPTIES {
        return None;
    }
    if alpha >= STABILITY_THRESHOLD[(empties & 63) as usize] {
        let need = (64 - alpha + 1) / 2;
        if need <= 32 && (opponent.count_ones() as i32) >= need + STABILITY_CUT_MARGIN {
            return stability_sweep_low(player, opponent, need, alpha);
        }
    }
    None
}

#[inline(never)]
fn stability_sweep_low(player: u64, opponent: u64, need: i32, alpha: i32) -> Option<i32> {
    let bound =
        64 - 2 * crate::stability::stable_count_at_least(opponent, player, need as u32) as i32;
    (bound <= alpha).then_some(bound)
}

struct AbortFlag<'p> {
    flag: std::sync::atomic::AtomicBool,
    parent: Option<&'p AbortFlag<'p>>,
}

impl<'p> AbortFlag<'p> {
    const fn root() -> AbortFlag<'static> {
        AbortFlag {
            flag: std::sync::atomic::AtomicBool::new(false),
            parent: None,
        }
    }

    fn child(parent: &'p AbortFlag<'p>) -> AbortFlag<'p> {
        AbortFlag {
            flag: std::sync::atomic::AtomicBool::new(false),
            parent: Some(parent),
        }
    }

    fn abort(&self) {
        self.flag.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    fn aborted(&self) -> bool {
        let mut cur = Some(self);
        while let Some(f) = cur {
            if f.flag.load(std::sync::atomic::Ordering::Relaxed) {
                return true;
            }
            cur = f.parent;
        }
        false
    }

    fn descends_from(&self, ancestor: &AbortFlag) -> bool {
        let want = ancestor as *const AbortFlag as *const ();
        let mut cur = Some(self);
        while let Some(f) = cur {
            if std::ptr::eq(f as *const AbortFlag as *const (), want) {
                return true;
            }
            cur = f.parent;
        }
        false
    }
}

struct ThreadBudget {
    pool: EndPool,
    scratch: std::sync::Mutex<Vec<Scratch>>,
}

/// A worker's private caches: positions below `SELECTIVE_MIN_EMPTIES` are exact on every rung, so they outlive roots.
struct Scratch {
    l4: Vec<L4Entry>,
    l56: Vec<L4Entry>,
    l78: Vec<L4Entry>,
    nw: Vec<L4Entry>,
}

impl Scratch {
    fn new() -> Scratch {
        let cache = |bits: u32| zeroed_vec::<L4Entry>(1usize << bits);
        Scratch {
            l4: cache(L4_BITS),
            l56: cache(L56_BITS),
            l78: cache(L78_BITS),
            nw: cache(NULL_WINDOW_BITS),
        }
    }

    fn wipe(&mut self) {
        for c in [&mut self.l4, &mut self.l56, &mut self.l78, &mut self.nw] {
            c.fill(L4_EMPTY);
        }
    }
}

impl ThreadBudget {
    fn new(extra_threads: usize) -> ThreadBudget {
        ThreadBudget {
            pool: EndPool::new(extra_threads),
            scratch: std::sync::Mutex::new(Vec::new()),
        }
    }

    fn take_scratch(&self) -> Scratch {
        let popped = self.scratch.lock().unwrap().pop();
        popped.unwrap_or_else(Scratch::new)
    }

    fn give_scratch(&self, s: Scratch) {
        self.scratch.lock().unwrap().push(s);
    }
}

struct SplitPoint {
    board: Board,
    moves: *const ScoredMove,
    n_moves: usize,
    upper: i32,
    selective: Option<Selectivity>,
    nnue: Option<NnueProbe>,
    tt: *const HashTable,
    ev: *const OrderEval,
    group: *const AbortFlag<'static>,
    stop: *const StopHandle,
    budget: *const ThreadBudget,
    cursor: std::sync::atomic::AtomicUsize,
    shared_lower: std::sync::atomic::AtomicI32,
    active: std::sync::atomic::AtomicUsize,
    merge: std::sync::Mutex<SplitMerge>,
    nodes: std::sync::atomic::AtomicU64,
    waiter: std::thread::Thread,
}

unsafe impl Send for SplitPoint {}
unsafe impl Sync for SplitPoint {}

#[derive(Clone, Copy)]
struct SplitMerge {
    max: i32,
    best_val: i32,
    best: Option<Position>,
    aborted: bool,
}

fn split_merge(sp: &SplitPoint, val: i32, cur: i32, pos: Position) {
    let mut m = sp.merge.lock().unwrap();
    if val == ABORTED {
        m.aborted = true;
        TASK_ABORTED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return;
    }
    if val > m.max {
        m.max = val;
    }
    if val > cur && val > m.best_val {
        m.best_val = val;
        m.best = Some(pos);
    }
}

unsafe fn help_split(sp: &SplitPoint) -> bool {
    use std::sync::atomic::Ordering;
    let (tt, group, budget, ev) = unsafe { (&*sp.tt, &*sp.group, &*sp.budget, sp.ev.as_ref()) };
    let moves = unsafe { std::slice::from_raw_parts(sp.moves, sp.n_moves) };
    let mut scratch: Option<Scratch> = None;
    let mut nodes = 0u64;
    loop {
        if group.aborted() {
            break;
        }
        let cur = sp.shared_lower.load(Ordering::Relaxed);
        if cur >= sp.upper {
            break;
        }
        let idx = sp.cursor.fetch_add(1, Ordering::Relaxed);
        if idx >= sp.n_moves {
            break;
        }
        let m = moves[idx];
        let sc = scratch.take().unwrap_or_else(|| budget.take_scratch());
        let mut w = Worker::with_tables(tt, budget, group, sc);
        w.selective = sp.selective;
        w.nnue = sp.nnue.clone();
        w.stop = unsafe { sp.stop.as_ref() };
        let mut child = m.child(&sp.board);
        if let Some(e) = ev.filter(|_| child.empty_count() >= PVS_LIMIT) {
            w.order_ix = e.indexer().init(child.black, child.white);
        }
        let ch = child_hash_of(&child);
        let mut val = -w.pvs(&mut child, ch, -cur - 1, -cur, false, true, ev);
        if val == -ABORTED {
            val = ABORTED;
        } else if cur < val && val < sp.upper {
            let re = -w.pvs(&mut child, ch, -sp.upper, -val, false, false, ev);
            val = if re == -ABORTED { ABORTED } else { re };
        }
        if val != ABORTED && val > cur {
            sp.shared_lower.fetch_max(val, Ordering::Relaxed);
            if val >= sp.upper {
                ABORT_FIRED.fetch_add(1, Ordering::Relaxed);
                group.abort();
            }
        }
        if chaos_every() > 0
            && TASK_ABORTED
                .fetch_add(0, Ordering::Relaxed)
                .is_multiple_of(7)
        {
            let n = ABORT_FIRED.fetch_add(1, Ordering::Relaxed);
            if n.is_multiple_of(chaos_every()) {
                group.abort();
            }
        }
        nodes += w.nodes;
        scratch = Some(w.into_scratch());
        split_merge(sp, val, cur, m.pos);
    }
    if let Some(sc) = scratch {
        budget.give_scratch(sc);
        sp.nodes.fetch_add(nodes, Ordering::Relaxed);
        return true;
    }
    false
}

/// Each thread holds one slot per split it nests; 32 slots refused 60% of the splits on 32 threads.
const SPLIT_SLOTS: usize = 256;
/// How long a waiting owner sleeps between looks for a split under its own; 50 and 500 us measured the same.
const OWNER_POLL: std::time::Duration = std::time::Duration::from_micros(200);

#[inline(never)]
fn owner_pause() {
    // Windows rounds so short a park up to 16 ms; looking on instead solved FFO40-59 2% faster on 16 threads.
    if cfg!(windows) {
        std::thread::yield_now();
    } else {
        std::thread::park_timeout(OWNER_POLL);
    }
}

struct EndPool {
    /// Guards the sleep: workers wait under it, and whoever publishes a split takes it before waking them.
    /// Counts the splits published, so a worker that looked before the latest one does not sleep through it.
    sleep: std::sync::Mutex<u64>,
    cv: std::sync::Condvar,
    split_ptr: [std::sync::atomic::AtomicPtr<SplitPoint>; SPLIT_SLOTS],
    split_guard: [std::sync::atomic::AtomicUsize; SPLIT_SLOTS],
    workers: usize,
    /// Workers asleep.
    idle: std::sync::atomic::AtomicUsize,
    stop: std::sync::atomic::AtomicBool,
}

impl EndPool {
    fn new(workers: usize) -> EndPool {
        EndPool {
            sleep: std::sync::Mutex::new(0),
            cv: std::sync::Condvar::new(),
            split_ptr: [const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) };
                SPLIT_SLOTS],
            split_guard: [const { std::sync::atomic::AtomicUsize::new(0) }; SPLIT_SLOTS],
            workers,
            idle: std::sync::atomic::AtomicUsize::new(0),
            stop: std::sync::atomic::AtomicBool::new(false),
        }
    }

    fn idle(&self) -> usize {
        self.idle.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn may_split(&self, empties: u8) -> bool {
        empties >= PARALLEL_MIN_EMPTIES || (empties >= PARALLEL_MIN_EMPTIES_IDLE && self.idle() > 0)
    }

    fn register_split(&self, sp: &SplitPoint) -> Option<usize> {
        use std::sync::atomic::Ordering;
        let p = sp as *const SplitPoint as *mut SplitPoint;
        for i in 0..SPLIT_SLOTS {
            if self.split_ptr[i]
                .compare_exchange(std::ptr::null_mut(), p, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                *self.sleep.lock().unwrap() += 1;
                self.cv.notify_all();
                return Some(i);
            }
        }
        None
    }

    /// Takes the split away, then waits for its guards, which are raised before the split is read: sequentially
    /// consistent on both sides, or each could miss the other.
    fn unregister_split(&self, i: usize, sp: &SplitPoint) {
        use std::sync::atomic::Ordering;
        let p = sp as *const SplitPoint as *mut SplitPoint;
        let _ = self.split_ptr[i].compare_exchange(
            p,
            std::ptr::null_mut(),
            Ordering::SeqCst,
            Ordering::Relaxed,
        );
        while self.split_guard[i].load(Ordering::SeqCst) != 0 {
            std::hint::spin_loop();
        }
    }

    fn try_help_splits(&self) -> bool {
        use std::sync::atomic::Ordering;
        let mut order = [(0u8, 0u8); SPLIT_SLOTS];
        let mut n = 0;
        for (i, ptr) in self.split_ptr.iter().enumerate() {
            if ptr.load(Ordering::Relaxed).is_null() {
                continue;
            }
            self.split_guard[i].fetch_add(1, Ordering::SeqCst);
            let p = ptr.load(Ordering::SeqCst);
            if !p.is_null() {
                order[n] = (64 - unsafe { (*p).board.empty_count() }, i as u8);
                n += 1;
            }
            self.split_guard[i].fetch_sub(1, Ordering::Release);
        }
        order[..n].sort_unstable();
        order[..n]
            .iter()
            .any(|&(_, slot)| self.help_slot(slot as usize, |_| true))
    }

    fn help_slot(&self, i: usize, wanted: impl Fn(&SplitPoint) -> bool) -> bool {
        use std::sync::atomic::Ordering;
        // Most slots are empty: a plain look keeps every scan off the guards' shared lines.
        if self.split_ptr[i].load(Ordering::Relaxed).is_null() {
            return false;
        }
        self.split_guard[i].fetch_add(1, Ordering::SeqCst);
        let p = self.split_ptr[i].load(Ordering::SeqCst);
        if p.is_null() || !wanted(unsafe { &*p }) {
            self.split_guard[i].fetch_sub(1, Ordering::Release);
            return false;
        }
        let sp = unsafe { &*p };
        sp.active.fetch_add(1, Ordering::AcqRel);
        self.split_guard[i].fetch_sub(1, Ordering::Release);
        let ran = unsafe { help_split(sp) };
        // The owner frees the split the moment `active` reads zero, so take the handle first.
        let waiter = sp.waiter.clone();
        if sp.active.fetch_sub(1, Ordering::AcqRel) == 1 {
            waiter.unpark();
        }
        ran
    }

    /// Only splits under `ancestor`: anything else could outlast the result its owner is waiting for.
    fn help_under(&self, ancestor: &AbortFlag) -> bool {
        (0..SPLIT_SLOTS)
            .any(|i| self.help_slot(i, |sp| unsafe { &*sp.group }.descends_from(ancestor)))
    }

    fn worker_loop(&self) {
        use std::sync::atomic::Ordering;
        let mut q = self.sleep.lock().unwrap();
        loop {
            if self.stop.load(Ordering::Relaxed) {
                return;
            }
            let published = *q;
            drop(q);
            let helped = self.try_help_splits();
            q = self.sleep.lock().unwrap();
            if helped || *q != published {
                continue;
            }
            if self.stop.load(Ordering::Relaxed) {
                return;
            }
            self.idle.fetch_add(1, Ordering::Relaxed);
            q = self.cv.wait(q).unwrap();
            self.idle.fetch_sub(1, Ordering::Relaxed);
        }
    }

    fn shutdown(&self) {
        let _q = self.sleep.lock().unwrap();
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        drop(_q);
        self.cv.notify_all();
    }
}

#[derive(Clone, Copy)]
struct Selectivity {
    t: f32,
    deep_root: bool,
    /// The warm-up's cut fails high only; a solve that answers with its value cuts both ways, which strays less.
    one_sided: bool,
}

impl Selectivity {
    /// For a solve whose value is the answer.
    fn valued(t: f32, root: &Board) -> Selectivity {
        Selectivity {
            t,
            deep_root: root.empty_count() >= 25,
            one_sided: false,
        }
    }

    /// For the warm-up of an exact solve.
    fn warm(t: f32, root: &Board) -> Selectivity {
        Selectivity {
            one_sided: cfg!(not(feature = "nnue-order")),
            ..Selectivity::valued(t, root)
        }
    }

    fn probe_depth(self, empties: u8) -> u8 {
        match (self.deep_root, empties >= 20) {
            (false, _) => 3,
            (true, true) => 6,
            (true, false) => 2,
        }
    }
}

fn selective_sigma(empties: u8, pc: u8) -> f32 {
    let e = (empties as f32).clamp(14.0, 30.0);
    let p = (pc as f32).clamp(2.0, 10.0);
    let s = 7.246577 + 0.020516 * e - 0.438464 * p - 0.004024 * e * e
        + 0.000167 * p * p
        + 0.009864 * e * p;
    s.max(1.0)
}

/// Nodes with this many empties or fewer are cut on the endgame network's word, the rest on the NNUE's.
#[cfg(not(feature = "nnue-order"))]
const NET_CUT_MAX_EMPTIES: u8 = 20;
#[cfg(not(feature = "nnue-order"))]
const CUT_EPS: f32 = 1.0 / 256.0;

/// How far an exact score lands from a two-ply value, fitted on the nodes the selective rungs visit.
#[cfg(not(feature = "nnue-order"))]
struct CutModel {
    /// On one, the empties, odd empties and an expected cut node.
    mean: [f32; 4],
    ln_sigma: [f32; 4],
    /// How far under the goal a static value is still worth a two-ply one, at an expected all and an expected cut node.
    screen: [f32; 2],
}

#[cfg(not(feature = "nnue-order"))]
const NET_CUT: CutModel = CutModel {
    mean: [-1.1595, -0.0639, 1.3926, 2.6463],
    ln_sigma: [2.1572, -0.0308, 0.0516, -0.0634],
    screen: [8.8, 18.6],
};
#[cfg(not(feature = "nnue-order"))]
const NNUE_CUT: CutModel = CutModel {
    mean: [-0.2628, -0.0272, -0.0022, 3.0642],
    ln_sigma: [1.3766, -0.0135, 0.1673, 0.2679],
    screen: [3.7, 20.6],
};

#[cfg(not(feature = "nnue-order"))]
impl CutModel {
    /// What a two-ply value must clear the window by at confidence `t`, which grows with the empties: a wrong cut there
    /// reaches the root more often.
    fn margin(&self, t: f32, empties: u8, cut_node: bool) -> f32 {
        let x = [
            1.0,
            empties as f32,
            f32::from(empties & 1),
            f32::from(u8::from(cut_node)),
        ];
        let dot = |w: &[f32; 4]| w.iter().zip(&x).map(|(a, b)| a * b).sum::<f32>();
        (t * empties as f32 * (1.0 / 16.0) * dot(&self.ln_sigma).exp() - dot(&self.mean)).max(0.0)
    }
}

const SORT_DEPTH_LADDER: [u8; 64] = build_sort_ladder(SORT_STEPS);

const fn build_sort_ladder(steps: [u8; 3]) -> [u8; 64] {
    let mut t = [0u8; 64];
    let mut e = 0usize;
    while e < 64 {
        t[e] = if e >= steps[2] as usize {
            3
        } else if e >= steps[1] as usize {
            2
        } else if e >= steps[0] as usize {
            1
        } else {
            0
        };
        e += 1;
    }
    t
}

fn child_hash_of(child: &Board) -> u64 {
    zobrist::board_hash(child.player_bb(), child.opponent_bb())
}

/// The lowest of `moves` in the first of `ranks` that holds any, in none of them last; 0 when there is none.
#[inline(always)]
fn first_by_rank(moves: u64, ranks: &[u64; 4]) -> u64 {
    let mut pick = moves;
    for r in ranks.iter().rev() {
        let held = moves & r;
        pick = if held != 0 { held } else { pick };
    }
    pick.isolate_lowest_one()
}

#[inline]
fn parity_of(occupied: u64) -> u8 {
    let empty = !occupied;
    let mut parity = 0u8;
    for (id, mask) in QUADRANT_MASKS {
        if (empty & mask).count_ones() & 1 != 0 {
            parity |= id;
        }
    }
    parity
}

#[inline]
fn quadrant_id(sq: u8) -> u8 {
    const ID: [u8; 64] = {
        let mut t = [0u8; 64];
        let mut sq = 0;
        while sq < 64 {
            t[sq] = 1 << (((sq >> 5) & 1) | (((sq >> 2) & 1) << 1));
            sq += 1;
        }
        t
    };
    ID[(sq & 63) as usize]
}

const QUADRANT_MASKS: [(u8, u64); 4] = [
    (1, 0x0000_0000_0F0F_0F0F), // files 0-3, ranks 0-3
    (2, 0x0F0F_0F0F_0000_0000), // files 4-7, ranks 0-3
    (4, 0x0000_0000_F0F0_F0F0), // files 0-3, ranks 4-7
    (8, 0xF0F0_F0F0_0000_0000), // files 4-7, ranks 4-7
];

const PARITY_ODD_MASK: [u64; 16] = {
    let mut t = [0u64; 16];
    let mut p = 0usize;
    while p < 16 {
        let mut m = 0u64;
        let mut i = 0usize;
        while i < 4 {
            let (id, mask) = QUADRANT_MASKS[i];
            if p & id as usize != 0 {
                m |= mask;
            }
            i += 1;
        }
        t[p] = m;
        p += 1;
    }
    t
};

/// The bytes the solver's table takes at `bits`.
pub fn table_bytes(bits: u32) -> usize {
    (1usize << bits) * std::mem::size_of::<HashSlot>()
}

#[derive(Clone, Copy)]
struct HashEntry {
    black: u64,
    white: u64,
    lower8: i8,
    upper8: i8,
    depth: u8,
    best8: u8,
    flags: u8,
    date: u8,
}

impl HashEntry {
    #[inline]
    fn used(&self) -> bool {
        self.flags & 1 != 0
    }

    #[inline]
    fn is_seed(&self, now: u8) -> bool {
        self.date != now && self.depth >= SEED_MIN_EMPTIES
    }

    #[inline]
    fn lower(&self) -> i32 {
        if self.lower8 == i8::MIN {
            -VALUE_INF
        } else {
            self.lower8 as i32
        }
    }

    #[inline]
    fn upper(&self) -> i32 {
        if self.upper8 == i8::MAX {
            VALUE_INF
        } else {
            self.upper8 as i32
        }
    }

    #[inline]
    fn best(&self) -> Option<Position> {
        (self.best8 < 64).then_some(Position(self.best8))
    }

    #[inline]
    fn matches(&self, board: &Board) -> bool {
        let want = 1 | ((board.player as u8) << 1);
        ((self.black ^ board.black) | (self.white ^ board.white)) == 0 && (self.flags & 3) == want
    }
}

/// A `HashEntry` in three words, the boards mixed with the data word: a read that caught two writes matches no board.
#[repr(align(32))]
struct HashSlot([std::sync::atomic::AtomicU64; 3]);

impl HashSlot {
    #[inline(always)]
    fn load(&self) -> HashEntry {
        use std::sync::atomic::Ordering::Relaxed;
        let [a, b, d] = &self.0;
        let d = d.load(Relaxed);
        let [lower8, upper8, depth, best8, flags, date, ..] = d.to_le_bytes();
        HashEntry {
            black: a.load(Relaxed) ^ d,
            white: b.load(Relaxed) ^ d.rotate_left(32),
            lower8: lower8 as i8,
            upper8: upper8 as i8,
            depth,
            best8,
            flags,
            date,
        }
    }

    #[inline(always)]
    fn store(&self, e: HashEntry) {
        use std::sync::atomic::Ordering::Relaxed;
        let d = u64::from_le_bytes([
            e.lower8 as u8,
            e.upper8 as u8,
            e.depth,
            e.best8,
            e.flags,
            e.date,
            0,
            0,
        ]);
        let [a, b, w] = &self.0;
        a.store(e.black ^ d, Relaxed);
        b.store(e.white ^ d.rotate_left(32), Relaxed);
        w.store(d, Relaxed);
    }
}

struct HashTable {
    mask: u64,
    date: std::sync::atomic::AtomicU8,
    slots: crate::zeroed::ZeroedTable<HashSlot>,
    /// A solve has run since the last wipe; a table never written is all zero already, and
    /// wiping it would make the OS map every page of it.
    written: bool,
}

impl HashTable {
    fn new(bit_size: u32) -> HashTable {
        let slots = crate::zeroed::ZeroedTable::new(1usize << bit_size);
        HashTable {
            mask: ((slots.len() >> 1) - 1) as u64,
            date: std::sync::atomic::AtomicU8::new(1),
            slots,
            written: false,
        }
    }

    #[inline]
    fn date(&self) -> u8 {
        self.date.load(std::sync::atomic::Ordering::Relaxed)
    }

    #[inline(always)]
    fn pair(&self, hash: u64) -> (&HashSlot, &HashSlot) {
        let base = ((hash & self.mask) as usize) << 1;
        debug_assert!(base + 1 < self.slots.len());
        unsafe {
            (
                self.slots.get_unchecked(base),
                self.slots.get_unchecked(base + 1),
            )
        }
    }

    #[inline(always)]
    fn prefetch(&self, hash: u64) {
        prefetch(self.pair(hash).0);
    }

    fn wipe(&mut self, threads: usize) {
        if !std::mem::take(&mut self.written) {
            return;
        }
        let clear = |slots: &mut [HashSlot]| {
            for w in slots.iter_mut().flat_map(|s| s.0.iter_mut()) {
                *w.get_mut() = 0;
            }
        };
        if threads <= 1 {
            clear(&mut self.slots);
            return;
        }
        let chunk = self.slots.len().div_ceil(threads);
        std::thread::scope(|scope| {
            for slots in self.slots.chunks_mut(chunk) {
                scope.spawn(move || clear(slots));
            }
        });
    }

    #[inline]
    fn get(&self, board: &Board, hash: u64) -> Option<HashEntry> {
        let (s0, s1) = self.pair(hash);
        let e0 = s0.load();
        if e0.matches(board) {
            return Some(e0);
        }
        let e1 = s1.load();
        e1.matches(board).then_some(e1)
    }

    fn update(
        &self,
        board: &Board,
        hash: u64,
        alpha: i32,
        beta: i32,
        value: i32,
        best: Option<Position>,
    ) {
        let best8 = best.map_or(255, |p| p.index());
        let now = self.date();
        let (s0, s1) = self.pair(hash);
        let (e0, e1) = (s0.load(), s1.load());
        let fresh = HashEntry {
            black: board.black,
            white: board.white,
            lower8: if value > alpha { value as i8 } else { i8::MIN },
            upper8: if value < beta { value as i8 } else { i8::MAX },
            depth: board.empty_count(),
            best8,
            flags: 1 | ((board.player as u8) << 1),
            date: now,
        };
        let (slot, mut e) = if e0.matches(board) {
            (s0, e0)
        } else if e1.matches(board) {
            (s1, e1)
        } else {
            let (victim, old) = if e0.depth <= e1.depth {
                (s0, e0)
            } else {
                (s1, e1)
            };
            if !old.used() || old.depth <= board.empty_count() {
                victim.store(fresh);
            }
            return;
        };
        if e.is_seed(now) {
            slot.store(fresh);
            return;
        }
        if value < beta && (value as i8) < e.upper8 {
            e.upper8 = value as i8;
        }
        if value > alpha && (value as i8) > e.lower8 {
            e.lower8 = value as i8;
        }
        if best8 != 255 {
            e.best8 = best8;
        }
        e.date = now;
        slot.store(e);
    }

    fn demote_to_seeds(&self) {
        let next = self.date().wrapping_add(1).max(1);
        self.date.store(next, std::sync::atomic::Ordering::Relaxed);
    }

    /// Older entries turn into seeds by date; only a date near wrapping (a solve takes a few) forces a wipe.
    fn clear(&mut self, threads: usize) {
        if self.date() >= u8::MAX - 16 {
            self.wipe(threads);
            self.date.store(1, std::sync::atomic::Ordering::Relaxed);
        } else {
            self.demote_to_seeds();
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndSolverMode {
    WinLossDraw,
    WinDraw,
    DrawLoss,
    Perfect,
}

#[derive(Debug, Clone)]
pub struct EndSolverResult {
    pub best_move: Option<Position>,
    pub value: i32,
    pub nodes: u64,
}

pub type NnueProbe = (
    std::sync::Arc<crate::nnue::Nnue>,
    std::sync::Arc<crate::midgame::SharedTt>,
);

/// An entry of a worker's private cache; `best8` is the move plus one, 0 for none.
#[derive(Clone, Copy)]
#[repr(C, packed)]
struct L4Entry {
    player: u64,
    opponent: u64,
    lower: i8,
    upper: i8,
    best8: u8,
}

const _: () = assert!(std::mem::size_of::<L4Entry>() == 19);

const L4_EMPTY: L4Entry = L4Entry {
    player: 0,
    opponent: 0,
    lower: 0,
    upper: 0,
    best8: 0,
};

#[inline(always)]
fn cache_slot(cache: &[L4Entry], hash: u64) -> &L4Entry {
    unsafe { cache.get_unchecked((hash as usize) & (cache.len() - 1)) }
}

#[inline]
fn cache_cut(
    cache: &[L4Entry],
    hash: u64,
    player: u64,
    opponent: u64,
    alpha: i32,
    beta: i32,
) -> Option<i32> {
    let e = cache_slot(cache, hash);
    if e.player == player && e.opponent == opponent {
        if (e.lower as i32) >= beta {
            return Some(e.lower as i32);
        }
        if (e.upper as i32) <= alpha {
            return Some(e.upper as i32);
        }
    }
    None
}

#[inline]
fn cache_store(
    cache: &mut [L4Entry],
    hash: u64,
    player: u64,
    opponent: u64,
    alpha: i32,
    beta: i32,
    score: i32,
    best: Option<Position>,
) {
    let idx = (hash as usize) & (cache.len() - 1);
    let e = unsafe { cache.get_unchecked_mut(idx) };
    if e.player != player || e.opponent != opponent {
        *e = L4Entry {
            player,
            opponent,
            lower: i8::MIN,
            upper: i8::MAX,
            best8: 0,
        };
    }
    if score > alpha {
        e.lower = e.lower.max(score as i8);
    }
    if score < beta {
        e.upper = e.upper.min(score as i8);
    }
    if let Some(b) = best {
        e.best8 = b.index() + 1;
    }
}

/// `T` must be valid as all zeros.
fn zeroed_vec<T>(len: usize) -> Vec<T> {
    let layout = std::alloc::Layout::array::<T>(len).expect("table size overflow");
    unsafe {
        let p = std::alloc::alloc_zeroed(layout) as *mut T;
        assert!(!p.is_null(), "table allocation failed");
        Vec::from_raw_parts(p, len, len)
    }
}

pub struct Solver {
    hash_table: HashTable,
    threads: usize,
    nnue: Option<NnueProbe>,
    scratch: Option<Scratch>,
    /// Set between games.
    wipe: bool,
    budget: Option<std::sync::Arc<ThreadBudget>>,
    budget_handles: Vec<std::thread::JoinHandle<()>>,
    stop: Option<StopHandle>,
    /// The warm-up rung a cut solve finished, which beats the midgame backup as its move.
    pub warm_rung: Option<(i32, Option<Position>)>,
    only_rung: Option<f32>,
    center: Option<i32>,
    center_width: Option<i32>,
    exact_from: Option<i32>,
}

struct Worker<'a> {
    nodes: u64,
    l4: Vec<L4Entry>,
    l56: Vec<L4Entry>,
    l78: Vec<L4Entry>,
    nw: Vec<L4Entry>,
    order_ix: OrderIndices,
    tt: &'a HashTable,
    abort: &'a AbortFlag<'a>,
    budget: &'a ThreadBudget,
    stop: Option<&'a StopHandle>,
    best: Option<Position>,
    warm_score: Option<i32>,
    selective: Option<Selectivity>,
    nnue: Option<NnueProbe>,
}

impl<'a> Worker<'a> {
    fn into_scratch(self) -> Scratch {
        Scratch {
            l4: self.l4,
            l56: self.l56,
            l78: self.l78,
            nw: self.nw,
        }
    }

    fn with_tables(
        tt: &'a HashTable,
        budget: &'a ThreadBudget,
        abort: &'a AbortFlag<'a>,
        sc: Scratch,
    ) -> Worker<'a> {
        Worker {
            tt,
            stop: None,
            nodes: 0,
            best: None,
            warm_score: None,
            selective: None,
            order_ix: OrderIndices::ZERO,
            nnue: None,
            l56: sc.l56,
            l78: sc.l78,
            nw: sc.nw,
            l4: sc.l4,
            budget,
            abort,
        }
    }

    /// `(lower, upper, best move)` for a 7-10 empties position the table does not hold.
    #[inline]
    #[allow(clippy::type_complexity)]
    fn l78_probe(
        &self,
        hash: u64,
        player: u64,
        opponent: u64,
    ) -> Option<(i32, i32, Option<Position>)> {
        let e = cache_slot(&self.l78, hash);
        if e.player != player || e.opponent != opponent {
            return None;
        }
        let lo = if e.lower == i8::MIN {
            -VALUE_INF
        } else {
            e.lower as i32
        };
        let hi = if e.upper == i8::MAX {
            VALUE_INF
        } else {
            e.upper as i32
        };
        Some((lo, hi, e.best8.checked_sub(1).map(Position)))
    }

    #[inline]
    fn should_abort(&mut self) -> bool {
        if self.abort.aborted() {
            return true;
        }
        self.stop.is_some_and(|s| s.is_stopped())
    }
}

impl Drop for Solver {
    fn drop(&mut self) {
        self.drop_budget();
    }
}

impl Solver {
    pub fn new(bit_size: u32) -> Solver {
        Solver {
            hash_table: HashTable::new(bit_size),
            threads: 1,
            nnue: None,
            scratch: None,
            wipe: true,
            budget: None,
            budget_handles: Vec::new(),
            stop: None,
            warm_rung: None,
            only_rung: None,
            center: None,
            center_width: None,
            exact_from: None,
        }
    }

    pub fn table_move(&self, board: &Board) -> Option<Position> {
        let hash = zobrist::board_hash(board.player_bb(), board.opponent_bb());
        self.hash_table.get(board, hash)?.best()
    }

    fn ensure_budget(&mut self, extra: usize) -> std::sync::Arc<ThreadBudget> {
        if self.budget.as_ref().is_none_or(|b| b.pool.workers != extra) {
            self.drop_budget();
            let b = std::sync::Arc::new(ThreadBudget::new(extra));
            for _ in 0..extra {
                let bc = std::sync::Arc::clone(&b);
                self.budget_handles
                    .push(std::thread::spawn(move || bc.pool.worker_loop()));
            }
            self.budget = Some(b);
        }
        std::sync::Arc::clone(self.budget.as_ref().unwrap())
    }

    fn drop_budget(&mut self) {
        if let Some(b) = self.budget.take() {
            b.pool.shutdown();
            for h in self.budget_handles.drain(..) {
                let _ = h.join();
            }
        }
    }

    pub fn set_nnue(
        &mut self,
        nn: std::sync::Arc<crate::nnue::Nnue>,
        tt: std::sync::Arc<crate::midgame::SharedTt>,
    ) {
        self.nnue = Some((nn, tt));
    }

    /// Makes the next solve start from empty tables, as between games.
    pub fn clear_tables(&mut self) {
        self.wipe = true;
    }

    pub fn set_stop(&mut self, stop: Option<StopHandle>) {
        self.stop = stop;
    }

    pub fn set_threads(&mut self, threads: usize) {
        self.threads = threads.max(1);
    }

    pub fn solve(&mut self, mode: EndSolverMode, board: &Board) -> EndSolverResult {
        self.solve_with_eval(mode, board, None)
    }

    /// The value of one selective rung alone (`t` as in `SELECTIVE_LADDER`), not an exact solve.
    pub fn solve_selective(&mut self, board: &Board, t: f32, ev: &OrderEval) -> EndSolverResult {
        self.only_rung = Some(t);
        let r = self.solve_with_eval(EndSolverMode::Perfect, board, Some(ev));
        self.only_rung = None;
        r
    }

    /// `solve_selective` with its first window centred on `center` instead of the evaluator's guess.
    pub fn solve_selective_around(
        &mut self,
        board: &Board,
        t: f32,
        ev: &OrderEval,
        center: i32,
    ) -> EndSolverResult {
        self.center = Some(center);
        let r = self.solve_selective(board, t, ev);
        self.center = None;
        r
    }

    /// `solve_selective_around` with a first window of `width` either side instead of `VALUED_ASPIRATION_WIDTH`.
    pub fn solve_selective_around_width(
        &mut self,
        board: &Board,
        t: f32,
        ev: &OrderEval,
        center: i32,
        width: i32,
    ) -> EndSolverResult {
        self.center_width = Some(width);
        let r = self.solve_selective_around(board, t, ev, center);
        self.center_width = None;
        r
    }

    /// An exact solve that skips the selective warm-up, starting its window at `from`.
    pub fn solve_exact_from(
        &mut self,
        board: &Board,
        ev: &OrderEval,
        from: i32,
    ) -> EndSolverResult {
        self.exact_from = Some(from);
        let r = self.solve_with_eval(EndSolverMode::Perfect, board, Some(ev));
        self.exact_from = None;
        r
    }

    /// With an evaluator, solves from `SELECTIVE_PASS_MIN_EMPTIES` up start from a selective warm-up.
    pub fn solve_with_eval(
        &mut self,
        mode: EndSolverMode,
        board: &Board,
        ev: Option<&OrderEval>,
    ) -> EndSolverResult {
        self.warm_rung = None;
        if !board.check_all() {
            // The side to move passes; the game goes on unless the opponent cannot move either.
            let mut passed = *board;
            passed.pass();
            if !passed.check_all() {
                return EndSolverResult {
                    best_move: None,
                    value: final_score(board),
                    nodes: 0,
                };
            }
            let mirrored = match mode {
                EndSolverMode::WinDraw => EndSolverMode::DrawLoss,
                EndSolverMode::DrawLoss => EndSolverMode::WinDraw,
                m => m,
            };
            let r = self.solve_with_eval(mirrored, &passed, ev);
            return EndSolverResult {
                best_move: None,
                value: -r.value,
                nodes: r.nodes,
            };
        }

        let t_clear = crate::time::Instant::now();
        let budget_arc = self.ensure_budget(self.threads - 1);
        let mut root = self.scratch.take().unwrap_or_else(Scratch::new);
        if std::mem::take(&mut self.wipe) {
            self.hash_table.wipe(self.threads);
            root.wipe();
            budget_arc.scratch.lock().unwrap().clear();
        } else {
            self.hash_table.clear(self.threads);
        }
        self.hash_table.written = true;
        CLEAR_NS.fetch_add(
            t_clear.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );

        let budget: &ThreadBudget = &budget_arc;
        let tt = &self.hash_table;
        let stop_ref = self.stop.as_ref();
        let root_abort = AbortFlag::root();
        let (value, nodes, best, root_back, warm) = 'run: {
            let mut w = Worker::with_tables(tt, budget, &root_abort, root);
            w.stop = stop_ref;
            w.nnue = self.nnue.clone();
            let mut b = *board;
            if let (Some(t), Some(e)) = (self.only_rung, ev) {
                let guess = self.center.unwrap_or_else(|| w.estimate_score(board, e));
                w.selective = Some(Selectivity::valued(t, board));
                let width = self.center_width.unwrap_or(VALUED_ASPIRATION_WIDTH);
                let s = w.aspiration_width(&mut b, guess, width, ev);
                w.selective = None;
                w.tt.demote_to_seeds();
                break 'run (s, w.nodes, w.best, w.into_scratch(), None);
            }
            let mut warm = None;
            if let Some(g) = self.exact_from {
                w.warm_score = Some(g - (g & 1));
            } else if let Some(e) = ev.filter(|_| board.empty_count() >= SELECTIVE_PASS_MIN_EMPTIES)
            {
                let mut guess = w.estimate_score(board, e);
                for t in SELECTIVE_LADDER {
                    w.selective = Some(Selectivity::warm(t, board));
                    let mut sb = *board;
                    let s = w.aspiration_width(&mut sb, guess, WARM_ASPIRATION_WIDTH, ev);
                    w.selective = None;
                    if t >= WARM_FALLBACK_T && s != ABORTED {
                        warm = Some((s, w.best));
                    }
                    guess = s - (s & 1);
                    w.tt.demote_to_seeds();
                    w.warm_score = Some(guess);
                }
                w.tt.demote_to_seeds();
            }

            let v = match mode {
                EndSolverMode::WinLossDraw => w.pvs_root(&mut b, -1, 1, ev),
                EndSolverMode::WinDraw => w.pvs_root(&mut b, 0, 1, ev),
                EndSolverMode::DrawLoss => w.pvs_root(&mut b, -1, 0, ev),
                EndSolverMode::Perfect => w.perfect(&mut b, ev),
            };
            (v, w.nodes, w.best, w.into_scratch(), warm)
        };
        self.scratch = Some(root_back);
        self.warm_rung = warm;

        EndSolverResult {
            best_move: best,
            value,
            nodes,
        }
    }
}

impl Worker<'_> {
    fn seed_search(
        &mut self,
        board: &Board,
        hash: u64,
        ev: &OrderEval,
        ix: &OrderIndexer,
        indices: &mut OrderIndices,
        depth: u8,
        alpha: f32,
        beta: f32,
    ) -> f32 {
        self.nodes += 1;

        if let Some(v) = wipeout_score(board.player_bb(), board.opponent_bb()) {
            return v as f32;
        }
        if depth == 0 {
            return board_value(ev, board, indices);
        }

        let mut tt_move: Option<Position> = None;
        if let Some(e) = self.tt.get(board, hash) {
            tt_move = e.best();
            if !e.is_seed(self.tt.date()) && e.lower() >= e.upper() {
                return e.lower() as f32;
            }
        }

        let moves = board.movable();
        if moves == 0 {
            let mut child = *board;
            child.pass();
            if child.movable() == 0 {
                return final_score(board) as f32;
            }
            return -self.seed_search(
                &child,
                zobrist::board_hash(board.opponent_bb(), board.player_bb()),
                ev,
                ix,
                indices,
                depth,
                -beta,
                -alpha,
            );
        }

        let mover = board.player();
        let mut children = [(Position(0), *board, 0u64, 0u64, 0i32); 34];
        let mut n = 0usize;
        let mut m = moves;
        while m != 0 {
            let sq = m.trailing_zeros() as u8;
            m &= m - 1;
            let pos = Position(sq);
            let mut child = *board;
            let flipped = child.make_move_bits(pos);
            let child_hash = zobrist::board_hash(
                board.opponent_bb() ^ flipped,
                board.player_bb() | flipped | pos.to_bit(),
            );
            let key = if child.player_bb() == 0 || Some(pos) == tt_move {
                i32::MIN
            } else if depth >= 2 {
                let saved = *indices;
                ix.apply(indices, pos, flipped, mover);
                let v = (board_value(ev, &child, indices) * 8.0) as i32;
                *indices = saved;
                v
            } else {
                0
            };
            children[n] = (pos, child, child_hash, flipped, key);
            n += 1;
        }
        let children = &mut children[..n];
        if depth >= 2 || tt_move.is_some() {
            children.sort_unstable_by_key(|c| c.4);
        }

        let mut alpha = alpha;
        let mut best_val = f32::NEG_INFINITY;
        for (pos, child, child_hash, flipped, _) in children.iter() {
            let saved = *indices;
            ix.apply(indices, *pos, *flipped, mover);
            let v = -self.seed_search(
                child,
                *child_hash,
                ev,
                ix,
                indices,
                depth - 1,
                -beta,
                -alpha,
            );
            *indices = saved;
            if v > best_val {
                best_val = v;
                if v > alpha {
                    alpha = v;
                }
            }
            if alpha >= beta {
                break;
            }
        }

        best_val
    }

    fn perfect(&mut self, board: &mut Board, ev: Option<&OrderEval>) -> i32 {
        if let Some(score) = self.warm_score {
            return self.aspiration_width(board, score, EXACT_ASPIRATION_WIDTH, ev);
        }

        let mut val = self.pvs_root(board, -1, 1, ev);
        if val == ABORTED {
            return ABORTED;
        }
        if val > 0 {
            let bound = val + 8;
            // One below the proven bound: at the bound itself a move that only fails low reads as reaching it.
            val = self.pvs_root(board, val - 1, bound, ev);
            if val == ABORTED {
                return ABORTED;
            }
            if val >= bound {
                val = self.pvs_root(board, val - 1, 64, ev);
            }
        } else if val < 0 {
            let bound = val - 8;
            val = self.pvs_root(board, bound, val, ev);
            if val == ABORTED {
                return ABORTED;
            }
            // At -64 the value is already exact, and (-64, -64) is an empty window that reads whatever the table holds.
            if val <= bound && val > -64 {
                val = self.pvs_root(board, -64, val, ev);
            }
        }
        val
    }

    fn estimate_score(&mut self, board: &Board, e: &OrderEval) -> i32 {
        let ix = e.indexer();
        let mut indices = ix.init(board.black, board.white);
        let hash = zobrist::board_hash(board.player_bb(), board.opponent_bb());
        let depth = ESTIMATE_DEPTH.min(board.empty_count());
        let v = self.seed_search(
            board,
            hash,
            e,
            ix,
            &mut indices,
            depth,
            f32::NEG_INFINITY,
            f32::INFINITY,
        );
        let rounded = (v / 2.0).round() as i32 * 2;
        rounded.clamp(-62, 62)
    }

    fn aspiration_width(
        &mut self,
        board: &mut Board,
        mut score: i32,
        width: i32,
        ev: Option<&OrderEval>,
    ) -> i32 {
        let mut left = width;
        let mut right = width;
        for _ in 0..12 {
            let lo = (score - left).max(-64);
            let hi = (score + right).min(64);
            if lo >= hi || (lo <= -64 && hi >= 64) {
                break;
            }
            let val = self.pvs_root(board, lo, hi, ev);
            if val == ABORTED {
                return ABORTED;
            }
            if val <= lo && lo > -64 {
                score = val;
                left = (left * 2).min(128);
                // One above, so an upper bound that is the value itself lands inside.
                right = 1;
            } else if val >= hi && hi < 64 {
                score = val;
                left = 1;
                right = (right * 2).min(128);
            } else {
                return val;
            }
        }
        self.pvs_root(board, -64, 64, ev)
    }

    fn pvs_root(
        &mut self,
        board: &mut Board,
        alpha: i32,
        beta: i32,
        ev: Option<&OrderEval>,
    ) -> i32 {
        let mut lower = alpha;
        let upper = beta;
        let hash = zobrist::board_hash(board.player_bb(), board.opponent_bb());

        self.nodes += 1;

        if let Some(e) = ev.filter(|_| board.empty_count() >= PVS_LIMIT) {
            self.order_ix = e.indexer().init(board.black, board.white);
        }
        let root_mover = board.player();

        let mut moves = MoveBuf::new();
        let tt_best = self.tt.get(board, hash).and_then(|e| e.best());
        self.gen_moves(board, &mut moves);
        self.score_moves(board, &mut moves, tt_best, ev, i32::MIN / 2);
        if moves.is_empty() {
            return final_score(board);
        }
        moves.sort_by_key(|m| m.value);

        let mut best = moves[0].pos;
        let mut max;

        {
            let m0 = moves[0];
            let mut child = m0.child(board);
            let ch = child_hash_of(&child);
            max = -self.pvs_ordered(&mut child, ch, -upper, -lower, false, ev, m0, root_mover);
            if max == -ABORTED {
                return ABORTED;
            }
            if max > lower {
                lower = max;
            }
        }

        if moves.len() > 2 && board.empty_count() >= PARALLEL_MIN_EMPTIES && lower < upper {
            if let Some((val, bpos)) = self.split_siblings(board, &moves[1..], lower, upper, ev) {
                if val == ABORTED {
                    return ABORTED;
                }
                if val > max {
                    max = val;
                    if let Some(p) = bpos {
                        best = p;
                    }
                }
                self.tt.update(board, hash, alpha, beta, max, Some(best));
                self.best = Some(best);
                return max;
            }
        }

        for m in &moves[1..] {
            if lower >= upper {
                break;
            }
            let mut child = m.child(board);
            let ch = child_hash_of(&child);
            let mut val =
                -self.pvs_ordered(&mut child, ch, -lower - 1, -lower, true, ev, *m, root_mover);
            if val == -ABORTED {
                return ABORTED;
            }
            if lower < val && val < upper {
                val = -self.pvs_ordered(&mut child, ch, -upper, -val, false, ev, *m, root_mover);
                if val == -ABORTED {
                    return ABORTED;
                }
            }
            if val > max {
                max = val;
                best = m.pos;
                if max > lower {
                    lower = max;
                }
            }
        }
        self.tt.update(board, hash, alpha, beta, max, Some(best));
        self.best = Some(best);
        max
    }

    fn split_siblings(
        &mut self,
        parent: &Board,
        siblings: &[ScoredMove],
        lower: i32,
        upper: i32,
        ev: Option<&OrderEval>,
    ) -> Option<(i32, Option<Position>)> {
        use std::sync::atomic::{AtomicI32, AtomicU64, AtomicUsize, Ordering};

        let pool = &self.budget.pool;
        if pool.workers == 0 {
            return None;
        }
        let group = AbortFlag::child(self.abort);
        let sp = SplitPoint {
            board: *parent,
            moves: siblings.as_ptr(),
            n_moves: siblings.len(),
            upper,
            selective: self.selective,
            nnue: self.nnue.clone(),
            tt: self.tt,
            ev: ev.map_or(std::ptr::null(), |e| e),
            group: (&group as *const AbortFlag<'_>).cast(),
            stop: self.stop.map_or(std::ptr::null(), |s| s),
            budget: self.budget,
            cursor: AtomicUsize::new(0),
            shared_lower: AtomicI32::new(lower),
            active: AtomicUsize::new(0),
            merge: std::sync::Mutex::new(SplitMerge {
                max: i32::MIN,
                best_val: i32::MIN,
                best: None,
                aborted: false,
            }),
            nodes: AtomicU64::new(0),
            waiter: std::thread::current(),
        };
        let slot = pool.register_split(&sp);
        // A helper's cut must stop the owner's own child too, or the owner finishes a refuted subtree.
        let outer = self.abort;
        self.abort = unsafe { std::mem::transmute::<&AbortFlag<'_>, &AbortFlag<'_>>(&group) };

        let mut unwound = false;
        let mut cut_short = false;
        loop {
            if group.aborted() {
                cut_short = true;
                break;
            }
            let cur = sp.shared_lower.load(Ordering::Relaxed);
            if cur >= upper {
                break;
            }
            let idx = sp.cursor.fetch_add(1, Ordering::Relaxed);
            if idx >= sp.n_moves {
                break;
            }
            let m = siblings[idx];
            let mut child = m.child(parent);
            let ch = child_hash_of(&child);
            let mover = parent.player();
            let mut val = -self.pvs_ordered(&mut child, ch, -cur - 1, -cur, true, ev, m, mover);
            if cur < val && val < upper {
                val = -self.pvs_ordered(&mut child, ch, -upper, -val, false, ev, m, mover);
            }
            if val == -ABORTED {
                unwound = outer.aborted() || self.stop.is_some_and(|s| s.is_stopped());
                cut_short = true;
                break;
            }
            if val > cur {
                sp.shared_lower.fetch_max(val, Ordering::Relaxed);
            }
            split_merge(&sp, val, cur, m.pos);
            if val >= upper {
                ABORT_FIRED.fetch_add(1, Ordering::Relaxed);
                group.abort();
                break;
            }
        }
        self.abort = outer;
        sp.cursor.store(sp.n_moves, Ordering::Release);
        if let Some(i) = slot {
            pool.unregister_split(i, &sp);
        }
        while sp.active.load(Ordering::Acquire) != 0 {
            if !pool.help_under(&group) {
                owner_pause();
            }
        }

        self.nodes += sp.nodes.load(Ordering::Relaxed);
        let mg = *sp.merge.lock().unwrap();
        if unwound || ((mg.aborted || cut_short) && mg.max < upper) {
            return Some((ABORTED, mg.best));
        }
        Some((mg.max, mg.best))
    }

    /// Enhanced transposition cutoff: a child the table already proves good enough.
    #[inline(always)]
    fn etc_cut(&mut self, board: &Board, moves: &MoveBuf, upper: i32) -> Option<i32> {
        for m in moves.iter() {
            self.nodes += 1;
            let child = m.child(board);
            if let Some(e) = self.tt.get(&child, child_hash_of(&child)) {
                if !e.is_seed(self.tt.date()) && -e.upper() >= upper {
                    return Some(-e.upper());
                }
            }
        }
        None
    }

    fn pvs(
        &mut self,
        board: &mut Board,
        hash: u64,
        alpha: i32,
        beta: i32,
        passed: bool,
        cut_node: bool,
        ev: Option<&OrderEval>,
    ) -> i32 {
        let mut lower = alpha;
        let mut upper = beta;

        self.nodes += 1;
        if self.should_abort() {
            return ABORTED;
        }
        let mover = board.player();

        if let Some(v) = wipeout_score(board.player_bb(), board.opponent_bb()) {
            return v;
        }
        let entry = self.tt.get(board, hash);
        if let Some(e) = entry.filter(|e| !e.is_seed(self.tt.date())) {
            let mut unused = false;
            if let Some(v) = narrow(&mut lower, &mut upper, &mut unused, e.lower(), e.upper()) {
                return v;
            }
        }

        let (player, opponent) = (board.player_bb(), board.opponent_bb());
        if let Some(bound) = stability_cut(player, opponent, board.empty_count(), lower) {
            return bound;
        }

        if let (Some(sel), Some(e)) = (self.selective, ev) {
            if board.empty_count() >= SELECTIVE_MIN_EMPTIES && upper - lower <= 1 {
                if let Some(v) = self.selective_cut(board, hash, e, sel, lower, upper, cut_node) {
                    return v;
                }
            }
        }

        let mut moves = MoveBuf::new();
        self.gen_moves(board, &mut moves);

        if moves.is_empty() {
            if passed {
                return final_score(board);
            }
            board.pass();
            let val = -self.pvs(
                board,
                zobrist::board_hash(board.opponent_bb(), board.player_bb()),
                -upper,
                -lower,
                true,
                !cut_node,
                ev,
            );
            board.pass();
            if val == -ABORTED {
                return ABORTED;
            }
            self.tt.update(board, hash, alpha, beta, val, None);
            return val;
        }

        if moves.iter().any(|m| m.child(board).player_bb() == 0) {
            self.tt.update(board, hash, alpha, beta, 64, None);
            return 64;
        }

        if board.empty_count() == PVS_LIMIT {
            if let Some(v) = self.null_window_etc(player, opponent, &moves, lower, upper) {
                return v;
            }
        } else if board.empty_count() > PVS_LIMIT {
            if let Some(v) = self.etc_cut(board, &moves, upper) {
                return v;
            }
        }

        let mut max = i32::MIN;
        let mut best = None;

        let tt_best = entry.and_then(|e| e.best());

        if !cut_node
            && upper - lower == 1
            && self.budget.pool.may_split(board.empty_count())
            && board.empty_count() <= SPEC_SPLIT_MAX_EMPTIES
            && moves.len() > 2
            && self.budget.pool.workers > 0
        {
            let by_mobility = self.expects_all(board, tt_best.is_some(), lower, ev);
            self.score_moves(
                board,
                &mut moves,
                tt_best,
                ev.filter(|_| !by_mobility),
                lower,
            );
            moves.sort_unstable_by_key(|m| m.value);
            if let Some((val, bpos)) = self.split_siblings(board, &moves, lower, upper, ev) {
                if val == ABORTED {
                    return ABORTED;
                }
                self.tt.update(board, hash, alpha, beta, val, bpos);
                return val;
            }
        }

        if let Some(bpos) = tt_best {
            if let Some(idx) = moves.iter().position(|m| m.pos == bpos) {
                let m = moves.swap_remove(idx);
                let mut child = m.child(board);
                let ch = child_hash_of(&child);
                max = self.descend_ordered(&mut child, ch, -upper, -lower, !cut_node, ev, m, mover);
                if max == ABORTED {
                    return ABORTED;
                }
                best = Some(m.pos);
                if max > lower {
                    lower = max;
                }
                if lower >= upper {
                    self.tt.update(board, hash, alpha, beta, max, best);
                    return max;
                }
            }
        }

        let by_mobility = !cut_node
            && upper - lower == 1
            && self.expects_all(board, tt_best.is_some(), lower, ev);
        self.score_moves(board, &mut moves, None, ev.filter(|_| !by_mobility), lower);

        let mut next = 0usize;
        if max == i32::MIN {
            Self::select_next(&mut moves, 0);
            let m = moves[0];
            next = 1;
            let mut child = m.child(board);
            let ch = child_hash_of(&child);
            max = self.descend_ordered(&mut child, ch, -upper, -lower, !cut_node, ev, m, mover);
            if max == ABORTED {
                return ABORTED;
            }
            best = Some(m.pos);
            if max > lower {
                lower = max;
            }
        }

        // A cut node whose first move failed is usually cut by the next one: search that alone first.
        let pool = &self.budget.pool;
        let mut alone =
            usize::from(cut_node && pool.workers > 0 && pool.idle() < IDLE_FOR_NO_LONE_MOVE);
        let mut may_split = pool.may_split(board.empty_count());

        while next < moves.len() {
            if lower >= upper {
                break;
            }
            if may_split && alone == 0 && moves.len() - next > 1 {
                may_split = false;
                moves[next..].sort_unstable_by_key(|m| m.value);
                if let Some((val, bpos)) =
                    self.split_siblings(board, &moves[next..], lower, upper, ev)
                {
                    if val == ABORTED {
                        return ABORTED;
                    }
                    if val > max {
                        max = val;
                        if let Some(p) = bpos {
                            best = Some(p);
                        }
                    }
                    self.tt.update(board, hash, alpha, beta, max, best);
                    return max;
                }
            }
            alone = alone.saturating_sub(1);
            Self::select_next(&mut moves, next);
            let m = moves[next];
            next += 1;
            let mut child = m.child(board);
            let ch = child_hash_of(&child);
            let val = self.with_child_indices(ev, child.empty_count(), m, mover, |w| {
                w.descend_null_window(&mut child, ch, lower, upper, true, ev)
            });
            if val == ABORTED {
                return ABORTED;
            }
            if val > max {
                max = val;
                best = Some(m.pos);
                if max > lower {
                    lower = max;
                }
            }
        }

        self.tt.update(board, hash, alpha, beta, max, best);
        max
    }

    #[inline(always)]
    fn with_child_indices<R>(
        &mut self,
        ev: Option<&OrderEval>,
        child_empties: u8,
        m: ScoredMove,
        mover: Color,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        let Some(e) = ev.filter(|_| child_empties >= PVS_LIMIT) else {
            return f(self);
        };
        let saved = self.order_ix;
        e.indexer()
            .apply(&mut self.order_ix, m.pos, m.flipped, mover);
        let v = f(self);
        self.order_ix = saved;
        v
    }

    fn pvs_ordered(
        &mut self,
        child: &mut Board,
        hash: u64,
        alpha: i32,
        beta: i32,
        cut_node: bool,
        ev: Option<&OrderEval>,
        m: ScoredMove,
        mover: Color,
    ) -> i32 {
        self.with_child_indices(ev, child.empty_count(), m, mover, |w| {
            w.pvs(child, hash, alpha, beta, false, cut_node, ev)
        })
    }

    fn descend_ordered(
        &mut self,
        child: &mut Board,
        hash: u64,
        alpha: i32,
        beta: i32,
        cut_node: bool,
        ev: Option<&OrderEval>,
        m: ScoredMove,
        mover: Color,
    ) -> i32 {
        self.with_child_indices(ev, child.empty_count(), m, mover, |w| {
            w.descend(child, hash, alpha, beta, cut_node, ev)
        })
    }

    #[inline(always)]
    fn descend(
        &mut self,
        child: &mut Board,
        hash: u64,
        alpha: i32,
        beta: i32,
        cut_node: bool,
        ev: Option<&OrderEval>,
    ) -> i32 {
        if child.empty_count() >= PVS_LIMIT {
            let v = self.pvs(child, hash, alpha, beta, false, cut_node, ev);
            if v == ABORTED {
                return ABORTED;
            }
            -v
        } else {
            let (player, opponent, empties) =
                (child.player_bb(), child.opponent_bb(), child.empty_count());
            let parity = parity_of(player | opponent);
            if empties >= NULL_WINDOW_MIN_EMPTIES && beta - alpha == 1 {
                return -self.null_window_root(child, hash, alpha, parity);
            }
            if empties >= MOVE_ORDERING_LIMIT {
                -self.alpha_beta_ordered(
                    player,
                    opponent,
                    empties,
                    child.player,
                    hash,
                    alpha,
                    beta,
                    false,
                    parity,
                    ev,
                    NO_LEGAL_HINT,
                )
            } else {
                -self.alpha_beta(
                    player,
                    opponent,
                    empties,
                    hash,
                    alpha,
                    beta,
                    false,
                    parity,
                    NO_LEGAL_HINT,
                )
            }
        }
    }

    #[inline(always)]
    fn descend_null_window(
        &mut self,
        child: &mut Board,
        hash: u64,
        lower: i32,
        upper: i32,
        cut_node: bool,
        ev: Option<&OrderEval>,
    ) -> i32 {
        let mut val = self.descend(child, hash, -lower - 1, -lower, cut_node, ev);
        if val == ABORTED {
            return ABORTED;
        }
        if lower < val && val < upper {
            val = self.descend(child, hash, -upper, -val, false, ev);
            if val == ABORTED {
                return ABORTED;
            }
        }
        val
    }

    /// Positions from `TT_MIN_EMPTIES` go to the shared table, the rest to the worker's own cache.
    fn ordered_store(
        &mut self,
        use_tt: bool,
        to_move: Color,
        hash: u64,
        player: u64,
        opponent: u64,
        orig_alpha: i32,
        beta: i32,
        value: i32,
        best: Option<Position>,
    ) {
        if use_tt {
            self.tt.update(
                &board_of(player, opponent, to_move),
                hash,
                orig_alpha,
                beta,
                value,
                best,
            );
        } else {
            cache_store(
                &mut self.l78,
                hash,
                player,
                opponent,
                orig_alpha,
                beta,
                value,
                best,
            );
        }
    }

    /// One child at the negated window: ordered search above the limit, plain below.
    #[inline(always)]
    fn child_value(
        &mut self,
        player: u64,
        opponent: u64,
        n_empties: u8,
        to_move: Color,
        m: ScoredMove,
        alpha: i32,
        beta: i32,
        parity: u8,
        ev: Option<&OrderEval>,
    ) -> i32 {
        let (cbp, cbo) = (opponent ^ m.flipped, player | m.flipped | m.pos.to_bit());
        let cp = parity ^ quadrant_id(m.pos.index());
        let ch = zobrist::board_hash(cbp, cbo);
        let ce = n_empties - 1;
        if ce >= MOVE_ORDERING_LIMIT {
            -self.alpha_beta_ordered(
                cbp,
                cbo,
                ce,
                to_move.opponent(),
                ch,
                -beta,
                -alpha,
                false,
                cp,
                ev,
                m.legal,
            )
        } else {
            -self.alpha_beta(cbp, cbo, ce, ch, -beta, -alpha, false, cp, m.legal)
        }
    }

    /// The caller's `[alpha, alpha + 1]` on a child; `PVS_LIMIT - 1` empties also go through the shared table.
    fn null_window_root(&mut self, child: &Board, hash: u64, alpha: i32, parity: u8) -> i32 {
        let (player, opponent, empties) =
            (child.player_bb(), child.opponent_bb(), child.empty_count());
        let shared = empties == PVS_LIMIT - 1;
        if shared {
            if let Some(e) = self
                .tt
                .get(child, hash)
                .filter(|e| !e.is_seed(self.tt.date()))
            {
                if e.lower() > alpha {
                    return e.lower();
                }
                if e.upper() <= alpha {
                    return e.upper();
                }
            }
        }
        let before = self.nodes;
        let legal = bitboard::mobility(player, opponent, bitboard::empty_bb(player, opponent));
        let v = self.null_window(player, opponent, empties, alpha, legal, parity);
        if shared && self.nodes - before >= SHARE_MIN_NODES {
            self.tt.update(child, hash, alpha, alpha + 1, v, None);
        }
        v
    }

    /// `null_window` from its floor up, the plain search below it.
    #[inline(always)]
    fn null_window_child(
        &mut self,
        player: u64,
        opponent: u64,
        n_empties: u8,
        alpha: i32,
        legal: u64,
        parity: u8,
    ) -> i32 {
        if n_empties >= NULL_WINDOW_MIN_EMPTIES {
            -self.null_window(player, opponent, n_empties, alpha, legal, parity)
        } else {
            let hash = zobrist::board_hash(player, opponent);
            -self.alpha_beta(
                player,
                opponent,
                n_empties,
                hash,
                alpha,
                alpha + 1,
                false,
                parity,
                legal,
            )
        }
    }

    /// A null window below `PVS_LIMIT` empties, kept in the worker's own cache alone.
    fn null_window(
        &mut self,
        player: u64,
        opponent: u64,
        n_empties: u8,
        alpha: i32,
        legal: u64,
        parity: u8,
    ) -> i32 {
        #[derive(Clone, Copy)]
        struct Child {
            player: u64,
            opponent: u64,
            legal: u64,
            value: i32,
            sq: u8,
        }
        /// A reply count this low is searched at once, without scoring the rest.
        const FORCED: u32 = 1;

        self.nodes += 1;
        let beta = alpha + 1;
        if legal == 0 {
            let reply = bitboard::mobility(opponent, player, bitboard::empty_bb(player, opponent));
            if reply == 0 {
                return final_score_bb(player, opponent);
            }
            return -self.null_window(opponent, player, n_empties, -beta, reply, parity);
        }
        let hash = zobrist::board_hash(player, opponent);
        if let Some(v) = cache_cut(&self.nw, hash, player, opponent, alpha, beta) {
            return v;
        }
        if let Some(bound) = stability_cut(player, opponent, n_empties, alpha) {
            return bound;
        }

        let ctx = bitboard::FlipCtx::new(player, opponent);
        let empties = bitboard::empty_bb(player, opponent);
        let mut buf = [const { std::mem::MaybeUninit::<Child>::uninit() }; 16];
        let mut n = 0usize;
        let mut m = legal;
        while m != 0 {
            let sq = m.trailing_zeros() as u8;
            m &= m - 1;
            let f = ctx.flip(sq);
            if f == opponent {
                return 64;
            }
            debug_assert!(n < buf.len());
            unsafe { buf.get_unchecked_mut(n) }.write(Child {
                player: opponent ^ f,
                opponent: player | f | (1u64 << sq),
                legal: 0,
                value: 0,
                sq,
            });
            n += 1;
        }
        let children: &mut [Child] =
            unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut Child, n) };
        let mut best = i32::MIN;
        let mut forced = 0usize;

        if n == 1 {
            let c = children[0];
            let l = bitboard::mobility(c.player, c.opponent, empties & !(1u64 << c.sq));
            best = self.null_window_child(
                c.player,
                c.opponent,
                n_empties - 1,
                -beta,
                l,
                parity ^ quadrant_id(c.sq),
            );
            forced = 1;
        } else {
            for k in 0..n {
                let c = unsafe { children.get_unchecked_mut(k) };
                let l = bitboard::mobility(c.player, c.opponent, empties & !(1u64 << c.sq));
                let wm = l.count_ones() + (l & CORNER_MASK).count_ones();
                c.legal = l;
                if wm > FORCED {
                    c.value = child_order_value(c.sq, c.opponent, wm as i32, parity);
                    continue;
                }
                let c = *c;
                children[k] = children[forced];
                forced += 1;
                let v = self.null_window_child(
                    c.player,
                    c.opponent,
                    n_empties - 1,
                    -beta,
                    l,
                    parity ^ quadrant_id(c.sq),
                );
                best = best.max(v);
                if v > alpha {
                    self.nodes += k as u64 + 1;
                    cache_store(&mut self.nw, hash, player, opponent, alpha, beta, v, None);
                    return v;
                }
            }
            self.nodes += n as u64;
        }
        if n_empties >= NULL_WINDOW_ETC_MIN_EMPTIES {
            for c in children[forced..].iter() {
                let e = cache_slot(&self.nw, zobrist::board_hash(c.player, c.opponent));
                if e.player == c.player && e.opponent == c.opponent && i32::from(e.upper) <= -beta {
                    let v = -i32::from(e.upper);
                    cache_store(&mut self.nw, hash, player, opponent, alpha, beta, v, None);
                    return v;
                }
            }
        }
        for i in forced..n {
            let mut first = i;
            for j in i + 1..n {
                if unsafe { children.get_unchecked(j).value < children.get_unchecked(first).value }
                {
                    first = j;
                }
            }
            let c = children[first];
            children[first] = children[i];
            let v = self.null_window_child(
                c.player,
                c.opponent,
                n_empties - 1,
                -beta,
                c.legal,
                parity ^ quadrant_id(c.sq),
            );
            if v > best {
                best = v;
                if v > alpha {
                    break;
                }
            }
        }
        cache_store(
            &mut self.nw,
            hash,
            player,
            opponent,
            alpha,
            beta,
            best,
            None,
        );
        best
    }

    /// The cutoff by children at `PVS_LIMIT` empties, whose bounds are in the worker's own cache.
    #[inline(always)]
    fn null_window_etc(
        &mut self,
        player: u64,
        opponent: u64,
        moves: &MoveBuf,
        lower: i32,
        upper: i32,
    ) -> Option<i32> {
        if upper - lower != 1 {
            return None;
        }
        for m in moves.iter() {
            self.nodes += 1;
            let (cp, co) = (opponent ^ m.flipped, player | m.flipped | m.pos.to_bit());
            let e = cache_slot(&self.nw, zobrist::board_hash(cp, co));
            if e.player == cp && e.opponent == co && i32::from(e.upper) <= -upper {
                return Some(-i32::from(e.upper));
            }
        }
        None
    }

    /// Whether a node's children are worth ordering only by mobility, since it is likely to visit all of them.
    #[inline(always)]
    fn expects_all(&self, board: &Board, tried: bool, lower: i32, ev: Option<&OrderEval>) -> bool {
        if tried {
            return true;
        }
        let Some(e) = ev.filter(|_| board.empty_count() >= EVAL_ORDER_EMPTIES) else {
            return false;
        };
        board_value(e, board, &self.order_ix) + EXPECT_ALL_MARGIN < lower as f32
    }

    fn alpha_beta_ordered(
        &mut self,
        player: u64,
        opponent: u64,
        n_empties: u8,
        to_move: Color,
        hash: u64,
        alpha: i32,
        beta: i32,
        passed: bool,
        parity: u8,
        ev: Option<&OrderEval>,
        legal: u64,
    ) -> i32 {
        debug_assert!(alpha < beta, "alpha_beta_ordered needs a non-empty window");
        let mut alpha = alpha;
        let mut beta = beta;

        self.nodes += 1;

        if let Some(v) = wipeout_score(player, opponent) {
            return v;
        }

        let use_tt = n_empties >= TT_MIN_EMPTIES;
        if use_tt {
            self.tt.prefetch(hash);
        }

        if let Some(bound) = stability_cut(player, opponent, n_empties, alpha) {
            return bound;
        }

        let mut l78_best: Option<Position> = None;
        let entry = if use_tt {
            self.tt.get(&board_of(player, opponent, to_move), hash)
        } else {
            None
        };
        let mut narrowed = false;
        if let Some(e) = entry.filter(|e| !e.is_seed(self.tt.date())) {
            if let Some(v) = narrow(&mut alpha, &mut beta, &mut narrowed, e.lower(), e.upper()) {
                return v;
            }
        }

        if !use_tt {
            if let Some((lo, hi, best)) = self.l78_probe(hash, player, opponent) {
                l78_best = best;
                if let Some(v) = narrow(&mut alpha, &mut beta, &mut narrowed, lo, hi) {
                    return v;
                }
            }
        }

        if narrowed {
            if let Some(bound) = stability_cut(player, opponent, n_empties, alpha) {
                return bound;
            }
        }

        let orig_alpha = alpha;
        let mut moves = MoveBuf::new();
        self.gen_moves_bb(player, opponent, n_empties, &mut moves, legal);

        if moves.is_empty() {
            if passed {
                return final_score_bb(player, opponent);
            }
            let val = -self.alpha_beta_ordered(
                opponent,
                player,
                n_empties,
                to_move.opponent(),
                zobrist::board_hash(player, opponent),
                -beta,
                -alpha,
                true,
                parity,
                ev,
                NO_LEGAL_HINT,
            );
            self.ordered_store(
                use_tt, to_move, hash, player, opponent, orig_alpha, beta, val, None,
            );
            return val;
        }

        if moves.len() == 1 {
            let m = moves.at(0);
            return self.child_value(
                player, opponent, n_empties, to_move, m, alpha, beta, parity, ev,
            );
        }

        let tt_best = entry.and_then(|e| e.best()).or(l78_best);
        let mut best = None;
        let mut scored_from = 0usize;
        if let Some(bpos) = tt_best {
            if let Some(idx) = moves.iter().position(|m| m.pos == bpos) {
                moves.swap(0, idx);
                scored_from = 1;
                let m = moves.at(0);
                let val = self.child_value(
                    player, opponent, n_empties, to_move, m, alpha, beta, parity, ev,
                );
                if val >= beta {
                    alpha = val;
                    best = Some(m.pos);
                    self.ordered_store(
                        use_tt, to_move, hash, player, opponent, orig_alpha, beta, alpha, best,
                    );
                    return alpha;
                }
                alpha = alpha.max(val);
            }
        }

        if n_empties >= EVAL_ORDER_EMPTIES {
            let scratch = board_of(player, opponent, to_move);
            self.score_moves(
                &scratch,
                moves.tail_mut(scored_from),
                None,
                ev,
                i32::MIN / 2,
            );
        } else {
            self.nodes += score_moves_static(player, opponent, moves.tail_mut(scored_from), None);
        }

        for i in scored_from..moves.len() {
            Self::select_next(&mut moves, i);
            let m = moves.at(i);
            let val = self.child_value(
                player, opponent, n_empties, to_move, m, alpha, beta, parity, ev,
            );
            if val >= beta {
                alpha = val;
                best = Some(m.pos);
                break;
            }
            alpha = alpha.max(val);
        }

        self.ordered_store(
            use_tt, to_move, hash, player, opponent, orig_alpha, beta, alpha, best,
        );
        alpha
    }

    /// The five-empty child: cached four-empty search, or the plain one.
    #[inline(always)]
    fn child5(
        &mut self,
        player: u64,
        opponent: u64,
        pos_bit: u64,
        flips: u64,
        empties: u64,
        alpha: i32,
        beta: i32,
        parity: u8,
    ) -> i32 {
        let cp = opponent ^ flips;
        let co = player | flips | pos_bit;
        let child_hash = zobrist::board_hash(cp, co);
        if let Some(h) = cache_cut(&self.l4, child_hash, cp, co, alpha, beta) {
            self.nodes += 1;
            return -h;
        }
        if cp == 0 {
            self.nodes += 1;
            return 64;
        }
        if let Some(bound) = stability_cut(cp, co, 4, alpha) {
            self.nodes += 1;
            return -bound;
        }
        let r = self.last4_bb(cp, co, empties & !pos_bit, alpha, beta, false, parity);
        cache_store(&mut self.l4, child_hash, cp, co, alpha, beta, r, None);
        -r
    }

    fn alpha_beta(
        &mut self,
        player: u64,
        opponent: u64,
        n_empties: u8,
        hash: u64,
        alpha: i32,
        beta: i32,
        passed: bool,
        parity: u8,
        legal: u64,
    ) -> i32 {
        if n_empties == 4 {
            if let Some(v) = wipeout_score(player, opponent) {
                self.nodes += 1;
                return v;
            }
            if let Some(bound) = stability_cut(player, opponent, 4, alpha) {
                self.nodes += 1;
                return bound;
            }
            let empties = bitboard::empty_bb(player, opponent);
            return self.last4_bb(player, opponent, empties, alpha, beta, passed, parity);
        }

        self.nodes += 1;
        if let Some(v) = wipeout_score(player, opponent) {
            return v;
        }
        if let Some(bound) = stability_cut(player, opponent, n_empties, alpha) {
            return bound;
        }
        if let Some(v) = cache_cut(&self.l56, hash, player, opponent, alpha, beta) {
            return v;
        }

        let empties = bitboard::empty_bb(player, opponent);
        let legal = legal_or(legal, player, opponent, empties);
        if legal == 0 {
            if passed {
                return final_score_bb(player, opponent);
            }
            return -self.alpha_beta(
                opponent,
                player,
                n_empties,
                zobrist::board_hash(player, opponent),
                -beta,
                -alpha,
                true,
                parity,
                NO_LEGAL_HINT,
            );
        }

        let odd = PARITY_ODD_MASK[parity as usize];
        // A quadrant's only empty goes first, and corners outrank parity: 5-7% fewer nodes at 20-29 empties.
        let mut lone = 0u64;
        for (_, mask) in QUADRANT_MASKS {
            let e = empties & mask;
            if e & e.wrapping_sub(1) == 0 {
                lone |= e;
            }
        }
        let ranks = [lone, odd & CORNER_MASK, CORNER_MASK, odd];
        let ctx = bitboard::FlipCtx::new(player, opponent);
        let mut best = alpha;
        let mut rest = legal;
        let mut pos_bit = first_by_rank(rest, &ranks);
        let mut flips = ctx.flip(pos_bit.trailing_zeros() as u8);
        loop {
            let sq = pos_bit.trailing_zeros() as u8;
            rest ^= pos_bit;
            let next_bit = first_by_rank(rest, &ranks);
            let next_flips = if rest == 0 {
                0
            } else {
                ctx.flip(next_bit.trailing_zeros() as u8)
            };
            let child_parity = parity ^ quadrant_id(sq);
            let val = if n_empties == 5 {
                if rest != 0 {
                    let (cp, co) = (opponent ^ next_flips, player | next_flips | next_bit);
                    prefetch(cache_slot(&self.l4, zobrist::board_hash(cp, co)));
                }
                self.child5(
                    player,
                    opponent,
                    pos_bit,
                    flips,
                    empties,
                    -beta,
                    -best,
                    child_parity,
                )
            } else {
                let cp = opponent ^ flips;
                let co = player | flips | pos_bit;
                -self.alpha_beta(
                    cp,
                    co,
                    n_empties - 1,
                    zobrist::board_hash(cp, co),
                    -beta,
                    -best,
                    false,
                    child_parity,
                    NO_LEGAL_HINT,
                )
            };
            if val >= beta {
                cache_store(
                    &mut self.l56,
                    hash,
                    player,
                    opponent,
                    alpha,
                    beta,
                    val,
                    None,
                );
                return val;
            }
            best = best.max(val);
            if rest == 0 {
                cache_store(
                    &mut self.l56,
                    hash,
                    player,
                    opponent,
                    alpha,
                    beta,
                    best,
                    None,
                );
                return best;
            }
            (pos_bit, flips) = (next_bit, next_flips);
        }
    }

    #[inline]
    fn last4_bb(
        &mut self,
        player: u64,
        opponent: u64,
        empties: u64,
        alpha: i32,
        beta: i32,
        passed: bool,
        parity: u8,
    ) -> i32 {
        let mut e = empties;
        let p1 = e.trailing_zeros() as u8;
        e &= e - 1;
        let p2 = e.trailing_zeros() as u8;
        e &= e - 1;
        let p3 = e.trailing_zeros() as u8;
        e &= e - 1;
        let p4 = e.trailing_zeros() as u8;
        self.last4(
            player, opponent, p1, p2, p3, p4, alpha, beta, passed, parity,
        )
    }

    fn last4(
        &mut self,
        player: u64,
        opponent: u64,
        p1: u8,
        p2: u8,
        p3: u8,
        p4: u8,
        alpha: i32,
        beta: i32,
        passed: bool,
        parity: u8,
    ) -> i32 {
        self.nodes += 1;

        let (p1, p2, p3, p4) = if parity != 0 {
            let m = ((parity & quadrant_id(p1) != 0) as u8)
                | (((parity & quadrant_id(p2) != 0) as u8) << 1)
                | (((parity & quadrant_id(p3) != 0) as u8) << 2)
                | (((parity & quadrant_id(p4) != 0) as u8) << 3);
            match m {
                0b0010 => (p2, p1, p3, p4),
                0b0100 => (p3, p1, p2, p4),
                0b0101 => (p1, p3, p2, p4),
                0b0110 => (p2, p3, p1, p4),
                0b1000 => (p4, p1, p2, p3),
                0b1001 => (p1, p4, p2, p3),
                0b1010 => (p2, p4, p1, p3),
                0b1011 => (p1, p2, p4, p3),
                0b1100 => (p3, p4, p1, p2),
                0b1101 => (p1, p3, p4, p2),
                0b1110 => (p2, p3, p4, p1),
                0b1111 => {
                    let (q1, q2, q3, q4) = (
                        quadrant_id(p1),
                        quadrant_id(p2),
                        quadrant_id(p3),
                        quadrant_id(p4),
                    );
                    if q1 == q2 && q1 == q3 {
                        (p4, p1, p2, p3)
                    } else if q1 == q2 && q1 == q4 {
                        (p3, p1, p2, p4)
                    } else if q1 == q3 && q1 == q4 {
                        (p2, p1, p3, p4)
                    } else {
                        (p1, p2, p3, p4)
                    }
                }
                _ => (p1, p2, p3, p4),
            }
        } else {
            (p1, p2, p3, p4)
        };

        let mut alpha = alpha;
        let mut any = false;

        let (f1, f2, f3, f4) = bitboard::flippable4(player, opponent, p1, p2, p3, p4);

        if f1 != 0 {
            any = true;
            let val = self.last3_min(
                opponent ^ f1,
                player | f1 | (1u64 << p1),
                p2,
                p3,
                p4,
                alpha,
                beta,
                false,
                parity ^ quadrant_id(p1),
            );
            if val >= beta {
                return val;
            }
            if val > alpha {
                alpha = val;
            }
        }
        if f2 != 0 {
            any = true;
            let val = self.last3_min(
                opponent ^ f2,
                player | f2 | (1u64 << p2),
                p1,
                p3,
                p4,
                alpha,
                beta,
                false,
                parity ^ quadrant_id(p2),
            );
            if val >= beta {
                return val;
            }
            if val > alpha {
                alpha = val;
            }
        }
        if f3 != 0 {
            any = true;
            let val = self.last3_min(
                opponent ^ f3,
                player | f3 | (1u64 << p3),
                p1,
                p2,
                p4,
                alpha,
                beta,
                false,
                parity ^ quadrant_id(p3),
            );
            if val >= beta {
                return val;
            }
            if val > alpha {
                alpha = val;
            }
        }
        if f4 != 0 {
            let val = self.last3_min(
                opponent ^ f4,
                player | f4 | (1u64 << p4),
                p1,
                p2,
                p3,
                alpha,
                beta,
                false,
                parity ^ quadrant_id(p4),
            );
            return alpha.max(val);
        }

        if !any {
            if passed {
                return final_score_bb(player, opponent);
            }
            return -self.last4(
                opponent, player, p1, p2, p3, p4, -beta, -alpha, true, parity,
            );
        }

        alpha
    }

    #[inline(always)]
    fn last3(
        &mut self,
        player: u64,
        opponent: u64,
        p1: u8,
        p2: u8,
        p3: u8,
        alpha: i32,
        beta: i32,
        passed: bool,
        parity: u8,
    ) -> i32 {
        self.nodes += 1;

        let (p1, p2, p3) = {
            let m = ((parity & quadrant_id(p1) != 0) as u8)
                | (((parity & quadrant_id(p2) != 0) as u8) << 1)
                | (((parity & quadrant_id(p3) != 0) as u8) << 2);
            match m {
                0b010 => (p2, p1, p3),
                0b100 => (p3, p1, p2),
                0b101 => (p1, p3, p2),
                0b110 => (p2, p3, p1),
                _ => (p1, p2, p3),
            }
        };

        let mut alpha = alpha;
        let mut any = false;

        let (f1, f2, f3) = bitboard::flippable3(player, opponent, p1, p2, p3);

        if f1 != 0 {
            any = true;
            let val = self.last2_min(
                opponent ^ f1,
                player | f1 | (1u64 << p1),
                p2,
                p3,
                alpha,
                beta,
                false,
            );
            if val >= beta {
                return val;
            }
            if val > alpha {
                alpha = val;
            }
        }
        if f2 != 0 {
            any = true;
            let val = self.last2_min(
                opponent ^ f2,
                player | f2 | (1u64 << p2),
                p1,
                p3,
                alpha,
                beta,
                false,
            );
            if val >= beta {
                return val;
            }
            if val > alpha {
                alpha = val;
            }
        }
        if f3 != 0 {
            let val = self.last2_min(
                opponent ^ f3,
                player | f3 | (1u64 << p3),
                p1,
                p2,
                alpha,
                beta,
                false,
            );
            return alpha.max(val);
        }

        if !any {
            if passed {
                return final_score_bb(player, opponent);
            }
            return self.last3_min(opponent, player, p1, p2, p3, alpha, beta, true, parity);
        }

        alpha
    }

    #[inline(always)]
    fn last3_min(
        &mut self,
        player: u64,
        opponent: u64,
        p1: u8,
        p2: u8,
        p3: u8,
        alpha: i32,
        beta: i32,
        passed: bool,
        parity: u8,
    ) -> i32 {
        self.nodes += 1;

        let (p1, p2, p3) = {
            let m = ((parity & quadrant_id(p1) != 0) as u8)
                | (((parity & quadrant_id(p2) != 0) as u8) << 1)
                | (((parity & quadrant_id(p3) != 0) as u8) << 2);
            match m {
                0b010 => (p2, p1, p3),
                0b100 => (p3, p1, p2),
                0b101 => (p1, p3, p2),
                0b110 => (p2, p3, p1),
                _ => (p1, p2, p3),
            }
        };

        let mut beta = beta;
        let mut any = false;

        let (f1, f2, f3) = bitboard::flippable3(player, opponent, p1, p2, p3);

        if f1 != 0 {
            any = true;
            let val = self.last2(
                opponent ^ f1,
                player | f1 | (1u64 << p1),
                p2,
                p3,
                alpha,
                beta,
                false,
            );
            if val <= alpha {
                return val;
            }
            if val < beta {
                beta = val;
            }
        }
        if f2 != 0 {
            any = true;
            let val = self.last2(
                opponent ^ f2,
                player | f2 | (1u64 << p2),
                p1,
                p3,
                alpha,
                beta,
                false,
            );
            if val <= alpha {
                return val;
            }
            if val < beta {
                beta = val;
            }
        }
        if f3 != 0 {
            let val = self.last2(
                opponent ^ f3,
                player | f3 | (1u64 << p3),
                p1,
                p2,
                alpha,
                beta,
                false,
            );
            return beta.min(val);
        }

        if !any {
            if passed {
                return -final_score_bb(player, opponent);
            }
            return self.last3(opponent, player, p1, p2, p3, alpha, beta, true, parity);
        }

        beta
    }

    #[inline(always)]
    fn last2(
        &mut self,
        player: u64,
        opponent: u64,
        p1: u8,
        p2: u8,
        alpha: i32,
        beta: i32,
        passed: bool,
    ) -> i32 {
        self.nodes += 1;

        let mut alpha = alpha;
        let mut any = false;

        let (f1, f2) = bitboard::flippable2(player, opponent, p1, p2);
        if f1 != 0 {
            any = true;
            let (v, c) = Self::last1_value(opponent ^ f1, p2);
            self.nodes += c;
            let val = -v;
            if val >= beta {
                return val;
            }
            if val > alpha {
                alpha = val;
            }
        }
        if f2 != 0 {
            let (v, c) = Self::last1_value(opponent ^ f2, p1);
            self.nodes += c;
            return alpha.max(-v);
        }

        if !any {
            if passed {
                return final_score_bb(player, opponent);
            }
            return self.last2_min(opponent, player, p1, p2, alpha, beta, true);
        }

        alpha
    }

    #[inline(always)]
    fn last2_min(
        &mut self,
        player: u64,
        opponent: u64,
        p1: u8,
        p2: u8,
        alpha: i32,
        beta: i32,
        passed: bool,
    ) -> i32 {
        self.nodes += 1;

        let mut beta = beta;
        let mut any = false;

        let (f1, f2) = bitboard::flippable2(player, opponent, p1, p2);
        if f1 != 0 {
            any = true;
            let (v, c) = Self::last1_value(opponent ^ f1, p2);
            self.nodes += c;
            let val = v;
            if val <= alpha {
                return val;
            }
            if val < beta {
                beta = val;
            }
        }
        if f2 != 0 {
            let (v, c) = Self::last1_value(opponent ^ f2, p1);
            self.nodes += c;
            return beta.min(v);
        }

        if !any {
            if passed {
                return -final_score_bb(player, opponent);
            }
            return self.last2(opponent, player, p1, p2, alpha, beta, true);
        }

        beta
    }

    #[inline(always)]
    fn last1_value(player: u64, p1: u8) -> (i32, u64) {
        let diff = 2 * player.count_ones() as i32 - 63;
        let (mine, theirs) = bitboard::count_last_flips(player, p1);

        if mine > 0 {
            return (diff + 2 * mine as i32 + 1, 1);
        }
        if theirs > 0 {
            return (diff - 2 * theirs as i32 - 1, 2);
        }
        let v = match diff.cmp(&0) {
            std::cmp::Ordering::Greater => diff + 1,
            std::cmp::Ordering::Less => diff - 1,
            std::cmp::Ordering::Equal => 0,
        };
        (v, 2)
    }

    fn selective_cut(
        &mut self,
        board: &Board,
        hash: u64,
        ev: &OrderEval,
        sel: Selectivity,
        lower: i32,
        upper: i32,
        cut_node: bool,
    ) -> Option<i32> {
        #[cfg(not(feature = "nnue-order"))]
        if sel.one_sided {
            return self.one_sided_cut(board, ev, sel, lower, upper, cut_node);
        }
        let _ = (cut_node, sel.one_sided);
        self.two_sided_cut(board, hash, ev, sel, lower, upper)
    }

    /// The node is taken to fail high when a two-ply value clears the window by the model's margin.
    #[cfg(not(feature = "nnue-order"))]
    fn one_sided_cut(
        &mut self,
        board: &Board,
        ev: &OrderEval,
        sel: Selectivity,
        lower: i32,
        upper: i32,
        cut_node: bool,
    ) -> Option<i32> {
        let empties = board.empty_count();
        let net = empties <= NET_CUT_MAX_EMPTIES;
        let model = if net { &NET_CUT } else { &NNUE_CUT };
        let goal = lower as f32 + model.margin(sel.t, empties, cut_node);
        if goal >= 64.0 {
            return None;
        }
        let gate = goal - model.screen[usize::from(cut_node)];
        if net {
            if board_value(ev, board, &self.order_ix) < gate {
                return None;
            }
            let ix = ev.indexer();
            let mut indices = self.order_ix;
            let v = shallow_search(
                board,
                ev,
                ix,
                &mut indices,
                2,
                goal - CUT_EPS,
                goal,
                &mut self.nodes,
            );
            return (v >= goal).then_some(upper);
        }
        let (nn, mtt) = self.nnue.clone()?;
        let mut acc = nn.indices(board.black, board.white);
        if nn.eval_from_indices(&acc, board) < gate {
            return None;
        }
        let mut ms = crate::midgame::NnueSearch::new(nn, mtt);
        let v = ms.negamax(board, &mut acc, 2, goal - CUT_EPS, goal);
        self.nodes += ms.nodes;
        (v >= goal).then_some(upper)
    }

    fn two_sided_cut(
        &mut self,
        board: &Board,
        hash: u64,
        ev: &OrderEval,
        sel: Selectivity,
        lower: i32,
        upper: i32,
    ) -> Option<i32> {
        let empties = board.empty_count();
        let pd = sel.probe_depth(empties);
        let error = sel.t * selective_sigma(empties, pd);
        let gate = (error - SELECTIVE_GATE_OFFSET).max(1.0);
        let (hi, lo) = (upper as f32 + error, lower as f32 - error);

        if let Some((nn, mtt)) = self.nnue.clone() {
            const EPS: f32 = 0.01;
            let mut acc = nn.indices(board.black, board.white);
            let d0 = nn.eval_from_indices(&acc, board);
            let mut ms = crate::midgame::NnueSearch::new(nn, mtt);
            let mut cut = None;
            if hi < 64.0
                && d0 >= upper as f32 + gate
                && ms.negamax(board, &mut acc, pd as u32, hi - EPS, hi) >= hi
            {
                cut = Some(upper);
            } else if lo > -64.0
                && d0 <= lower as f32 - gate
                && ms.negamax(board, &mut acc, pd as u32, lo, lo + EPS) <= lo
            {
                cut = Some(lower);
            }
            self.nodes += ms.nodes;
            return cut;
        }

        let ix = ev.indexer();
        let mut indices = ix.init(board.black, board.white);
        let (inf, neg_inf) = (f32::INFINITY, f32::NEG_INFINITY);
        let d0 = self.seed_search(board, hash, ev, ix, &mut indices, 0, neg_inf, inf);
        if hi < 64.0 && d0 >= upper as f32 + gate {
            let v = self.seed_search(board, hash, ev, ix, &mut indices, pd, hi - 1.0, hi);
            if v >= hi {
                return Some(upper);
            }
        }
        if lo > -64.0 && d0 <= lower as f32 - gate {
            let v = self.seed_search(board, hash, ev, ix, &mut indices, pd, lo, lo + 1.0);
            if v <= lo {
                return Some(lower);
            }
        }
        None
    }

    fn gen_moves(&self, board: &Board, out: &mut MoveBuf) {
        self.gen_moves_bb(
            board.player_bb(),
            board.opponent_bb(),
            board.empty_count(),
            out,
            NO_LEGAL_HINT,
        )
    }

    fn gen_moves_bb(&self, p: u64, o: u64, n_empties: u8, out: &mut MoveBuf, legal: u64) {
        out.len = 0;

        let n = {
            let mut m = legal_or(legal, p, o, bitboard::empty_bb(p, o));
            let ctx = bitboard::FlipCtx::new(p, o);
            let mut n = 0usize;
            while m != 0 {
                let sq = m.trailing_zeros() as u8;
                m &= m - 1;
                out.write_at(
                    n,
                    ScoredMove {
                        pos: Position(sq),
                        flipped: ctx.flip(sq),
                        value: 0,
                        legal: NO_LEGAL_HINT,
                    },
                );
                n += 1;
            }
            n
        };

        out.len = n;
        if n_empties >= PVS_LIMIT {
            for m in out.iter() {
                self.tt.prefetch(zobrist::board_hash(
                    o ^ m.flipped,
                    p | m.flipped | m.pos.to_bit(),
                ));
            }
        }
    }

    fn score_moves(
        &mut self,
        board: &Board,
        moves: &mut [ScoredMove],
        tt_best: Option<Position>,
        ev: Option<&OrderEval>,
        alpha: i32,
    ) {
        let (player, opponent) = (board.player_bb(), board.opponent_bb());
        let Some(e) = ev.filter(|_| board.empty_count() >= EVAL_ORDER_EMPTIES) else {
            self.nodes += score_moves_static(player, opponent, moves, tt_best);
            return;
        };
        let ix = e.indexer();
        let mut indices = self.order_ix;
        let mover = board.player();
        let mut scored = 0u64;
        let sort_hi = if alpha <= i32::MIN / 4 {
            f32::INFINITY
        } else {
            -(alpha - SORT_ALPHA_DELTA) as f32
        };
        let sort_depth = SORT_DEPTH_LADDER[(board.empty_count() as usize).min(63)];
        // Past the first few by mobility, a move keeps its mobility order behind the evaluated ones.
        const UNEVALUATED: i32 = 1 << 20;
        // The web's networks evaluate every move: their limit is 0.
        #[allow(clippy::absurd_extreme_comparisons)]
        let few = board.empty_count() <= FEW_EVALS_MAX_EMPTIES && moves.len() > FEW_EVALS;
        for sm in moves.iter_mut() {
            let cp = opponent ^ sm.flipped;
            let co = player | sm.flipped | sm.pos.to_bit();
            sm.value = if cp == 0 {
                i32::MIN
            } else if Some(sm.pos) == tt_best {
                i32::MIN + 1
            } else {
                let (wm, legal) = weighted_mobility(cp, co);
                sm.legal = legal;
                wm * MOBILITY_ORDER_WEIGHT[sort_depth as usize]
                    + potential_mobility(cp, co) * POTENTIAL_ORDER_WEIGHT
                    - corner_stability_bb(co) * CORNER_ORDER_WEIGHT
            };
        }
        let mut evaluated = moves.len();
        if few {
            for i in 0..FEW_EVALS {
                Self::select_next(moves, i);
            }
            evaluated = FEW_EVALS;
        }
        for (k, sm) in moves.iter_mut().enumerate() {
            if sm.value <= i32::MIN + 1 {
                continue;
            }
            if k >= evaluated {
                sm.value += UNEVALUATED;
                scored += 1;
                continue;
            }
            let (pos, flipped) = (sm.pos, sm.flipped);
            let saved = indices;
            ix.apply(&mut indices, pos, flipped, mover);
            let v = if sort_depth > 0 {
                let child = sm.child(board);
                let (lo, hi) = (f32::NEG_INFINITY, sort_hi);
                shallow_search(&child, e, ix, &mut indices, sort_depth, lo, hi, &mut scored)
            } else {
                scored += 1;
                let cp = opponent ^ flipped;
                let co = player | flipped | pos.to_bit();
                let wm = (sm.legal.count_ones() + (sm.legal & CORNER_MASK).count_ones()) as i32;
                e.eval_order_bb(cp, co, mover.opponent(), &indices, wm)
            };
            indices = saved;
            sm.value += (v * 8.0) as i32;
        }
        self.nodes += scored;
    }

    #[inline]
    fn select_next(moves: &mut [ScoredMove], i: usize) {
        let mut best = i;
        let n = moves.len();
        for j in i + 1..n {
            unsafe {
                if moves.get_unchecked(j).value < moves.get_unchecked(best).value {
                    best = j;
                }
            }
        }
        moves.swap(i, best);
    }
}

#[derive(Clone, Copy)]
struct ScoredMove {
    pos: Position,
    flipped: u64,
    value: i32,
    legal: u64,
}

impl ScoredMove {
    #[inline(always)]
    fn child(&self, parent: &Board) -> Board {
        let mut b = *parent;
        b.apply_flips(self.pos, self.flipped);
        b
    }
}

const MAX_MOVES: usize = 34;

struct MoveBuf {
    buf: [std::mem::MaybeUninit<ScoredMove>; MAX_MOVES],
    len: usize,
}

impl MoveBuf {
    #[inline]
    fn new() -> MoveBuf {
        MoveBuf {
            buf: [const { std::mem::MaybeUninit::uninit() }; MAX_MOVES],
            len: 0,
        }
    }

    #[inline(always)]
    fn write_at(&mut self, i: usize, m: ScoredMove) {
        debug_assert!(i < MAX_MOVES);
        unsafe { self.buf.get_unchecked_mut(i).write(m) };
    }

    #[inline(always)]
    fn at(&self, i: usize) -> ScoredMove {
        debug_assert!(i < self.len);
        unsafe { self.buf.get_unchecked(i).assume_init() }
    }

    #[inline(always)]
    fn tail_mut(&mut self, from: usize) -> &mut [ScoredMove] {
        debug_assert!(from <= self.len);
        unsafe {
            std::slice::from_raw_parts_mut(
                self.buf.as_mut_ptr().add(from) as *mut ScoredMove,
                self.len - from,
            )
        }
    }

    #[inline]
    fn swap_remove(&mut self, i: usize) -> ScoredMove {
        let out = unsafe { self.buf[i].assume_init() };
        self.len -= 1;
        self.buf[i] = self.buf[self.len];
        out
    }
}

impl std::ops::Deref for MoveBuf {
    type Target = [ScoredMove];
    #[inline]
    fn deref(&self) -> &[ScoredMove] {
        unsafe { std::slice::from_raw_parts(self.buf.as_ptr() as *const ScoredMove, self.len) }
    }
}

impl std::ops::DerefMut for MoveBuf {
    #[inline]
    fn deref_mut(&mut self) -> &mut [ScoredMove] {
        unsafe {
            std::slice::from_raw_parts_mut(self.buf.as_mut_ptr() as *mut ScoredMove, self.len)
        }
    }
}

#[rustfmt::skip]
const SHALLOW_ORDER: [u8; 64] = [
     0,  9,  3,  5,  5,  3,  9,  0,
     9, 12,  7,  8,  8,  7, 12,  9,
     3,  7,  1,  4,  4,  1,  7,  3,
     5,  8,  4,  6,  6,  4,  8,  5,
     5,  8,  4,  6,  6,  4,  8,  5,
     3,  7,  1,  4,  4,  1,  7,  3,
     9, 12,  7,  8,  8,  7, 12,  9,
     0,  9,  3,  5,  5,  3,  9,  0,
];

const SHALLOW_TIERS: [u64; 13] = {
    let mut t = [0u64; 13];
    let mut sq = 0usize;
    while sq < 64 {
        t[SHALLOW_ORDER[sq] as usize] |= 1u64 << sq;
        sq += 1;
    }
    t
};

fn shallow_search(
    board: &Board,
    ev: &OrderEval,
    ix: &OrderIndexer,
    indices: &mut OrderIndices,
    depth: u8,
    alpha: f32,
    beta: f32,
    nodes: &mut u64,
) -> f32 {
    *nodes += 1;
    if depth == 0 {
        let (p, o) = (board.player_bb(), board.opponent_bb());
        let (wm, _) = weighted_mobility(p, o);
        let v = ev.eval_order_bb(p, o, board.player(), indices, wm);
        return v + wm as f32 * LEAF_MOBILITY_WEIGHT;
    }
    let moves = board.movable();
    if moves == 0 {
        let mut p = *board;
        p.pass();
        if p.movable() == 0 {
            return final_score(board) as f32 * 1000.0;
        }
        return -shallow_search(&p, ev, ix, indices, depth, -beta, -alpha, nodes);
    }
    let mut alpha = alpha;
    let mut best = f32::NEG_INFINITY;
    let mover = board.player();

    'classes: for tier in SHALLOW_TIERS {
        let mut m = moves & tier;
        while m != 0 {
            let sq = m.trailing_zeros() as u8;
            m &= m - 1;
            let pos = Position(sq);
            let mut child = *board;
            let flipped = child.make_move_bits(pos);
            let saved = *indices;
            ix.apply(indices, pos, flipped, mover);
            let v = -shallow_search(&child, ev, ix, indices, depth - 1, -beta, -alpha, nodes);
            *indices = saved;
            if v > best {
                best = v;
                if v > alpha {
                    alpha = v;
                }
                if alpha >= beta {
                    break 'classes;
                }
            }
        }
    }
    best
}

/// The evaluator's value of a board for its side to move.
fn board_value(ev: &OrderEval, board: &Board, indices: &OrderIndices) -> f32 {
    let (p, o) = (board.player_bb(), board.opponent_bb());
    ev.eval_order_bb(p, o, board.player(), indices, weighted_mobility(p, o).0)
}

#[inline]
fn weighted_mobility(cp: u64, co: u64) -> (i32, u64) {
    let m = bitboard::mobility(cp, co, !(cp | co));
    ((m.count_ones() + (m & CORNER_MASK).count_ones()) as i32, m)
}

/// Empty squares beside `co`'s discs: what `cp` may come to play.
#[inline]
fn potential_mobility(cp: u64, co: u64) -> i32 {
    const NOT_FIRST: u64 = 0xfefe_fefe_fefe_fefe;
    const NOT_LAST: u64 = 0x7f7f_7f7f_7f7f_7f7f;
    let row = co | ((co << 1) & NOT_FIRST) | ((co >> 1) & NOT_LAST);
    ((row | (row << 8) | (row >> 8)) & !(cp | co)).count_ones() as i32
}

/// Returns how many children it scored, for the node count.
fn score_moves_static(
    player: u64,
    opponent: u64,
    moves: &mut [ScoredMove],
    tt_best: Option<Position>,
) -> u64 {
    let mut scored = 0u64;
    let parity = parity_of(player | opponent);
    for sm in moves.iter_mut() {
        let cp = opponent ^ sm.flipped;
        let co = player | sm.flipped | sm.pos.to_bit();
        sm.value = if cp == 0 {
            i32::MIN
        } else {
            scored += 1;
            let (v, legal) = move_ordering_value(sm.pos, cp, co, parity);
            sm.legal = legal;
            v
        };
    }
    if let Some(best) = tt_best {
        if let Some(sm) = moves
            .iter_mut()
            .find(|m| m.pos == best && m.value != i32::MIN)
        {
            sm.value = i32::MIN + 1;
        }
    }
    scored
}

/// `move_ordering_value` for a child whose mover has `wm` weighted mobility, off by a constant.
#[inline(always)]
fn child_order_value(sq: u8, co: u64, wm: i32, parity: u8) -> i32 {
    wm * (1 << 15)
        - SQUARE_VALUE[(sq & 63) as usize] as i32
        - corner_stability_bb(co) * (1 << 11)
        - (parity & quadrant_id(sq) != 0) as i32 * (1 << 8)
}

fn move_ordering_value(pos: Position, cp: u64, co: u64, parity: u8) -> (i32, u64) {
    const W_MOBILITY: i32 = 1 << 15;
    const W_CORNER_STABILITY: i32 = 1 << 11;
    /// A move into a region with an odd number of empties; 1 << 14 and up lose nodes.
    const W_ODD_REGION: i32 = 1 << 8;

    let mut score = SQUARE_VALUE[(pos.index() & 63) as usize] as i32;
    score += corner_stability_bb(co) * W_CORNER_STABILITY;
    score += (parity & quadrant_id(pos.index()) != 0) as i32 * W_ODD_REGION;
    let (wm, legal) = weighted_mobility(cp, co);
    score += (36 - wm) * W_MOBILITY;
    (-score, legal)
}

const SQUARE_VALUE: [u8; 64] = [
    18, 4, 16, 12, 12, 16, 4, 18, //
    4, 2, 6, 8, 8, 6, 2, 4, //
    16, 6, 14, 10, 10, 14, 6, 16, //
    12, 8, 10, 0, 0, 10, 8, 12, //
    12, 8, 10, 0, 0, 10, 8, 12, //
    16, 6, 14, 10, 10, 14, 6, 16, //
    4, 2, 6, 8, 8, 6, 2, 4, //
    18, 4, 16, 12, 12, 16, 4, 18,
];

#[inline]
fn corner_stability_bb(bb: u64) -> i32 {
    const RANK1_CORNERS: u64 = 0x0100_0000_0000_0001;
    const RANK8_CORNERS: u64 = 0x8000_0000_0000_0080;
    const FILE_A_CORNERS: u64 = 0x0000_0000_0000_0081;
    const FILE_H_CORNERS: u64 = 0x8100_0000_0000_0000;

    let stable = (((RANK1_CORNERS & bb) << 1)
        | ((RANK8_CORNERS & bb) >> 1)
        | ((FILE_A_CORNERS & bb) << 8)
        | ((FILE_H_CORNERS & bb) >> 8)
        | CORNER_MASK)
        & bb;
    stable.count_ones() as i32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Board;

    #[test]
    fn concurrent_table_writes_never_give_a_board_another_boards_bounds() {
        let table = HashTable::new(1);
        let boards: Vec<(Board, i32)> = (0..4u64)
            .map(|k| {
                let mut b = Board::new();
                b.black = 0x8_1000_0000 ^ (k << 40);
                (b, 2 * k as i32 - 3)
            })
            .collect();
        std::thread::scope(|scope| {
            for t in 0..4 {
                let (table, boards) = (&table, &boards);
                scope.spawn(move || {
                    for n in 0..200_000usize {
                        let (b, v) = &boards[(n * 7 + t) % boards.len()];
                        table.update(b, 0, -64, 64, *v, None);
                        let (b, v) = &boards[(n + t) % boards.len()];
                        if let Some(e) = table.get(b, 0) {
                            assert_eq!((e.lower(), e.upper()), (*v, *v));
                        }
                    }
                });
            }
        });
    }

    #[test]
    fn the_solved_move_reaches_the_solved_value() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut rand = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut solver = Solver::new(16);
        let mut check = Solver::new(16);
        let mut wrong = Vec::new();
        for i in 0..3000u64 {
            let stop = 7 + (i % 8) as u8;
            let mut b = Board::new();
            while b.empty_count() > stop
                && !(b.movable() == 0 && {
                    let mut p = b;
                    p.pass();
                    p.movable() == 0
                })
            {
                let moves = b.movable();
                if moves == 0 {
                    b.pass();
                    continue;
                }
                let n = rand() % moves.count_ones() as u64;
                let mut m = moves;
                for _ in 0..n {
                    m &= m - 1;
                }
                b.make_move(Position::from_index(m.trailing_zeros()).unwrap())
                    .unwrap();
            }
            if b.movable() < 2 || b.empty_count() > stop {
                continue;
            }
            let r = solver.solve_with_eval(EndSolverMode::Perfect, &b, None);
            let mut after = b;
            after.make_move(r.best_move.unwrap()).unwrap();
            let sign = if after.movable() == 0 {
                after.pass();
                1
            } else {
                -1
            };
            if after.movable() == 0 {
                continue;
            }
            check.clear_tables();
            let reply = check.solve_with_eval(EndSolverMode::Perfect, &after, None);
            if sign * reply.value != r.value {
                wrong.push((b.to_string(), r.best_move, r.value, sign * reply.value));
            }
        }
        assert!(wrong.is_empty(), "moves that miss their value: {wrong:?}");
    }

    #[cfg(not(feature = "nnue-order"))]
    #[test]
    fn a_selective_solve_too_wide_to_cut_is_exact() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut rand = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let ev = OrderEval::zeroed();
        let (mut sel, mut exact) = (Solver::new(16), Solver::new(16));
        let mut checked = 0;
        while checked < 40 {
            let mut b = Board::new();
            while b.empty_count() > 18 && b.movable() != 0 {
                let moves = b.movable();
                let mut m = moves;
                for _ in 0..rand() % moves.count_ones() as u64 {
                    m &= m - 1;
                }
                b.make_move(Position::from_index(m.trailing_zeros()).unwrap())
                    .unwrap();
            }
            if b.empty_count() != 18 || b.movable() == 0 {
                continue;
            }
            // sigma is at least 1, so a margin of t discs outruns any score.
            let r = sel.solve_selective(&b, 130.0, &ev);
            assert_eq!(
                r.value,
                exact.solve(EndSolverMode::Perfect, &b).value,
                "{b}"
            );
            assert!(b.movable() & r.best_move.unwrap().to_bit() != 0, "{b}");
            checked += 1;
        }
    }

    #[test]
    fn shallow_subsets_cover_the_same_moves_as_the_scan() {
        let mut seed = 0x1234_5678_9abc_def1u64;
        let mut rand = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..20_000 {
            let mut empty = 0u64;
            while empty.count_ones() < 6 {
                empty |= 1u64 << (rand() % 64);
            }
            let player = !empty & rand();
            let opponent = !empty & !player;
            if player == 0 || opponent == 0 {
                continue;
            }

            let mut scanned = 0u64;
            let mut e = empty;
            while e != 0 {
                let sq = e.trailing_zeros() as u8;
                e &= e - 1;
                if bitboard::flippable(player, opponent, 1u64 << sq) != 0 {
                    scanned |= 1u64 << sq;
                }
            }

            let moves = bitboard::mobility(player, opponent, empty);
            assert_eq!(moves, scanned, "mobility disagrees with the flip scan");

            for parity in 0..16u8 {
                let odd = PARITY_ODD_MASK[parity as usize];
                let (om, em) = (moves & odd, moves & !odd);
                let subsets = [
                    om & CORNER_MASK,
                    om & !CORNER_MASK,
                    em & CORNER_MASK,
                    em & !CORNER_MASK,
                ];
                let mut union = 0u64;
                let mut total = 0u32;
                for m in subsets {
                    union |= m;
                    total += m.count_ones();
                }
                assert_eq!(union, moves, "subsets lose a move");
                assert_eq!(total, moves.count_ones(), "subsets repeat a move");
            }
        }
    }

    #[test]
    fn sort_ladder_steps_one_ply_at_a_time() {
        for (e, &d) in SORT_DEPTH_LADDER.iter().enumerate() {
            let e = e as u8;
            let want = if e >= SORT_STEPS[2] {
                3
            } else if e >= SORT_STEPS[1] {
                2
            } else if e >= SORT_STEPS[0] {
                1
            } else {
                0
            };
            assert_eq!(d, want, "sort depth at {e} empties");
        }
        const _: () = assert!(SORT_STEPS[0] < SORT_STEPS[1] && SORT_STEPS[1] < SORT_STEPS[2]);
    }

    fn corner_stability_loop(bb: u64) -> i32 {
        use crate::pattern::sq::*;
        let has = |s: u8| bb & (1u64 << s) != 0;
        let mut count = 0;
        for (corner, edge1, edge2) in [(A1, B1, A2), (A8, B8, A7), (H1, G1, H2), (H8, G8, H7)] {
            if has(corner) {
                count += 1;
                if has(edge1) {
                    count += 1;
                }
                if has(edge2) {
                    count += 1;
                }
            }
        }
        count
    }

    #[test]
    fn corner_stability_matches_the_loop() {
        const RELEVANT: [u8; 12] = [0, 1, 8, 7, 6, 15, 56, 57, 48, 63, 62, 55];
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let relevant_mask: u64 = RELEVANT.iter().fold(0, |m, s| m | (1u64 << s));
        for pattern in 0..4096u32 {
            let mut bits = 0u64;
            for (i, sq) in RELEVANT.iter().enumerate() {
                if pattern >> i & 1 != 0 {
                    bits |= 1u64 << sq;
                }
            }
            for _ in 0..64 {
                let bb = bits | (next() & !relevant_mask);
                assert_eq!(
                    corner_stability_bb(bb),
                    corner_stability_loop(bb),
                    "bb={bb:#018x}"
                );
            }
        }
    }

    fn negamax(board: &Board, passed: bool) -> i32 {
        let moves = board.movable();
        if moves == 0 {
            if passed {
                return final_score(board);
            }
            let mut b = *board;
            b.pass();
            return -negamax(&b, true);
        }
        let mut best = -VALUE_INF;
        let mut m = moves;
        while m != 0 {
            let bit = m.trailing_zeros();
            m &= m - 1;
            let mut child = *board;
            child.make_move_bits(Position::from_index(bit).unwrap());
            let v = -negamax(&child, false);
            if v > best {
                best = v;
            }
        }
        best
    }

    fn position_with_empties(empties: u8) -> Board {
        let mut b = Board::new();
        let mut ply = 0usize;
        while b.empty_count() > empties {
            let moves = b.movable();
            if moves == 0 {
                let mut p = b;
                p.pass();
                if p.movable() == 0 {
                    break; // game ended early
                }
                b = p;
                continue;
            }
            let bit = if ply.is_multiple_of(2) {
                moves.trailing_zeros()
            } else {
                63 - moves.leading_zeros()
            };
            b.make_move_bits(Position::from_index(bit).unwrap());
            ply += 1;
        }
        b
    }

    #[cfg(not(feature = "nnue-order"))]
    #[test]
    fn a_solve_after_a_stopped_one_is_exact() {
        let ev = OrderEval::zeroed();
        let stop = StopHandle::new();
        for threads in [1, 4] {
            let mut solver = Solver::new(16);
            solver.set_threads(threads);
            solver.set_stop(Some(stop.clone()));
            for empties in 15..=20 {
                let b = position_with_empties(empties);
                let solve =
                    |s: &mut Solver| s.solve_with_eval(EndSolverMode::Perfect, &b, Some(&ev));
                let want = solve(&mut Solver::new(16)).value;
                for micros in [100, 1_000, 5_000, 20_000] {
                    std::thread::scope(|scope| {
                        scope.spawn(|| {
                            std::thread::sleep(std::time::Duration::from_micros(micros));
                            stop.stop();
                        });
                        solve(&mut solver);
                    });
                    stop.reset();
                    assert_eq!(
                        solve(&mut solver).value,
                        want,
                        "{empties} empties, {micros} us"
                    );
                }
            }
        }
    }

    #[test]
    fn test_solver_matches_negamax_shallow() {
        for empties in [4u8, 6, 8] {
            let board = position_with_empties(empties);
            if board.is_game_over() {
                continue;
            }
            let expected = negamax(&board, false);
            let mut solver = Solver::new(14);
            let result = solver.solve(EndSolverMode::Perfect, &board);
            assert_eq!(
                result.value,
                expected,
                "perfect solve mismatch at {} empties",
                board.empty_count()
            );
        }
    }

    #[test]
    fn test_solver_wld_sign_matches_perfect() {
        let board = position_with_empties(10);
        let mut solver = Solver::new(14);
        let perfect = solver.solve(EndSolverMode::Perfect, &board);
        let wld = solver.solve(EndSolverMode::WinLossDraw, &board);
        assert_eq!(
            wld.value.signum(),
            perfect.value.signum(),
            "WLD sign must match the exact result"
        );
    }

    #[test]
    fn test_solver_best_move_is_legal() {
        let board = position_with_empties(12);
        let mut solver = Solver::new(14);
        let result = solver.solve(EndSolverMode::Perfect, &board);
        let best = result.best_move.expect("a legal move exists");
        assert!(
            board.movable() & best.to_bit() != 0,
            "solver's best move must be legal"
        );
        assert!(result.nodes > 0);
    }

    #[test]
    fn the_table_keeps_a_legal_reply_to_the_best_move() {
        let board = position_with_empties(16);
        let mut solver = Solver::new(16);
        let best = solver
            .solve(EndSolverMode::Perfect, &board)
            .best_move
            .unwrap();
        let mut child = board;
        child.make_move_bits(best);
        let reply = solver.table_move(&child).expect("the reply was stored");
        assert!(child.movable() & reply.to_bit() != 0);
    }

    #[test]
    fn test_solver_pass_position() {
        let mut b = Board::new();
        b.black = 1u64 << 0; // A1
        b.white = 1u64 << 8; // B1
        b.empty_count = 62;
        b.player = Color::White; // White has no move
        let mut solver = Solver::new(10);
        let result = solver.solve(EndSolverMode::Perfect, &b);
        assert_eq!(result.best_move, None, "pass position returns no move");
    }

    #[test]
    fn test_last1_exact() {
        let board = position_with_empties(1);
        if board.empty_count() == 1 && !board.is_game_over() {
            let expected = negamax(&board, false);
            let mut solver = Solver::new(10);
            let result = solver.solve(EndSolverMode::Perfect, &board);
            assert_eq!(result.value, expected, "last1 exact score");
        }
    }

    #[test]
    fn test_quadrant_parity() {
        let b = Board::new();
        assert_eq!(parity_of(b.black | b.white), 0b1111);
    }

    #[test]
    fn quadrant_id_matches_the_file_rank_split() {
        for sq in 0u8..64 {
            let (file, rank) = (sq / 8, sq % 8);
            let want = match (file < 4, rank < 4) {
                (true, true) => 1,
                (false, true) => 2,
                (true, false) => 4,
                (false, false) => 8,
            };
            assert_eq!(quadrant_id(sq), want, "square {sq}");
        }
    }
}
