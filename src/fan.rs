//! Siblings opened to idle threads (young brothers wait): the bookkeeping both searches share.

use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release, SeqCst};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize};
use std::sync::{Arc, Mutex, MutexGuard};

/// The flag of a whole fan; the bits below it are its kids'.
const FAN: u64 = 1 << 63;

#[repr(C)]
struct AbortNode {
    /// Keeps the flags, read at every node, off the cache line of the `Arc`'s counts.
    _counts_line: [u64; 8],
    flags: AtomicU64,
    parent: Option<AbortChain>,
}

/// A stop, a fan's or one of its kids', that also trips when any ancestor's does.
#[derive(Clone)]
pub(crate) struct AbortChain {
    node: Arc<AbortNode>,
    /// The flags of `node` that stop this one: the fan's, and a kid's own.
    mask: u64,
}

impl AbortChain {
    pub(crate) fn child(parent: Option<AbortChain>) -> AbortChain {
        AbortChain {
            node: Arc::new(AbortNode {
                _counts_line: [0; 8],
                flags: AtomicU64::new(0),
                parent,
            }),
            mask: FAN,
        }
    }

    fn kid(&self, k: usize) -> AbortChain {
        AbortChain {
            node: self.node.clone(),
            mask: FAN | 1 << k,
        }
    }

    /// Stops the whole fan.
    pub(crate) fn raise(&self) {
        self.node.flags.fetch_or(FAN, Relaxed);
    }

    fn raise_kid(&self, k: usize) {
        self.node.flags.fetch_or(1 << k, Relaxed);
    }

    pub(crate) fn stopped(&self) -> bool {
        let mut c = self;
        loop {
            if c.node.flags.load(Relaxed) & c.mask != 0 {
                return true;
            }
            match &c.node.parent {
                Some(p) => c = p,
                None => return false,
            }
        }
    }

    pub(crate) fn descends_from(&self, fan: &AbortChain) -> bool {
        let mut c = self;
        loop {
            if Arc::ptr_eq(&c.node, &fan.node) {
                return true;
            }
            match &c.node.parent {
                Some(p) => c = p,
                None => return false,
            }
        }
    }
}

const OPEN: u8 = 0;
const WRITING: u8 = 1;
const WRITTEN: u8 = 2;

struct Kid {
    taken: AtomicBool,
    /// The first search to finish the kid owns its value.
    state: AtomicU8,
    bits: AtomicU32,
    /// Searches of this kid now running; more than one when the owner takes over a slow helper's.
    running: AtomicU32,
    taken_over: AtomicBool,
}

/// The kids of one fan, each taken once, by whoever comes first; the owner may take over a slow helper's.
pub(crate) struct Kids {
    kids: Vec<Kid>,
    left: AtomicUsize,
    helpers: AtomicUsize,
    /// Nodes the fan's searches visited.
    pub(crate) nodes: AtomicU64,
    /// Raised on a cut, or with the node's own stop; a kid's part of it once a search has the kid's value.
    pub(crate) stop: AbortChain,
    /// Depth left at the kids: the largest is the nearest the root.
    depth: u32,
}

impl Kids {
    pub(crate) fn new(n: usize, depth: u32, stop: AbortChain) -> Kids {
        Kids {
            kids: (0..n)
                .map(|_| Kid {
                    taken: AtomicBool::new(false),
                    state: AtomicU8::new(OPEN),
                    bits: AtomicU32::new(0),
                    running: AtomicU32::new(0),
                    taken_over: AtomicBool::new(false),
                })
                .collect(),
            left: AtomicUsize::new(n),
            helpers: AtomicUsize::new(0),
            nodes: AtomicU64::new(0),
            stop,
            depth,
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.kids.len()
    }

    /// Claims kid `k`; false if someone already has.
    pub(crate) fn take(&self, k: usize) -> bool {
        if self.kids[k].taken.swap(true, AcqRel) {
            return false;
        }
        self.left.fetch_sub(1, Relaxed);
        true
    }

    fn open(&self) -> bool {
        self.left.load(Relaxed) > 0 && !self.stop.stopped()
    }

    /// Whether every kid a search started on has its value.
    fn settled(&self) -> bool {
        self.kids
            .iter()
            .all(|k| k.running.load(Acquire) == 0 || k.state.load(Acquire) == WRITTEN)
    }

    /// Kid `k`'s value, once a search wrote it.
    pub(crate) fn result(&self, k: usize) -> Option<u32> {
        let kid = &self.kids[k];
        (kid.state.load(Acquire) == WRITTEN).then(|| kid.bits.load(Relaxed))
    }

    /// Searches kid `k` given its stop; the first finisher writes the value, stops the rest, and the fan too if `cuts`.
    pub(crate) fn run(
        &self,
        k: usize,
        search: impl FnOnce(AbortChain) -> u32,
        cuts: impl FnOnce(u32) -> bool,
    ) {
        let kid = &self.kids[k];
        kid.running.fetch_add(1, AcqRel);
        let bits = search(self.stop.kid(k));
        if kid
            .state
            .compare_exchange(OPEN, WRITING, AcqRel, Acquire)
            .is_ok()
        {
            if cuts(bits) {
                self.stop.raise();
            }
            kid.bits.store(bits, Relaxed);
            kid.state.store(WRITTEN, Release);
            self.stop.raise_kid(k);
        }
        kid.running.fetch_sub(1, AcqRel);
    }

    pub(crate) fn depth(&self) -> u32 {
        self.depth
    }

    /// Searches every kid nobody has taken, in order, until the fan stops.
    pub(crate) fn search_free(&self, mut search: impl FnMut(usize)) {
        for k in 0..self.kids.len() {
            if self.stop.stopped() {
                break;
            }
            if self.take(k) {
                search(k);
            }
        }
    }

    /// A kid a helper is still searching and nobody took over yet, now taken over by the caller.
    pub(crate) fn take_over(&self) -> Option<usize> {
        self.kids.iter().position(|kid| {
            kid.running.load(Acquire) > 0
                && kid.state.load(Acquire) == OPEN
                && !kid.taken_over.swap(true, AcqRel)
        })
    }
}

/// A search's fan: its kids plus whatever the search needs to search one.
pub(crate) trait HasKids: Send + Sync {
    fn kids(&self) -> &Kids;
}

/// On a cache line pair of its own: threads without work read these counts in a loop.
#[repr(align(128))]
struct Apart<T>(T);

/// Open fans, each with its kids' depth.
type Open<F> = Vec<(u32, Arc<F>)>;

/// The fans open right now, for idle threads to pick from.
pub(crate) struct FanList<F> {
    fans: Apart<Mutex<Open<F>>>,
    n: Apart<AtomicUsize>,
    added: Apart<AtomicUsize>,
    looking: Apart<AtomicUsize>,
}

impl<F: HasKids> FanList<F> {
    pub(crate) fn new() -> FanList<F> {
        FanList {
            fans: Apart(Mutex::new(Vec::new())),
            n: Apart(AtomicUsize::new(0)),
            added: Apart(AtomicUsize::new(0)),
            looking: Apart(AtomicUsize::new(0)),
        }
    }

    /// Held for well under a microsecond, so a thread that finds it taken looks again instead of sleeping.
    fn lock(&self) -> MutexGuard<'_, Open<F>> {
        for _ in 0..1000 {
            if let Ok(g) = self.fans.0.try_lock() {
                return g;
            }
            std::hint::spin_loop();
        }
        self.fans.0.lock().unwrap()
    }

    /// Whether an awake thread found no open fan and looks for the next one.
    pub(crate) fn wanted(&self) -> bool {
        self.looking.0.load(Relaxed) > 0
    }

    /// Whether `news` came within `looks` looks, the caller counted as looking meanwhile.
    pub(crate) fn look(&self, looks: u32, mut news: impl FnMut() -> bool) -> bool {
        self.looking.0.fetch_add(1, Relaxed);
        let found = (0..looks).any(|_| {
            for _ in 0..16 {
                std::hint::spin_loop();
            }
            news()
        });
        self.looking.0.fetch_sub(1, Relaxed);
        found
    }

    /// Counts the fans ever opened: while it stands still, no closed fan has turned open.
    pub(crate) fn added(&self) -> usize {
        self.added.0.load(SeqCst)
    }

    pub(crate) fn add(&self, f: &Arc<F>) {
        self.lock().push((f.kids().depth, f.clone()));
        self.n.0.fetch_add(1, Relaxed);
        self.added.0.fetch_add(1, SeqCst);
    }

    /// Joins the open fan nearest the root, under `under` if given: its siblings are the largest pieces of work.
    /// False if there was none, true when it is worth asking again.
    pub(crate) fn help(&self, under: Option<&AbortChain>, run: impl FnOnce(&Arc<F>)) -> bool {
        if self.n.0.load(Relaxed) == 0 {
            return false;
        }
        let pick = {
            // A thread that finds the list taken looks again later: waiting here would hold up the owners.
            let Ok(fans) = self.fans.0.try_lock() else {
                for _ in 0..32 {
                    std::hint::spin_loop();
                }
                return true;
            };
            let mut best: Option<&(u32, Arc<F>)> = None;
            for x in fans.iter() {
                let k = x.1.kids();
                if best.is_none_or(|b| x.0 > b.0)
                    && k.open()
                    && under.is_none_or(|a| k.stop.descends_from(a))
                {
                    best = Some(x);
                }
            }
            best.map(|(_, f)| {
                f.kids().helpers.fetch_add(1, AcqRel);
                f.clone()
            })
        };
        let Some(f) = pick else {
            return false;
        };
        run(&f);
        f.kids().helpers.fetch_sub(1, AcqRel);
        true
    }

    /// Takes back what nobody started and waits out the helpers, helping the fans under this one meanwhile.
    pub(crate) fn close(
        &self,
        f: &Arc<F>,
        mut help_under: impl FnMut(&AbortChain) -> bool,
        mut take_over: impl FnMut() -> bool,
    ) {
        let kids = f.kids();
        for k in 0..kids.len() {
            kids.take(k);
        }
        self.lock().retain(|x| !Arc::ptr_eq(&x.1, f));
        self.n.0.fetch_sub(1, Relaxed);
        let mut idle = 0u32;
        while kids.helpers.load(Acquire) > 0 && !kids.settled() {
            // Only fans below: one elsewhere would hold the owner past its result. A set-aside helper's kid is searched too.
            if help_under(&kids.stop) || take_over() {
                idle = 0;
                continue;
            }
            idle += 1;
            if idle < 64 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }
}
