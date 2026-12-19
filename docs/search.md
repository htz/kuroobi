# Search

Three searches and their transposition tables (one each):

| Search | File | Plays |
|---|---|---|
| Search on a clock | `clock.rs` | Every move of a game on a clock, from the end of the book to the exact solve (GUI games with a clock, GGS) |
| Midgame search | `midgame.rs` | Fixed levels, analysis and hints, book generation, the solver's selective probes, and the fallback move when a solve is cut |
| Endgame exact solve | `solver.rs` | The end of a clocked game once the clock search has nothing left to widen, and the fixed levels from their solve empties (from depth 14, the four empties above those selectively) |

All three evaluate with the NNUE ([Evaluation function](eval.md)); the
solver orders its moves with the endgame network.

## Search on a clock (`clock.rs`)

![What each search covers](img/search-flow.svg)

A game on a clock is played by one search from the first move out of
book to the exact solve. Nothing switches at a fixed number of empties;
the clock decides how far each move gets.

**Passes.** Iterative deepening starts at depth 6 or 7 (the parity of
the discs on the board) and adds two plies per pass. Once the next
depth would come within five plies of the end, the pass goes to the full
depth instead. From then on each pass searches the full depth again with
a wider ProbCut margin, in half-sigmas `3 → 4 → 5 → 6 → 8`; the next
step after 8 is the exact solve, which `Engine::play_clock` runs on the
solver until the same deadline. A solve the deadline cuts leaves the
last pass's move in place. Each move starts again at the narrowest margin;
only at 7 empties or fewer, where the first pass already searches the full
depth, does the margin the last move reached carry over.

**No move, one move.** With no legal move the search returns a pass
without searching. A forced move is still searched for one pass, because
its value is reported and graphed; the search stops as soon as a pass
completes.

**One node.** Scores are integer discs. At a leaf the NNUE value is
rounded and clamped to ±64; past 60 discs on the board the rest is
searched exactly without a table. ProbCut applies at null-window nodes
from depth 2: the probe depth comes from `PROBE_DEPTH` (none from depth
35 up), the margin is the model's σ(empties, depth, probe depth) from the
weights file times the pass's half-sigmas, and a probe that fails inside
the margin hands its best move to the ordering. Where the weights carry
the game search's own table, its σ replaces the fitted one, widened by
`TABLE_SPREAD` because probes run inside probes and their errors add up,
and the probe's window moves down by its mean μ (deep minus probe,
rounded to a disc).
A model with neither searches without ProbCut.

**Ordering.** The table's (or the probe's) move first. The rest are sorted
only once it has not cut. From depth 2 the key is the opponent's mobility
after the move, a corner reply counting twice and a corner move worth one
reply; from depth 10 the child's NNUE evaluation joins it at 3 replies a
disc. A history count (raised on a cut by the depth, lowered for the moves
tried before it, divided by 8 between moves) and a penalty for the X and C
squares break ties, and at depth 1 they and the corner bonus are the
whole key. A book entry that does not name a best move seeds its
best-scored move into the table, so the search tries it first.

**ETC.** At null-window nodes from depth 6, a child whose table entry, deep
and wide enough, already proves the cut ends the node before any child is
searched.

**Table.** Two-way buckets of a 64-bit key xor data and the data, so a
torn write fails the key check. An entry holds a lower and upper bound,
the move, the depth and the margin it was searched with; a store at the
same depth and margin keeps both bounds unless they cross. A bound is used
only from an entry at least as deep, searched with a margin at least as
wide. On the PV only the upper bound may cut, so the move to play is
always searched. Each move advances a generation, and an entry of an
older generation gives way to a new one. The size is the midgame
table's setting (`hash_mid`); a new game clears it.

**Threads.** Helper threads only search siblings (YBWC, the bookkeeping in
`fan.rs` shared with the midgame search). From depth 9 a node opens the
siblings after its first move to every idle thread; an expected All node
opens all of them at once. From depth 7 a node does so only while some
thread has no work, and from depth 5 only while an awake one looks for
some: shared any more freely, 16 threads were no faster than 8. Idle
threads join the open node nearest the root, looking for one for about
0.2 ms before they sleep, and an owner waiting for its helpers helps only
under its own node or searches a sibling a helper has not finished. A sibling that beats alpha
cuts a null-window node and stops the others; on the PV the others go on
and the ones that beat alpha are searched again afterwards. Nodes inside a
ProbCut probe never open their siblings.

**Time.** With `r` the clock less 2 s (at least 0.2 s) and `n` the
discs on the board, a move gets

    budget = max(0.02 s, 1.8 · r / max(4.8, 37 − n))

and 1.2 times that for the first search of a game before 40 discs. A new
pass starts only while the budget lasts, and past half of it only when
the last pass changed the best move or failed low. A pass the deadline
cuts is discarded.

Two tests on the other moves, each a null-window pass over the root without
the best move, run after a pass that reached depth 20 short of the full
depth:

- **A clear best move stops early.** Once it has held for two passes in a
  row, it is played if every other move fails low at its score less 5 discs
- **A close one gets longer.** From 38 empties, once per move, if another
  move comes within 1 disc of it, the budget grows by `1.8 · r / (37 − n)`,
  up to half of `r`

There is nothing to calibrate per machine: a slower
machine reaches less depth in the same budget.

## Midgame search (`midgame.rs`)

`NnueSearch` searches with continuous NNUE values (f32 discs) and a null
window of 0.01 disc. `Engine::choose_within` runs it to the level's depth
(or a deadline), analysis runs it per move from a cleared table, and the solver
runs it as a shallow probe.

### Iterations and when to stop

Iterative deepening from depth 1, each depth inheriting the previous
one's best move through the table. With a deadline:

- **A depth starts only if it can finish.** Its time is predicted from
  the growth the last two depths showed, clamped to 2-6 times the last
  depth's time; if that passes the deadline, the search stops with the
  last completed depth. A depth the deadline cuts is discarded.
- **A settled move stops early.** From depth 28, once 10% of the time is
  spent, if the best move is the one of one or two depths back and every
  other move fails a null-window check 2 discs below the best value, the
  search stops. The best move can alternate between two candidates across
  depths, which is why two back counts.

### One node

- **PVS**: the first child gets the full window; the rest are checked
  with a null window and re-searched with a full window when they beat
  alpha. The re-search window starts at the null-window result.
- **The table's move is searched on its own, before any ordering.** If it
  cuts, the ordering — one NNUE evaluation per child — never runs. Both
  stored moves still get a large bonus in the ordering keys, so where the
  table's move is not searched first (an expected All node about to
  split, below) it still sorts first.
- **Depth-1 null-window nodes** have their own routine: no table, no list,
  no scoring of the moves. Each side keeps a rate per square of how often
  that move cut such a node when tried (a running average over about the
  last 16 tries, starting from the square types: corner, box, block, then
  X/C), and the move with the highest rate goes first; the node returns the
  moment alpha is exceeded. Against the fixed square-type order this
  searches 5-8% fewer nodes. They are the most numerous nodes and sit
  below every split, so
  the table's round trips there would be pure sequential cost. (The four
  centre squares are in none of the four masks; they are never legal.)
- **Depth 0** evaluates without probing the table, and a pass at depth 0
  evaluates inline, so depth-1 nodes need no child hashes.
- **Prefetch from the parent.** Ordering has already built each child's
  board, so it hashes it there and issues a prefetch (to L2) of the
  child's table line, which arrives while the remaining moves are being
  ordered. The table almost always misses the cache, and the child's
  first action is to probe it.
- **Indices are copied, never undone** (see
  [Incremental pattern indices](eval.md#incremental-pattern-indices)).

### Move ordering

Every move is scored and sorted; the keys depend on the node type:

| Node | Key (larger first) |
|---|---|
| Table moves | the best move, then the second best, ahead of everything |
| Null window | 0.25 × weighted mobility − the child's evaluation |
| Full window (PV) | (35 × weighted mobility + 17 × potential mobility) / 269 − the child's evaluation |

Weighted mobility is `38 − (2 × opponent replies + opponent corner
replies)`; potential mobility is 38 less the empties next to the
mover's discs. The child's evaluation is used from depth 3 (`EVAL_ORDER_DEPTH`);
at depth 2 mobility alone orders.

Every move is scored even when the table has a move: the younger
siblings are exactly what the parallel search hands out, and a badly
ordered sibling that beats alpha stops the fan-out and has everything
behind it re-searched.

### The transposition table (`SharedTt`)

4-way buckets of 128 bytes, a pair of cache lines each (four 24-byte
entries and padding), each entry holding the 64-bit hash key, f32 lower and upper bounds, two best
moves, the depth and the ProbCut relax level. 2^22 entries (134MB) by
default (`hash_mid`). Clearing advances an epoch instead of writing the
table.

- **Two bounds, not one value with a tag.** A node that failed low leaves
  only an upper bound; a later search that needs a lower bound would learn
  nothing from a single tagged value. Both ends accumulate in the same
  entry, and a hit narrows the window from both sides. ProbCut is
  probabilistic, so searching a node with another window can give
  `lower > upper`; lowering one bound past the other moves both.
- **Two best moves.** A new best move pushes the old one to second.
- **Replacement by level.** An entry's level is (depth, relax level). A
  store for the same position merges at the same level, overwrites a
  lower level and is dropped against a higher one; a new position takes
  the first slot that is empty, of an older epoch, or at a level no
  higher than its own, and is dropped if all four are worth more.
  Shallow stores near the leaves must not evict the deep entries the next
  iteration needs, which a direct-mapped table cannot express.
- **An entry is used only by a search at its own relax level or below**
  (the relax level is how far a helper's ProbCut margin was widened, below).
  Without that, a helper adopts the main thread's more aggressive pruning as
  its own.
- **A torn-down search stores nothing**, and ProbCut cuts are never
  stored (see [ProbCut](#probcut-mpc)).

### Parallel search

The search keeps its helper threads from one move to the next and starts
them anew when the thread count changes. An idle one looks for work for a
few tens of microseconds before it sleeps, since waking it takes longer
than the next node takes to open its siblings. Results are not
bit-identical to the sequential search, by design.

**Shallow depths: Lazy SMP** (depths 1-10). Each helper searches the root
on its own, some ahead of the main depth (helper `i` by twice the
trailing zeros of `i + 1` plies) and some with ProbCut widened by
`1.18^level` (level `i / 2`, at most 2), filling the shared table for the
main thread.

**Deeper: open siblings (YBWC).** From depth 11, a node at or above the
split depth leaves its unsearched siblings open (`Fan`) after the first
child returns:

- **Any idle thread takes the next sibling from the open node nearest the
  root**, where the pieces are largest. The parent takes from the same
  list, so nothing waits for a thread that is busy elsewhere.
- **An expected All node opens its siblings before its first child
  returns.** Every move of an All node gets searched anyway. The type
  alternates down a null-window subtree (the child of a Cut node is an All
  node, and so is the root of a fail-low probe); a first child that does
  cut aborts the siblings.
- **A sibling that beats alpha closes the fan.** At a null-window node
  that is the cut. At a PV node the sibling is re-searched with the full
  window, and the siblings not yet settled are opened again under the
  raised alpha: work on the old window is stopped rather than finished.
- **A parent waiting for its fan helps only fans under it.** A fan
  elsewhere could hold it past the moment its own result is ready, and the
  cut it is about to return would then arrive after other threads had
  searched siblings it would have stopped.
- **Abort flags chain through every ancestor**, so an aborted ancestor
  stops all the tasks under it instead of leaving them running for a
  parent that waits. A fan and its kids share one word of flags, allocated only at nodes that split;
  the fan-out's own cutoff is a local bool, which also works where no flag
  exists.
- **The split depth** (`YBWC_MIN`) is 6 on two threads and 5 from three,
  and one less while an awake thread looks for work.
- **One worker starts the next depth**, and from 13 threads another the one after, while the rest split the current
  one (from depth 11 and three threads), opening its own nodes to the pool like the
  main thread, and stops when the current depth returns. Split work runs
  out near the end of a depth; the next depth is work that is certain to
  be needed.

The search knobs in this section (`YBWC_MIN`, `SMP_MAX_DEPTH`, `MPC_T`,
…) are constants in a normal build; `--features tunable` reads them from
the environment variable of the same name.

---

## ProbCut (MPC)

Selective pruning that predicts the result of a deep search from a
shallow one and skips the deep search when the shallow result passes the
window by a confidence margin. Restricted to null-window nodes (never on
the PV).

The error model is measured per network. `nnue_mpccalib` searches
held-out positions at several depths, each as an **independent search with
a cleared table**, fits σ(empties, depth, probe depth) as a quadratic in a
linear combination of the three (six coefficients), and writes it into
the weights file it was given (`--write`). With `--alpha` it also
measures a per-position factor α from own and opponent mobility (4 × 4
bands) at several depths and empties, interpolated linearly in both, and
writes it next to σ. With `--model` it measures the game search itself:
values at every depth up to `--max-depth`, deepened on one table per
position as a game's passes are, without ProbCut. For each empties count
and depth it keeps the mean and σ of that depth's value minus its probe's,
as measured, with no fitted form. The game search reads the nearest cell; past
the deepest measured depth, the deepest.

In the midgame search (`mpc_cut`):

- From depth 4. The probe depth is `2*(d/4) + (d&1)` — roughly
  half, but **parity-preserving** (tempo parity has a strong effect on
  the evaluation error)
- The margin is `t × σ`, with `t = 1.1` (`midgame::mpc_t()`) scaled per
  node: by `1.05 / (1 + 0.05·dev)`, where `dev` counts how often the line
  left the first-searched move, by α where the weights carry it, and by
  `1.18^level` for a Lazy SMP helper's relax level
- Two stages: the static evaluation must clear the bound by the margin
  less 4 discs before the probe runs at all
- ProbCut stays on inside its own probe, up to three levels deep, unless
  the probe reaches the end of the game (empties < depth + 6);
- **ProbCut results are never written to the transposition table**, so an
  unproven bound never masquerades as a settled value carrying a depth
- Off in a bare `NnueSearch` (the exactness tests assume that) and on in
  `EngineConfig` by default; `--no-mpc` turns it off

The search on a clock applies its own form (above): the same σ, its own
probe-depth table and a margin set per pass rather than per node.

---

## Endgame exact solve (`solver.rs`)

The strategy changes with the number of empties, which stands in for the
depth left.

| Empties | Strategy |
|---|---|
| 13 or more | PVS + the main transposition table, with ETC (at 13 on null windows, against the private cache `nw`), evaluation-based ordering from 14 and splitting across threads from 16 (from 13 with a worker asleep) |
| 6-12 | null windows run `null_window` on a private cache (`nw`); 12 empties also share the main table. Wider windows run ordered αβ, with the main table at 11-12 and a private cache (`l78`) at 7-10 |
| 5 (and 6 in a wider window) | plain αβ over five move classes + a private cache (`l56`) |
| 4 | a private cache (`l4`) in front of `last4` (specialised search in quadrant-parity order) |
| 3/2/1 | `last3` / `last2` / `last1_value` (direct computation, no recursion) |

Without the warm-up below, `perfect` first proves the sign with a ±1
window and then the value, 8 discs at a time beyond it, then to ±64.

### Null windows at 6-12 empties

`null_window` searches a null window on the worker's own cache, never the
shared table. A reply the opponent answers at most once is searched at
once; the rest are ordered by opponent mobility, corner stability, an odd
region and square value, as the static ordering does.

From 7 empties, before any of those is searched, the cache is asked for a child
whose bound already cuts the node: 4% fewer nodes.

Results at 12 empties that cost 256 nodes or more go to the main table
and **are kept from rung to rung**: no rung cuts below 13 empties, so such
a result is exact on every one.

### Staged move ordering

| Empties | Ordering |
|---|---|
| 29 or more | evaluation + **2-ply lookahead** (with pruning) |
| 20-28 | evaluation + **1-ply lookahead** |
| 16-19 | evaluation (0 ply) |
| 14-15 | evaluation of the three moves mobility puts first; the rest keep mobility order behind them |
| below 14 | static: opponent mobility, then corner-anchored stable discs, then an odd region, then square value |

With the evaluation the key is (smaller first)

    eval × 8
    + opponent replies × (24, 16, 15 for a lookahead of 0, 1, 2 plies)
    + potential mobility × 8
    − corner-anchored stable discs × 8

A reply onto a corner counts twice; potential mobility is the empties
beside the mover's discs, where the opponent may come to play. Below 14
empties an odd region is a quadrant with an odd number of empties.

The evaluation is the [endgame network](eval.md#the-endgame-network-endnetrs)
at 30 empties and fewer and the NNUE above. The lookahead is not full
width: it uses `shallow_search` with pruning and caps the value with the
node's alpha (its sign flipped, as it runs from the child's point of
view). Its leaves add 0.3 disc per reply of their mover
(`LEAF_MOBILITY_WEIGHT`). Its nodes, the children the ordering scores and
the children ETC probes all count as nodes.

**A null-window node the search expects to visit every child of is ordered
by mobility alone**: the table already holds a move that did not cut it,
or its value is 10 discs under the window.

### Quadrant parity

The board is split into four quadrants and **moves in quadrants with
an odd number of empties are tried first** (`parity_of` /
`quadrant_id` / `PARITY_ODD_MASK`). A standard endgame ordering rule, tied directly
to the fight over the last move. It is built into `last4` / `last3`
as well.

A quadrant's only empty is played first. At 5 and 6 empties corners come
next, ahead of parity. Within one class the squares stay in board-index
order.

### The stability cut, and where it stops paying

A node whose stable discs already bound the result past the window can
return without searching (see [Stable discs](board.md#stable-discs-stability)).
Two guards keep it cheap: the window must be extreme enough for the empty
count (`STABILITY_THRESHOLD`), and a popcount must show enough discs of
the right colour before `stable_count_at_least` runs at all. The popcount
gate's margin is 8 discs.

The floor is four empties (`STAB_MIN_EMPTIES`).

### Immediate wipeout detection

Once one side's discs reach zero no further move is possible, so
`wipeout_score` returns ±64 on the spot. Moves that cause a wipeout
are also placed first in the ordering.

### Selective warm-up pass and a window centred on its score

From 18 empties, when an evaluator is given, **the full-depth endgame
search is first run with selectivity**. The point is not the warmed table
but **the score it returns, which centres the exact pass's window**.

- A 2-ply search with the evaluation gives the first estimate
- Three rungs, `t = 1.2`, `2.4`, `3.6`, each searched in a window ±2 around
  the previous score, widened on a fail. A rung cuts at null-window nodes
  of 13 empties and up, and only where the node fails high: a two-ply value
  must clear the window by `t × empties / 16 × σ − mean`, where the model's
  mean and σ depend on the empties, their parity and whether the node is
  expected to cut, fitted on the nodes the rungs visit. The value is the
  endgame network's at 20 empties and fewer and the NNUE's above; a static
  value far enough under the goal skips the two-ply search
- After each rung the table's entries are **demoted to a treatment that
  trusts the best move only** (`demote_to_seeds`, a date bump:
  entries at 13 or more empties from an earlier date keep only their
  move; below 13 no cut is selective, so those stay exact). An exact
  search must not believe estimated bounds, and without the demotion a
  careful rung trusts a coarse rung's entries and re-confirms a wrong
  value
- The exact pass starts from a **±1 window** on the last rung's score
  and widens only the side that failed, doubling each time
- The cheap first rung gives the next one its moves, which otherwise
  searches on a cold table
- Below 18 empties the exact search is cheap enough that the pass does not
  pay for itself

**A solve whose value is the answer** (`solve_selective`: the four
empties above a level's solve, gendata's) cuts both ways with an NNUE midgame probe instead, in a window
±6: the one-sided cut strays further at the same nodes. Its `t` is in
sigmas of `selective_sigma(empties, probe depth)`.

**A cut solve plays the last rung's move** when the 3.6 rung finished
(`Solver::warm_rung`); otherwise `Engine::choose_within`, when it has a
deadline, plays a midgame search given 5% of the time before the solve
started.

### Parallel solve

Helper threads (threads − 1) live as long as the solver. A node splits
its siblings (`split_siblings`) into a split point any idle thread can
join; threads take siblings by an atomic cursor, search each with a null
window at the shared lower bound and re-search on an improvement.

- **Where**: at the root after its first move; at PVS nodes from 16
  empties after the first move (YBWC); and at expected All nodes of the
  null window between 16 and 24 empties, every sibling at once, the
  first included. With a worker asleep, from 13 empties
- **A cut node searches its second move alone** before splitting
  the rest: a cut node whose first move failed is usually cut by the next.
  With three or more workers asleep it splits at once
- **A helper's cut stops the owner's own child too**, through the split's
  abort flag, or the owner finishes a refuted subtree
- **A waiting owner helps only splits under its own**; anything else
  could outlast the result it is waiting for. Idle helpers join the split
  nearest the root
- Each thread has its own `l4` / `l56` / `l78` / `nw` caches; the main table is
  shared without locks

---

## Parallel search correctness

`split_siblings` hands children to other threads and takes the best of
the returned values. Value and move are accumulated separately, and an
aborted child proves nothing.

### A fail-soft lower bound is the node's value, not the move to play

A child searched with a null window that does not exceed it returns an
**upper bound for that move**: usable as the node's value, no evidence
that the move is best. The value accumulates unconditionally; the move
accumulates **only when it exceeds the window (`val > cur`)**.

    if val > max { max = val; }                       // node value
    if val > cur && val > best_val { best_val = val; best = Some(child); }

The midgame search keeps the same separation (`best` and `best_val`).

### An abort destroys the proof that the window was not exceeded

When one sibling produces a β cut, the remaining threads are aborted.
**The value of an aborted child is not even an upper bound**, so the
node must not be decided by that value. When an abort happens without
a cut having occurred (a deadline expiring, for instance), the whole
node returns `ABORTED` and leaves the decision to the caller.

`ABORTED = i32::MIN + 1` is chosen so as to avoid the accident where
`-ABORTED` becomes `i32::MAX`, gets written to the transposition table
and then collapses the moment it is rounded to `i8`. **There are many
paths that propagate the value with its sign flipped**, so the
sentinel has to be a value that survives negation. In the midgame search
`ABORTED` is −∞, and a node that would store it stores nothing.

### Verifiers

Checks make the engine play and compare the move: the parallel search's
move against the sequential exact solve, the midgame search against
itself, the same through `Engine::choose_within`, and the fallback move on
a deadline. A `--features tunable` build raises the abort rate with
`SOLVER_CHAOS=n` (a thread that has not produced a cut aborts once every
n times).

---

## Transposition table (solver)

### Entry layout (32 bytes)

```
black ^ data u64 | white ^ data.rotl(32) u64 | data u64: lower i8 | upper i8 | depth u8 | best u8 | flags u8 | date u8 | pad[2]
```

- **No hash key is stored**. `(black, white, player)` identifies the
  position completely, so the hash is used only to select the bucket
- Scores are held as i8, with `i8::MIN` / `i8::MAX` as the ±∞
  sentinels
- At 32 bytes, **two entries fit in one cache line, so a 2-way
  associative bucket costs a single memory access**
- `flags` holds the used / side-to-move bits; `date` ages entries between
  rungs and between solves
- **No locks**: the fields sit in one data word, and both board words are
  stored XORed with it. A read that caught two writes matches no board
  and counts as a miss

The table is kept across solves: a new solve advances the date, which
turns older entries at 13 or more empties into seeds that keep only
their move. That holds after a stopped solve too: no search below 13 empties
is cut short. The table is wiped only when the date would wrap and between
games (`Engine::clear_tables`).

### Replacement policy

The `depth` field holds **the empty count**, and the shallower of the
pair is evicted. The closer an entry is to the root (the more empties it
has), the stronger its survival.

### The tables by empties

| Empties | Table |
|---|---|
| 11 or more | the main table: 2^n entries of 32 bytes, shared by every thread. `EngineConfig` defaults to n = 22 (134MB), the GUI to 24 (537MB) (`hash_end`) |
| 7-10 | `l78`: a direct-mapped private cache per thread, 2^15 entries of 19 bytes (622KB), which also keeps the best move |
| 5-6 | `l56`: the same shape, 2^14 entries (311KB) |
| 4 | `l4`: the same shape, 2^13 entries (156KB) |

The small caches are **sized for latency rather than hit rate**: at these
layers transpositions are dense, but under empty-count replacement they
always lose the fight for slots in the main table, and a cache that stays
in L1/L2 is worth more than one that holds more. From 13 empties move
generation prefetches each child's line of the main table; at 5 empties the
next sibling's line of `l4` is prefetched while a child is searched.

The **capacity** of the main table strongly governs endgame performance.
For problems that search billions of nodes, 2^22 entries is
oversaturated by orders of magnitude, and the overwriting directly hurts
search efficiency: 2^26 takes 14-16% fewer nodes and 23-31% less time on
the hard FFO positions.

> **Important invariant**: a transposition table must never be shared
> across evaluation functions. Entries identify only the position and
> not the evaluation function, so sharing contaminates match results
> (symptom: A and B win exactly the same number of games, over and over).
> `Engine::clear_tables` is what a driver calls between games.
