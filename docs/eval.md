# Evaluation function

The part that turns a board into a number. The evaluators share one
mechanism for reading the board — groups of squares (patterns) whose
indices are kept up to date as moves are played:

- **The NNUE** is the evaluation the searches play with: every move and
  analysis, and the solver's selective probes.
- **The endgame network** orders the endgame solver's moves, screens its
  cuts and gives its warm-up the starting estimate.

## Patterns

![Evaluation patterns](img/patterns.svg)

*KUROOBI's pattern set: 32 masks, drawn as 8 kinds with their orientations. Dark green is the first orientation, pale green the others.*

For every fixed group of squares (a mask), the disc configuration is
converted into a base-3 index with `0 = own, 1 = opponent, 2 = empty`
(the leading square is the most significant digit), so a table read by a
mask has `3^size` rows.

One set is defined, `KUROOBI_PATTERNS` in `pattern.rs`, and read in two ways:

| Constant | Tables | Masks | Read by |
|---|---|---|---|
| `KUROOBI_PATTERNS` | 8 | 32 | The web build's order network: symmetric masks sharing a table |
| `KUROOBI_PATTERNS_UNTIED` | 32 | 32 | The evaluation and endgame networks: the same masks in the same order, every mask its own table (641,520 rows) |

Trying another set means editing this constant and retraining; a
weights file records its table sizes, so weights of another set do not
load.

The stage is the number of discs placed (60 − empties); there are
`STAGE_COUNT = 61` of them, and the NNUE's per-stage parts and the
training reports are split by it.

---

## Incremental pattern indices

Recomputing every mask's index at each evaluation would dominate the
search, so the indices are **updated incrementally as moves are played**
(`pattern_index.rs`), for both networks.

The core trick is to **hold the indices in absolute colors (0 = black,
1 = white, 2 = empty)**. That makes them independent of the side to move,
so an update does not have to care about it. Only when evaluating from
White's point of view is the index mapped through a precomputed
**digit-swap table** (`swap_tables[size]`, an involution that exchanges
digits 0 and 1).

Implementation notes:

- The update table is dense: `dense_pow3[sq][mask]` holds the digit
  weight `3^k`, or 0 where the mask does not contain the square, so one
  square's update is a single sweep across the mask slots
- The update is a `wrapping_add` of `digit_diff.wrapping_mul(pow3)`. The
  difference is two's complement, but since the true result always fits in
  `0..3^size` the wrapping arithmetic is exactly correct
- `PatternIndices` is a `Copy` type of `[u16; 32]` (64 bytes). x86-64 builds
  with AVX2 keep the colour-swapped indices beside it (128 bytes): updating
  both costs less than a swap-table lookup per mask at each evaluation. A child's
  indices are a copy of the parent's with the move applied, never an
  undo: copying is fewer instructions than walking the flips back, and it
  breaks the dependency chain an undo would form

The endgame solver carries the endgame network's indices down its tree the
same way, from both colours' sides at once: its 32 masks, taken with the
colours exchanged, fill the second half of the 64 lanes, so a reader
chooses a half and nothing is swapped.

---

## NNUE evaluation function

The incrementally maintained pattern indices (the 32-mask set) are fed
through a network that can express interactions between features.

```text
32 masks ─┬▶ feature table (256/row, all stages) ── sum ── pairwise fold ──▶ 128 ─┐
          └▶ phase table (128/row, 6 stage buckets) ─ sum ── clamp² ───────▶ 128 ─┤ + mobility
                                                                                  ▼
          per-stage stack (60 heads): 257 → 16 (squared and plain) → 64 → 1, with a skip from the 256 inputs
```

- **Feature table**: one 256-wide row per pattern index, shared by every
  stage. The sum is folded pairwise (`a × b` of the clamped halves) into
  `H = 128`
- **Phase table**: a 128-wide row per index in each of six stage buckets
  (ten stages each), summed and passed through a clamped square
- **Stack**: one small network per stage (stages 0-59), reading the 256
  values and the side to move's mobility; its output also takes the 256
  inputs directly

The trainer writes f32 (`BBRVNN11`, 2.6 GB). The engines load what
`nnue_to_engine` writes from it (`KUROEVAL`, 1.3 GB, zstd-compressed to
553 MB as `eval.zst`): both tables as the i16 rows the search reads, so it searches
exactly like the f32 file but cannot be trained further. The endgame
network ships zstd-compressed the same way (`endnet_from_nnue`, 246 MB to
178 MB, `endgame.zst`); the loader reads compressed and plain files alike.
A compressed file is named `*.zst`: the tools that compress refuse any
other name, and nothing that writes uncompressed accepts it. The browser loads the web model `nnue_to_web`
writes (`BBRVWEB1`). Each header carries the accumulator width, the feature count and the phase-table and
stack sizes, and a mismatch fails the load. `eval.zst` and `endgame.zst` also carry the format they share
(`weights_file::FORMAT`) and a fingerprint of the pattern set they were trained on, and a build refuses any other. The format is
raised when either file's layout, the networks' sizes or the pattern set changes. The file also carries the
model's own ProbCut table of mean and σ, written by `nnue_mpccalib` (see
[Search](search.md#probcut-mpc)); a file without one searches without
ProbCut.

### How it runs

**The accumulator is rebuilt at the leaf, not maintained through the
tree.** Internal nodes carry only the 2-byte pattern indices; the 256-wide sum is built from them when a
position is evaluated. Maintaining it across moves would touch about 50
random cache lines per move (the width × old/new × overlapping masks),
more memory traffic than rebuilding at the leaves.

The search runs the network in integers (`nnue/stack_q.rs`, built by
`Nnue::quantize`, which must be called after loading):

- Both tables in **i16**, each starting on a 64-byte line, read through the side
  to move's indices. NEON sums the rows a lane group at a
  time in independent registers, prefetching the next rows, so the 32 rows
  do not form one serial dependency chain
- The stack's two hidden layers in **i8** weights and its output layer in
  **i16**, with i32 sums. The i8 weights are laid out for
  `vdotq_laneq_s32`, which is also `vpdpbusd`'s order; WebAssembly reads a copy as i16 pairs
- On x86-64 (`nnue/stack_q/x86.rs`) the CPU is asked at run time: AVX-512 with
  VNNI sums both tables in one pass of twelve registers; otherwise AVX2 sums
  them eight registers at a time, and the hidden layers use AVX-VNNI where
  there is one, else `vpmaddubsw` on weights bounded so that no pair of
  products saturates, with the few that exceed the bound added back exactly

**i16 is the precision of the tables.** f32 and i32 cost about five times
the time for no measurable accuracy; i16 loses about 0.1% of MSE.

> **Pitfall**: integer read-outs accumulate into i32 lanes, and an
> accumulator times a weight times the width overflows them, flipping the
> sign of the evaluation. The scales are chosen backwards from the i32
> limit, and `vector_kernel_matches_scalar` and
> `integer_stack_matches_f32_on_trained_weights` (in `nnue/stack_q.rs`)
> hold the integer path to the f32 one. Speed measured on a build whose
> path-agreement tests fail is not a measurement: a summation that drops
> lanes looks fast because it does less of the work.

### Choosing H (the accumulator width)

The width is **H = 128**, a constant in `nnue.rs`; a weights file records
its own width, so another width means editing that constant and training
from scratch.

Training is in [Learning](learning.md#nnue-training-nnue_train).

## The endgame network (`endnet.rs`)

`weights/endgame.zst` evaluates positions of 30 empties and fewer for the
solver. It reads the NNUE's 32 masks, one row of 128 per pattern index, in
one of three ten-ply buckets:

```text
32 masks ─▶ row table (128/row, bucket by ply) ─ sum ─ clamp 0..1, square ─▶ dot with the ply's 128 weights ─▶ disc difference
```

- Rows are **i8**, and the 32 sums fit i16; weights, biases and the rest
  are i16 and i32, so a read is one gather of 32 rows, one square and one
  dot product. NEON, AVX2, AVX-512 and scalar code give the same bits, which
  `the_vector_sum_matches_the_scalar_one` holds
- The value is the side to move's final disc difference in 1/256 disc
- A file carries its shape, and a mismatch fails the load. A mobility
  weight per ply is part of the format; networks trained by
  `nnue_train --endgame` leave it at zero
