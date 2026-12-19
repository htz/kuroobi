# Learning

Supervised training of the networks from game records: the NNUE
(`nnue_train`) and the endgame network (`nnue_train --endgame`). The
options are listed in [CLI tools](cli.md#training).

## Training data

The record format is `kuroobi::record`, 24 bytes in a `.rec` file:
mover's discs, opponent's discs, search value, what the search value is
(solved, selective solve and its ProbCut t, midgame search and its depth,
or unknown), final disc difference and where it comes from, move played,
random-move flag, side to move, and whether the record starts a game.
Ply is `60 - empties`.
The teacher value is derived on load by the record's rule: the first two
plies teach 0, a random-move position (or one without a game result)
teaches its search value, every other position teaches the game's final
disc difference.
`--search-value-to-ply n` makes every position from ply 2 up to ply n
teach its search value instead. In memory an example is the mover's discs
as Black with the teacher value from the mover's view.

Filters drop positions by ply, random moves and the gap between search
value and result (`--min-ply`, `--max-ply`, `--drop-random`,
`--max-score-diff`, `--keep-above-ply`).

### Sharded loading

The trainer reads data larger than memory in shards. With
`--max-examples` as the ceiling (48M examples), the data is **cut into shards along file boundaries, read
one shard at a time and dropped**. An `Example` in memory is 24 bytes, so
a corpus of tens of GB on disk would not load whole, while re-reading it
every epoch costs seconds against minutes of training.

- The shard plan is drawn up from file sizes alone. The binary is
  fixed-length, so `size / 24` is the exact count and the split is
  decided before reading anything
- **Shuffling happens within a shard**, and **the order of the files is
  permuted every epoch**, so the same files are not always together.
  `nnue_train --interleave` instead builds each shard from a slice of
  every file
- `--decay` and `--plateau` move the learning rate by epochs, not shards: a
  shard is a pass that splits one epoch. `--cosine` moves it every
  minibatch

Peak RSS therefore does not depend on the size of the dataset: it is
`--max-examples × 24 bytes` plus the model.

### Judging a run by held-out data (`--val`)

The MSE a training loop prints is an **on-line error measured while the
weights move**, a different thing from the error on a hold-out: it can
bottom out and rise while the held-out error is still falling. **It must
not be used to decide when to stop.**

`--val <file>` (repeatable) scores the held-out set with frozen weights
after every epoch and keeps the best weights separately in `--out` (the
latest epoch goes beside it with the extension replaced by `.last.bin`). Since the last
epoch is not necessarily the best, the kept file is the deliverable.

Strength is judged by head-to-head games.

## NNUE training (`nnue_train`)

Minibatch AdamW (`--adam --minibatch n`, both required), optionally with
Lookahead (k = 6, α = 0.5), a cosine schedule (`--cosine`, entered
partway with `--start-epoch`) or a plateau ladder. The network is not
symmetric by construction, so the symmetric forms are training data:
`--sym-train` draws one of the eight forms per example per epoch.
`--init` starts from existing weights with a cold optimizer; `--checkpoint` / `--resume` carry the optimizer's
moments and loop state, so a resumed run is indistinguishable from an
uninterrupted one. `--train-stages lo-hi` trains only the per-stage heads
and the phase table's rows of a range that covers whole phase-table buckets,
leaving every other stage untouched.

After training, `nnue_mpccalib` measures the network's ProbCut σ (with
α and the game search's per-empties model) and writes it into the same weights file
(see [Search](search.md#probcut-mpc)); a network without it searches
without ProbCut. `nnue_to_engine` then writes the file the engines load.

### The step on the GPU (`--gpu`)

`nnue_train --gpu` runs the optimizer step in WGSL (wgpu; Metal on
macOS). The interesting part is not the forward pass: the two feature
tables are sparse, and a batch touches about a tenth of the phase table's
rows. Walking all of them every batch applies a zero gradient to most of
the table — the volume, not the bandwidth, is the limit.

`K_ROW_STEP` walks only the touched rows: it sums each row's gradient over
the examples that used it and steps the row in the same pass, first
catching up what the row missed since it last moved. The CPU trainer
replays those steps one by one (`nnue::catch_up`); the GPU sums them in
closed form, m's decay as a series with the denominator taken where that
series has its weight. The step's gradient norm is known only once every row
is summed, so table rows are clipped with the previous step's factor, on
both trainers; a trainer's first step, which has none, leaves the rows
where they are rather than step them unclipped. A
Lookahead sync folds only the rows stepped since the previous sync (the
rest still hold fast == slow), the phase table a row at a time; a
trainer's first sync sweeps every row.
Within the kernels, a batch is ordered by stage and leading pattern index,
both tables' per-example gradients are kept, packed in a buffer of their
own, as the top byte of each half, rounded stochastically so sums over examples stay unbiased, and the
narrower table takes two segments per workgroup.

The forward pass gathers from half-precision copies of both tables, which
the step and the sync rewrite along with the f32 rows they change; Adam's
moments for the tables are kept as bfloat16 pairs, rounded
stochastically. The heads run one example per thread, a workgroup holding
one stage, from a copy of that stage's weights laid out by input so each
load feeds four multiply-adds.

The CPU builds each batch's sparse rows on a worker thread while the GPU
runs the previous one, each table split into row ranges built in
parallel, and the next shard loads and shuffles behind the current pass.

`KUROOBI_GPU_PROF=1` prints the per-kernel breakdown, sampled every 32nd
batch (`KUROOBI_GPU_PROF=<n>` samples every n-th); `KUROOBI_TRAIN_PROF=1`
splits an epoch into load / shuffle / pass / val.

## The endgame network (`nnue_train --endgame`)

The endgame network is the NNUE's phase tables and the part of the output
layer that reads them. `nnue_train --endgame` trains it as a network size
of its own (`EndDims`): the other layers are present, start at zero and,
with every gradient they get zero, stay there, so the GPU trainer, its
symmetries, schedule and validation run unchanged.
`--init-from-nnue <eval.bin>` starts the phase tables and those output
weights from the engine's network. `endnet_from_nnue` writes the trained
file as `endgame.bin`, rounding the rows to i8 (a row over ±127/255 is
clamped).

The positions are those of 11-30 empties (`--min-ply 30 --max-ply 49`)
with each record's own value as the target (`--search-value-to-ply 60`):
solves at 22 empties and below, search values above.
