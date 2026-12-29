# GUI

The desktop app for play, study and the book. What only KUROOBI's developers use — the GGS and
FlipSight clients, AI control and the environment variables — is in [Developer features](developer.md).

`crates/gui/` is built with Tauri. The screen is web technology (React +
TypeScript, built with Vite), the thinking is the Rust side calling the
library directly, and IPC connects the two. The engine is not split off
into a separate process, so even a search in progress can report back
to the screen as it goes. The UI is in English or Japanese (Settings →
Display → Language). The build steps and the pitfalls are in
[CLAUDE.md](../CLAUDE.md).

## The app bundle

`crates/gui/tools/bundle-app.sh <variant>` builds the app for one platform
into `target/bundle/<variant>/` and zips it as `Kuroobi-<variant>.zip`:

| Variant | Runs on | Inside the zip |
|---|---|---|
| `macos-arm64` | Mac with Apple silicon | `Kuroobi.app`, signed ad hoc |
| `macos-x64` | Intel Mac with AVX2 (2013 on) | `Kuroobi.app`, signed ad hoc |
| `windows-x64` | Windows, x64 with AVX2 | `Kuroobi\Kuroobi.exe` |
| `windows-x64-avx512` | Windows, x64 with AVX-512 | `Kuroobi\Kuroobi.exe` |
| `windows-arm64` | Windows on ARM | `Kuroobi\Kuroobi.exe` |

`--pgo <weights dir>` optimizes it with a profile: `kuroobi-pgo` (`crates/gui/tools/pgo.rs`, the
`pgo` feature) plays games at fixed levels and on a clock, analyzes, and solves
`problems/calib1030.obf` (10 to 30 empties) on those weights, built from the app's own dependency
graph so the engine's functions carry the names the app's do; the script stops when they do not.
A tag `v<version>` (the version in `tauri.conf.json`) runs `.github/workflows/release.yml`, which
builds `macos-arm64` and the three Windows variants with `--pgo` on the newest weights and attaches
the zips to the tag's release. Its notes (`crates/gui/tools/release-notes.sh`) list the subjects of
the `feat`, `fix` and `perf` commits since the tag before that touch the engine or the app's crates,
so those subjects are written for the app's users. The AVX-512 variant is profiled at x86-64-v3, which every runner runs, and
built at x86-64-v4: only the vector kernels, whose code differs, go without the profile.

The weights and the book are not inside: until it has weights, the app stays on
Settings → Engine, which downloads them or takes a folder that has them.
The book is downloaded or picked there too; the app plays without one.

Weights are published as releases of their own repository,
[kuroobi-weights](https://github.com/htz/kuroobi-weights), tagged
`v<format>.<release>` (`v1.3`), and the app takes only the newest of the format it was built for. They go to `weights/` in
`~/Library/Application Support/kuroobi/` (`%APPDATA%\kuroobi\` on Windows), the version before kept beside the one in use.
Once a day at launch the app asks GitHub for a newer version and marks
Settings when there is one; it downloads nothing by itself.

The book is published the same way in a repository of its own,
[kuroobi-book](https://github.com/htz/kuroobi-book), under its own format
and versions (`v<book format>.<release>`), so a new weights format leaves
the book as it is and the other way round. It goes to `book/` in the same
folder, where a newer version takes the place of the one before and what
the app learned beside it stays.

The app writes nothing into itself: the book it learns and its log go to
`~/Library/Application Support/kuroobi/` too.

The bundle has none of the [developer features](developer.md); the script stops when the binary
still carries one of them, or a path of the machine that built it.

## The window

The menu on the left is where you go: **Play, Study and Book**, and
**Settings** (⌘,) at the bottom.

The status bar at the bottom is the same on every screen. On the left is
whatever is running — Analyzing, Thinking, Learning, the node count and
the speed of the current search — and on the right CPU and memory.

Errors and notices appear as toasts at the bottom right. In any list,
↑ ↓ move to the next row after a row has been clicked.

As the window narrows, the right-hand panel folds first (a panel button
appears in the toolbar to bring it back over the board), then the menu
shrinks to icons, then the auxiliary information in the toolbar goes;
the board is the last thing left. In a short window Study hides its eval
graph behind a Graph button.

## Play

![Play screen](img/gui-play.png)

*Play. Controls above the board, disc counts and clocks below. The right
panel holds the strength on top and the game record below; the record
carries the evaluation, thinking time and source of every move, and
poor moves get a ▼ with how much they lost. The node count and speed are
in the status bar at the bottom.*

Choose which side KUROOBI plays with **KUROOBI plays** (Black, White,
Both, None) and press **Start Game**, or simply play your move on the
board, which starts the game. On KUROOBI's turn the board takes no
move. With None both sides are human; with Both KUROOBI plays itself. **Stop Game**
pauses. **Evals** shows the evaluation of every legal move on the board
while you play (off by default in Play, kept separately from Study).

On every board, a value on a legal move is the side to move's (higher is
better for whoever plays next), and the legal-move dots and value discs
take that side's colour: dark when Black is to move, light when White is.
The side to move's stone count under the board sits in an outlined box.

The right panel's **Strength** chooses between:

- **Level** — a preset (`Lv1 — depth 1 / solve 2` … `Lv13 — depth 24 /
  solve 26`) or **Custom…** with its own depth and exact-solve depth. The
  level can be changed during a game.
- **Time control** — 1 to 30 minutes, or **Custom…** to the second
  (0:01 to 99:59, see below; 0 would mean playing by level). Custom
  starts from the choice selected just before it; the first default is
  10 minutes. KUROOBI plans each move from its
  remaining time (see [Search](search.md#search-clockrs)), and
  you get the same clock. Once the game starts the two times left
  replace the choice.

The **Book** switch below decides whether book moves are played (on by
default; turn it off when research calls for the engine's own move).
From **Start Game** on, and while the record has a move, Level / Time
control and the clock are fixed until **New Game**.

The clock runs only while a game is being played (from Start game until
Stop game, the end, or a pause), and each move is charged to the side
that made it. When a side runs out, the game stops with "Black ran out
of time" / "White ran out of time". The times are kept per move, so a
take-back or a jump in the record puts them back; moves nobody timed (a
loaded record, moves played without a clock) count as both clocks full.

- **Take Back** (⌘Z) returns to before your own last move, taking
  KUROOBI's replies and passes with it. With None it takes back one move
  at a time, with Both one move. If KUROOBI has only made the first move,
  nothing happens.
- **Clicking a move in the record** during a game pauses there. Playing a
  move on that position takes the game on from it (as a take-back), and
  KUROOBI answers.
- **Leaving Play** for another screen pauses the game and its clock;
  Start game continues from the same position.
- **New Game** (⌘N) asks first when the board has a record, since Play
  and Study share one record ("Start a new game?").

A finished game is imported into the book when learning is on (see
[Learning the book from real games](#learning-the-book-from-real-games-not-repeating-the-same-loss)).

## Study

![Study screen](img/gui-study.png)

*Study. Below the board is the strip that walks the moves (the losing
move carries a red mark), and below that the evaluation graph measured
across the game record. With Evals on, the squares of the board show the
evaluation of every legal move as well.*

Study shares the board and record with Play; KUROOBI never moves here.
The right panel's **Analysis settings** (level and book, kept separately
from Play's strength) decide how strongly positions are measured.

- **Analyze** scores every position of the record under identical
  conditions and draws the eval graph (legend Book / Solve / Search);
  the losing move gets a red mark on the strip and on the graph.
  **Stop Analysis** stops it, keeping the points measured so far.
  Switching between a running analysis and a game asks first.
- **Evals** (on by default in Study) shows every legal move's value on
  the board. The record's values and the graph are always Black's
  (above zero is good for Black).
- Walk the record with the strip below the board, the record in the
  right panel, a click on the graph, or the keys: ← → one move, with ⇧
  ten moves, with ⌘ to the first or last position.
- Playing a move on the board that matches the record steps forward.
  Playing a different move asks first ("Play a different move?"), then
  drops the rest of the record and its analysis.

## Game records

**Load…** (⌘O; the record panel in Play and Study) reads a paste, or a
file picked with **From File…**. The form is worked out from the text:

- **GGF** (Generic Game Format), which GGS uses, so a game that does not
  start from the initial position (a random opening) is reproduced along
  with its starting position;
- a move list (`f5d6c3…`); case, spaces, move numbers such as `2.` and
  other stray text are ignored, so a PlayOK copy loads as it is;
- a board alone: 64 squares from a1 to h8 and the side to move, where
  `-` or `.` is empty, `X` `x` `B` `b` `0` `*` black and `O` `o` `W`
  `w` `1` white, with spaces and line breaks allowed anywhere in it;
- a board followed by the moves played from it;
- an Othello Quest saved game (its JSON).

Before loading, a preview shows the form, the discs and the position at
the move picked with its slider (the last one at first), which is where
the record opens; a board alone shows whose turn it is. If the board
already holds a record, loading asks first ("Replace the record?"),
wherever the record comes from — a paste, a file, or **Open in Study**
on another screen.

**Export…** (⌘S) shows the record as **Moves** (the first default), **GGF**,
**Board + moves** or **Board** (the position on screen), remembering the last
choice, to **Copy** or **Save to File…** (`.ggf` for GGF, `.txt` for the
rest). The move list drops the colours, the result and the starting
position, so GGF is the better choice for handing a game to other
software.

## Board editor

**Edit Board** (⌘E; the record panel in Play and Study) sets up any position by hand, a puzzle for example, starting from the
board on screen. Pick black, white or erase on the right (keys 1–3) and
press or drag across squares. A press that starts on a stone of the
picked colour erases for the whole drag. **Start Position**, **Clear**
and **Swap Colors** (every stone turned over, and the side to move with
them) change the whole board; ⌘Z / ⇧⌘Z undo and redo one press or
button at a time. The side to move's legal moves are marked as in a
game, and the panel says how many there are.

**Play from Here** (⌘↩) and **Open in Study**, at the foot of the
panel, replace the record with
the position (asking first if the record has moves). If the side to
move has no move, the record starts with its pass; if neither side can
move, both are disabled. **Cancel** (Esc) or leaving for another screen
keeps the board as it was.

## Book

![Book browser](img/gui-book.png)

*Book. The values of the candidate moves appear on the board, the
branches in the indented tree. Moves learned from real games carry a gold
Learned mark.*

The **Book** tab (⌘B) walks the book from a position. The tree on the
left lists the branches with each move's value and the number of games
it was played in; clicking a row makes it the new root, and **Open in
study** takes the line into Study. On the board only book moves can be
pressed. The right panel shows **This position** (its value, depth and
**Source**: book.zst or Learned from play) and **Next move**. ← goes
back, ↑ to the start, → follows the best move. Without a book file the
screen says so and offers **Open Settings**.

The **Learning log** tab lists every imported game (filter by All / Lost
games and by period). For the selected game it shows the move that lost
the most on a board, **Open in Study** for that position, and **Updated
book entries** — each move whose value was rewritten (old → new, or
New). **Show in Book** opens the position in the Book tab, and **Undo**
removes the game's import.

## Settings

Settings is a screen of its own; changes apply at once.

- **Engine** — the files the engine uses (the evaluation and endgame networks,
  book), each with **Choose…** and the load state, and **Reset to
  defaults** to forget the chosen locations. Without a choice,
  `weights/` is found by walking up. **Threads** (used by games,
  study and learning) and the midgame / endgame **hash table**
  sizes (from the next launch), offered up to what fits in half this
  machine's memory. **Learning**: the **Import this board's
  games** switch (games finished in Play), the counts of stored and
  learned positions, and **Learning Log**.
- **Display** — theme, language, and the board:
  coordinates, the grain of the tatami, the disc flip (None / Fast /
  Slow), orientation (Black at bottom / White at bottom / You at bottom) and the mat color.
- **About** — the version and build, the weights' version, a link to the
  website, and **Licenses**: KUROOBI's license and
  those of every open-source component the app is built with.

The settings are kept in the OS config directory.

## Keys

⌘N new game, ⌘Z take back, ⌘S export, ⌘O load, ⌘E edit board (these in
Play and Study only; elsewhere ⌘Z stays the text field's undo), ⌘B book, ⌘,
settings. In Study ← → move one move (⇧ ten, ⌘ to the end); in the Book
tab ← back, ↑ start, → best move. No shortcut acts while a dialog is
open or a text field has the focus. On Windows ⌘ is Ctrl and ⇧ is Shift, and
Ctrl+Y also redoes in board editing.

## Learning the book from real games (not repeating the same loss)

In back-to-back games against the same opponent, two deterministic
engines easily repeat the same game record. Inside the book the choice
is spread by a randomised pick with a tolerance (a draw among the moves
within **Book variety** discs of the best, 1 by default, weighted by how
often each was played; set in Play; the
width narrows in a straight line from the first move to none at move 30), but
that alone does not prevent a lost line from being played out again —
without a book the choice is completely deterministic, and the same loss
is repeated exactly.

So finished games are imported into the book **win or lose**
(`learn.rs`). Each position the game passed through is given the move
actually played and an evaluation of the best of the other legal moves
(the alternative), and the final disc difference (for a resigned game,
the search value at the end) is written back to the root with negamax.

- Since each position's value is the best of its candidates, the value
  of a loss only travels back through the stretch where the alternative
  was bad too, and **localises where a good alternative remains — at the
  losing move**. Even opening moves are never avoided as collateral, and
  following the same line, the randomised pick naturally veers to the
  alternative at the losing move
- Won games are imported too, so that a line which was only won because
  the opponent erred, where the alternative was better, is not kept
  believed good
- The values alone are not enough. The book is only consulted while more
  than 28 squares are empty, and only for positions whose every move has a
  value; past that the search decides, and it picks the losing move again.
  Within the tolerance, the randomised pick can also go back to a move the
  loss pushed down. So a move **learning demoted** — below its value in
  `book.zst`, or with no value there, and below the position's best learned
  move — is never played: wherever the book or the search picks it, at any
  number of empties, the learned best is played instead. A move the solver
  read out stays, since learned values are game results, not solves. A person who
  memorised a won game then finds KUROOBI leaving it at the losing move at
  the latest

Games finished in Play are imported; a record that was merely loaded, and
a game that does not start from the initial position, are not. **Import
this board's games** under Settings → Engine turns it off. The
[developer build](developer.md#learning-from-ggs-and-flipsight-games)
imports GGS and FlipSight games as well.

Whichever client played it, a game goes to the one learner of the
process (`crates/play/src/learner.rs`): it imports one game at a time,
one search at a time, and waits while a game is played or a search runs
on the board (the status bar shows Learning). It alone writes what is learned, to a file separate from the
book itself (`book_learn.txt` beside it), so the clients' imports never
overwrite each other and it does not clash while `bookgen` is updating
the main file; every engine reads the file again before its next book
move once an import is written, so the next game already plays the
learned line. Even where there is
no book file a "book of experience" grows from the positions real games
went through.

The Learning log follows each import all the way to **game → losing move
→ the moves that were rewritten (old→new)**. Write-back overwrites
values, so a single odd game changes the moves that follow — the details
are kept so it can be found, and **an import can be undone per game**.
Undoing restores the value of a move that was in the book already, and
removes, candidate and all, a move that was not.
