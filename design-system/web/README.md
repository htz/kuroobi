# Design system: the web

The design system of the site and Kuroobi for web (`web/`). A web page is
read at arm's length, on any screen from a phone up, and used with a
finger as often as a mouse; the app's design system (`design-system/gui/`)
is sized for a desktop window and is not used here. The implementation in
`web/src/` is the source of truth; this folder describes it, and the
canvas (`design/web/`) draws with it.

Every page and every change to one follows this, in this order: the
canvas, then this design system if the canvas needs something it lacks,
then the code.

## Colour

The app's colour tokens, shared as they are (`crates/gui/src-ui/tokens.css`):
grounds `bg` / `panel` / `card`, lines `border` / `border-weak`, text
`text` / `sub`, `accent` for actions and the current item, `bad` for losses
and errors, and the board, stones and board marks. Dark is the default;
the theme menu or the OS switches to light. Text keeps 4.5:1 on its ground.

## Type

Two families: `ff-web` (Noto Sans JP) for everything, `ff-code` (JetBrains
Mono) for moves, records, numbers in columns and code. Greek letters (σ) come
from Noto Sans, which `ff-web` loads for that range alone.

| Token | Size | For |
|---|---|---|
| `t-display` | 34–60px | A page's own title (Notes) |
| `t-h1` | 28–40px | Section headings, an article's title |
| `t-h2` | 22–28px | Headings inside a section or article |
| `t-h3` | 19px | Card titles, the play screen's title |
| `t-lead` | 16–19px | The paragraph under a title |
| `t-body` | 16px | Body text, panel headings, a game's result |
| `t-small` | 14px | Controls (buttons, selects, toggles), table and list rows, notes under a heading |
| `t-meta` | 13px | Captions, labels over a control, table headings, legends, axis labels, dates |

**Nothing is smaller than 13px (`t-meta`) as it appears on the screen.**
That holds for text inside graphics as much as for HTML: a board or a
graph that scales with its box keeps its text at 13px or more at the
smallest size it is drawn, growing its text back as it shrinks (or
drawing in screen pixels). Text that does not fit at 13px is left out and
said once beside the graphic instead (a board's eval circles show the
value only, and a badge at its upper right says where a value came from:
a check on `text` for a solve to the end, an open book on `accent` for the
opening book, none for a search). `EvalLegend`, right under the board
whenever it shows evals, names each mark the board draws with a sample
of it, and nothing for a search, which has no mark; the book's entry joins
while the evals are the book's (a position the book holds).

Line heights: 1.9 for body text, 1.35 for headings, 1.5 for controls and
rows. Numbers in columns use tabular figures.

## Space and size

- Page: content at most `c-max` (1200px) wide with `gutter` (16–40px) at
  the sides; prose at most `c-text` (680px). Sections are `s-section`
  (64–112px) apart.
- Inside a panel or card: 20px padding, 16–18px between its parts, 8–12px
  between the items of a row.
- **Anything pressed is at least 44px tall** (buttons, selects, toggles,
  radio cards, links styled as buttons, rows of a table or list that can
  be pressed). A panel's heading row is 36px.
- Corners: 14px for panels and cards (`r-card`), 10px for controls, 8px
  for small buttons, a pill for tags.
- A page works at 390px wide: columns stack, toolbars wrap, wide tables
  scroll inside their box, and nothing scrolls the page sideways.

## Labels

A control's label names its object and the action on it, and nothing
else: 棋譜を読み込み, 棋譜を分析, リンクをコピー (Load a record, Analyze
the game, Copy link). 開く is for files only; a record comes in pasted, picked
or dropped, so it is 読み込み. No する, no sentence, no explanation; the object is never
dropped either. A switch says what turning it on shows (盤に評価値を表示).
Sending something elsewhere is one Share menu (`MenuButton` with the share
icon), not a button per way of sending.

A control that cannot be pressed loses its ground, its border goes to
`border-weak` and its text to `sub`, so it never reads as one that can.

## Components

Each is a React component in `web/src/components/` (the site's markup
pieces are classes in `web/src/styles/site.css`). The canvas mounts them
from the built bundle as `window.KuroobiWeb`.

| Component | What |
|---|---|
| `Icon` | A 24-grid line icon in the text's colour, 18px beside a label: share, link, copy, x, more, open, chevron, close, file, load, redo, check, external, view, first, prev, next, last |
| `Button` | `primary` (accent ground) or `secondary` (outline); 44px, never smaller; text `t-small` 500/700; an `icon` before the label, which sits in `.w-btn-label` so a narrow bar can keep only the icon (the button then carries the label as its `aria-label`) |
| `MenuButton` | A `Button` that opens a list of actions under it, right-aligned: `card` ground, 44px items with an icon in `sub`; Escape and a click outside close it, arrow keys move between items. An item with `checked` is a switch (`menuitemcheckbox`): it stays open when pressed and shows an `accent` check at the right while on |
| `Dialog` | A modal over the page (`<dialog>`): `panel` ground, `border`, 20px padding, title `t-body` 700 with a 44px close button at its right, actions in a wrapping row at the foot; Escape, the backdrop and the close button close it; `inline` draws it in place for the canvas |
| `Tag` | A value's label inside a component (the format a record was read as): a 24px pill, `t-meta` 500 on `card` |
| `LoadRecord` | The load dialog: a 5-row `ff-code` text box that also takes a dropped file (dashed `accent` edge while one is over it), a 120px board of where the record ends with its format `Tag`, file name, disc counts and moves · side to move; Choose a file at the left of the foot, Cancel and Load at the right. Reads what the app reads: moves, a board, a board with moves, GGF, Othello Quest. Its picker, like Load an obf's, lists every file: a type filter greys out .ggf and .obf on iOS, which has no type for them |
| `BoardCover` | A card over the board for what has to be settled before the board is played (a game's colour and strength, and Start the game): the board dimmed behind it in the page's ground, a `panel` card up to 380px with a `t-body` 700 title. It sits in the board's frame, so it is in view wherever the board is, a phone's first screen included |
| `StepNav` | Moving through a record from just under the board: first, back, `n / m` (`ff-code`, the current ply bold), forward, last; 44px buttons, the ends disabled where there is nowhere to go |
| `Segmented` | A choice of pages or modes shown side by side (Play / Study / Benchmark), or with `onSelect` a choice within the page (a `FigReplay`'s lines), the same to look at; 44px items in a 3px-padded frame, 18px at their sides (12px on a phone, 4px under 380px, so the names keep one line) |
| `RadioCards` | Two to four exclusive choices as cards; 44px each. Where the choice is a colour each card holds its `stone`, the name and a `t-meta` `sub` `hint` at the right (first, second); the radio dot goes (it stays for keyboards and readers) and the chosen card shows as `card` ground with a 2px `accent` edge. Disabled, the whole set goes to 0.7 and `sub` text, the chosen card keeps a `border` edge and the others `border-weak` |
| `Select` | A native select styled to 44px, `t-small`, with its own `chevron` 14px in from the right edge (the browser's arrow is turned off); full width in a panel |
| `Strength` | KUROOBI's level: a `Select` of Lv1–Lv13 by name alone, and Custom, which opens two `Select`s for depth and solve under it; then what the level reads with (`.w-level`): a `panel` box, 8px corners, `t-meta` rows of a `sub` label and an `ff-code` value at the right — search depth and solve, and with `book` (a game's level) how far it plays the book and how wide it picks from it |
| `Field` | A `t-meta` `sub` label over a control or a value (`.pa-value`, `t-small`), 8px apart |
| `BenchTable` | The endgame problems of a set, one 44px row per problem: an 18px checkbox with the number as its label (52px × 44px; the one in the heading picks all not solved yet, or with none left all of them, dashed while only some are), which on a solved row is an 18px `redo` mark in `sub` until pressed, then the box again, checked, empties, then time (3 decimals), nodes and NPS ending flush right so a phone shows them without scrolling, then the answer (two best moves, `/` between, the rest counted in `sub` `t-meta` (他 7); empty where the obf gives none; a cell too narrow ends in …) and KUROOBI's move and value 12px apart from them; a value that is not the answer in `bad`; the problem being solved shows `Busy`'s dot under time, and while solving the boxes are disabled. A row pressed outside its box shows its board and is the current one (`card` ground, `accent` edge). The totals (time, nodes, NPS, and right answers of those solved that have one) close it in 700 once one is solved. `ff-code`, wider than its box scrolls sideways inside it, the checkbox and number staying at the left |
| `SolveBar` (`.w-bar`) | What is done with the problems picked, floating at the foot of the screen: a `panel` card up to 480px, 16px off the edges, Clear selection and a primary that counts them (Solve 3 problems); while solving `Busy`, n / m, Stop and a `Progress`. Nothing picked, no bar. The page ends clear of it and a `Toast` comes over it |
| `Toggle` | An on/off switch with its label on the left; a 44px row, a 44×26 switch |
| `Progress` | A known share of work done; a 6px bar, `track` groove, `accent` fill |
| `Busy` | Work running now: an 8px `accent` dot and `t-small` `accent` text |
| `StoneDot` | A disc's colour: 28px in the `Scoreboard`, 18px beside a label, 12px in a table |
| `Panel` | A titled box on the right of the play screen: `panel` ground, `border`, 20px padding, heading `t-body` 700; a `note` (`t-meta` `sub`) at the heading's right |
| `Scoreboard` | Both sides' disc counts above the board, one card each, Black left: 28px stone and a 32px `ff-code` 700 count; no names (the panel says which colour is yours). The side to move stands out: its card raised (`card` ground, `border` edge) and its stone ringed in `accent` with a 3px gap; the other side's stone at half strength and its count in `sub`, on a `border-weak` card. While KUROOBI thinks its ring breathes and `Busy` sits at the right. A card under 260px wide (a phone) sits closer (10px gaps, 12px sides) and keeps only Busy's dot, the words left to screen readers, so the card never wraps. Once the game is over the same two cards, at the same 72px, say who won at that same right, so the stone and the count never move, coming in with a short rise: the winner's card raised with Win (`t-body` 700, `t-small` on a phone), the other's back as an idle side's with Loss in `sub`; a draw raises both with Draw. A card too narrow for that (under 166px, a small phone) puts it under the count. In a game the player's own card carries the tone: a win fills it in `accent-dim` with `on-accent` text, a loss gives it a `bad` edge and a `bad` Loss; study stays neutral. The full `result` (You win / KUROOBI wins / Draw; in study Black wins / White wins / Draw) with the count is the status screen readers hear |
| `Toast` (`.w-toast`) | That something was done (copied): a 44px `card` pill with an `accent` check, at the foot of the screen, centred, for 2 seconds |
| `.w-more` (class) | A link that stands on its own (all notes, open in Study, the related notes): `t-small` 500, a 44px target |
| `.tag` (class) | A label on a card or an article (Web, Search): a pill, `t-meta` 500, `sub` on `panel` |
| `Board` | The board, as the app draws it, with web text: coordinates and eval values never under 13px on screen; an eval circle shows the value only, the best in `mark-*-best` and bold. A move is shown being played: the placed stone grows in (200ms), each stone it turns narrows to nothing and opens in its new colour (320ms), nearer ones first, 60ms apart; until they settle the board shows no legal marks and takes no clicks. With reduced motion there is no movement; `marks` outlines squares in `accent` (2.5px on screen), as `FigBoard`'s `hi` |
| `CandidateList` | The moves of a position, best first: square (`ff-code`), value; 40px rows, `t-small` |
| `KifuTable` | The record: #, move with `StoneDot`, then by `columns`: `eval` (study) the value with the loss (▼, `bad`) before it, then how the analysis read that position in `sub`: its depth, Solve when solved, a selective endgame solve's confidence (確率 73%), or Book (定石) when the value is the book's; `none` nothing; `reading` (a game) nothing either, but KUROOBI's own moves end in a `sub` chevron and pressing one (tap, click, Enter) opens under it what it read, as one block with the row (one `card` ground, one hover, the accent edge running down both when it is the current move): a three-column list under the move column, each a `t-meta` `sub` label over its `t-small` `ff-code` value — Eval, Depth (or Solve), Time on the first line, Nodes and NPS on the second; a move played from the book shows only Eval and Depth, reading Book (定石), having taken no search. Nothing of it shows until someone asks for that move. 44px rows, `t-small`, heading `t-meta`; its box grows with the record up to 360px and scrolls beyond |
| `EvalGraph` | Eval over the 60 moves of a game, Black's view, said in the heading (黒視点), beside the plot on the right where it is wide enough (黒有利 / 互角 / 白有利), and inside it at every width (▲ 黒有利 at its upper left, ▼ 白有利 at its lower left, over the lines with a `bg` edge and under the points; a losing move near the start puts its label a line further in): drawn in screen pixels, axis labels and legend `t-meta`, the readout of the move under the pointer `t-small` in the heading row; the losing move marked in `bad`. A point from the book is filled in `gold`, one solved in `text`, one searched in `accent`, and one solved selectively a `text` ring between them, its readout giving the confidence (確率読み 73%). Points are sized for 9px between moves and shrink with a narrower graph, so a phone's stay apart. A mouse reads out the move under it and jumps there when pressed, and on while dragged; a finger sliding sideways reads out and jumps the same, its readout staying after it lifts, while a vertical slide scrolls the page |
| `FigFlow` | Kind A, a flow (`notes/FigFlow.tsx`): `steps` down one main line, each a box (`n`, a `sub` line, a `val`, a `role`, `dec` for a decision's pill) with the edge arriving from above (`label`, `dashed`, `both`); `to` branches right through a labelled connector, the first beside the box and the rest under it; `from` a side input pointing back in; `{ par: [a, b] }` two columns split off and joined back; `back` a loop up to a step's `id`. Boxes are 1fr / 148px connector / 1fr; a flow with no branch is one 360px column |
| `FigLanes` | Kind B: lanes of steps one above the other, a head and a `sub` note each, every box as wide as in the longest lane so lengths compare; `strong` arrows (3px `ok`) with a `foot` saying what they carry |
| `FigSequence` | Kind B: participants as columns over dashed lifelines, one 52px row per message (label over its arrow, `dashed` for a reply), a message to itself as a loop, a note in `gold` in its participant's column |
| `FigBars` | Kind C: label, bar, value per row, bars from 0 to the largest value; two `series` per row drawn as two 14px bars, the first quiet; with a `band`, diverging from a zero line, the noise band shaded through every row and values inside it quiet |
| `FigColumns` | Kind D: columns from 0 over ordered categories, y ticks and gridlines, the values over them (only the highest past 8 columns) |
| `FigLines` | Kind D: one or two series over categories or a numeric x (`points`, `xTicks`), the first solid `accent` with dots and its values above, the second dashed `sub` with rings and its values below; a `shade`d span of x with its label |
| `FigRange` | Kind D: ranges on one number line, a row each (a 10px bar, a ring at `at`, `quiet` for the second method), the line's ticks under them |
| `FigBoard` | Kind E: an 8×8 board in the board's colours with coordinates, text on its squares in the marks' dark ink, stones, `hi` squares ringed in `accent`, `dim` squares (or the `rest`) faded, facts beside it as a `sub` name and a mono value |
| `FigMasks` | Kind F: small 8×8 masks, a name over each and its size under it; `accent` the shape as drawn, light `accent` its other orientations |
| `FigTree` | A game tree the reader steps through (`tree` as nested arrays, leaves the numbers): at first only the leaves have values and every other position is a dashed `bg` box with `?`; each step settles one position, children first, and a `t-small` `sub` line under the tree says how (`相手の手番: +3・+12 の小さいほう → +3`, the value in `accent` `ff-code`), with a `StepNav` (up to 300px, centred) under it. The position just settled is `fg-main` and the edge to the child it took 2.5px `accent`; a child taken earlier keeps a 2px `text` edge, the others 1.5px `sub` at 45%. Once the root is settled, the line both sides play is `accent` from the root to its leaf and the legend's line says so. Rows are 104px apart, boxes 64 × 46px (leaves 52px), each level named at the left in a 132px column (your turn, the opponent's, the tips of the search). With `negamax` every value is from the side to move: a settled position puts its children's values negated on their edges (`ff-code` `t-meta` on `bg`, the ones just used in `accent`) and takes the larger. On a phone the names go above the tree as a list (`1 段目 自分の手番 · …`) and boxes narrow to 56px (leaves 46px) |
| `FigReplay` | A record the reader steps through (`moves`, from ply `at`). The `Board` (moves shown being played) and its `StepNav` under it (`nav`) are always the figure; a note asks for the rest, so each shows only what it explains: `list` the record as a `KifuTable` beside the board (a row pressed goes there), `lines` records to switch between with a `Segmented` over it, `notes` a word on a move (its number in `ff-code`, a value in `ok` or `bad`, a `sub` note), `series` values per move as `.fg-kv` beside the board and, with `bars`, a strip under it (one column per move, those played in `accent`, the current in `text`, the rest `sub` at 45%; pressed or dragged it moves there), `compare` a second record on its own board, both stepped by one `StepNav` and each with its moves so far in `ff-code` under it, an `ok` pill (同じ局面) when they stand the same; `marks` squares outlined at a ply (the stable discs). The board shows the legal moves of every position; a line shorter than the ply shown goes to its own end. With nothing beside it the board is centred at up to 360px; with something it sits left at up to 300px, stacked on a phone |
| `FigLive` | A figure KUROOBI fills in on the reader's device (`demo`: `solve`, `selective`, `tt`, `clock`): the `Board` at up to 300px on the left, a `Select` (an FFO problem, or the time left), the run's buttons in `.pa-buttons` and what came back on the right, stacked on a phone. Nothing loads until a button is pressed: before that what the model downloads as in `t-meta` `sub` (初回 26.4 MB), then `Busy` with a `Progress` and MB downloaded, a failure as the play screen's alert row. While it reads, `Busy` and its button turns to Stop (secondary). `solve` puts every move's exact value on the board, `EvalLegend` under it, and value, best move, nodes, time and NPS as `.fg-kv`; `selective` (the levels' selective solve at its mildest cut, then the exact one) and `tt` (a depth-20 midgame search, Read and Clear the table) add a row per run to an article table under the board, figures right-aligned in `ff-code`; `clock` adds a row per time left to an article table (`.na-table.fg-clock`; on a phone each row takes two lines, the bar across the width and then the move and its figures, each named by its `data-label`, with no header row): its time as a bar, drawn as the budget (quiet) up to a `.fg-bar-mark` at 80% of the track when the search starts, the time used filling it in `accent` as it reads and running on past the mark in `bad` (`.fg-bar.fg-over`, its figures too, with a legend key) when it overruns, rescaled only past the track's end, `used / budget` under it; then the move, eval, depth and nodes it read, `—` while it reads. The board carries each chosen move's eval and shows the legal moves |

Evals on the screen are whole numbers; which move is best, and the order of
moves, come from the unrounded values.

## Figures

A note's figures are drawn from data in the MDX (`<FigFlow steps={…} />`), by the components
in `web/src/components/notes/`, never as pictures or hand-written SVG. Every kind:

- sits in the frame of the article's code and tables (1px `border`, 12px corners, 24px 20px
  inside, 20px 16px on a phone) and wraps sideways inside it rather than the page;
- has a caption in a `panel` foot bar, `t-meta` `sub`, led by its number in `text` 500: 図 n
  (Fig. n in English), counted per article by CSS, so a figure moved or added renumbers itself;
- colours by role, from the tokens only, so both themes hold: `accent` the main thing or the
  series being shown, `ok` what is kept or returned, `bad` what fails, `gold` an approximation or
  a table look-up, a dashed `sub` edge for what is fixed or only referred to, `sub` at 45% for a
  baseline or a value within the noise. A role tints its box's ground 14% over `card`. A legend
  names each colour a figure uses, over it;
- draws lines 1.5px `sub` with 8px heads (a series 2.5px, a carried-over arrow 3px `ok`), dashed
  for a deadline, a fallback or a reply;
- sets every text in HTML at screen size, `t-small` in boxes and bar labels, `t-meta` for edge
  labels, ticks and values, nothing under 13px; code between backticks is plain `ff-code`. A
  chart's plot stretches with its box but its text does not scale;
- starts bars and columns at 0 (lines may start above it), every value written beside its mark.

On a phone (560px and under) each kind re-flows, never shrinks: a flow becomes one column with
the main line 27px from the left and each branch on its own row under its box; lanes of more
than three steps turn to run down side by side; bars put the label over the bar; columns past
7 keep only the highest value and past 10 every other x label; a sequence's columns narrow and its
labels wrap; masks go three across; the board shrinks with its text at 13px and its facts go
under it.

A loop back up leaves its box to the right, its label over that stretch, rises at three
quarters of the connector column and comes back into the box it returns to with a head; on a
phone it keeps a 24px lane at the right of the rows it passes, its label under the box it
leaves. The boxes it starts and ends at take no branch to the right.

## Play screen states

A game keeps an unhurried pace whatever KUROOBI's speed: its stone lands no
sooner than 800ms after yours (yours has turned its stones by then), and the
turn comes back to you only once its stones have settled; until then its
card stays the one to move. The result shows once the last stones settle.

The page opens with a `BoardCover` over the board: your colour, KUROOBI's
strength, and Cancel beside Start the game, which waits for the evaluation.
Cancel always closes it on the board as it stands; with no game yet that is
the opening, under it Take back (disabled) and New game as the primary button.
The game panel then holds what applies while playing: Take back and New game
first, the switch for evals on the board (off, and there before a game too),
then the colour and strength the game was started with, disabled (a setting
that cannot change now is shown as one, not as text). New game is the primary
button once the game is over. It brings the cover back over the board as it
stands, so the final position stays in sight and a slip loses nothing; Start
the game clears the board. A game in progress is kept in the tab
(`sessionStorage`), so going to study, a page of its own, and back finds it
again. The evaluation loads, or fails to,
only before a game; a failure is an alert row (`bad` edge and text) with
Reload the page.

The cover has three uses, one title each: Set up a game (New game, from the
opening); Play from this position, when a record that has not ended is loaded
in play or Play from this position is pressed in study, with the record's board,
scores and moves under it, a Starting position `Field` (move n · side to move)
above the colour (the side to move by default) and Start the game; and Game
settings, from Change settings in the game panel (under the colour and strength
it shows disabled) or in a phone's game menu, with Continue the game. Cancel leaves
the game as it was in all three. A changed colour or strength applies from the
position as it stands: KUROOBI reads again if it is now its turn. A loaded record
that has ended goes to study.

Study has a `StepNav` under the board. It reads the position's moves only
when the worker is free: while the whole record is analyzed the candidate list
says so, and at the end of a game there is nothing to read.

The layout is `.pa-*` in `site.css`, which the canvas boards use too. Wide,
the board and what belongs to it (score, `StepNav`, graph) are the left
column and the panels the right. Below 860px the two become one column in the
order a phone is used: score, board, then what moves it, the graph, the record.
In a game that is one row under the board in place of the game panel: Take back,
New game and an icon-only game menu (`more`) holding the evals switch and,
while the game goes on, Change settings; in study it is
the `StepNav` and the analysis panel. Below 560px the bar above keeps to one row: the
page's name is left to the header (it stays for readers), and Load and Share
keep only their icons.

## Benchmark

`/play/bench/` solves endgame problems to the end in the browser and times them: FFO's
four sets (`problems/fforum-*.obf`) built in, and any obf one loads. The results `Panel`
(its note how many are solved, 8 / 19) with the `BenchTable` is the left column; the
right holds the `Panel` of the set (Benchmark, the threads the engine searches on as its
note, the set as a `Select`, Load an obf, then a primary that
solves at once: Solve all 19, Solve the 11 left once some are, or Solve all 19 again once
all are; with any picked it is the `SolveBar`'s own, Solve 3 problems) and under it the board of the
current problem, with each move's value from the obf on it where the obf gives them
(the best bold, no mark: nothing says whether they were solved), its set, number,
empties and side to move, and Open this position in Study. The set, its results, the
picks and the problem looked at last the visit, so coming back from Study finds them.
The `SolveBar` solves what is picked, one or many, in
order; only the rows solved change, each leaving the picks as it is solved, and Stop
leaves the problem being solved as it was, it and those after it still picked. A solved
row's redo mark picks it to be solved again, among others or alone, its result staying
until then. While solving, everything but the rows and Stop is
disabled. A loaded obf joins the sets under its file name and is chosen; its problems
are numbered from 1, and a file with no board in it, or one over 10 MB, is said so in a
`Toast`. Choosing a set clears the results and the picks. Each problem is solved from
empty tables. On a narrow screen: the board, the set's panel, the results.

Moving between play, study and the benchmark does not reload the page (Astro's
`ClientRouter`, with no animation): the engine and its evaluation load once per
visit, so the loading row shows only the first time. A page left while the engine
is still searching restarts it, so the next page does not wait behind that search.

## Site pages

The header, footer, notes index, articles and the 404 page are markup with
classes in `site.css` (`.hd-*`, `.ft-*`, `.nx-*`, `.na-*`, `.np`, `.nf-*`);
the canvas boards use the same classes, so a board and its page cannot drift.
On a phone the header's sections take a second row and the language button
keeps only its globe. Every link standing on its own is 44px; links inside a
sentence are not. An article's code block is a framed figure with the
language and a Copy button in a bar over it, and copying shows a `Toast`;
tables sit in a bordered, scrolling frame. The contents list does not follow
the scroll and marks the first section until another comes into view. An
article has at least one tag; the first is its breadcrumb. The top page leaves
out its notes section, and the play page its related notes, while there are
none. The 404 page answers every missing path in both languages, so it says
everything in both.

A link out of the site opens in a new window and says so: an arrow leaving a
box after its text (`.w-ext-icon`, 14px), and "opens in a new window" for
screen readers. The header's GitHub button, an icon already, carries a smaller
arrow at its corner; a menu item that leaves the site (Share on X) carries it
at its right. Links out of a note get the same when the page loads.

Japanese the site writes breaks only between phrases: `ja.json` carries U+200B
there (and a no-break space inside a name such as Kuroobi for web), and the
element carries `.w-keep`. A note's body, written elsewhere, asks the browser
to break by phrase (`word-break: auto-phrase`) where it can.

## Share images

A note's share image (1200×630) is one column in the middle: the drawing for
the note's first tag at the top, the title, and the KUROOBI logo at the foot.
All three sit in the middle 630px, which a square crop keeps. The drawings are
line art in the accent colour, one per tag: a search tree, an evaluation curve,
a bitboard, an open book, a browser window.

Behind them lies the site's board, only there to say "Othello": seen flat from
above (never in 3D or perspective), exactly 8 columns across the full width,
faint, centred, with the starting position's four stones behind the title. The
title is set at the largest of 80, 68, 56 and 48px at which it fits the column
in two or three lines. `web/src/lib/ogp.ts` draws it at build time as the
article's `ogp.png`, which the article's `og:image` names.

## Building

The canvas mounts the components from a bundle built from `web/src/` (not in
git). Run after `npm ci` in `web/`:

```sh
node design-system/web/tools/build.mjs   # -> design-system/web/project/components/bundle.{js,css}, design/web/project/site.css
```

`bundle.js` is `window.KuroobiWeb` (it reads `window.React`); `bundle.css` is
the site's style layer (`web/src/styles/site.css`) without the colour tokens,
which the canvas has from its copy of the app's `tokens.css`. Copy both to
the canvas's `project/ds/kuroobiweb/components/` when they change.
