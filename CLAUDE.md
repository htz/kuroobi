# Working rules for this repository

The README and `docs/` document what is built and how; this file only
covers how to work here.

Code, comments, commits and docs are English. Japanese appears in
`README.ja.md`, the app's `ja.yaml`, the site's Japanese pages, and the
text of the design systems and canvases.

## Before landing a change

Any engine change must pass all three. CI runs them too, along with the
`nnue-scalar` build, `crates/web` (clippy, tests, wasm builds), the site,
the GUI frontend and the GUI app's clippy and tests. The app itself is
built only by the release workflow (`release.yml`), whose
`bundle-app.sh` also fails when a developers' feature is left in it.

```sh
cargo fmt --all
cargo clippy --all-targets -- -D warnings
cargo test --release
```

Clippy exceptions are mostly for loops whose iteration order is
meaningful and for wide signatures; each is allowed on the module or the
item that needs it, with the reason commented where it is not one of
these.

**The GUI and `crates/web` are workspace members outside
`default-members`.** Root `cargo fmt --all` formats them, but root clippy
and test skip them. When you touch the GUI, also run:

```sh
cd crates/gui && npm run check && npm run build
cargo clippy --all-targets -- -D warnings && cargo test --release
```

When you touch `crates/web`, or engine code it builds:

```sh
cd crates/web && cargo clippy --all-targets -- -D warnings && cargo test --release
cargo clippy --target wasm32-unknown-unknown -- -D warnings
cargo clippy --target wasm32-wasip1-threads -- -D warnings
```

CI uses the latest stable toolchain; when CI fails but local passes,
run `rustup update stable` before fixing anything.

## Touching the GUI

**Tauri embeds the frontend into the binary**, so the frontend builds
first:

```sh
cd crates/gui
npm run build
cargo build --release
```

**Verify the embed** by checking that the JS filename referenced by
`ui/index.html` (a content hash) exists inside the binary; content
strings do not show up in `strings` because the embed is compressed:

```sh
W=$(grep -o 'index-[A-Za-z0-9_-]*\.js' ui/index.html)
strings ../../target/release/kuroobi-gui | grep -c "$W"    # 0 means stale
```

**The app handed out is another build**: `crates/gui/tools/bundle-app.sh` makes
it without the `developer` feature and, on the screens, with `__DEVELOPER__`
false, which leaves out GGS, FlipSight, AI control and the `KUROOBI_*`
variables. After a change to the GUI, also run `npm run build:release` and
`cargo clippy --all-targets --no-default-features -- -D warnings`. A text of
the screens both builds have (Play, Study, Book, Settings) never depends on
those features: it reads the same with and without them.

**Never leave `.js` files in `src-ui/js/`.** Vite resolves
extension-less imports to `.js` before `.ts`. `npm run check` fails on
this.

**Take window-scoped screenshots** with the `window-screenshot` skill.

**Drive the GUI through its control socket, not by clicking**: with
`kuroobi-mcp` (`crates/mcp`, built by the root `cargo build` into
`target/release/` beside the GUI), as the `kuroobi-gui` MCP server in
`.mcp.json` (`kuroobi-mcp --mcp`) or from the shell
(`target/release/kuroobi-mcp [--instance test] status`). The
tools are named `namespace__operation`: `launch`, `quit` and `status` for
the app itself; `ggs__` (GGS), `fs__` (FlipSight bots; adding a bot or
changing its token, which carry the token, stay on the screen), `game__`
(the local board and engine),
`kifu__` and `engine__` for operations that mean the same with or without
the window, run through the same commands the GUI's controls run; and
`gui__` for what only the window has: `gui__show` / `gui__current` for its
menus, `gui__text`, `gui__screenshot`, and `gui__ai_control` /
`gui__set_ai_control` for the socket itself. A tool is a use case an outside
caller needs, not a widget: nothing that only changes what the screen shows
(browsing the book, filters) beyond switching menus. Dots or colons may be refused by the AI APIs the tools
are handed to. Each running GUI opens the socket
beside its GGS data (`ggs_games/.control.sock`; on Windows a named pipe
derived from that folder, `resources::control_pipe`) unless Settings > AI
control or `--no-control` turns it off. `--instance test` is
`tmp/guitest`, whose `ggs_games` holds only local-server accounts; use it
for anything that is not meant to reach the real GGS account.

**Launch the real GUI only from `crates/gui/`** (`launch` does): weights
and GGS data are found relative to the launch folder.

**The app's design system lives in `design-system/gui/`, its screen
designs in `design/gui/`** (how to build and publish each: its README). A
change to a screen updates `design-system/gui/project/screens.md` in the
same commit as the code.

**The site (`web/`) has its own design system, `design-system/web/`, and
its own canvas, `design/web/`; never the app's.** No text under 13px as it
appears on screen (graphics included), 44px for anything pressed. Any
change to what a page shows goes canvas first, then the design system if
the canvas needs something new, then the code; the canvas draws with the
design system's built components (`window.KuroobiWeb`).

**The notes (`web/src/content/notes/`) carry only what a reader building
an engine can use.** No internal working notes: how published values are
measured, which build (PGO or not) a number came from, CI, when a change
is kept or reverted, or reminders to the writer. Keep the prose short:
whatever compares goes in a table, whatever has steps, structure or numbers
goes in a figure (the `Fig*` components), and the text only joins them.

## Measure before deciding

1. **No measured improvement, no merge.** Discard the implementation.
   The README and `docs/` describe only what is built, so a rejection
   is not recorded there.
2. **Strength is judged only by head-to-head play**, never by training
   loss (MSE).
3. **Play the matches under game conditions** (`kuroobi-gtp --depth N
   --solve-empties M`, or a clock).
4. **Clear transposition tables every game.**
5. **Check both shallow and deep position sets.**
6. **Imported values must carry their relative scale.**
7. **Exactness is guarded by reference-implementation agreement**: root
   values must match a reference negamax.
8. **Suspect capacity before treating symptoms.**

- PGO training positions must include 30-empties problems.
- PGO is for release builds and the measurements the docs publish; while
  developing, measure plain release builds, the other engines' too.

## Weights and the book

`weights/` is not in git (size); tests needing it are `#[ignore]`d.

Locations are resolved by `resources`: a config file (the OS config
dir; on macOS `~/Library/Application Support/kuroobi/resources.conf`)
can re-point them; otherwise `KUROOBI_WEIGHTS_DIR`, then (the networks
only) what the GUI downloaded, then `weights/` in
the launch folder or up to two levels above it, then the checkout's own.
The GUI sets the config file in Settings > Engine.

**Call `quantize()` after loading NNUE weights**, or the SIMD path
crashes.

## UI strings live in the locale files

**No implementation file carries display text.** Every user-visible
string is a key in `crates/gui/src-ui/locales/en.yaml` and `ja.yaml`; the
screen calls `t('key')` (`crates/gui/src-ui/js/i18n.ts`). English is the
fallback for every language. The language follows the machine by default
and is switchable in Settings > Display.

Adding a string means adding the key to **both** files. `t()` must be
called during render — a module-level constant holding translated text
does not update when the language changes.

Two places cannot use `t()` and are fed over IPC instead
(`backend.*` keys, `set_backend_strings`): OS notifications and native
file dialogs, both rendered from Rust. Rust commands never return a
message; they return an `err.*` key (with `|name=value` for
interpolation) that the frontend translates via `tErr()`.

**Evals leave the engine as whole numbers**: on every screen
(`wholeEval` in `js/evalfmt.ts`) and in what is sent to GGS and
FlipSight. Decimals stay internal.

Japanese terms, used consistently in `ja.yaml`, the site and every Japanese document:

| Use | Not |
|---|---|
| 定石 | 定石 book, book |
| 読切 | 完全読み |
| 分析 (running evals over a record) | 採点, グラフ計算 |
| KUROOBI (our engine) | エンジン |

Code identifiers (`book`, `solve`, ...) and English UI text stay in the
engine's own vocabulary: book, solve, analysis.

GGS clocks and game endings use one word per idea in Japanese, English
and code alike (the server's own names in the last column):

| 日本語 | Not | English | Code / GGS |
|---|---|---|---|
| 持ち時間 | | Main time | `main`, clock's first part |
| 延長 (time spent past the main time) | ロス, 延長時間 | Extension | `ext`, `in_extension` |
| 時間超過 (main time used up, game goes on in the extension; whoever went first cannot win) | 持ち時間切れ | Over time | `over_time`, `timeout` |
| 時間切れ (extension used up too; the board ends at ±64) | | Out of time | `out_of_time`, `fatal-timeout` |
| 投了 (whole match, both boards of a synchro) | | Resign | `resign` |
| 中断 (whole match) | | Adjourn | `adjourn`, `stored` |
| 面 (one board of a synchro match) | 局 | Board | `board`, `.N.0` / `.N.1` |
| 決着 (how a match or board was decided) | 終わり方 | Decided by | `ending` |
| 石差 (GGS's figure for a match — a synchro pair's is the mean of its two boards, except in a tournament's game list, which shows their sum — or for one board) | 合計, 平均 | Disc diff | `my_diff`, `disc_diff` |

## Progress output

**Every tool and script that can run longer than a few seconds prints
its progress** (done / total, elapsed, time left) while it runs, not
only a line at the start and a result at the end. A new tool gets it
from the start; one found without it is fixed before it is run again.

## Comments

**A comment says only what the code cannot**: a measured constant, a
protocol quirk, or the reason behind a branch that looks wrong — each
in one line. Anything that restates the code, narrates a change, or
describes a test its name already describes gets deleted.

## Commits

- Messages are English and explain **why**, not what.
- Include numbers for anything measured.
- Sign commits (`commit.gpgsign` is on).
