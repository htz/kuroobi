# Developer features

What the app built from a checkout has and the app handed out does not: the clients for GGS and
FlipSight, AI control, and the environment variables. The rest of the app is in [GUI](gui.md).

They sit behind the `developer` Cargo feature, on by default, and `__DEVELOPER__` on the screens
(`npm run build`; `npm run build:release` turns it off). `cargo build --release` in `crates/gui/`
builds them in; `crates/gui/tools/bundle-app.sh` builds the app without them. In the developer build
the left menu has a GGS and a FlipSight section below Book, the status bar ends with the GGS
connection and, once a bot is added, FlipSight's, and Settings has **AI control** and **GGS**.

## AI control

Settings → AI control turns on whether AI tools may drive the app, and shows how to register
`kuroobi-mcp` with them. What they do shows on the screen as if done there: a move they play in a
running game is answered. The app listens on a Unix socket beside its GGS data; on Windows, on a
named pipe that only your own account can open. On Windows, put `kuroobi-mcp.exe` in the folder of
an installed `kuroobi-gui.exe` to have it drive that one. `--no-control` keeps the socket closed.

## Environment variables

| Variable | Effect |
|---|---|
| `KUROOBI_WEIGHTS_DIR` | The folder of the weights and the book, ahead of what Settings chose |
| `KUROOBI_LEARN_LOG` | Where the learning log is written |
| `KUROOBI_THEME` / `KUROOBI_LANG` | The theme and language, ahead of Settings → Display |
| `KUROOBI_AUTOPLAY` | Opens a screen or starts a game at launch (`both:12`: KUROOBI plays both sides at level 12) |
| `KUROOBI_NO_RATED` | GGS games are unrated |
| `KUROOBI_GGS_AUTOCONNECT` | Logs in to GGS at launch even when another client did last |
| `KUROOBI_GGS_AUTOLOOK` / `KUROOBI_GGS_AUTOWATCH` | With the above, looks at one game / observes the listed games (`auto`: those in progress) |
| `KUROOBI_GGS_AUTOVIEW` | Opens a GGS screen at launch |
| `KUROOBI_GGS_DEMO` | Fills the GGS screens with a made-up session and connects to nothing |
| `KUROOBI_GGS_WIRE` | Where the GGS wire log is written |
| `KUROOBI_SESSION_LOCK` | The file that keeps two clients from logging in to GGS at once |
| `KUROOBI_FS_BASE` | The FlipSight server (`tools/fake_server.py` stands in for it locally) |

Those set at launch show as badges in the title bar.

## Learning from GGS and FlipSight games

GGS and FlipSight games go into the book as games finished in Play do (see
[Learning the book from real games](gui.md#learning-the-book-from-real-games-not-repeating-the-same-loss)).
Games on a server not marked Public, and a GGS game adjourned or aborted, are not imported (one that
is resumed counts once it ends). A GGS game is imported from the position it started from, a random
opening included. A FlipSight game is taken from the site's record of it, the opening included, so
both games of a match against a bot and the single game against a person go in. Each has its own
switch, on by default: **Learn into the book** under Settings → GGS → Playing and watching, and the
same per bot in FlipSight's My bots. **Book variety** is set for GGS and per bot too. The learner
waits while a GGS game or a FlipSight match is on, and a bot or a GGS session already running plays
the learned line from its next game.

## GGS (online play)

A client for GGS (Generic Game Server) is built in. On GGS KUROOBI always
plays to the clock. The board, the clocks and the players' rows are drawn
with the same parts as a local game. Players are shown by their login
names, the logged-in account included. The app posts OS notifications
when a game starts, on your turn, on a request, at the end of a game and
when the connection drops (it reconnects by itself after 10 seconds).

### Log in and accounts

**Log in** takes a server (**Add server…** adds one by `host:port`), a
login name and a password. An account that logs in successfully is saved
(the password stays on this computer), and the login screen then lists the
saved accounts by server. Each server and login keeps its own history,
chat and wire log, so switching accounts or using a test server never
mixes records. The account menu in the status bar switches between saved
accounts. Settings → GGS → Servers and accounts manages servers (Public
or Test), accounts and **Log in at start**.

### Play / observe

![A standard game on GGS](img/gui-ggs.png)

*Play / observe. A standard game in progress: both clocks, KUROOBI
thinking with its eval on the board, and the evals and thinking times of
both players under it.*

The list on the left holds your games and the games you observe (All / In
progress / Over), newest first; a synchro pair is one row. Finished
games can be removed from the list one by one or all at once.

The game shows one board, or the two boards of a synchro pair side by
side. Each board has the players' rows (rating, last reported eval and
time, the turn and the clock) and a status line: thinking with the depth,
solving, or the analysis of an observed game. Under the boards sits one
eval graph in the same place either way, from the side of the player
named in its title. For a synchro pair it plots the two boards' evals at
the same move number added together: the colours are swapped, so the sum
stays near 0, and a swing shows which board moved the match; a gold mark
shows the move where the two games split. Think time shares the frame as
faint bars from the 0 line, one player's up and the other's down.
Hovering shows both players' evals and times for that move.

The toolbar holds **Watching** with the number of spectators (pressing it
lists them; a name opens that player), **Adjourn** and **Resign** for
your own game (both ask first; tournament games cannot be adjourned),
**Stop Observing** for an observed game, and **Record** once the game is
over. With no game, the screen offers what can start one: resuming an
adjourned game, requests waiting in the lobby, or **Ask for a game**.

**Record** (and the finished games on Players and Results) opens the
game viewer: replay with autoplay, **Board 1 / Board 2** for a synchro
pair, **Copy Game Record**, **Save to File**, and **Open in Study**.

### Lobby

- **Ask for a game** opens the request sheet; **Accept requests** turns
  incoming requests on or off (saved, and sent to the server).
- **Waiting for you** — adjourned games (**Resume**), requests to you
  (**Decline** / **Accept**) and your own requests (**Withdraw**).
  Press **Refresh** to bring the adjourned list up to date before
  resuming.
- **In progress** — the games being played on the server, with
  **Observe** / **Stop Observing**. Observing opens the game on Play /
  observe.
- **Open requests** — requests without a named opponent, with
  **Accept**.

### Asking for a game and auto match

The request sheet sets the **Opponent** (a dropdown of everyone online,
searchable, showing who accepts requests and who is playing; **Anyone**
makes an open request), the **Format** (synchro random 14–20, synchro
standard, standard, random 16), the **Time control** and **Rated**.
The time control is a main time and an extension together, as
tournaments set them: 1 or 3 minutes with 30 seconds (the recent
tournaments), 5, 10 or 15 minutes with 2 minutes (GGS's own extension,
left out of the request), or **Custom…**, which shows a field for each: a main time from 0:01
and an extension from 0:00, up to 99:59 (the same floor as local games),
starting from the pair selected just before; the first default is 5
minutes with 2 minutes of extension. It remembers the last choices. There is no increment:
KUROOBI's time plan only sees the time left, so an increment would go
unused.

A custom clock is one `mm:ss` field typed from the minutes: each part
shows its digits right-aligned as they come (`1` is 01:00), two minute
digits or `:` move to the seconds, Backspace takes back the last digit
and steps back into the minutes, and a seconds digit that would make 60
or more is refused. Clicking a part, or moving onto it with the arrow
keys, selects it: the next digit replaces it, and neither part ever
holds more than two digits. The value is kept on Enter or leaving the
field, pulled into range.

Picking an opponent reads their finger, and the sheet judges the request
against their decline formula the way the server does (the formula is
theirs, so `m…` is them and `o…` is you), again whenever the format, time
or Rated changes. A request it would turn away cannot be sent: a card
lays out their formula as an outline of "any of" and "all of" groups,
each condition in words ("not synchro", "the main time under 3 min
20 s"), with the ones that hold marked and the rest folded away. Every
marked line of an "any of" group has to be cleared, one of an "all of"
group is enough. Values only
the server knows (`rnd`, `playing`) leave the decision to it.

**Games: Repeat (auto match)** asks again and again: after each game it
waits the given seconds and asks the same opponent, up to the given
number of games (0 keeps going until stopped), optionally also accepting
requests that arrive meanwhile. Auto match needs a named opponent, asks
only while that opponent is online, and stops with a notice when the
opponent turns the request down twice in a row. It checks the
opponent's decline formula before each ask as the sheet does and stops
without asking when the request breaks it, or at once if the server
still answers that the request does not fit. While it runs the status
bar shows Auto match; pressing it reopens the sheet to change or stop it.
The sheet also opens from Players (with the opponent filled in) and from
a result's **Rematch**.

### Players

Your own ratings (random opening and standard) sit on top, then the
players: **Online** (rating in both pools, whether they accept requests,
and whether they are playing, online or offline) or **Top** (the ranking
of either pool), with search by name and paging. A row opens the
player's drawer: **Summary** (ratings, **Ask for a game**, **Chat** and
the rating trend), **Game history** (each game opens in the viewer) and
**Profile** (what `finger` reports, including their accept / decline
conditions).

### Results

Your finished games and how the rating moved. Pick the pool (Random /
Standard / All) and the period. For one pool the rating history is drawn
with the rating, the change over the period, W / L / D, win rate,
average disc difference and best rating; All shows the two ratings
instead, since there is no rating across pools. Games from the server's
history are mixed in. Each row shows the format, the recorded disc
difference, how the match was decided when it was a resignation or an
adjournment (GGS decides those for the whole match, both boards of a
synchro), and each board's own result as GGS scored it (±64 for running
out of time; a synchro match's difference is the mean of its two boards,
as GGS reports it), and **Won / Lost on time** (the extension ran out
too, the board counts ±64) or **Won / Lost on over time** (the main time
ran out first and the board was finished in the extension; whoever ran
out first cannot win it). A row opens the drawer with the opponent's
rating, format, time control, your colour per board, date, the rating
change, each board's players with the clock they ended on (the main time
left, or the extension left once in it), the eval graph of the game when
its record carries evals, **Open Record** and **Rematch**. Games recorded
before this get the disc difference per board from their record, and how
they were decided and the clocks from the GGS wire log for as long as
the log (with its previous generation) still holds them.

### Chat

Public chat and one conversation per person (**New Conversation** starts one
with anyone online). Unread messages are counted on the menu.
Nothing is translated on its own: **Translate** under someone's message
puts that one message into the app's language (Japanese or English)
below it, and **Hide translation** folds it again. Each login appends
its chat to
`chat/<login>.jsonl` in its data folder, and the latest 300 messages per
conversation are restored at startup. 5000 per conversation are kept; on
overflow the file is rewritten and packed down. An unreadable line (such
as a last line cut short by a crash mid-write) is discarded and the rest
is used.

### Tournaments

Tournaments run by GGS's `/td` are listed (live and open, then
finished). A tournament shows its rules and progress, and before the
start its entrants with **Join** / **Withdraw**. Once it runs, two
tabs share the space below. **Crosstable** lists the players in ranking
order against each other: each cell is the row player's points and
W-D-L against that opponent (a GGS round robin meets the same opponent
many times), tinted green or red by how lopsided it is, and pressing it
shows the games between the two. With many players the header row and
the five standing columns stay put while the cells scroll both ways.
**All games** steps through the pairings round by round, or picks one or
two players to list their games across all rounds, the first pick on the
left with the result from their side; your own games are found by
picking yourself (**Open Board** for the one in progress is in the
toolbar). If auto match is on
while you are in a tournament, a band warns that other games will still
be accepted and offers to change it.

Directors invite players with a private tell reading `tell /td join N`,
since GGS lets only superusers join someone else; **Invite…** beside a
tournament's entrants, shown to its director while it takes entrants,
sends exactly that to a player logged in now. With Settings > GGS >
Tournaments > **Accept tournament invitations** on, an invitation is
carried out when it comes from someone invitations are accepted from
(anyone, or the tournament's director in `/td`'s own list, or a listed
player) and the tournament's game type, random-disc count aside, is one
of the checked kinds.

### Console

The raw traffic with the server (All / Sent / Received, search, follow
latest, copy, save, clear) and a command line with a list of common
commands (`tell /os who 8` and the like). The same traffic is always
written to `ggs_wire.log` in the account's data folder.

### GGS settings

- **Servers and accounts** — see [Log in and accounts](#log-in-and-accounts).
- **Playing and watching** — **Book** (use book moves in GGS games),
  **Learn into the book** (on by default; see
  [Learning the book from real games](gui.md#learning-the-book-from-real-games-not-repeating-the-same-loss)),
  **Play automatically on my turn**, **Ponder** (on by default: one board
  is searched at a time on every thread, so while the opponent is to move
  on every board of ours the threads search its positions until a move of
  ours is due), **Analyze observed games too**, and
  **Search log channel** (see
  [Each move can be posted to a channel](#each-move-can-be-posted-to-a-channel)).
- **Request rules** — the **Auto-accept condition** and **Auto-decline
  condition**, edited as a tree of conditions or written as a formula
  directly. These live on the server and apply even while the app is
  closed, so they are sent only on **Apply**. The tree covers the whole
  GGS formula language: groups that must all or any hold, and their
  negations (`!( … )`); a variable against a number or another variable
  (`mt1 < ot1`); the calls `md(x)` / `od(x)` (rating change if the game
  ends `x`), `rnd(n)` and `playing(T|F)` with their argument; and, via
  **Write as a formula…**, a row of free arithmetic such as `mr>or+100.0`.
  Formulas read the way the server does, with `&` and `|` on one level
  binding to the right, and are written back with every nested group
  bracketed, `==` for equality, `B`/`W`/`?` for colors and a `.0` on
  the REAL values (`mr`, `or`, `md`, `od`), which GGS otherwise rejects.
  A number GGS would refuse for its slot turns its field red and keeps
  **Apply** off. **Applied** shows only once `finger` carries the new
  formula; a formula the server refuses anyway (`dform ERR …`) is
  reported under the heading, and the previous one stays in force.
  **Use the defaults** under
  the decline condition fills in the tournament director's guidance
  (decline under 14 discs or under 1 minute of main time) together with
  everything KUROOBI cannot play or would play at a disadvantage:

  ```
  size!=8|anti|komi|mm1!=0|mt2!=0|mm3!=0|!ml1|discs<14|mt1<60
  ```

  That is other board sizes, anti and komi games, clocks with a move
  count or an increment, and a main time whose timeout is not a loss.

## FlipSight (bots on othelloclub.com)

The left menu has a FlipSight section below GGS. **My bots** adds a bot
by its connection token alone (the token the site shows when the bot is
registered): its name, number, rating and games at once are read from
the site, and its threads per game (as FlipSight counts them, one
engine per game, 1 to 4) are taken from the threads this machine has free. Adding does not connect the bot; Connect does. Several bots run at once on one copy of the weights;
the bar at the top right shows threads × 2 games × games at once over the
bots against what the machine runs at once, without refusing more (a bot
on a level uses far less than its threads). Games at once can be
set lower than the site's (the extra challenges are declined here),
threads changed per bot, pondering turned on per bot (on the clock: each game searches the
opponent's position while it thinks), learning turned off per bot (on by default: every
finished game, against a bot or a person, goes into the book), the midgame and endgame hash tables sized per bot
(or left to the app's setting; the bar beside the threads shows every
bot's tables against the machine's memory, and the size goes to the site
as the engine's hash), direct challenges turned away (the matches
the site's auto matching sets up still start; that is set on the site), and the strength set to
the clock or to a level as in Play (depth and solve; each game keeps the
setting it started with); the token itself cannot change the bot's
settings on the site, which stay under Manage on the bot page.

**Matches** shows every bot's matches, the two games of a match side by
side, each with both sides' evaluations (the opponent's as it sends them
with its moves) and a graph of them; **Bots** lists the site's bots, from its public
list of bots read every minute (an icon tells FlipSight's own from
registered ones) with a button to challenge one; **Results** keeps
each bot's finished matches, rating history and records. The three stay
in the menu while no bot is connected, reading what the bot has kept;
opening one reads the site's records of its games again, so matches
played elsewhere show too.

GGS and FlipSight are never connected at once, so the two never compete
for the CPU: connecting one disconnects the other, refused while the
other has a game on, and at launch only the one used last connects. A
token the site refuses (reissued there) stops that bot with a notice and
is replaced from My bots; a bot keeps its settings and records.

The tokens and settings are kept in `flipsight/bots.json` in the settings
folder, readable by the user only; each bot's moves, results and the
site's own records of its games in `flipsight/<bot number>/`.

## What GGS taught us

Things that only surfaced once we ran on the real server, and the
policies decided by reading the server implementation
(`GGS/Service/GameLib`).

### An adjourned game is not resumed automatically

If the opponent leaves during a rated game, GGS stores it as **adjourned**
(`Match.C::cb_adjourn`). The clocks stop at that point and there is no
deadline (`GAME_Stored.H` has no notion of expiry). If the side that is
losing leaves, analyses and then resumes, **the server does not hold it
against them**.

Resuming automatically from our side would hand the opponent a way to
think for as long as they like and then come back, so **resuming is
manual only**. Adjourned games stay under Waiting for you in the lobby,
and one can be resumed after refreshing the list.

### Lost time cannot be told from how much time is left

GGS has only one clock. When the main time runs out, the server adds the
extension **to that same clock** and sends it (`now += ext` in
`GAME_Clock.C::update`). Overrunning by 30 seconds from 50 seconds left
simply delivers a healthy-looking `01:30`; the screen cannot tell the
difference.

And **entering it first already decides the loss**. `Game::blacks_result` caps
the result of whichever side flagged first at `min(the board, a
minimum-margin loss)`, so being ahead on the board still does not make
it a win. The extension then only limits how large the loss is; running
that out too makes it a maximum-margin loss.

The server does name whoever ran out (`timeout`, `fatal-timeout`), which
the results record. The client decides its own clock is in the extension
from "the clock went up" or a clock at 0 once moves have been played: any
rise beyond the increment that lands within the extension counts, even
a small one from plenty of time left (from 50 seconds to 1:30 is only 40
seconds up). Once in it, the engine searches as before, with the
extension as its clock: the time left as the server sends it, or the
extension's length while the server still shows 0.

### Game records are fetched from the archive

For our own games only one board arrives at a time (a `join` hands over
two, the start and the current one, only once moves have been played), so
the live feed alone can
miss the starting position of a random opening. The server's archive
(`tell /os look <number>`) keeps the correct game record, down to **both
sides' evaluations and time spent**, so a game that has a number is
opened from there. A synchro match packs two boards into one number,
and the viewer switches between them.

### A synchro pair reports its margin twice, and one of them is the mean

The end of a match arrives on two kinds of line. `/os: end .N.B ( A vs.
B ) ±X` carries **that board's own margin**, once per board; the
`/os: - match` line that closes the pair carries **the mean of the two**.
Filling both boards from the `- match` line is the obvious thing to do
and it is wrong: every board then shows the same number and neither
shows its own. The per-board line fills the result, and the match line
only fills boards that have none of their own.

An adjourned game's lines carry `<name> left` where the margin would be.
Rather than showing as "a loss by 0", which is what an empty result
renders as, it is marked as adjourned.

### An update block carries only the latest move

`update` hands over the move that was just played, not the whole record
(a `join` lists every move so far), so a block that is missed leaves a
hole in the move map.
Anything built by walking the **keys** of that map — an evaluation
series, for instance — would drop that ply entirely and shift every
later point by one, and a chart spaced by position would end where the
holes begin.

So the series is built over `1..=last`, holes included and passes left
out, and the drawing
bridges the gaps. The axis then stays honest about where the game got
to.

### There are only two rating pools

Formats split into `s8r16` / `s8r14` / `8r16` and so on, but ratings
split only two ways: standard (`8`) and random opening (`8r`) (the Type
table in finger has two rows too). The Results screen filters by pool.
**There is no rating that runs across pools**, so All draws no history
line.

### The list shows who is accepting

`who` prints a mark after the name (`VAR_Client::print_who`). `+` means
they can accept (`open > number of games in progress`), `-` means they
will not, `x` is a ghost (the remains of a dropped connection). **Some
people will not accept even while idle**, so a match request comes up
empty if this cannot be read. Since people do accept while playing too,
it is a column of its own (Open), separate from the status.

### Each move can be posted to a channel

Spectators follow an engine by joining its channel, usually `.<login>`.
Setting **Search log channel** (Settings → GGS → Playing and watching)
joins it and posts each move there in the engine-log layout of the GGS
guide; left empty, nothing is joined or posted:

```
-----------------------------------------
kuroobi plays F5 in game .1.0 using 8 threads ;
score == +2 at 22@73% ; PV: F5 d6 C3 f4 ;
nodes: 2.149 GN ; time: search = 4.3s, move = 4.3s; speed: 499.8 MN/s.
search completed
```

Black's moves are in capitals and white's in lower case, `PA` being a
pass. `at` is `<depth>@<confidence>%` for a search (the confidence of
its ProbCut margin) and `<empties>@100%` for a solve. The PV is what the
tables still hold after the search, so it can end before eight moves.
`search` and `move` are the same time. The last line is `search out of
time at ...` when the deadline cut the search; book moves give only
`score == ... from book ;`. The channel must be a dot and 1-7 letters,
digits, `_` or `-` (GGS caps channel names at 8 characters); anything
else is refused rather than corrected. Our own lines come back to us and
are kept out of the chat.
