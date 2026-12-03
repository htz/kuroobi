A row in the left list of FlipSight "Matches": one bot match, the opponent first, then this machine's bot, then the date and time it started.

## When to use
- To list the matches of this machine's bots, in progress and finished, and show the boards on the right when one is clicked. A finished match is closed from the list with the ✕ at the top right.
- Not for: GGS games (`MatchRow`: two players side by side, no pictures), or the record table of finished matches (`ResultRow`).

## Props
- `name` (required), `photo`: the opponent and its picture (28, across both lines).
- `own` (required), `ownPhoto`: this machine's bot and its picture (14), on the second line.
- `when`: when the match started, in epoch seconds (the site's `room_created_at` while in progress, its record's `started_ms` once finished); 0 or missing leaves the line empty.
- `kind` (required): the format, as a `Tag` ("標準"; a match is always two games, so that is not said).
- `diff`: the disc difference of a finished match, both games summed. `undefined` = still playing (nothing shown); `null` = ended without a result ("—").
- `ev`: a match in progress's latest evaluation from this machine's bot, both games summed; shown under the `Tag` like `MatchRow`'s ("+5.4" `ok` / "−2.0" `bad` / "0.0" `sub`, `fs-5` weight 400). `null` or `undefined` = nothing.
- `outcome`: `win` / `loss` / `draw`, the result whose colour the difference takes when its sign does not tell it (a resignation at equal discs).
- `active`, `onSelect` (required). `onClose`: given on a finished match; shows the ✕.

## Rules
- Left the opponent's `BotPhoto`; then the opponent's name `fs-5` (`sub` once finished) over this machine's bot `fs-6` in `sub`; at the right, stacked and right-aligned, the `Tag` over the disc difference `fs-5` bold: "+22" `ok`, "−4" `bad`, "0" and "—" `sub` (in `outcome`'s colour when given). No win/loss word and no "finished" tag: the sign and colour say who won, and the list is headed "In progress" / "Over".
- A third line under this machine's bot: the start as "12/02 21:42" (`whenFull`) in `fs-6` `sub`, tabular, on every row in progress or over.
- The names are one line each and give way with "…"; the right column never shrinks, so a long name cannot push it out of the pane.
- Padding `sp-2` vertical and `sp-3` horizontal, a `border-weak` line below. Selected is `picked`, as `MatchRow`.

## Similar components
- `MatchRow`: a GGS game, with the same date line. `ResultRow`: one row of the record table.

Used in: the left list of FlipSight "Matches" in `fs/FsScreens.tsx` (width `w-list`).
