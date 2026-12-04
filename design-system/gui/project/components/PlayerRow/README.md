Lays out one player: stone colour, name and rating in a frame, and the clock with a note under it at the right.

## When to use
- Place one above the GGS board (the opponent or the player with black) and one below it (you or the player with white).
- Do not use: to show both sides' disc counts together (`ScoreRow`).

## Props
- `color` (`'b'`/`'w'`), `name` (required).
- `rate`: rating. Shown beside the name with one decimal place.
- `meta`: a note under the clock, outside the frame (in the app, evals such as "Eval -2 · 6s", "Eval +12 solved" or another engine's "Eval -12.35").
- `photo`: a bot's picture (`BotPhoto`, 22) between the stone and the name; `null` draws the letter tile, `undefined` nothing (GGS players have none).
- `clock`: the remaining-time string.
- `active`: the side to move. Gives the stone, name and rating frame an `accent` edge and background (16%), and gives the clock an `accent` edge too (the same frame as `ScoreRow`). The side not to move also has a transparent frame, so the name never shifts.

## Rules
- Height `h-row2`, spacing `sp-2`. The stone is a 14px `StoneDot`, the name `fs-4` bold (selectable via `k-sel`).
- The frame holds only who plays; what the engine read (the note) stays outside it.
- The clock and the note never shrink. When the row is narrow the rating drops out whole first, then the name ends in an ellipsis.
- Rating and note are `fs-6` in `sub`, the note right-aligned under the clock with tabular figures. The clock is `fs-4` weight 600 with corners `r-pill`, `card` background and `text` text; when not the side to move, its edge is `border`.

## Similar components
- `ScoreRow`: black and white disc counts and both clocks in one row. PlayerRow is one player at a time.

Used in: GgsScreens.tsx, the board of GGS "Play / observe" (MatchBoard); `fs/FsScreens.tsx`, beside each board of a FlipSight match (with `photo`).
