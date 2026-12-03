Shows one finished game as a single row: result, opponent, format, disc difference, (how it was decided, board 1, board 2), rating and date. Clicking opens the details.

## When to use
- The list of game results. Used together with `ResultHead`.
- Do not use: for games in progress (`MatchRow`).

## Props
- `win` (required), `draw`, `adjourned`: the result shown ("W" `ok`, "L" `bad`, "D" and "A" `sub`). With `adjourned` the disc difference is "—".
- `opponent`, `discs` (required): the opponent and the disc difference from your side ("+" when positive).
- `when`: the date and time the game started, always "10/26 22:41" (`whenFull`: month/day and time, so every row reads the same; the rating chart's axis keeps the short `whenShort`). `note`: the format (type name). `rating`: the rating after that game (1 decimal place).
- `boards`: when passed, shows the "Decided by", "Board 1" and "Board 2" columns (paired with `ResultHead boards`). Each board is `{ diff, tag?, tone? }` (`ResultBoardCell`: the disc difference on the board (empty squares go to the winning side), and a clock tag "Won on time/Lost on time" or "Won on over time/Lost on over time"). If the array passed is empty, the columns are empty.
- `ending`: how the whole match was decided, `{ text, tone }` ("Opp. resigned" `gold`, "Resigned" `bad`, "Adjourned" `sub`).
- `delta`: what the game did to the rating, in its own column after the rating (paired with `ResultHead delta`): "+1.6" `ok`, "−0.9" `bad`, "0.0" `sub`; `null` leaves the cell empty, `undefined` means the table has no such column.
- `photo`: the opponent's picture (`BotPhoto`, 20) before the name, for a bot; `null` draws the letter tile, `undefined` nothing.
- `noOutcome` (paired with `ResultHead noOutcome`): no win/loss column; the disc difference is bold in the result's colour instead (`ok` / `bad` / `sub`).
- `picked`: highlight (in the app, linked to hover on the rating chart). `onHover(on)`.
- `onClick`: when present the row becomes a button. With `dim` (a game without a record) it has opacity 0.5 and can still be pressed.

## Rules
- Height `h-field`, a `border-weak` line below, horizontal padding and column gap `sp-2`. Text `fs-5`; supplementary columns `fs-6` `sub`; numbers are tabular.
- The date column is 88px (`W_WHEN`), right-aligned, wide enough for "12/31 23:59" at `fs-6`; `ResultHead` heads it "Date" (日時) at the same width.
- The highlight is `picked` (`card` background and a 2px `accent` bar on the left, the same as `ListRow`).

## Similar components
- `TableRow`: a row whose columns you define freely. ResultRow has fixed result columns.

Used in: `ggs/Results.tsx`, "Finished games" on the GGS "Results" screen; `ggs/Players.tsx`, the match history in player details; `fs/FsScreens.tsx`, FlipSight "Results" (with `photo` and `noOutcome`).
