A small graph drawn during a GGS match, overlaying the evals sent by the two players over time and bars of their thinking time.

## When to use
- During a single-board match, or to show both boards of a synchro match together. For a synchro match it draws the "sum of both boards", adding the two boards' values from the move where both boards have one (one board alone does not make a sum: a lopsided opening is −20 on one board and +20 on the other). The lines start at 0 on the move before anything is reported, the end of a random opening, and run from there to the first sum (`sumBoards` in `js/ggsui.tsx`), and marks with `split` the move number where the two boards' moves first diverge.
- Not for: the result of analysing one game in study (`EvalGraph`).

## Props
- `points`: an array of `{ x, mine, opp, mySecs?, oppSecs? }`. `x` is the move number (the point is placed at this move's position, so series that start midway or have missing moves stay aligned with the horizontal axis). `mine`/`opp` are disc differences from the view of the person named in the heading (in the app, the first player in the list) (`null` for a missing move; the line skips over it). `mySecs`/`oppSecs` are thinking seconds.
- `plies`: the move count on the horizontal axis. `height`: the drawing height (default 96. In the app, the height shared with the board in Play / observe (normally 132, 64–260), 132 in FlipSight matches, and 180 in the result details).
- `title`: the heading (defaults to "Eval". In the app, "Evaluations (from alice's side)").
- `names` (required): `{ mine, opp }`. The names of the two lines in the legend. Pass the players' names (do not write "me" or "opponent").
- `split`: the move number where the boards diverged (the first placed move that differs). Draws a vertical dotted `gold` line through that move's points, the move just split, never between two moves; the number sits above the line in `gold` `fs-7`, and the heading shows "Split at move 7" in `gold`.
- `opening`: the moves of a random opening the game started from (FlipSight's 8; `openingOf` in `js/ggsui.tsx` reads it from the summed points). Moves 0 to it are shaded in `sub` at 14%, as FlipSight's own graph shades them. Omit it when the game starts from move 0 (GGS).
- `aligned`: the move up to which both boards have values of their own: the slower board's move count, while the boards stand at different moves. A solid 1.5px `sub` line at that move with its number above in `sub` `fs-7`, and everything past it (lines and points, drawn as before it) faded to 40%: there the slower board's last value is held, so the sum is not yet both boards'. Omit it when the boards stand at the same move or the slower board has ended (its final value is settled).

## Rules
- The `mine` line (1.5px) and points are `accent`; the `opp` line (1px, drawn over `mine`'s) and points are `text`. Both sides' points are the same size (4.4px across). Where both values meet at a move, `mine`'s point becomes an 8px ring (1.6px `accent` on `bg`) with `opp`'s point inside it, so a value both sides share still shows two marks. The legend's marks take the same colours. The zero line is `border`; the other gridlines are `border-weak`.
- Thinking time is overlaid in the same frame: `mine` grows up from the zero line (`accent` 22%), `opp` grows down (`sub` 30%). Seconds scale on the right edge.
- The heading row is height `h-head`, `fs-7`, `sub`, with only the title and legend (the names of the two lines).
- For the hovered move, it shows a vertical dotted line, rings on the points, and beside them a tooltip with "Move n", both players' evals (whole numbers) and thinking times (only when that move has a time). The tooltip goes to the right of the dotted line, or to the left if it does not fit.
- Vertical-axis tick labels are thinned out when their spacing gets narrower than 14px (all lines remain). Labels do not overlap even when the graph shrinks in a short window.
- Width follows the parent, measured with ResizeObserver.

## Similar components
- `EvalGraph`: the large graph for study. It has jumping to a move, blunder marks and colouring by source. EvalTrend is a small trend for following a match.

Used in: below the board in GGS "Play / observe" in `GgsScreens.tsx`, the result details (`Drawer`) in `ggs/Results.tsx`, and the matches and result details in `fs/FsScreens.tsx`.
