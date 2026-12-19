A panel placed on the right of the screen. Its content starts with its own `Section` headings; there is no tab strip.

## When to use
- On board screens, to show supporting information that should stay visible beside the board. Place it as the last child of `Body`. Play and study have strength on top (study: the analysis settings) and the game record below; book has "This position" and "Next move".
- Not for: details of a person or match selected in a list (`Drawer`).

## Props
- `children` (required): usually a series of `Section`s.
- `open`: whether to show it at a width of 1120px or less. Toggled by the Toolbar's `dock.onToggle`.
- `scroll` (default true): makes the content box `k-scroll`. With `false` the content becomes a vertical flex, so the strength on top stays fixed while only the game record below scrolls (`PlayDock` for play and study).

## Rules
- Width is `w-dock` (held by the CSS `.k-dock`), background `panel`, a `border` line on the left.
- In windows wider than 1120px it is always shown regardless of `open`. At 1120px or less it is shown only when `open`, overlaying the right edge of `Body` (top edge below `h-bar`, shadow `sh-2`). In that case pass `inset` to `Main` to clear the board column.
- Width and display are owned by the CSS breakpoint; do not write them in style.

## Similar components
- `Nav` switches screens on the left. Dock is supporting information on the right.
- Things to show in a dialog (settings, loading a game record) are `Overlay` + `Modal`.
- Details of a selected row are `Drawer` (overlaid from the right only while something is selected).

Used in: `crates/gui/src-ui/js/PlayDock.tsx` (the right panel for play and study: strength on top, game record below), `crates/gui/src-ui/js/App.tsx` (the book screen's right panel), `BoardEdit.tsx` (`EditDock`, while editing the board).
