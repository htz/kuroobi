/** What the page asks the engine worker, and what comes back. Boards travel as cells; the worker makes the bitboards. */
import type { Cell, Side } from '../lib/othello';

/** A strength as the app's levels set it: a search depth, and the exact solve from so many squares left. */
export type Level = { depth: number; solve: number };

export type Request =
  /** `book: false` searches even where the book has the position; `tolerance`: how far below the best a book move may be picked (1 disc unless given). */
  | { id: number; kind: 'choose'; cells: Cell[]; turn: Side; level: Level; book?: boolean; tolerance?: number }
  | { id: number; kind: 'evaluate'; cells: Cell[]; turn: Side; level: Level }
  | { id: number; kind: 'analyze'; cells: Cell[]; turn: Side; depth: number }
  | { id: number; kind: 'book'; cells: Cell[]; turn: Side }
  | { id: number; kind: 'clock'; cells: Cell[]; turn: Side; ms: number; book?: boolean }
  | { id: number; kind: 'newGame' };

/** On shared memory, the last request id the page no longer wants, which the page raises itself. */
export type Control = { kind: 'cancelled'; through: Int32Array };

/** KUROOBI's move, and what it took: `nodes` searched in `ms` milliseconds. */
/** `selective`: a selective endgame solve's confidence in %, 0 when it was not one. `book`: played from the book. `budget`: the ms a clock gave it, 0 off the clock. */
export type Choice = { move: number; score: number; depth: number; exact: boolean; selective: number; book: boolean; nodes: number; ms: number; budget: number };
export type Valued = { move: number; score: number };
/** `depth` is how deep the search reached; 0 when the value was solved or `book`, taken from the book. */
export type Value = { score: number; exact: boolean; depth: number; selective: number; book: boolean };

export type Reply =
  | { kind: 'progress'; loaded: number; total: number }
  /** `stop`: on shared memory, the engine's stop flag, which the page sets itself to end a search at once. */
  | { kind: 'ready'; threads: number; stop?: { buffer: SharedArrayBuffer; at: number } }
  | { kind: 'failed'; message: string }
  | { id: number; kind: 'choose'; choice: Choice }
  /** Sent as a clock move starts: the ms its search begins with, before the move comes back. */
  | { id: number; kind: 'budget'; ms: number }
  | { id: number; kind: 'evaluate'; value: Value }
  | { id: number; kind: 'analyze'; moves: Valued[]; nodes: number; ms: number }
  | { id: number; kind: 'book'; moves: Valued[] }
  | { id: number; kind: 'newGame' };

/** The wasm is the site's own, named by its hash at build time (scripts/engine.sh puts it there). */
export const WASM_URL = `/engine/kuroobi_ai-${__WASM_HASH__}.wasm`;
/** The threaded build, for a cross-origin isolated page. */
export const WASM_MT_URL = `/engine/kuroobi_ai-mt-${__WASM_MT_HASH__}.wasm`;
/**
 * The model is deployed apart from the site: this small file, never cached, names the current network,
 * the order network that orders the solve's last plies and the book (paths carrying their hashes, so a browser
 * fetches one again only when it changed) and their sizes.
 */
export const MODEL_INDEX = '/engine/model.json';
/** `bytes` the file's size, `sent` what a reader downloads of it (compressed; absent where it is not). */
export type ModelFile = { url: string; bytes: number; sent?: number };
/** An index deployed before the book came has none, and the engine plays without one. */
export type ModelIndex = ModelFile & { order: ModelFile; book?: ModelFile };
