export interface Choice {
  move: number;
  score: number;
  depth: number;
  exact: boolean;
  /** A selective endgame solve's confidence in %; 0 when it was not one. */
  selective: number;
  /** Played from the book; `score` is then the book's value and `depth` 0. */
  book: boolean;
  /** Positions searched for it, the solve included. */
  nodes: number;
}

export interface ClockChoice extends Choice {
  /** The time the clock gave this move, in milliseconds. */
  budget: number;
}

export interface Valued {
  move: number;
  score: number;
}

export class KuroobiAI {
  /**
   * `orderBytes` (endgame.bin) orders the solve's last plies; without it the model orders the whole solve.
   * `bookBytes` (book.bin, `book_to_web`'s output) is played and valued from as the app does.
   * `spawnWorker` (starting kuroobi_ai_thread.js) takes the wasm32-wasip1-threads build on shared memory, searching on `threads` threads.
   */
  static load(
    wasmUrl: string | URL | ArrayBuffer | Uint8Array,
    modelBytes: ArrayBuffer | Uint8Array,
    options?: { threads?: number; spawnWorker?: () => Worker; orderBytes?: ArrayBuffer | Uint8Array; bookBytes?: ArrayBuffer | Uint8Array },
  ): Promise<KuroobiAI>;
  /** Whether moves are played from the book (as at the start) or always searched. */
  useBook(on: boolean): void;
  /** How far below the best a book move may be and still be picked at random, in discs at the start (narrowing to none at move 30). */
  bookTolerance(discs: number): void;
  newGame(): void;
  setPosition(black: bigint, white: bigint, blackToMove: boolean): void;
  /** The ms `choose(clockMs)` would start its search with here, before it runs. */
  clockBudget(clockMs: number): number;
  choose(clockMs: number): ClockChoice;
  chooseLevel(depth: number, solveEmpties: number): Choice;
  evaluate(depth: number, solveEmpties: number): { score: number; exact: boolean; depth: number; selective: number; book: boolean };
  analyze(depth: number): Valued[];
  /** The moves the book holds for the position, valued as the book has them, best first; none outside the book. */
  bookMoves(): Valued[];
  /** The positions the last search or analysis took. */
  lastNodes(): number;
  stop(): void;
  /**
   * On shared memory, the flag `stop()` sets: storing 1 in `new Uint8Array(buffer)[at]` (with `Atomics.store`) from
   * another thread ends the search running here. `null` on memory that is not shared.
   */
  stopFlag(): { buffer: SharedArrayBuffer; at: number } | null;
}
