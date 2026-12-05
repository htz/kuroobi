import type { Cell, Side } from '../lib/othello';
import type { Choice, Control, Level, Reply, Request, Valued, Value } from './protocol';

type Dist<T> = T extends unknown ? Omit<T, 'id'> : never;

/**
 * The engine in a worker. A search holds the worker until it returns: on shared memory the page stops it through the
 * engine's own flag; elsewhere stopping one means replacing the worker, which reads the model back from the browser's
 * cache.
 */
export class Engine {
  private worker!: Worker;
  private next = 1;
  private pending = new Map<number, (r: Reply) => void>();
  private budgets = new Map<number, (ms: number) => void>();
  onProgress: (loaded: number, total: number) => void = () => {};
  ready!: Promise<void>;
  /** The threads it searches on, known once ready. */
  threads = 1;
  private stopFlag: { bytes: Uint8Array; at: number } | null = null;
  private cancelled: Int32Array | null = null;

  constructor() {
    this.start();
  }

  private start() {
    this.worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
    this.stopFlag = null;
    this.cancelled = self.crossOriginIsolated ? new Int32Array(new SharedArrayBuffer(4)) : null;
    if (this.cancelled) this.worker.postMessage({ kind: 'cancelled', through: this.cancelled } satisfies Control);
    this.ready = new Promise((resolve, reject) => {
      this.worker.onmessage = (e: MessageEvent<Reply>) => {
        const r = e.data;
        if (r.kind === 'progress') this.onProgress(r.loaded, r.total);
        else if (r.kind === 'ready') {
          this.threads = r.threads;
          if (r.stop) this.stopFlag = { bytes: new Uint8Array(r.stop.buffer), at: r.stop.at };
          resolve();
        }
        else if (r.kind === 'failed') reject(new Error(r.message));
        else if (r.kind === 'budget') this.budgets.get(r.id)?.(r.ms);
        else {
          this.pending.get(r.id)?.(r);
          this.pending.delete(r.id);
          this.budgets.delete(r.id);
        }
      };
    });
  }

  /**
   * Ends whatever the engine is doing and drops what is queued; their replies still come, from searches cut short.
   * Without shared memory the worker is replaced instead, and those replies never come.
   */
  cancel() {
    if (this.stopFlag && this.cancelled) {
      Atomics.store(this.cancelled, 0, this.next - 1);
      Atomics.store(this.stopFlag.bytes, this.stopFlag.at, 1);
    }
    else void this.restart();
  }

  /** Ends whatever the engine is doing; replies still owed never come. */
  restart(): Promise<void> {
    this.worker.terminate();
    this.pending.clear();
    this.budgets.clear();
    this.start();
    return this.ready;
  }

  /** Whether a search is still running or queued. */
  get busy(): boolean {
    return this.pending.size > 0;
  }

  private ask(req: Dist<Request>): Promise<Reply> {
    const id = this.next++;
    return new Promise((resolve) => {
      this.pending.set(id, resolve);
      this.worker.postMessage({ ...req, id });
    });
  }

  /** `book: false` searches even where the book has the position; `tolerance`: how far below the best a book move may be picked. */
  async choose(cells: Cell[], turn: Side, level: Level, book = true, tolerance = 1): Promise<Choice> {
    const r = await this.ask({ kind: 'choose', cells, turn, level, book, tolerance });
    return (r as Extract<Reply, { kind: 'choose' }>).choice;
  }

  /** The move KUROOBI plays with `ms` left on its clock, and the time the clock gave it; `onBudget` hears that
   *  time as the search starts. */
  async clock(cells: Cell[], turn: Side, ms: number, onBudget?: (ms: number) => void, book = true): Promise<Choice> {
    if (onBudget) this.budgets.set(this.next, onBudget);
    const r = await this.ask({ kind: 'clock', cells, turn, ms, book });
    return (r as Extract<Reply, { kind: 'choose' }>).choice;
  }

  /** Every move valued, with the positions it took and how long. */
  async analyzeTimed(cells: Cell[], turn: Side, depth: number): Promise<{ moves: Valued[]; nodes: number; ms: number }> {
    const r = (await this.ask({ kind: 'analyze', cells, turn, depth })) as Extract<Reply, { kind: 'analyze' }>;
    return { moves: r.moves, nodes: r.nodes, ms: r.ms };
  }

  async evaluate(cells: Cell[], turn: Side, level: Level): Promise<Value> {
    const r = await this.ask({ kind: 'evaluate', cells, turn, level });
    return (r as Extract<Reply, { kind: 'evaluate' }>).value;
  }

  async analyze(cells: Cell[], turn: Side, depth: number): Promise<Valued[]> {
    const r = await this.ask({ kind: 'analyze', cells, turn, depth });
    return (r as Extract<Reply, { kind: 'analyze' }>).moves;
  }

  /** The moves the book holds for the position and their values, best first; none outside the book. */
  async book(cells: Cell[], turn: Side): Promise<Valued[]> {
    const r = await this.ask({ kind: 'book', cells, turn });
    return (r as Extract<Reply, { kind: 'book' }>).moves;
  }

  async newGame(): Promise<void> {
    await this.ask({ kind: 'newGame' });
  }
}
