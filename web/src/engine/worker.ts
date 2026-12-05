/// <reference lib="webworker" />
import { KuroobiAI } from '../../../crates/web/kuroobi_ai.js';
import { bits } from '../lib/othello';
import { MODEL_INDEX, WASM_MT_URL, WASM_URL, type Control, type ModelFile, type ModelIndex, type Reply, type Request } from './protocol';

declare const self: DedicatedWorkerGlobalScope;
const post = (r: Reply) => self.postMessage(r);

type Model = { model: Uint8Array; order: Uint8Array; book?: Uint8Array };

/** The network, the order network and the book from the browser's cache, or fetched with progress and then kept there. */
async function model(): Promise<Model> {
  const index = await fetch(MODEL_INDEX, { cache: 'no-cache' });
  if (!index.ok) throw new Error(`${MODEL_INDEX}: ${index.status}`);
  const { order, book, ...net } = (await index.json()) as ModelIndex;
  const files: ModelFile[] = book ? [net, order, book] : [net, order];
  const total = files.reduce((n, f) => n + f.bytes, 0);
  const cache = 'caches' in self ? await caches.open('kuroobi-model').catch(() => null) : null;
  // Only the current files are kept: older versions go.
  for (const old of (await cache?.keys()) ?? []) {
    if (!files.some((f) => old.url.endsWith(f.url))) await cache?.delete(old);
  }
  let loaded = 0;
  const one = async ({ url }: ModelFile): Promise<Uint8Array> => {
    const hit = await cache?.match(url);
    if (hit) {
      const bytes = new Uint8Array(await hit.arrayBuffer());
      loaded += bytes.length;
      return bytes;
    }
    const res = await fetch(url);
    if (!res.ok || !res.body) throw new Error(`${url}: ${res.status}`);
    const parts: Uint8Array[] = [];
    const reader = res.body.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value);
      loaded += value.length;
      post({ kind: 'progress', loaded, total });
    }
    const bytes = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
    let at = 0;
    for (const p of parts) {
      bytes.set(p, at);
      at += p.length;
    }
    await cache?.put(url, new Response(bytes)).catch(() => undefined);
    return bytes;
  };
  return { model: await one(net), order: await one(order), book: book && await one(book) };
}

/**
 * Search threads: all but two of the cores, at most 8, as FlipSight's engine takes them. Safari reports 4 cores
 * whatever the device has, and an iPhone or a Mac has at least 6.
 */
function threads(): number {
  const cores = navigator.hardwareConcurrency || 1;
  const ua = navigator.userAgent;
  if (cores === 4 && /AppleWebKit/.test(ua) && !/Chrome\/|Chromium\/|Edg\/|Firefox\//.test(ua)) return 6;
  return cores > 9 ? 8 : Math.max(1, cores - 2);
}

const THREADS = self.crossOriginIsolated ? threads() : 1;

/** The threaded engine where the page can share memory with workers, else the single-threaded one. */
function load({ model: m, order, book }: Model): Promise<KuroobiAI> {
  if (THREADS < 2) return KuroobiAI.load(WASM_URL, m, { orderBytes: order, bookBytes: book });
  return KuroobiAI.load(WASM_MT_URL, m, {
    threads: THREADS,
    orderBytes: order,
    bookBytes: book,
    spawnWorker: () => new Worker(new URL('../../../crates/web/kuroobi_ai_thread.js', import.meta.url), { type: 'module' }),
  });
}

const ready: Promise<KuroobiAI> = model().then(load);
ready.then(
  (ai) => post({ kind: 'ready', threads: THREADS, stop: ai.stopFlag() ?? undefined }),
  (e: unknown) => post({ kind: 'failed', message: String(e) }),
);

let cancelled: Int32Array | null = null;

self.onmessage = async (e: MessageEvent<Request | Control>) => {
  const req = e.data;
  if (req.kind === 'cancelled') {
    cancelled = req.through;
    return;
  }
  const ai = await ready;
  // A request the page dropped before it began still owes a reply: the shallowest search gives one at once.
  const late = cancelled !== null && req.id <= Atomics.load(cancelled, 0);
  if (req.kind === 'newGame') {
    ai.newGame();
    post({ id: req.id, kind: 'newGame' });
    return;
  }
  const { black, white } = bits(req.cells);
  ai.setPosition(black, white, req.turn === 1);
  const t0 = performance.now();
  // The book stays on for the graph's values whatever the last move was told.
  if (req.kind === 'choose' || req.kind === 'clock' || req.kind === 'evaluate') ai.useBook(req.kind === 'evaluate' || req.book !== false);
  if (req.kind === 'choose' || req.kind === 'clock') ai.bookTolerance(req.kind === 'choose' ? req.tolerance ?? 1 : 1);
  if (req.kind === 'choose') {
    const c = late ? ai.chooseLevel(1, 0) : ai.chooseLevel(req.level.depth, req.level.solve);
    post({ id: req.id, kind: 'choose', choice: { ...c, budget: 0, ms: performance.now() - t0 } });
  }
  else if (req.kind === 'clock') {
    const ms = late ? 1 : req.ms;
    post({ id: req.id, kind: 'budget', ms: ai.clockBudget(ms) });
    const c = ai.choose(ms);
    post({ id: req.id, kind: 'choose', choice: { ...c, ms: performance.now() - t0 } });
  }
  else if (req.kind === 'book') post({ id: req.id, kind: 'book', moves: ai.bookMoves() });
  else if (req.kind === 'evaluate') post({ id: req.id, kind: 'evaluate', value: late ? ai.evaluate(1, 0) : ai.evaluate(req.level.depth, req.level.solve) });
  else {
    const moves = ai.analyze(late ? 1 : req.depth);
    post({ id: req.id, kind: 'analyze', moves, nodes: ai.lastNodes(), ms: performance.now() - t0 });
  }
};
