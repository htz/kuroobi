// Whether a page can start the built engines: `node check_engine.mjs SINGLE.wasm THREADED.wasm [MODEL]`.
// With MODEL, also whether the engine reads its networks: a site (https://...) serving them, or a folder holding
// eval.bin and endgame.bin (web/model).
import { readFileSync } from 'node:fs';
import { imports as threadImports, poolControl } from './wasi_threads.js';

const [single, threaded, model] = process.argv.slice(2);
const compile = (path) => new WebAssembly.Module(readFileSync(path));

const memory = new WebAssembly.Memory({ initial: 1, maximum: 1, shared: true });
const given = threadImports(memory, poolControl(1));
const missing = WebAssembly.Module.imports(compile(threaded)).filter((i) => !(i.name in (given[i.module] ?? {})));
if (missing.length) throw new Error(`wasi_threads.js lacks ${missing.map((i) => i.name).join(', ')}`);

const env = { now_ms: () => performance.now(), wall_ms: () => Date.now() };
const { exports: ai } = new WebAssembly.Instance(compile(single), { env });
if (model?.startsWith('https://')) {
  const site = model;
  const get = async (path) => {
    const res = await fetch(new URL(path, site));
    if (!res.ok) throw new Error(`${path}: ${res.status}`);
    return res;
  };
  const put = async ({ url }) => {
    const bytes = new Uint8Array(await (await get(url)).arrayBuffer());
    const at = ai.alloc(bytes.length);
    new Uint8Array(ai.memory.buffer, at, bytes.length).set(bytes);
    return [at, bytes.length];
  };
  const net = await (await get('/engine/model.json')).json();
  if (ai.load_model(...(await put(net)), ...(await put(net.order)), 1) !== 0) throw new Error(`the engine cannot read ${net.url}`);
} else if (model) {
  const put = (name) => {
    const bytes = readFileSync(`${model}/${name}`);
    const at = ai.alloc(bytes.length);
    new Uint8Array(ai.memory.buffer, at, bytes.length).set(bytes);
    return [at, bytes.length];
  };
  if (ai.load_model(...put('eval.bin'), ...put('endgame.bin'), 1) !== 0) throw new Error(`the engine cannot read ${model}`);
}
