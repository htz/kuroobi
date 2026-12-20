// Bundle the GUI's components into one classic script reading window.React / window.ReactDOM.
import { rolldown } from '../../../crates/gui/node_modules/rolldown/dist/index.mjs';
import yaml from '../../../crates/gui/node_modules/js-yaml/dist/js-yaml.mjs';
import { readFileSync, writeFileSync } from 'node:fs';
import { reactShims } from '../../react-shims.mjs';

const shims = {
  ...reactShims,
  api: `const none = () => Promise.reject(new Error('no backend in the design system'));
    const stub = new Proxy({}, { get: () => none });
    export const api = stub, ggsApi = stub; export const jsLog = () => {}, emitApp = () => {};
    export const onApp = async () => () => {}, onHints = async () => () => {}, onGgsSnapshot = async () => () => {};`,
};
const plugin = {
  name: 'ds',
  resolveId(id, importer) {
    if (id in shims && id !== 'api') return '\0shim:' + id;
    if (id === './api' && importer && importer.includes('/src-ui/js/')) return '\0shim:api';
    if (id.endsWith('?raw')) return { id: new URL(id.slice(0, -4), 'file://' + importer).pathname + '?raw' };
  },
  load(id) {
    if (id.startsWith('\0shim:')) return shims[id.slice(6)];
    if (id.endsWith('?raw')) return 'export default ' + JSON.stringify(readFileSync(id.slice(0, -4), 'utf8'));
    if (id.endsWith('.yaml')) return 'export default ' + JSON.stringify(yaml.load(readFileSync(id, 'utf8')));
  },
};
const bundle = await rolldown({ input: new URL('./entry.tsx', import.meta.url).pathname, plugins: [plugin],
  transform: { jsx: { runtime: 'automatic' }, define: { __DEVELOPER__: 'true' } } });
const { output } = await bundle.generate({ format: 'iife', name: 'KuroobiUI', minify: true });
let code = output[0].code;
writeFileSync(new URL('./bundle.raw.js', import.meta.url), code);
console.log('bytes', code.length);
