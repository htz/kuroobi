// Writes licenses.txt, the licence of KUROOBI and of every component the app handed out is built with:
// the Rust crates of the release build on the platforms it ships for, and the npm packages the screens import.
//   usage: node tools/licenses.mjs   (from crates/gui)
import { execFileSync } from 'node:child_process';
import { readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const gui = join(dirname(fileURLToPath(import.meta.url)), '..');
const root = join(gui, '../..');
const TARGETS = ['aarch64-apple-darwin', 'x86_64-apple-darwin', 'x86_64-pc-windows-msvc', 'aarch64-pc-windows-msvc', 'x86_64-unknown-linux-gnu'];
const RULE = '='.repeat(40);
const LICENCE_FILE = /^(licen[cs]e|copying|notice|unlicense)/i;

// Line ends as LF, so a checkout with CRLF (Windows) writes the same file.
const read = (path) => readFileSync(path, 'utf8').replace(/\r\n/g, '\n');
const run = (cmd, args) => execFileSync(cmd, args, { cwd: root, encoding: 'utf8', maxBuffer: 1 << 28 });

const tree = run('cargo', ['tree', '-p', 'gui', '--no-default-features', '--features', 'tauri/custom-protocol',
  '-e', 'normal,no-proc-macro', '--prefix', 'none', ...TARGETS.flatMap((t) => ['--target', t])]);
const used = new Set(tree.split('\n').map((l) => l.split(' (')[0].trim()).filter(Boolean));
const meta = JSON.parse(run('cargo', ['metadata', '--format-version', '1']));

const files = (dir) => readdirSync(dir).filter((f) => LICENCE_FILE.test(f) && statSync(join(dir, f)).isFile()).sort()
  .map((f) => read(join(dir, f)).trim());

const parts = [];
for (const p of meta.packages) {
  if (!p.source || !used.has(`${p.name} v${p.version}`)) continue;
  const texts = files(dirname(p.manifest_path));
  parts.push({ name: `${p.name} ${p.version}`, texts: texts.length ? texts : [[p.license, p.repository].filter(Boolean).join('\n')] });
}

// The packages the screens' bundle carries: those imported, and what they depend on.
const modules = join(gui, 'node_modules');
const imported = new Set();
const walk = (dir) => readdirSync(dir).forEach((f) => {
  const path = join(dir, f);
  if (statSync(path).isDirectory()) return walk(path);
  for (const m of readFileSync(path, 'utf8').matchAll(/from '([^.'/][^']*)'/g)) imported.add(m[1].split('/')[0]);
});
walk(join(gui, 'src-ui/js'));
const seen = new Set();
const add = (name) => {
  if (seen.has(name)) return;
  seen.add(name);
  const dir = join(modules, name);
  const pkg = JSON.parse(readFileSync(join(dir, 'package.json'), 'utf8'));
  Object.keys(pkg.dependencies ?? {}).forEach(add);
  const texts = files(dir);
  parts.push({ name: `${name} ${pkg.version}`, texts: texts.length ? texts : [pkg.license] });
};
[...imported].forEach(add);

// One block per text, naming every component that carries it: a dual-licensed crate is named under both.
const blocks = new Map();
for (const { name, texts } of parts) {
  for (const text of texts) {
    const key = text.split(/\s+/).join(' ');
    const b = blocks.get(key) ?? { names: [], texts: [text] };
    if (!b.names.includes(name)) b.names.push(name);
    blocks.set(key, b);
  }
}
const block = (names, texts) => [RULE, names.join(', '), RULE, '', texts.join('\n\n'), ''].join('\n');
const byName = (x, y) => x.localeCompare(y);
const sorted = [...blocks.values()].map((b) => ({ ...b, names: b.names.sort(byName) })).sort((a, b) => byName(a.names[0], b.names[0]));
const version = JSON.parse(readFileSync(join(gui, 'tauri.conf.json'), 'utf8')).version;
const out = [block([`kuroobi ${version}`], [read(join(root, 'LICENSE')).trim()]),
  ...sorted.map((b) => block(b.names, b.texts))].join('\n');
writeFileSync(join(gui, 'licenses.txt'), out);
console.log(`licenses.txt: ${parts.length} components, ${blocks.size} texts, ${out.length} bytes`);
