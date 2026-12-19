// Bundle the web's components into one classic script, window.KuroobiWeb, reading window.React, and the
// site's style layer into bundle.css and the canvas's site.css: what the canvas (design/web) mounts.
import { rolldown } from '../../../web/node_modules/rolldown/dist/index.mjs';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { reactShims } from '../../react-shims.mjs';

const OUT = new URL('../project/components/', import.meta.url);
mkdirSync(OUT, { recursive: true });
const plugin = {
  name: 'web-ds',
  resolveId(id) { if (id in reactShims) return '\0shim:' + id; },
  load(id) { if (id.startsWith('\0shim:')) return reactShims[id.slice(6)]; },
};
const bundle = await rolldown({ input: new URL('./entry.tsx', import.meta.url).pathname, plugins: [plugin],
  transform: { jsx: { runtime: 'automatic' } } });
const { output } = await bundle.generate({ format: 'iife', name: 'KuroobiWeb', minify: true });
const code = output[0].code.replace(/<!--/g, '\\x3C!--');
if (code.toLowerCase().includes('</script')) throw new Error('</script in the bundle');
globalThis.window = globalThis;
window.React = (await import('../../../web/node_modules/react/index.js')).default;
window.KuroobiWeb = new Function(code + ";return KuroobiWeb;")();
const names = Object.keys(window.KuroobiWeb).filter((k) => /^[A-Z][a-z]/.test(k) && typeof window.KuroobiWeb[k] === 'function');
writeFileSync(new URL('bundle.js', OUT), '/* @ds-bundle: ' + JSON.stringify({ format: 4, namespace: 'KuroobiWeb', components: names.map((name) => ({ name })) }) + ' */\n' + code);
// The colour tokens come from the canvas's own copy of the app's tokens.css; the fonts from its Google Fonts link.
const css = readFileSync(new URL('../../../web/src/styles/site.css', import.meta.url), 'utf8')
  .replace(/^@import [^\n]*\n/m, '')
  .replace(/--ff-web: (var\(--font-greek\), )?var\(--font-jp\),/, '--ff-web: "Noto Sans JP",')
  .replace('--ff-code: var(--font-mono),', '--ff-code: "JetBrains Mono",');
for (const to of [new URL('bundle.css', OUT), new URL('../../../design/web/project/site.css', import.meta.url)]) {
  writeFileSync(to, '/* Kuroobi web — web/src/styles/site.css */\n' + css);
}
console.log(names.length, 'components:', names.join(' '));
