// Vite resolves an extension-less import to `.js` before `.ts`, so a leftover would shadow its source.
import { readdirSync } from 'node:fs';

const stale = readdirSync('src-ui/js').filter((f) => f.endsWith('.js'));
if (stale.length) {
  console.error(`stale .js files in src-ui/js, delete them: ${stale.join(', ')}`);
  process.exit(1);
}
