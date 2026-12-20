import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import yaml from '@rollup/plugin-yaml';

// Emit the static site Tauri loads into ui/ (tauri.conf.json's
// frontendDist points there), or the one of the app handed out, without
// the developers' screens, into ui-release/ (build.rs points there).
export default defineConfig(({ mode }) => {
  const release = mode === 'release';
  return {
    plugins: [react(), yaml()],
    root: 'src-ui',
    define: { __DEVELOPER__: JSON.stringify(!release) },
    build: {
      outDir: release ? '../ui-release' : '../ui',
      emptyOutDir: true,
      target: 'safari16',       // match Tauri's WebView (WebKit)
      sourcemap: !release,
    },
    server: { port: 5184, strictPort: true },
  };
});
