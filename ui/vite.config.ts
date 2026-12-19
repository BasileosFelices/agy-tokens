import fs from 'node:fs';
import path from 'node:path';
import {defineConfig} from 'vite';
import {viteSingleFile} from 'vite-plugin-singlefile';

function readPackageVersion(): string {
  const pyprojectPath = path.resolve(__dirname, '../pyproject.toml');
  const lines = fs.readFileSync(pyprojectPath, 'utf-8').split(/\r?\n/);
  let inProject = false;
  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (line.startsWith('[')) {
      inProject = line === '[project]';
      continue;
    }
    if (!inProject || line.startsWith('#')) continue;
    const match = line.match(/^version\s*=\s*["']([^"']+)["']/);
    if (match) return match[1];
  }
  throw new Error(`Could not read [project].version from ${pyprojectPath}`);
}

export default defineConfig({
  plugins: [viteSingleFile()],
  define: {
    __APP_VERSION__: JSON.stringify(readPackageVersion()),
  },
  build: {
    outDir: path.resolve(__dirname, '../agy_tokens/ui'),
    emptyOutDir: true,
    assetsInlineLimit: 100_000_000,
    cssCodeSplit: false,
    rollupOptions: {
      input: path.resolve(__dirname, 'dashboard.html'),
    },
  },
});
