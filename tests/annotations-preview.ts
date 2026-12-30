import { mkdir, mkdtemp, rm } from 'node:fs/promises';
import { pathToFileURL } from 'node:url';
import { build, preview, type InlineConfig } from 'vite';

// Use the same static test screen for manual checks and Playwright. No HMR,
// public assets, product entry point or changes to the distribution build.
export async function startEditor(port = 0) {
  await mkdir('artifacts', { recursive: true });
  const outDir = await mkdtemp('artifacts/annotation-editor-');
  const cleanup = () => rm(outDir, { recursive: true, force: true });
  const config: InlineConfig = {
    configFile: false, publicDir: false, logLevel: 'error',
    build: { outDir },
    preview: { host: '127.0.0.1', port },
    plugins: [{
      name: 'rectangle-editor-test-screen',
      transformIndexHtml: {
        order: 'pre',
        handler(html) { return html.replace('/src/main.tsx', '/tests/fixtures/annotation-editor.tsx'); },
      },
      closePreviewServer: cleanup,
    }],
  };
  try {
    await build(config);
    return await preview(config);
  } catch (error) {
    await cleanup();
    throw error;
  }
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) {
  const server = await startEditor(5173);
  console.log(server.resolvedUrls!.local[0]);
  process.once('SIGINT', () => server.close());
  process.once('SIGTERM', () => server.close());
}
