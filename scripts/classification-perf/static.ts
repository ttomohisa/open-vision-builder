import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { createServer } from 'node:http';
import { extname, join } from 'node:path';
import type { BrowserContext } from '@playwright/test';
import { build } from 'vite';
import { sha } from './fixtures.ts';
import { timingPlugin } from './timing.ts';

const base = process.env.OVB_BASE ?? '/open-vision-builder/';
const model = 'models/mobilenetv4-small/';
const metadata = base + 'build-info.json';
const mime: Record<string, string> = {
  '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm',
  '.css': 'text/css', '.json': 'application/json',
};

export async function buildSite(outDir: string) {
  assert(/^\/[\w-]+(?:\/[\w-]+)*\/$/.test(base), 'Expected the app subpath');
  await build({ logLevel: 'error', base, build: { outDir }, worker: { plugins: () => [timingPlugin()] } });
  const manifest = JSON.parse(readFileSync(join(outDir, model, 'model.json'), 'utf8'));
  const modelSha = manifest.artifact.sha256;
  const modelUrl = base + model + 'backbone.onnx?sha256=' + modelSha;
  const files = new Map<string, Buffer>();
  function add(path: string, url = base + path) {
    files.set(url, readFileSync(join(outDir, path)));
  }
  add('index.html', base);
  for (const asset of readdirSync(join(outDir, 'assets'))) add('assets/' + asset);
  for (const name of ['model.json', 'reference.json', 'NOTICE.txt', 'LICENSE.txt', 'MODEL_CARD.md']) add(model + name);
  add(model + 'backbone.onnx', modelUrl);
  for (const name of ['predict.py', 'README.txt']) add('kit/' + name);
  for (const ext of ['mjs', 'wasm']) add('runtime/onnxruntime/ort-wasm-simd-threaded.' + ext);
  // As with a local build, the optional CI metadata is absent.
  files.set(metadata, Buffer.alloc(0));
  files.set('/favicon.ico', Buffer.alloc(0));
  assert.equal(sha(files.get(modelUrl)!), modelSha);
  assert.equal(sha(readFileSync(join('dist', model, 'backbone.onnx'))), modelSha);
  const worker = [...files.keys()].find(path => path.startsWith(base + 'assets/worker-'));
  assert(worker && files.get(worker)!.includes('stepStart'), 'Timing plugin did not run');
  return { files, modelUrl, manifest, workerSha: sha(files.get(worker)!) };
}

export function traffic() {
  return { origin: '', browserGets: {} as Record<string, number>, serverGets: {} as Record<string, number>, unexpected: 0 };
}

export function allowed(files: ReadonlyMap<string, Buffer>, origin: string, method: string, url: string) {
  return method === 'GET' && url.startsWith(origin + '/') && files.has(url.slice(origin.length));
}

// Playwright routing disables the HTTP cache. Keep it enabled, observe both
// sides and deny off-origin requests via CSP (also sent on Worker scripts).
export async function serve(site: Awaited<ReturnType<typeof buildSite>>,
  log: ReturnType<typeof traffic>, stop: (reason: string) => void) {
  function reject() {
    log.unexpected++;
    stop('Unexpected network activity');
  }
  const server = createServer((req, res) => {
    const path = req.url ?? '';
    if (req.method !== 'GET' || !site.files.has(path)) {
      res.writeHead(403).end();
      reject();
      return;
    }
    log.serverGets[path] = (log.serverGets[path] ?? 0) + 1;
    res.writeHead(path === metadata ? 404 : 200, {
      'Content-Type': mime[path === base ? '.html' : extname(path)] ?? 'application/octet-stream',
      'Cache-Control': path === base || path === metadata ? 'no-store' : 'private, max-age=3600',
      'Content-Security-Policy': "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; connect-src 'self' blob:; img-src 'self' blob: data:; worker-src 'self' blob:; form-action 'none'",
    }).end(site.files.get(path));
  });
  await new Promise<void>((resolve, reject) => server.once('error', reject).listen(0, '127.0.0.1', resolve));
  const address = server.address();
  assert(address && typeof address !== 'string');
  log.origin = 'http://127.0.0.1:' + address.port;
  function attach(context: BrowserContext) {
    context.on('request', request => {
      const url = request.url();
      if (url.startsWith('blob:' + log.origin + '/') || url.startsWith('data:')) return;
      if (!allowed(site.files, log.origin, request.method(), url) || request.postDataBuffer() !== null) return reject();
      const path = url.slice(log.origin.length);
      log.browserGets[path] = (log.browserGets[path] ?? 0) + 1;
    });
    context.on('weberror', () => stop('Uncaught page error'));
    context.on('page', page => page.on('websocket', reject));
    context.on('console', message => {
      if (message.type() === 'error' && /content security policy/i.test(message.text())) reject();
    });
  }
  return { attach, url: log.origin + base, close: () => { server.close(); server.closeAllConnections(); } };
}
