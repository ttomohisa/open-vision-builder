// Single-use local driver for run_det05.py. No HTTP handlers for training or uploads.
import { chromium } from '@playwright/test';
import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { build } from 'vite';

const mode = process.argv[2], checkOnly = mode === '--check', fresh = mode === '--fresh';
if (!checkOnly && !fresh && mode !== '--train') throw new Error('Use --check for preflight');
const storage = resolve('artifacts/det05'), assets = resolve(storage, 'assets'), run = resolve(storage, 'run');
const sha = data => createHash('sha256').update(data).digest('hex');
const emit = data => process.stdout.write(JSON.stringify(data) + '\n');
const resources = new Map(), served = [], requests = [], violations = [];
let updates = 0;
function add(key, data, type = 'application/octet-stream') {
  if (resources.has(key)) throw new Error('Duplicate resource');
  resources.set(key, { data, type });
}

function permitted(key) {
  if (!resources.has(key)) return false;
  if (fresh) return true; // Only runtime, module, saved model and eight inputs are mounted.
  return updates === 16 || !/^\/[4-7]\.f32$/.test(key);
}

function verifyNetwork() {
  if (violations.length || JSON.stringify([...served].sort()) !== JSON.stringify([...requests].sort())) {
    throw new Error('Unexpected browser traffic, page error, or mismatched static GETs: ' + violations.join(', '));
  }
}

const server = createServer((request, response) => {
  const key = request.url;
  if (request.method !== 'GET' || !permitted(key) || request.headers['transfer-encoding'] || +request.headers['content-length'] > 0) {
    violations.push('server');
    response.writeHead(403).end();
    return;
  }
  served.push(key);
  const { data, type } = resources.get(key);
  response.writeHead(200, { 'Content-Type': type, 'Cache-Control': 'no-store' }).end(data);
});

let browser;
try {
  const recipeBytes = await readFile(resolve(assets, 'recipe.json'));
  const recipe = JSON.parse(recipeBytes);
  const registration = checkOnly ? null : JSON.parse(await readFile(resolve(run, 'attempt.json')));
  if (!checkOnly) {
    if (registration.recipe !== sha(recipeBytes) || Date.now() >= registration.stopAt) throw new Error('Not registered or expired');
    await writeFile(resolve(run, fresh ? 'fresh.lock' : 'train.lock'), '1\n', { flag: 'wx' });
    const session = JSON.parse(await readFile(resolve(run, 'status.json')));
    if (!session.native?.progress?.passed || (fresh && !session.browser?.progress?.passed)) throw new Error('Prerequisite failed');
  }

  const runtime = ['ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm'];
  for (const file of runtime) {
    add('/runtime/' + file, await readFile(resolve('node_modules/onnxruntime-web/dist', file)),
      file.endsWith('.mjs') ? 'text/javascript' : 'application/wasm');
  }
  const built = await build({ configFile: false, logLevel: 'silent', publicDir: false, build: {
    write: false, target: 'es2022', minify: false, assetsInlineLimit: 0,
    rolldownOptions: { input: resolve('tests/fixtures/det05-browser.ts'), preserveEntrySignatures: 'strict',
      output: { codeSplitting: false, entryFileNames: 'det05.js' } },
  } });
  const outputs = (Array.isArray(built) ? built : [built]).flatMap(bundle => bundle.output);
  const entry = outputs.find(item => item.type === 'chunk' && item.isEntry);
  if (!entry || entry.imports.length || entry.dynamicImports.some(name => name !== entry.fileName)) throw new Error('External dependency');
  for (const item of outputs) add('/' + item.fileName, item.type === 'chunk' ? item.code : item.source,
    item.fileName.endsWith('.js') ? 'text/javascript' : 'application/wasm');
  add('/', '<!doctype html><title>DET-05</title><link rel="icon" href="data:,">', 'text/html');
  const code = Object.fromEntries(Array.from(resources, ([path, value]) => [path, sha(value.data)]));
  if (!checkOnly && (Object.keys(code).length !== Object.keys(registration.code).length ||
    Object.entries(code).some(([name, value]) => registration.code[name] !== value))) throw new Error('Browser bundle changed');
  const inputs = Array.from({ length: 8 }, (_, i) => i + '.f32');
  if (!checkOnly) {
    for (const name of fresh ? inputs : [...inputs, 'head.json', 'complete.onnx', 'prefix.onnx', '0.json', '1.json', '2.json', '3.json']) {
      const data = await readFile(resolve(assets, name));
      if (sha(data) !== recipe.files[name]) throw new Error('Resource integrity: ' + name);
      add('/' + name, data);
    }
    if (fresh) add('/model.onnx', await readFile(resolve(run, 'kit/model.onnx')));
    else add('/recipe.json', recipeBytes);
  }
  await new Promise((done, reject) => { server.once('error', reject); server.listen(0, '127.0.0.1', done); });
  const origin = 'http://127.0.0.1:' + server.address().port;
  browser = await chromium.launch({ headless: true, args: ['--disable-background-networking'] });
  const context = await browser.newContext({ serviceWorkers: 'block', acceptDownloads: !fresh });
  await context.route('**/*', async route => {
    const request = route.request(), url = new URL(request.url());
    if (request.method() !== 'GET' || url.origin !== origin || url.search || url.hash || request.postDataBuffer() || !permitted(url.pathname)) {
      violations.push('browser');
      return route.abort();
    }
    requests.push(url.pathname);
    await route.continue();
  });
  await context.routeWebSocket('**/*', socket => { violations.push('socket'); return socket.close(); });
  const page = await context.newPage();
  page.on('pageerror', error => violations.push(error.message.slice(0, 160)));
  await page.goto(origin + '/');
  await page.evaluate(async () => { globalThis.det05 = await import('./det05.js'); });
  verifyNetwork();
  const environment = { chromium: browser.version(), code };
  if (checkOnly) {
    emit(environment);
  } else {
    if (registration.chromium !== environment.chromium) throw new Error('Chromium changed');
    emit({ ready: true });
    for await (const line of createInterface({ input: process.stdin })) {
      const { action, args = [] } = JSON.parse(line);
      if (Date.now() >= registration.stopAt || !(fresh ? ['reload'] : ['initialize', 'inspect', 'update', 'exportModel']).includes(action)) {
        throw new Error('Operation not permitted');
      }
      const download = action === 'exportModel' ? page.waitForEvent('download') : null;
      const result = await page.evaluate(([method, params]) => globalThis.det05[method](...params), [action, args]);
      if (action === 'update' && !args[1]) updates++;
      if (download) {
        const file = await download;
        if (file.suggestedFilename() !== 'model.onnx') throw new Error('Unexpected filename');
        const path = resolve(run, 'kit/model.onnx');
        await file.saveAs(path);
        if (sha(await readFile(path)) !== result.sha256) throw new Error('Download mismatch');
      }
      verifyNetwork();
      emit({ result });
      if (fresh || download) break;
    }
  }
  await context.close();
  verifyNetwork();
} finally {
  await browser?.close();
  server.closeAllConnections();
  server.close();
  if (!checkOnly) await writeFile(resolve(run, fresh ? 'fresh-network.json' : 'train-network.json'),
    JSON.stringify({ requests, served, violations }));
}
