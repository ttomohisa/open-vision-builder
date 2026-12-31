// Local, single-use, static GET server and isolated Chromium. Only the controller can release a stage.
import { chromium } from '@playwright/test';
import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { build } from 'vite';

const mode = process.argv[2], preflight = mode === '--check', fresh = mode === '--fresh';
if (process.argv.length !== 3 || ![ '--check', '--train', '--fresh' ].includes(mode)) throw Error('Explicit mode required');
const storage = resolve('artifacts/det07'), assets = resolve(storage, 'assets'), run = resolve(storage, 'run');
const sha = data => createHash('sha256').update(data).digest('hex');
const emit = data => process.stdout.write(JSON.stringify(data) + '\n');
const json = async file => JSON.parse(await readFile(resolve(run, file)));
const resources = new Map(), served = [], requests = [], violations = [];
const recipeBytes = await readFile(resolve(assets, 'recipe.json'));
const recipe = JSON.parse(recipeBytes), { train, evaluation } = recipe.schedule;
if (recipe.schedule.experiment !== 'det07-k1-hard-negatives-v1' || process.env.CI) throw Error('DET-07 only, outside CI');
const ticket = preflight ? null : await json('attempt.json');
const phase = fresh ? 'fresh' : 'train';
let browser, evaluationOpen = false;

function add(key, data, type = 'application/octet-stream') {
  if (resources.has(key)) throw Error('Duplicate resource');
  resources.set(key, { data, type });
}
async function asset(file) {
  const data = await readFile(resolve(assets, file));
  if (sha(data) !== recipe.files[file]) throw Error('Asset drift ' + file);
  return data;
}
async function mount(ids) {
  for (const i of ids) add('/' + i + '.f32', await asset(i + '.f32'));
}
function checkNetwork() {
  if (violations.length || JSON.stringify([...served].sort()) !== JSON.stringify([...requests].sort())) {
    throw Error('Unexpected communication, browser error or unequal GET lists: ' + violations.join(', '));
  }
}
async function requireGate(name) {
  const record = await json('status.json');
  if (record.id !== recipe.schedule.experiment || record.reservation !== ticket.reservation || record.gates[name] !== true || record.outcome !== 'INCOMPLETE'
      || record.attempts.browser !== 1 || Date.now() >= ticket.stopAt || ticket.recipe !== sha(recipeBytes)) {
    throw Error('Missing reservation, prerequisite or time: ' + name);
  }
}
const server = createServer((req, res) => {
  if (req.method !== 'GET' || !resources.has(req.url) || req.headers['transfer-encoding'] || +req.headers['content-length'] > 0) {
    violations.push('server');
    res.writeHead(403).end();
    return;
  }
  served.push(req.url);
  const { data, type } = resources.get(req.url);
  res.writeHead(200, { 'Content-Type': type, 'Cache-Control': 'no-store' }).end(data);
});

try {
  if (!preflight) {
    await requireGate(fresh ? 'evaluation' : 'nativeTrain');
    await writeFile(resolve(run, phase + '.lock'), '1\n', { flag: 'wx' });
  }
  for (const file of ['ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm']) {
    add('/runtime/' + file, await readFile(resolve('node_modules/onnxruntime-web/dist', file)),
      file.endsWith('.mjs') ? 'text/javascript' : 'application/wasm');
  }
  const built = await build({ configFile: false, logLevel: 'silent', publicDir: false, build: {
    write: false, target: 'es2022', minify: false, assetsInlineLimit: 0,
    rolldownOptions: { input: resolve('tests/fixtures/det07-browser.ts'), preserveEntrySignatures: 'strict',
      output: { codeSplitting: false, entryFileNames: 'det07.js' } },
  } });
  const outputs = (Array.isArray(built) ? built : [built]).flatMap(bundle => bundle.output);
  const entry = outputs.find(item => item.type === 'chunk' && item.isEntry);
  if (!entry || entry.imports.length || entry.dynamicImports.some(name => name !== entry.fileName)) throw Error('External import');
  for (const item of outputs) add('/' + item.fileName, item.type === 'chunk' ? item.code : item.source,
    item.fileName.endsWith('.js') ? 'text/javascript' : 'application/wasm');
  add('/', '<!doctype html><title>DET-07</title><link rel="icon" href="data:,">', 'text/html');
  const code = Object.fromEntries(Array.from(resources, ([key, value]) => [key, sha(value.data)]));
  if (!preflight) {
    if (Object.keys(code).length !== Object.keys(ticket.code).length ||
        Object.entries(code).some(([n, hash]) => hash !== ticket.code[n])) throw Error('Bundle drift');
    if (fresh) {
      await mount([...train, ...evaluation]);
      add('/model.onnx', await readFile(resolve(run, 'kit/model.onnx')));
    } else {
      await mount(train);
      for (const file of ['head.json', 'complete.onnx', 'prefix.onnx', ...train.map(i => i + '.json')]) {
        add('/' + file, await asset(file));
      }
      add('/recipe.json', recipeBytes);
    }
  }
  await new Promise((ok, reject) => { server.once('error', reject); server.listen(0, '127.0.0.1', ok); });
  const origin = 'http://127.0.0.1:' + server.address().port;
  browser = await chromium.launch({ executablePath: '/usr/bin/chromium', headless: true,
    args: ['--disable-background-networking', '--no-proxy-server'] });
  const context = await browser.newContext({ serviceWorkers: 'block', acceptDownloads: !fresh && !preflight });
  await context.route('**/*', async route => {
    const req = route.request(), url = new URL(req.url());
    if (req.method() !== 'GET' || url.origin !== origin || url.hash || url.search || req.postDataBuffer() ||
        !resources.has(url.pathname)) {
      violations.push('browser');
      return route.abort();
    }
    requests.push(url.pathname);
    await route.continue();
  });
  await context.routeWebSocket('**/*', socket => { violations.push('socket'); return socket.close(); });
  const page = await context.newPage();
  page.on('pageerror', error => violations.push(error.message.slice(0, 120)));
  await page.goto(origin + '/');
  await page.evaluate(async () => { globalThis.det07 = await import('./det07.js'); });
  checkNetwork();
  const environment = { chromium: browser.version(), code };
  if (preflight) {
    const teachers = [];
    for (const i of train) teachers.push(JSON.parse(await asset(i + '.json')));
    const targetCounts = await page.evaluate(items => globalThis.det07.checkTeachers(items), teachers);
    checkNetwork();
    if (requests.join() !== '/,/det07.js') throw Error('Unexpected preflight resource');
    emit({ ...environment, targetCounts, preflightGets: requests.length });
  } else {
    if (ticket.chromium !== environment.chromium) throw Error('Chromium changed');
    emit({ ready: true });
    for await (const line of createInterface({ input: process.stdin })) {
      const { action, args } = JSON.parse(line);
      if (Date.now() >= ticket.stopAt ||
          !(fresh ? ['reload'] : ['initialize', 'inspect', 'update', 'openEvaluation', 'exportModel']).includes(action)) {
        throw Error('Operation not permitted');
      }
      if (action === 'openEvaluation') {
        await requireGate('browserTrain');
        const teachers = [];
        for (const i of evaluation) teachers.push(JSON.parse(await asset(i + '.json')));
        args.push(teachers);
        await mount(evaluation);
        evaluationOpen = true;
      }
      if (action === 'exportModel') {
        if (!evaluationOpen) throw Error('Evaluation locked');
        await requireGate('evaluation');
      }
      const download = action === 'exportModel' ? page.waitForEvent('download') : null;
      const result = await page.evaluate(([key, params]) => globalThis.det07[key](...params), [action, args]);
      if (download) {
        const file = await download;
        if (file.suggestedFilename() !== 'model.onnx') throw Error('Export name');
        const path = resolve(run, 'kit/model.onnx');
        await file.saveAs(path);
        if (sha(await readFile(path)) !== result.sha256) throw Error('Export integrity');
      }
      checkNetwork();
      emit({ result });
      if (fresh || download) break;
    }
  }
  await context.close();
  checkNetwork();
} finally {
  await browser?.close();
  server.closeAllConnections();
  server.close();
  if (!preflight) await writeFile(resolve(run, phase + '-network.json'),
    JSON.stringify({ served, requests, violations, evaluationOpen }));
}
