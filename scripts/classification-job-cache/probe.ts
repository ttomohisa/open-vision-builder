import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import type { BrowserContext } from '@playwright/test';
import { sha } from '../classification-perf/fixtures.ts';
import { observe } from '../classification-perf/observe.ts';
import { buildSite } from '../classification-perf/static.ts';

export type Site = Awaited<ReturnType<typeof buildSite>>;
export type Calls = {
  native: number; frozen: number; reference: number; evaluation: number;
  inputs: string[]; model: string;
};

// Applied to both throwaway source trees before #13's timing instrumentation.
// Count actual calls at session.run, independently of cache requests or replies.
function instrument(source: string) {
  function insert(boundary: string, before: string) {
    assert.equal(source.split(boundary).length, 2, 'Ambiguous test point ' + boundary);
    source = source.replace(boundary, before + '\n' + boundary);
  }
  insert('const worker = self', `
    const calls = { native: 0, frozen: 0, reference: 0, evaluation: 0, inputs: [], model: '' };
    let graph, exported;
    let role = 'native';`);
  insert('const referenceInput = preprocessRgba(', 'graph = session; calls.model = manifest.artifact.sha256;');
  insert('const seenImages =', "role = 'frozen';");
  insert('seenImages.add(imageHash);', 'calls.inputs.push(imageHash);');
  insert('const expectedFixture =', `
    if (fresh === graph) throw Error('Model was not reloaded');
    exported = fresh; role = 'reference';`);
  insert('for (const sample of tests)', "role = 'evaluation';");
  insert('outputs = await session.run(', `
    if (session !== (role === 'native' || role === 'frozen' ? graph : exported)) throw Error('Unexpected graph');
    calls[role]++;`);
  insert('worker.postMessage(message, transfers)', ''); // assert the post boundary, then include only terminal counts
  return source.replace('worker.postMessage(message, transfers)',
    "worker.postMessage(message.type === 'progress' ? message : { ...message, calls }, transfers)");
}

export async function buildPair(stage: string) {
  const cwd = process.cwd();
  async function build(mode: 'A' | 'B') {
    const root = join(stage, mode);
    const file = join(root, 'src/worker.ts');
    writeFileSync(file, instrument(readFileSync(file, 'utf8')));
    process.chdir(root);
    try {
      const site = await buildSite(join(stage, 'build-' + mode));
      assert.equal(site.manifest.artifact.sha256, '28857aef081dbba9e038c04cd8f2dabce28f654c66ffa47af1444179194f21d7');
      return site;
    } finally { process.chdir(cwd); }
  }
  const A = await build('A'), B = await build('B');
  assert.notEqual(A.workerSha, B.workerSha);
  assert.deepEqual(A.manifest, B.manifest);
  for (const [url, bytes] of A.files) {
    if (url.includes('/models/') || url.includes('/runtime/') || url.includes('/kit/')) assert(bytes.equals(B.files.get(url)!));
  }
  return { A, B };
}

// Functional test only. Change model metadata, not weights, graph or source.
export function alternateModel(site: Site, stage: string) {
  const path = join(stage, 'alternate.onnx');
  execFileSync('.venv/bin/python', ['-c', [
    'import sys, onnx', 'm = onnx.load("public/models/mobilenetv4-small/backbone.onnx")',
    'm.doc_string += " / same-tab cache test"', 'onnx.checker.check_model(m)', 'onnx.save(m, sys.argv[1])',
  ].join('\n'), path]);
  const bytes = readFileSync(path), hash = sha(bytes);
  const old = site.manifest.artifact.sha256;
  assert.notEqual(hash, old);
  const url = site.modelUrl.replace(old, hash);
  const manifest = site.modelUrl.split('backbone.onnx?')[0] + 'model.json';
  const original = site.files.get(manifest)!;
  const changed = structuredClone(site.manifest);
  Object.assign(changed.artifact, { sha256: hash, bytes: bytes.length });
  site.files.set(url, bytes);
  return { hash, use: (on: boolean) => site.files.set(manifest, on ? Buffer.from(JSON.stringify(changed)) : original) };
}

type Audit = {
  calls?: Calls; received: number; sent: number; bytes: number; terminated: boolean;
  labels?: string[]; rate?: number;
};
declare global {
  interface Window {
    __audit?: Audit;
    __reassign?: boolean;
    __late?: (current: number) => void;
    __injected?: boolean;
  }
}

// No cache simulation. Observe the actual App's messages and termination.
// Only the functional test injects job faults and changes a split the UI
// doesn't currently allow editing in place.
function observeJobs(safety: boolean) {
  window.Worker = class extends Worker {
    audit?: Audit;

    override postMessage(message: any, options?: Transferable[] | StructuredSerializeOptions) {
      if (message.type === 'run') {
        const audit: Audit = window.__audit = this.audit = {
          sent: message.previous?.filter(Boolean).length ?? 0, received: 0, bytes: 0, terminated: false,
        };
        for (const candidate of message.previous ?? []) audit.bytes += candidate?.values.buffer.byteLength ?? 0;
        this.addEventListener('message', ({ data }) => {
          if (data.calls) audit.calls = data.calls;
          if (data.type !== 'result') return;
          audit.received = data.updates?.length ?? 0;
          for (const update of data.updates ?? []) audit.bytes += update.feature.values.buffer.byteLength;
          if (safety) {
            const report = JSON.parse(data.report);
            audit.labels = report.labels;
            audit.rate = report.training.learningRate;
          }
        });
        if (safety && window.__reassign) {
          const samples = message.samples.map((s: any) => ({ ...s, label: 1 - s.label }));
          [samples[0].split, samples[4].split] = [samples[4].split, samples[0].split];
          message = { ...message, samples };
        }
        if (safety && window.__late) {
          window.__late(message.id);
          this.onmessage?.(new MessageEvent('message', { data: { type: 'error', id: message.id - 1, message: 'wrong job' } }));
          delete window.__late;
          window.__injected = true;
        }
      }
      if (Array.isArray(options)) super.postMessage(message, options);
      else super.postMessage(message, options);
    }

    override terminate() {
      if (this.audit) {
        this.audit.terminated = true;
        if (safety && window.__perf.job?.cancel) {
          const reply = this.onmessage!.bind(this);
          // Even a forged current id from the old Worker must have no effect.
          window.__late = current => {
            reply(new MessageEvent('message', { data: { type: 'result', id: current, updates: [] } }));
            reply(new MessageEvent('message', { data: { type: 'error', id: current, message: 'late worker' } }));
          };
        }
      }
      super.terminate();
    }
  };
}

export async function observeContext(context: BrowserContext, safety: boolean) {
  // Playwright does not otherwise guarantee init-script ordering.
  await context.addInitScript({ content: '(' + observe.toString() + ')();(' + observeJobs.toString() + ')(' + safety + ');' });
  if (safety) await context.route('**/*', route => route.continue()); // disable HTTP caching for model switch only
}
