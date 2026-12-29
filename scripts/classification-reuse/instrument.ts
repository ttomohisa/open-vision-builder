import assert from 'node:assert/strict';
import type { Snapshot } from './cache.ts';

// Narrow, fail-closed substitutions against the pinned Worker, before Vite
// transpiles it. Do not touch model verification, decoding or evaluation.
export function instrument(source: string, preprocessing: string) {
  function replace(from: string, to: string) {
    assert.equal(source.split(from).length, 2, 'Missing or ambiguous Worker boundary: ' + from);
    source = source.replace(from, to);
  }
  const seen = 'const seenImages = new Set<string>();';
  const inference = 'const outputs = await infer(model.session, model.manifest.input.name, input);\n' +
    '    const features = outputs[model.manifest.features.name];';
  const result = "post({ type: 'result',";
  assert(source.indexOf('seenImages.add(imageHash);') > source.indexOf(seen) &&
    source.indexOf(inference) > source.indexOf('seenImages.add(imageHash);'), 'Expected duplicate check before lookup');
  replace(seen, seen + '\n  const store = featureStore(request.snapshot, model.manifest.artifact.sha256, ' +
    JSON.stringify(preprocessing) + ', model.manifest.features.size);');
  replace(inference, 'const features = await store.get(imageHash, async () => ' +
    '(await infer(model.session, model.manifest.input.name, input))[model.manifest.features.name]);');
  replace(result, result + ' snapshot: store.next,');
  return "import { featureStore } from '/scripts/classification-reuse/cache.ts';\n" + source;
}

export type Stats = { publications: number; hits: number; entries: number; bytes: number };
declare global {
  interface Window { __reuse?: Stats }
}

// Installed via Playwright in B only. No storage, fetch or cross-tab sharing.
// Reject late/error/cancelled jobs. A completed replacement drops removed images.
export function connectTab() {
  let snapshot: Snapshot | undefined;
  let active: Worker | undefined;
  let publications = 0;
  window.Worker = class extends Worker {
    job?: number;

    constructor(...args: ConstructorParameters<typeof Worker>) {
      super(...args);
      this.addEventListener('message', ({ data }) => {
        if (active !== this || data.id !== this.job || data.type !== 'result') return;
        const next: Snapshot = data.snapshot;
        snapshot = next;
        let bytes = 0;
        for (const vector of next.vectors.values()) bytes += vector.byteLength;
        window.__reuse = { publications: ++publications, hits: next.hits, entries: next.vectors.size, bytes };
        delete data.snapshot; // the App receives its ordinary result
      });
    }

    override postMessage(message: any, options?: Transferable[] | StructuredSerializeOptions) {
      if (message.type === 'run') {
        active = this;
        this.job = message.id;
        message = { ...message, snapshot };
      }
      if (Array.isArray(options)) super.postMessage(message, options);
      else super.postMessage(message, options);
    }

    override terminate() {
      if (active === this) active = undefined;
      super.terminate();
    }
  };
}
