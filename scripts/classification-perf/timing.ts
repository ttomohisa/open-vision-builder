import assert from 'node:assert/strict';
import type { Plugin } from 'vite';
import { recipe } from './fixtures.ts';

// Test build only. The UI creates and terminates a fresh Worker per job.
// Its normal progress messages combine the last feature with the first SGD
// step and ONNX serialization with evaluation. Mark those boundaries in situ.
const boundaries = {
  init: 'const started = performance.now();',
  features: 'const trainFeatures: number[]',
  train: 'const trained = await trainHead(',
  onnx: 'const bytes = exportClassifier(',
  verify: 'const fresh = await ort.InferenceSession.create(',
  evaluate: 'for (const sample of tests)',
  report: 'const modelHash = await sha256(bytes);',
  kit: 'const licenseFiles =',
  done: "post({ type: 'result',",
};

function insert(source: string, at: string, before: string) {
  assert.equal(source.split(at).length, 2, `Missing or ambiguous timing point: ${at}`);
  return source.replace(at, before + at);
}

export function timingPlugin(): Plugin {
  return {
    name: 'classification-measurements',
    enforce: 'pre',
    transform(source, id) {
      if (id.endsWith('/src/ml/head.ts')) {
        source = insert(source, '[value, nextParams, nextState] = step(', "performance.mark('stepStart');");
        return insert(source, 'await onEpoch?.(', "performance.mark('stepEnd');");
      }
      if (!id.endsWith('/src/worker.ts')) return;
      for (const [name, at] of Object.entries(boundaries)) {
        source = insert(source, at, `performance.mark('${name}');`);
      }
      return source.replace(boundaries.done, boundaries.done +
        " marks: performance.getEntriesByType('mark').map(m => [m.name, m.startTime]),");
    },
  };
}

export type Mark = [string, number];

export function quantile(values: number[], fraction: number) {
  assert(values.length && values.every(Number.isFinite), 'Missing or invalid timing samples');
  return [...values].sort((a, b) => a - b)[Math.ceil(fraction * values.length) - 1];
}

export function phases(marks: Mark[]) {
  const points = Object.keys(boundaries);
  const expected = [...points];
  expected.splice(points.indexOf('onnx'), 0, ...Array(recipe.epochs).fill(['stepStart', 'stepEnd']).flat());
  assert.deepEqual(marks.map(([name]) => name), expected, 'Incomplete or out-of-order worker marks');
  const steps: number[] = [];
  let last = 0;
  for (const [name, time] of marks) {
    assert(Number.isFinite(time) && time >= last, 'Non-monotone worker marks');
    if (name === 'stepEnd') steps.push(time - last);
    last = time;
  }
  const times = Object.fromEntries(marks);
  return {
    ...Object.fromEntries(points.slice(0, -1).map((name, i) => [name, times[points[i + 1]] - times[name]])),
    firstStep: steps[0],
    laterStepMedian: quantile(steps.slice(1), 0.5),
  };
}

export function frameGaps(frames: number[]) {
  const gaps = frames.slice(1).map((at, i) => at - frames[i]);
  return { p95: quantile(gaps, 0.95), max: Math.max(...gaps) };
}
