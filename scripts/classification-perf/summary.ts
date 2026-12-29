import assert from 'node:assert/strict';
import type { Dataset } from './project.ts';
import { emptyPeak, limits, type Peak } from './resources.ts';
import { quantile } from './timing.ts';
import type { Trial } from './trial.ts';

function range(values: (number | null)[]) {
  if (values.some(n => n === null)) return null;
  const sorted = [...values as number[]].sort((a, b) => a - b);
  return [sorted[0], quantile(sorted, 0.5), sorted.at(-1)!];
}

function peaks(samples: Peak[]) {
  return {
    rss: range(samples.map(p => p.rss))?.[2] ?? null,
    pageHeap: range(samples.map(p => p.pageHeap))?.[2] ?? null,
  };
}

// The three entries for a metric are min, median and max across contexts.
export function summarize(data: Dataset, trials: Trial[], autosave: boolean) {
  assert.equal(trials.length, limits.trials);
  assert(trials.every((t, i) => t.phase === 'complete' && t.attempt === i + 1 &&
    t.count === data.count && !t.network.unexpected && t.modelSha256 === trials[0].modelSha256));
  const ms = Object.fromEntries(Object.keys(trials[0].ms).map(name =>
    [name, range(trials.map(t => t.ms[name]))!]));
  assert(trials.every(t => t.cancelStep > 0 && t.modelSha256 && t.projectBytes > 0), 'Missing verification');
  const peak = peaks(trials.map(t => t.peak));
  const outside: string[] = [];
  const ops = ['import', 'backup', 'restore', 'reload', ...(autosave ? ['save', 'edit'] : [])];
  for (const op of ops) if (ms[op][1] > limits.operationMs) outside.push(op);
  for (const pass of ['first', 'repeat', 'retry']) {
    if (pass !== 'retry' && ms[pass][1] > limits.runMs) outside.push(pass);
    if (ms[pass + '.frameP95'][2] > limits.frameP95Ms) outside.push(pass + '.frameP95');
    if (ms[pass + '.frameMax'][2] > limits.frameMaxMs) outside.push(pass + '.frameMax');
  }
  if (ms.cancel[2] > limits.cancelMs) outside.push('cancel');
  if (peak.rss === null || peak.rss > limits.targetRss) outside.push('rss');
  const { items, ...input } = data;
  const stages = [...new Set(trials.flatMap(t => Object.keys(t.perPhase)))];
  return {
    ...input, completed: trials.length, outside, ms, peak,
    phasePeak: Object.fromEntries(stages.map(name => [name, peaks(trials.map(t => t.perPhase[name] ?? emptyPeak()))])),
    storageEstimate: Object.fromEntries(Object.keys(trials[0].usage).map(name =>
      [name, range(trials.map(t => t.usage[name].usage))])),
    quotaEstimate: range(trials.map(t => t.usage.reload.quota)),
    persisted: trials.map(t => t.usage.reload.persisted),
    projectBytes: range(trials.map(t => t.projectBytes)),
    modelSha256: trials[0].modelSha256,
    modelTransfers: Object.fromEntries(Object.keys(trials[0].modelTransfers).map(pass =>
      [pass, trials.map(t => t.modelTransfers[pass])])),
    cancelledAtSteps: trials.map(t => t.cancelStep),
  };
}

export function networkSummary(trials: Trial[]) {
  const paths = new Set(trials.flatMap(t => [...Object.keys(t.network.browserGets), ...Object.keys(t.network.serverGets)]));
  return {
    origins: trials.map(t => t.network.origin), unexpected: trials.reduce((n, t) => n + t.network.unexpected, 0),
    gets: Object.fromEntries([...paths].sort().map(path => [path, (['browserGets', 'serverGets'] as const)
      .map(field => trials.reduce((n, t) => n + (t.network[field][path] ?? 0), 0))])),
  };
}
