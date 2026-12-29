import { describe, expect, it } from 'vitest';
import { counts, fixture, split } from '../scripts/classification-perf/fixtures.ts';
import type { Dataset } from '../scripts/classification-perf/project.ts';
import { limits, treeRss, stopReason } from '../scripts/classification-perf/resources.ts';
import { allowed } from '../scripts/classification-perf/static.ts';
import { summarize } from '../scripts/classification-perf/summary.ts';
import { phases, frameGaps, type Mark } from '../scripts/classification-perf/timing.ts';
import { trialRecord } from '../scripts/classification-perf/trial.ts';

describe('classification performance inputs', () => {
  it('keeps balanced, disjoint, nested splits as the case grows', () => {
    for (const [i, count] of counts.entries()) {
      const rows = split(count);
      expect(new Set(rows.map(item => item.index)).size).toBe(count);
      expect(rows).toHaveLength(count);
      for (const label of [0, 1]) {
        expect(rows.filter(item => item.label === label && item.split === 'test')).toHaveLength([2, 4, 8][i]);
        expect(rows.filter(item => item.label === label && item.split === 'train')).toHaveLength([4, 12, 24][i]);
      }
      if (i) expect(rows).toEqual(expect.arrayContaining(split(counts[i - 1])));
    }
  });

  it('reproduces bytes and changes the real preprocessed tensor, including within a class', () => {
    const first = fixture(0);
    expect(first.bytes.equals(fixture(0).bytes)).toBe(true);
    expect(new Set([first, fixture(1), fixture(24)].map(item => item.inputSha256)).size).toBe(3);
  });
});

describe('classification measurements', () => {
  const marks: Mark[] = [
    ['init', 0], ['features', 10], ['train', 20],
    ...Array.from({ length: 40 }, (_, i): Mark[] => [
      ['stepStart', 20 + i * 5], ['stepEnd', (i ? 21 : 23) + i * 5],
    ]).flat(),
    ['onnx', 220], ['verify', 225], ['evaluate', 240], ['report', 260], ['kit', 261], ['done', 280],
  ];

  it('separates the actual SGD steps from yields and export from fresh evaluation', () => {
    expect(phases(marks)).toEqual({
      init: 10, features: 10, train: 200, firstStep: 3, laterStepMedian: 1,
      onnx: 5, verify: 15, evaluate: 20, report: 1, kit: 19,
    });
    expect(() => phases(marks.slice(0, -1))).toThrow();
    expect(() => phases(marks.filter(([name]) => name !== 'stepStart'))).toThrow();
    expect(() => phases([...marks.slice(0, -1), ['done', 100]])).toThrow();
    expect(frameGaps([...Array.from({ length: 20 }, (_, i) => i * 10), 390])).toEqual({ p95: 10, max: 200 });
    expect(() => frameGaps([42])).toThrow();
  });

  it('attributes only the Chromium tree and stops at the planned bounds', () => {
    const processes = new Map([
      [8, { ppid: 7, rss: 20 }], [10, { ppid: 1, rss: 1000 }],
      [7, { ppid: 6, rss: 30 }], [6, { ppid: 1, rss: 50 }],
    ]);
    expect(treeRss(6, processes)).toBe(100);
    expect(treeRss(1, processes)).toBeNull();
    expect(stopReason(limits.stopRss - 1, limits.reserve)).toBeUndefined();
    expect(stopReason(limits.stopRss, limits.reserve)).toMatch(/RSS/);
    expect(stopReason(null, limits.reserve - 1)).toMatch(/memory/);
  });

  it('allows only exact local static GETs, including the optional metadata path', () => {
    const origin = 'http://127.0.0.1:4444';
    const files = new Map([['/app/build-info.json', Buffer.alloc(0)]]);
    const url = origin + '/app/build-info.json';
    expect(allowed(files, origin, 'GET', url)).toBe(true);
    expect(allowed(files, origin, 'POST', url)).toBe(false);
    expect(allowed(files, origin, 'GET', url + '?x=1')).toBe(false);
    expect(allowed(files, origin, 'GET', url.replace('4444', '44440'))).toBe(false);
    expect(allowed(files, origin, 'GET', origin + '/app/missing')).toBe(false);
  });

  const data: Dataset = { count: 12, train: 8, test: 4, bytes: 20, sha256: 'inputs', items: [] };
  function completeTrials() {
    return [2, 1, 3].map((duration, i) => {
      const trial = trialRecord(12, i + 1);
      trial.phase = 'complete';
      trial.cancelStep = 5;
      trial.projectBytes = 100;
      trial.usage.reload = { usage: null, quota: null, persisted: null };
      trial.modelSha256 = 'model';
      trial.peak.rss = limits.targetRss;
      trial.ms = { import: duration, backup: 2, restore: 3, reload: 4, cancel: limits.cancelMs };
      for (const pass of ['first', 'repeat', 'retry']) {
        trial.ms[pass] = 100;
        trial.ms[pass + '.frameP95'] = 20;
        trial.ms[pass + '.frameMax'] = 80;
      }
      return trial;
    });
  }

  it('uses medians for time but worst response and RSS, without inventing saves or heap readings', () => {
    const trials = completeTrials();
    const main = summarize(data, trials, false);
    expect(main.ms.import).toEqual([1, 2, 3]);
    expect(main.ms.save).toBeUndefined();
    expect(main.peak.pageHeap).toBeNull();
    expect(main.outside).toEqual([]);
    for (const t of trials) Object.assign(t.ms, { save: limits.operationMs + 1, edit: 712 });
    trials[1].ms.cancel++;
    trials[0].ms['repeat.frameMax'] = 700;
    trials[2].peak.rss = null;
    expect(summarize(data, trials, true).outside).toEqual(['save', 'repeat.frameMax', 'cancel', 'rss']);
  });

  it('does not report a full case if a trial was stopped, missing or inconsistent', () => {
    const trials = completeTrials();
    expect(() => summarize(data, trials.slice(1), false)).toThrow();
    trials[1].phase = 'cancel';
    expect(() => summarize(data, trials, false)).toThrow();
    trials[1].phase = 'complete';
    trials[1].network.unexpected++;
    expect(() => summarize(data, trials, false)).toThrow();
  });
});
