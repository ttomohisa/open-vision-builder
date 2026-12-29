import { describe, expect, it } from 'vitest';
import type { Sample } from '../src/protocol';
import { compareRuns, evaluationChange, snapshotRun } from '../src/results/run-comparison';

const labels = ['暖色', '寒色', 'その他'];
const samples: Sample[] = ['a', 'b', 'c', 'd'].map((id, label) => ({
  id, name: 'same.png', split: 'test', file: new Blob([id]), label: label % 3,
}));
const backbone = '1'.repeat(64);
const predictions = samples.map(({ id, label }, i) => ({
  id, actual: label, predicted: [1, 1, 0, 0][i], inputSha256: id.repeat(64), scores: [0, 0, 0],
}));

function run(rows = predictions, images = samples, classes = labels, backboneSha256 = backbone) {
  return snapshotRun(classes, images, { summary: { predictions: rows }, backboneSha256 });
}

const first = run();

describe('comparison with the last successful classification run', () => {
  it('joins by ID in any order, including errors that switched to a different wrong class', () => {
    const next = predictions.map((p, i) => ({ ...p, predicted: [0, 2, 1, 0][i] })).reverse();
    const reordered = [...samples].reverse();
    expect(compareRuns(first, run(next, reordered), reordered)).toEqual({
      previousCorrect: 2, currentCorrect: 2, gained: 1, lost: 1,
      previousPredictions: new Map([['a', 1], ['b', 1], ['c', 0]]),
    });
  });

  it('ignores training edits and filenames, keeping no scores or strong image references', () => {
    const changed: Sample[] = [
      { ...samples[0], split: 'train', id: 'extra', file: new Blob(['extra']) },
      ...samples.map(sample => ({ ...sample, name: 'renamed.png' })),
    ];
    expect(first.answers.get('a')).toEqual({ actual: 0, predicted: 1, inputSha256: 'a'.repeat(64) });
    expect(compareRuns(first, run(predictions, changed), changed)).toEqual({
      previousCorrect: 2, currentCorrect: 2, gained: 0, lost: 0, previousPredictions: new Map(),
    });
  });

  it('rejects replaced originals with the same ID and filename, including identical resized inputs', () => {
    const replaced = [{ ...samples[0], file: new Blob(['changed']) }, ...samples.slice(1)];
    expect(compareRuns(first, run(predictions, replaced), replaced)).toEqual({ reason: '評価画像が変わりました。' });
  });

  it('withholds all counts if even one input changed or cannot be verified', () => {
    for (const inputSha256 of ['e'.repeat(64), '', 'unknown']) {
      const next = run([...predictions.slice(0, 3), { ...predictions[3], inputSha256 }]);
      expect(compareRuns(first, next, samples)).toEqual({ reason: expect.stringContaining('評価画像') });
    }
  });

  it('explains a corrected label immediately and makes the corrected run the next baseline', () => {
    const corrected = [{ ...samples[0], label: 1 }, ...samples.slice(1)];
    const next = run([{ ...predictions[0], actual: 1 }, ...predictions.slice(1)], corrected);
    const reason = '評価画像の正解ラベルが変わりました。';
    expect(evaluationChange(first, labels, corrected)).toBe(reason);
    expect(compareRuns(first, next, corrected)).toEqual({ reason });
    expect(compareRuns(next, next, corrected)).toMatchObject({ previousCorrect: 3, currentCorrect: 3, gained: 0, lost: 0 });
  });

  it('rejects class changes, including reordering', () => {
    for (const names of [labels.slice(0, 2), [...labels].reverse(), ['暖色', '変更', 'その他']]) {
      expect(compareRuns(first, run(predictions, samples, names), samples))
        .toEqual({ reason: expect.stringContaining('クラス') });
    }
  });

  it('rejects removed, added or replaced evaluation IDs', () => {
    const extra = { ...samples[0], id: 'new' };
    for (const changed of [samples.slice(1), [...samples, extra], [extra, ...samples.slice(1)]]) {
      expect(evaluationChange(first, labels, changed)).toBe('評価画像が変わりました。');
    }
  });

  it('checks the actual backbone, including missing or invalid identifiers on either side', () => {
    const changed = run(predictions, samples, labels, '2'.repeat(64));
    expect(compareRuns(first, changed, samples)).toEqual({ reason: '基盤ONNXの版が変わりました。' });
    for (const missing of [undefined, '', 'invalid']) {
      const unknown = { ...first, backboneSha256: missing } as typeof first;
      expect(compareRuns(first, unknown, samples)).toEqual({ reason: '基盤ONNXの版を確認できません。' });
      expect(compareRuns(unknown, unknown, samples)).toEqual({ reason: '基盤ONNXの版を確認できません。' });
    }
  });
});
