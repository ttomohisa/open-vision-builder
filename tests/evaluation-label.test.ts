import { describe, expect, it } from 'vitest';
import { correctEvaluationLabel } from '../src/results/evaluation-label';

describe('evaluation label corrections', () => {
  const samples = [
    { id: 'train', name: 'same.png', label: 0, split: 'train', file: new Blob(), preview: 'blob:a', synthetic: false },
    { id: 'a', name: 'same.png', label: 0, split: 'test', file: new Blob(), preview: 'blob:b', synthetic: true },
    { id: 'b', name: 'same.png', label: 0, split: 'test', file: new Blob(), preview: 'blob:c', synthetic: false },
  ] as const;

  it('changes only the requested test label while retaining image identity and sample metadata', () => {
    const result = correctEvaluationLabel(samples, 'a', 7, 8)!;
    expect(result[0]).toBe(samples[0]);
    expect(result[1]).toEqual({ ...samples[1], label: 7 });
    expect(result[1].file).toBe(samples[1].file);
    expect(result[2]).toBe(samples[2]);
    expect(samples[1].label).toBe(0);
  });

  it('leaves the result valid for missing IDs, training images and unchanged or invalid labels', () => {
    for (const id of ['missing', 'train']) expect(correctEvaluationLabel(samples, id, 1, 2)).toBeNull();
    for (const label of [0, -1, 2, 1.5, NaN]) expect(correctEvaluationLabel(samples, 'a', label, 2)).toBeNull();
  });
});
