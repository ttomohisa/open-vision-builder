import { describe, expect, it } from 'vitest';
import { confusionMatrix } from '../src/results/confusion-matrix';

describe('evaluation confusion matrix', () => {
  it('counts each image once in its actual row and predicted column, in label order', () => {
    const predictions = [
      { actual: 2, predicted: 0 }, { actual: 0, predicted: 2 },
      { actual: 2, predicted: 0 }, { actual: 1, predicted: 1 },
      { actual: 2, predicted: 2 }, { actual: 2, predicted: 0 },
    ];
    expect(confusionMatrix(3, predictions)).toEqual([[0, 0, 1], [0, 1, 0], [3, 0, 1]]);
  });

  it('keeps empty classes and never carries counts across runs', () => {
    const first = confusionMatrix(8, [{ actual: 7, predicted: 7 }]);
    expect(first).toHaveLength(8);
    expect(first[7]).toEqual([0, 0, 0, 0, 0, 0, 0, 1]);
    expect(first.flat().reduce((sum, count) => sum + count)).toBe(1);
    expect(confusionMatrix(8, []).flat()).toEqual(Array(64).fill(0));
  });
});
