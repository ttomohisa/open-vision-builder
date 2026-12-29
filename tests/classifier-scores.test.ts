import { describe, expect, it } from 'vitest';
import { classify } from '../src/results/scores';

describe('single-image classification', () => {
  it('keeps label order and applies stable softmax even for large logits', () => {
    const { scores, predicted } = classify(new Float32Array([999, 1000, 998]), 3);
    expect(predicted).toBe(1);
    expect(scores[0]).toBeCloseTo(0.24472847);
    expect(scores[1]).toBeCloseTo(0.66524096);
    expect(scores[2]).toBeCloseTo(0.09003057);
    expect(scores.reduce((a, b) => a + b)).toBeCloseTo(1);
  });

  it('selects the first tied class like the evaluation worker', () => {
    const { scores, predicted } = classify(new Float32Array(8).fill(-1000), 8);
    expect(scores).toEqual(Array(8).fill(1 / 8));
    expect(predicted).toBe(0);
  });

  it('rejects non-finite scores and a mismatched class count', () => {
    for (const values of [[0], [1, 2, 3], [0, Infinity], [NaN, 1], [0, -Infinity]]) {
      expect(() => classify(new Float32Array(values), 2)).toThrow();
    }
  });
});
