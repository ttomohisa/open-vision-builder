import { describe, expect, it } from 'vitest';
import { DFINE_FROZEN_NAMES, DFINE_TRAINABLE_NAMES } from '../src/ml/detection/head';
import { initialAdamState, proposeAdamW } from './fixtures/detector-adamw';

const trainable = DFINE_TRAINABLE_NAMES[0];
function tensors(values: number[], frozen = false) {
  const names = frozen ? [...DFINE_TRAINABLE_NAMES, ...DFINE_FROZEN_NAMES] : DFINE_TRAINABLE_NAMES;
  return Object.fromEntries(names.map(name => [name, { data: new Float32Array(values), shape: [values.length] }]));
}

describe('developer-only AdamW with zero weight decay', () => {
  it('bias corrects from the first accepted update and leaves controls, LQE and zero gradients alone', () => {
    const weights = tensors([0, 1, 0], true), gradient = tensors([1, 0, -1e-8]);
    const state = initialAdamState(weights);
    const first = proposeAdamW(weights, gradient, state);
    expect(first).toEqual(proposeAdamW(weights, gradient, state));
    expect(state.step).toBe(0);
    expect(state.expAvg[trainable].data[0]).toBe(0);
    expect(weights[trainable].data[0]).toBe(0);
    for (const name of DFINE_TRAINABLE_NAMES) {
      expect(first.weights[name].data[0]).toBeCloseTo(-0.0001, 10);
      expect(first.weights[name].data[1]).toBe(1);
      expect(first.weights[name].data[2]).toBeCloseTo(0.00005, 10);
    }
    for (const name of DFINE_FROZEN_NAMES) {
      expect(first.weights[name]).toEqual(weights[name]);
      expect(first.state.expAvg[name]).toBeUndefined();
    }
  });

  it('retains both moments when the gradient reverses', () => {
    const weights = tensors([0], true);
    const first = proposeAdamW(weights, tensors([1]), initialAdamState(weights));
    const second = proposeAdamW(first.weights, tensors([-1]), first.state);
    expect(first.state.step).toBe(1);
    expect(second.state.step).toBe(2);
    // m2=-.01, v2=.001999, mHat=-1/19, vHat=1.
    expect(second.state.expAvg[trainable].data[0]).toBeCloseTo(-0.01, 7);
    expect(second.state.expAvgSq[trainable].data[0]).toBeCloseTo(0.001999, 8);
    expect(second.weights[trainable].data[0]).toBeCloseTo(-0.0001 * 18 / 19, 10);
  });

  it('rejects invalid gradients and overflow before proposing an update', () => {
    const weights = tensors([0], true);
    for (const bad of [[1, 2], [NaN], [1e28]]) {
      expect(() => proposeAdamW(weights, tensors(bad), initialAdamState(weights))).toThrow();
    }
  });
});
