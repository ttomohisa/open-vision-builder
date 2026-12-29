// Developer harness only, fixed by detector-head-adamw-plan.json. Weight decay is zero.
import { DFINE_TRAINABLE_NAMES, type DFineWeights } from '../../src/ml/detection/head';

export type AdamState = { step: number; expAvg: DFineWeights; expAvgSq: DFineWeights };

export function initialAdamState(weights: DFineWeights): AdamState {
  function zeros() {
    return Object.fromEntries(DFINE_TRAINABLE_NAMES.map(name => {
      const { shape, data } = weights[name];
      return [name, { shape: [...shape], data: new Float32Array(data.length) }];
    }));
  }
  return { step: 0, expAvg: zeros(), expAvgSq: zeros() };
}

// A control proposes an update from the same state as training. Only acceptUpdate
// installs the returned weights and moments. Fixed LQE tensors are never written.
export function proposeAdamW(weights: DFineWeights, gradients: DFineWeights, current: AdamState) {
  const state = initialAdamState(weights), next = { ...weights };
  state.step = current.step + 1;
  const beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8, learningRate = 1e-4;
  const stepSize = learningRate / (1 - beta1 ** state.step);
  const denominatorScale = Math.sqrt(1 - beta2 ** state.step);
  for (const name of DFINE_TRAINABLE_NAMES) {
    const weight = weights[name], grad = gradients[name];
    const m = current.expAvg[name], v = current.expAvgSq[name];
    if (![grad, m, v].every(tensor => tensor?.data.length === weight.data.length &&
        JSON.stringify(tensor.shape) === JSON.stringify(weight.shape))) throw new Error(`AdamW shape mismatch: ${name}`);
    const first = state.expAvg[name].data, second = state.expAvgSq[name].data;
    const data = new Float32Array(weight.data.length);
    for (let i = 0; i < data.length; i++) {
      const g = grad.data[i];
      first[i] = beta1 * m.data[i] + (1 - beta1) * g;
      second[i] = beta2 * v.data[i] + (1 - beta2) * g * g;
      data[i] = weight.data[i] - stepSize * first[i] / (Math.sqrt(second[i]) / denominatorScale + epsilon);
      if (!Number.isFinite(data[i]) || !Number.isFinite(second[i])) throw new Error(`Nonfinite AdamW update: ${name}`);
    }
    next[name] = { shape: [...weight.shape], data };
  }
  return { weights: next, state };
}
