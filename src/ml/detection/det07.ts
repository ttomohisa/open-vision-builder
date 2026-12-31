import type { Review } from '../../annotations/rectangles';
import type { DFineLossTargets } from './loss-targets';
import type { DetectionTargets, MatchPrediction } from './matching';

const clip = (v: number) => Math.min(1, Math.max(0, v));

/** FP64 from the path's FP32 coordinates. No image clipping or IoU substitution. */
export function overlapOfSmaller(b: Float32Array, t: Float32Array) {
  const width = Math.max(0, Math.min(b[0] + b[2]/2, t[0] + t[2]/2)
    - Math.max(b[0] - b[2]/2, t[0] - t[2]/2));
  const height = Math.max(0, Math.min(b[1] + b[3]/2, t[1] + t[3]/2)
    - Math.max(b[1] - b[3]/2, t[1] - t[3]/2));
  return clip(width * height / Math.min(b[2] * b[3], t[2] * t[3]));
}

export function extraWeight(p: number, u: number) {
  const r = clip((p - 0.15) / 0.15);
  const a = clip(1 - 2*u);
  return 0.75 * r * a * p * (1 - p);
}

/** Called after validation and matching, before constructing any autodiff inputs.
 * The old FP32 weights are retained for audit. Never infer membership from y. */
export function det07Weights(
  prediction: MatchPrediction, targets: DetectionTargets, review: Review, base: DFineLossTargets,
) {
  const count = targets.labels.length;
  const { predictionIndices } = base.matches;
  if ((review !== 'empty' && review !== 'complete') || (review === 'empty') !== (count === 0)
    || count > 2 || predictionIndices.length !== count || prediction.logits.length !== 300
    || base.vflWeights.length !== 300) throw Error('Invalid DET-07 assignment or review');
  const applied = base.vflWeights.slice();
  for (let q = 0; q < applied.length; ++q) {
    if (predictionIndices.includes(q)) continue;
    const z = prediction.logits[q];
    const e = Math.exp(z >= 0 ? -z : z);
    const p = z >= 0 ? 1 / (1 + e) : e / (1 + e);
    if (p <= 0.15) continue;
    const b = prediction.boxes.subarray(q*4, q*4+4);
    let u = 0;
    for (let j = 0; j < count; ++j) {
      u = Math.max(u, overlapOfSmaller(b, targets.boxes.subarray(j*4, j*4+4)));
    }
    const delta = extraWeight(p, u);
    if (delta !== 0) applied[q] = base.vflWeights[q] + delta;
  }
  if (!applied.every(Number.isFinite)) throw Error('Invalid DET-07 weight');
  return { base: base.vflWeights, applied };
}

/** FP32 multiply then subtract, with no fused update or optimizer state. */
export function det07Sgd(values: Float32Array, gradient: Float32Array, rate: number) {
  if (values.length !== gradient.length || (rate !== 0.01 && rate !== 0.0001)) throw Error('Invalid DET-07 SGD');
  const alpha = Math.fround(rate);
  const next = values.map((v, i) => v - Math.fround(alpha * gradient[i]));
  if (!next.every(Number.isFinite)) throw Error('Non-finite DET-07 SGD');
  return next;
}
