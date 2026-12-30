import {
  boxOverlap, hungarianMatch,
  type DetectionTargets, type MatchedIndices, type MatchPrediction, type MatchShape,
} from './matching';

export interface DFineLossTargets {
  targetScores: Float32Array;
  vflWeights: Float32Array;
  matchedBoxes: Float32Array;
  matches: MatchedIndices;
  normalizer: number;
}

/**
 * Final-output recipe adapted from native D-FINE criterion at 956d1709314c2c6a4df6f34de232054578a7449f.
 * Matching, IoU target scores and probability-dependent VFL weights are snapshots
 * outside autodiff. This explicitly preserves the native detach operations.
 * Auxiliary, denoising, FGL and DDF losses are outside this bounded recipe.
 */
export function buildDFineLossTargets(
  prediction: MatchPrediction, targets: DetectionTargets, shape: MatchShape,
): DFineLossTargets {
  const matches = hungarianMatch(prediction, targets, shape);
  const targetScores = new Float32Array(shape.queries * shape.classes);
  const vflWeights = new Float32Array(shape.queries * shape.classes);
  for (let i = 0; i < prediction.logits.length; i++) {
    const score = 1 / (1 + Math.exp(-prediction.logits[i]));
    vflWeights[i] = 0.75 * score ** 2;
  }
  const matchedBoxes = new Float32Array(matches.predictionIndices.length * 4);
  for (let i = 0; i < matches.predictionIndices.length; i++) {
    const query = matches.predictionIndices[i]; const target = matches.targetIndices[i];
    const targetBox = targets.boxes.subarray(target * 4, target * 4 + 4);
    const iou = boxOverlap(prediction.boxes.subarray(query * 4, query * 4 + 4), targetBox).iou;
    const index = query * shape.classes + targets.labels[target];
    targetScores[index] = iou;
    vflWeights[index] = iou;
    matchedBoxes.set(targetBox, i * 4);
  }
  return { targetScores, vflWeights, matchedBoxes, matches, normalizer: Math.max(targets.labels.length, 1) };
}
