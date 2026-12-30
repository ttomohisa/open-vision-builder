import type { Tensor } from 'onnxruntime-web/wasm';
import type { Review } from '../../annotations/rectangles';
import { buildDFineLossTargets } from './loss';
import type { DetectionTargets } from './matching';

export const CUSTOM_QUERIES = 300;

// Neither the review decision nor the encoder's column order can be inferred from the arrays.
export interface EncodedImage {
  classIds: readonly string[];
  review: Review;
  targets: DetectionTargets;
}

export interface CustomPrediction {
  classIds: readonly string[];
  outputs: Record<string, Tensor>;
}

export function checkCustomClassCount(count: number) {
  if (count !== 1 && count !== 2) throw new Error('Expected one or two custom classes.');
}

/** Check the raw, batched K-class outputs before flattening them for the existing matcher. */
export function receiveCustomTargets(encoded: EncodedImage, prediction: CustomPrediction) {
  const { review, targets } = encoded;
  const { classIds, outputs } = prediction;
  const classes = classIds.length;
  checkCustomClassCount(classes);
  if (!Array.isArray(classIds) || !Array.isArray(encoded.classIds) || encoded.classIds.length !== classes
    || new Set(classIds).size !== classes || Array.from(classIds).some((id, i) =>
      typeof id !== 'string' || !id.trim() || id !== encoded.classIds[i])) {
    throw new Error('Unexpected class ID or order.');
  }
  if ((review !== 'complete' && review !== 'empty') || (review === 'empty') !== (targets.labels.length === 0)) {
    throw new Error('Inconsistent review.');
  }
  if (targets.labels.length > CUSTOM_QUERIES) throw new Error('Too many targets.');

  if (Object.keys(outputs).length !== 2) throw new Error('Unexpected outputs.');
  function read(name: 'logits' | 'boxes', width: number) {
    const tensor = outputs[name];
    if (!Object.hasOwn(outputs, name) || tensor?.type !== 'float32' || !(tensor.data instanceof Float32Array)
      || tensor.dims.length !== 3 || tensor.dims[0] !== 1 || tensor.dims[1] !== CUSTOM_QUERIES || tensor.dims[2] !== width) {
      throw new Error('Invalid output ' + name);
    }
    return tensor.data;
  }

  // The matcher validates buffer lengths, label ranges, finite values and box geometry, even for empty images.
  return buildDFineLossTargets({ logits: read('logits', classes), boxes: read('boxes', 4) },
    targets, { queries: CUSTOM_QUERIES, classes });
}
