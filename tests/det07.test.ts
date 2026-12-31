import { describe, expect, it } from 'vitest';
import { det07Sgd, det07Weights, extraWeight, overlapOfSmaller } from '../src/ml/detection/det07';
import { buildDFineLossTargets } from '../src/ml/detection/loss-targets';
import { computeDFineHeadGradients, DFINE_TRAINABLE_NAMES as names, type DFineWeights } from '../src/ml/detection/head';
import fixture from './fixtures/detection-head-reference.json';

const shape = { queries: 300, classes: 1 };
const empty = { labels: new Int32Array(), boxes: new Float32Array() };
const box = (...v: number[]) => Float32Array.from(v);
const repeat = (values: number[], n: number) => new Float32Array(Array(n).fill(values).flat());
const row = [0.25, 0.5, 0.25, 0.25];
const other = [0.75, 0.5, 0.25, 0.25];

function prepare(truth: number[][], boxes: number[][] = [], logits: number[] = []) {
  const p = { logits: new Float32Array(300), boxes: repeat([0.5, 0.125, 0.25, 0.125], 300) };
  boxes.forEach((b, j) => p.boxes.set(b, j*4));
  p.logits.set(logits);
  const t = { labels: new Int32Array(truth.length), boxes: box(...truth.flat()) };
  const labels = buildDFineLossTargets(p, t, shape);
  return { ...det07Weights(p, t, truth.length ? 'complete' : 'empty', labels), p, t, labels };
}

describe('DET-07 detached K=1 weights (artificial inputs only)', () => {
  it('ramps only between the two fixed scores', () => {
    for (const p of [0.15 - 1e-7, 0.15, 0.15 + 1e-7, 0.30 - 1e-7, 0.30, 0.30 + 1e-7]) {
      const r = p <= 0.15 ? 0 : p >= 0.30 ? 1 : (p - 0.15)/0.15;
      expect(extraWeight(p, 0)).toBe(0.75 * r * p * (1-p));
    }
    expect(extraWeight(2/3, 0) * 2/3).toBeCloseTo(1/9, 14);
  });

  it('uses intersection over the smaller box, even beyond the image and on touching edges', () => {
    const truth = box(...row);
    expect(overlapOfSmaller(box(0.5, 0.5, 0.25, 0.25), truth)).toBe(0);
    expect(overlapOfSmaller(box(0.375, 0.5, 0.25, 0.25), truth)).toBe(0.5);
    expect(overlapOfSmaller(box(0.25, 0.5, 0.125, 0.125), truth)).toBe(1);
    expect(overlapOfSmaller(box(0.25, 0.5, 1, 1), truth)).toBe(1);
    expect(overlapOfSmaller(box(0, 0.5, 0.375, 0.25), truth)).toBe(0.25);
  });

  it('does not reweight a matched candidate with IoU zero', () => {
    const { labels, applied, base } = prepare([row]);
    const [q] = labels.matches.predictionIndices;
    expect(labels.targetScores[q]).toBe(0);
    expect(base[q]).toBe(0);
    expect(applied[q]).toBe(0);
    expect(applied.filter(v => v === 0.375)).toHaveLength(299);
  });

  it('protects the second target, containment and exactly half, retaining the base on unmatched duplicates', () => {
    const { applied, base, labels } = prepare([row, other], [
      row, other, [0.75, 0.5, 0.125, 0.125], [0.375, 0.5, 0.25, 0.25], [0.4375, 0.5, 0.25, 0.25],
    ]);
    expect([...labels.matches.predictionIndices]).toEqual([0, 1]);
    expect(labels.normalizer).toBe(2);
    expect([...base.slice(0, 6)]).toEqual([1, 1, 0.1875, 0.1875, 0.1875, 0.1875]);
    expect([...applied.slice(0, 6)]).toEqual([1, 1, 0.1875, 0.1875, 0.28125, 0.375]);
  });

  it('treats all 300 empty candidates independently, preserving even tiny original weights', () => {
    const { applied, base, labels, p, t } = prepare([], [], [-100, -3, -1, 0, 100]);
    expect(labels.normalizer).toBe(1);
    expect(applied.slice(0, 2)).toEqual(base.slice(0, 2));
    expect(applied[2]).toBeGreaterThan(base[2]);
    expect(applied[3]).toBe(0.375);
    expect(applied[4]).toBe(0.75);
    expect(applied[299]).toBe(0.375);
    expect(() => det07Weights(p, t, 'unreviewed', labels)).toThrow();
    expect(() => det07Weights(p, t, 'complete', labels)).toThrow();
    expect(() => prepare([row, other, row])).toThrow();
    expect(() => prepare([], [[0, 0, 0, 1]])).toThrow();
    expect(() => prepare([], [], [NaN])).toThrow();
  });

  it('updates both groups with separate FP32 multiply and subtract', () => {
    const v = box(1.234567, -1e-4, 9e-8, 0);
    const g = box(-0.024, 1.5, -0.00001, 1e4);
    for (const rate of [0.01, 0.0001]) {
      const increments = box(...g.map(x => x * box(rate)[0]));
      expect(det07Sgd(v, g, rate)).toEqual(v.map((x, i) => x - increments[i]));
    }
    expect(() => det07Sgd(v, box(NaN, 0, 0, 0), 0.01)).toThrow();
  });

  it('changes actual WASM weight gradients and the LQE path, with detached coefficients', async () => {
    // Tile a tiny arithmetic fixture. No source weights or experiment image are read.
    const config = { ...fixture.config, ...shape, projection: box(...fixture.config.projection) };
    const x = {
      classInput: repeat(fixture.features.classInput.data, 75), bboxInput: repeat(fixture.features.bboxInput.data, 75),
      residualCorners: repeat(fixture.features.residualCorners.data, 75), references: repeat(fixture.features.references.data, 75),
    };
    const w: DFineWeights = Object.fromEntries(Object.entries(fixture.weights)
      .map(([key, v]) => [key, { data: Float32Array.from(v.data), shape: v.shape }]));
    w[names[6]] = { shape: [1, 3], data: new Float32Array(3) };
    w[names[7]] = { shape: [1], data: box(0) };
    const standard = await computeDFineHeadGradients(x, empty, w, config);
    const changed = await computeDFineHeadGradients(x, empty, w, config, { det07: { review: 'empty' } });
    expect(standard.det07).toBeUndefined();
    expect(changed.prediction).toEqual(standard.prediction);
    expect(changed.losses.vfl).toBeGreaterThan(standard.losses.vfl);
    expect(changed.losses.l1).toBe(0);
    expect(changed.losses.giou).toBe(0);
    const expected = changed.prediction.logits.reduce((sum, z, i) => sum + changed.det07!.applied[i]/(1+Math.exp(-z)), 0);
    expect(changed.gradients[names[7]].data[0]).toBeCloseTo(expected, 3);
    for (const key of [names[4], names[6]]) {
      expect(changed.gradients[key].data).not.toEqual(standard.gradients[key].data);
    }
    await expect(computeDFineHeadGradients(x, empty, w, config, { det07: { review: 'unreviewed' } })).rejects.toThrow();
  });
});
