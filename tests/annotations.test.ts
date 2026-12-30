import { describe, expect, it } from 'vitest';
import {
  createTargetEncoder, displayToImage, fromCorners, imageToDisplay, MAX_BOXES, moveBounds,
  resizeBounds, type Annotation, type Rectangle,
} from '../src/annotations/rectangles';

const box: Rectangle = { id: 'left', classId: 'fruit', x0: 0.125, y0: 0.25, x1: 0.625, y1: 0.75 };
const second = { ...box, id: 'right', x0: 0.5, x1: 1 };
const complete = (...boxes: Rectangle[]): Annotation => ({ review: 'complete', boxes });

describe('orientation-corrected image coordinates', () => {
  it('round trips portrait, landscape, zoom, scroll and fractional CSS sizes', () => {
    for (const [width, height] of [[240, 960], [900, 200], [333.25, 275.5]]) {
      for (const zoom of [0.5, 1, 2.5]) {
        const display = { left: -31.125, top: 70.25, width: width * zoom, height: height * zoom };
        for (const point of [{ x: 0, y: 0 }, { x: 1, y: 1 }, { x: 0.137, y: 0.72 }]) {
          const result = displayToImage(imageToDisplay(point, display), display);
          expect(result?.x).toBeCloseTo(point.x, 12);
          expect(result?.y).toBeCloseTo(point.y, 12);
        }
      }
    }
  });

  it('ignores letterboxing on start and clamps only an ongoing drag', () => {
    const area = { left: 30, top: 60, width: 400, height: 200 };
    const outside = { x: 24, y: 360 };
    expect(displayToImage(outside, area)).toBeNull();
    expect(displayToImage(outside, area, true)).toEqual({ x: 0, y: 1 });
    for (const invalid of [0, -1, NaN, Infinity]) {
      expect(() => displayToImage(outside, { ...area, width: invalid })).toThrow();
      expect(() => imageToDisplay({ x: 0, y: 1 }, { ...area, height: invalid })).toThrow();
    }
    expect(() => displayToImage({ x: NaN, y: 1 }, area, true)).toThrow();
    expect(() => imageToDisplay({ x: 1.1, y: 1 }, area)).toThrow();
  });

  it('normalizes a reverse drag and rejects invalid or flat rectangles', () => {
    const first = { x: 1, y: 1 };
    expect(fromCorners(first, { x: 0, y: 0 })).toEqual({ x0: 0, y0: 0, x1: 1, y1: 1 });
    for (const x of [1, -0.01, 1.01, Infinity, NaN, '0' as unknown as number]) {
      expect(fromCorners(first, { x, y: 0 })).toBeNull();
    }
    expect(fromCorners(first, { x: 0.5, y: 1 })).toBeNull();
  });

  it('moves without shrinking, and resizes relative to each opposite corner', () => {
    expect(moveBounds(box, -4, 3)).toEqual({ x0: 0, y0: 0.5, x1: 0.5, y1: 1 });
    expect(moveBounds(box, 4, -3)).toEqual({ x0: 0.5, y0: 0, x1: 1, y1: 0.5 });
    expect(() => moveBounds(box, Infinity, 0)).toThrow();
    for (const corner of ['nw', 'ne', 'sw', 'se'] as const) {
      const west = corner.endsWith('w');
      const north = corner.startsWith('n');
      const resized = resizeBounds(box, corner, { x: west ? 0 : 1, y: north ? 0 : 1 });
      expect(resized).toEqual({
        x0: west ? 0 : box.x0, y0: north ? 0 : box.y0,
        x1: west ? box.x1 : 1, y1: north ? box.y1 : 1,
      });
    }
    expect(resizeBounds(box, 'nw', { x: box.x1, y: 0 })).toBeNull();
  });
});

describe('confirmed rectangles → DetectionTargets', () => {
  const { toDetectionTargets } = createTargetEncoder(['fruit']);
  it('encodes multiple instances of one class, including overlap and edges', () => {
    const input = complete(box, second);
    const targets = toDetectionTargets(input);
    expect(targets.labels).toEqual(new Int32Array([0, 0]));
    expect(targets.boxes).toEqual(new Float32Array([0.375, 0.5, 0.5, 0.5, 0.75, 0.5, 0.5, 0.5]));
    targets.boxes.fill(0);
    expect(toDetectionTargets(input).boxes[0]).toBe(0.375);
  });

  it('distinguishes an explicit negative from unfinished work and contradictory states', () => {
    expect(toDetectionTargets({ review: 'empty', boxes: [] })).toEqual({
      labels: new Int32Array(), boxes: new Float32Array(),
    });
    for (const boxes of [[], [box]]) {
      expect(() => toDetectionTargets({ review: 'unreviewed', boxes })).toThrow(/未確認/);
      expect(() => toDetectionTargets({ review: 'other', boxes } as unknown as Annotation)).toThrow();
    }
    expect(() => toDetectionTargets(complete())).toThrow(/確認状態/);
    expect(() => toDetectionTargets({ review: 'empty', boxes: [box] })).toThrow(/確認状態/);
  });

  it('pins two class IDs per encoder, independent of caller mutations and display names', () => {
    const order = ['fruit', 'leaf'];
    const frozen = createTargetEncoder(order);
    order.reverse();
    const input = complete(box, { ...second, classId: 'leaf' });
    expect(frozen.classIds).toEqual(['fruit', 'leaf']);
    expect(Object.isFrozen(frozen.classIds)).toBe(true);
    expect(frozen.toDetectionTargets(input).labels).toEqual(new Int32Array([0, 1]));
    expect(createTargetEncoder(order).toDetectionTargets(input).labels).toEqual(new Int32Array([1, 0]));
    expect(() => toDetectionTargets(input)).toThrow(/クラスID/);
  });

  it('rejects malformed IDs, unknown assignments and invalid normalized or FP32 boxes', () => {
    for (const order of [[], [''], [' '], ['a', 'a'], Array<string>(1)]) {
      expect(() => createTargetEncoder(order)).toThrow();
    }
    expect(() => toDetectionTargets(complete(box, box))).toThrow(/枠ID/);
    for (const change of [
      { id: ' ' }, { classId: '' }, { classId: 'unknown' }, { x0: -1e-8 }, { y1: 1.00000001 },
      { y1: NaN }, { x1: Infinity }, { x0: box.x1 }, { x1: 0 }, { y1: 0.1 },
      { x0: 0, x1: Number.MIN_VALUE }, { y0: '0' },
    ]) {
      expect(() => toDetectionTargets(complete({ ...box, ...change } as Rectangle))).toThrow();
    }
  });

  it('refuses to discard overflow even when a caller uses fewer queries', () => {
    const boxes = Array.from({ length: MAX_BOXES }, (_, i) => ({ ...box, id: String(i) }));
    expect(toDetectionTargets(complete(...boxes)).labels.length).toBe(MAX_BOXES);
    expect(() => toDetectionTargets(complete(...boxes, box))).toThrow(/上限/);
    expect(() => createTargetEncoder(['fruit'], 1).toDetectionTargets(complete(box, second))).toThrow(/上限/);
    for (const limit of [0, -1, 1.2, NaN, Infinity, MAX_BOXES + 1]) {
      expect(() => createTargetEncoder(['fruit'], limit)).toThrow(/上限/);
    }
  });
});
