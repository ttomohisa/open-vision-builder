import { validateDetectionTargets, type DetectionTargets } from '../ml/detection/matching';

export interface Point { x: number; y: number }
export interface Bounds { x0: number; y0: number; x1: number; y1: number }
export interface Rectangle extends Bounds { id: string; classId: string }
export type Review = 'unreviewed' | 'complete' | 'empty';
export interface Annotation { review: Review; boxes: readonly Rectangle[] }
export type Corner = 'nw' | 'ne' | 'sw' | 'se';

// The measured content of the oriented image, in CSS pixels, excluding gutters.
type Display = Pick<DOMRectReadOnly, 'left' | 'top' | 'width' | 'height'>;

function checkTransform(point: Point, display: Display) {
  if (![point.x, point.y, display.left, display.top, display.width, display.height].every(Number.isFinite)
    || display.width <= 0 || display.height <= 0) throw new Error('画像の表示位置やサイズが不正です。');
}

const clamp = (value: number, min = 0, max = 1) => Math.max(min, Math.min(max, value));
const normalized = (value: number) => Number.isFinite(value) && value >= 0 && value <= 1;

/** Ignore starts in the gutters. An ongoing pointer gesture may finish at the edge. */
export function displayToImage(point: Point, display: Display, clampOutside = false): Point | null {
  checkTransform(point, display);
  const x = (point.x - display.left) / display.width;
  const y = (point.y - display.top) / display.height;
  if (!clampOutside && !(normalized(x) && normalized(y))) return null;
  return { x: clamp(x), y: clamp(y) };
}

export function imageToDisplay(point: Point, display: Display): Point {
  checkTransform(point, display);
  if (!normalized(point.x) || !normalized(point.y)) throw new Error('座標が画像の範囲外です。');
  return { x: display.left + point.x * display.width, y: display.top + point.y * display.height };
}

export function validBounds({ x0, y0, x1, y1 }: Bounds): boolean {
  return [x0, y0, x1, y1].every(normalized) && x0 < x1 && y0 < y1;
}

export function fromCorners(a: Point, b: Point): Bounds | null {
  // Check before Math.min / Math.max can coerce strings into coordinates.
  if (![a.x, a.y, b.x, b.y].every(normalized)) return null;
  const bounds = {
    x0: Math.min(a.x, b.x), y0: Math.min(a.y, b.y),
    x1: Math.max(a.x, b.x), y1: Math.max(a.y, b.y),
  };
  return validBounds(bounds) ? bounds : null;
}

export function resizeBounds(box: Bounds, corner: Corner, point: Point): Bounds | null {
  return fromCorners(point, {
    x: corner.endsWith('w') ? box.x1 : box.x0,
    y: corner.startsWith('n') ? box.y1 : box.y0,
  });
}

export function moveBounds(box: Bounds, dx: number, dy: number): Bounds {
  if (!validBounds(box) || !Number.isFinite(dx) || !Number.isFinite(dy)) throw new Error('移動先の座標が不正です。');
  dx = clamp(dx, -box.x0, 1 - box.x1);
  dy = clamp(dy, -box.y0, 1 - box.y1);
  return { x0: box.x0 + dx, x1: box.x1 + dx, y0: box.y0 + dy, y1: box.y1 + dy };
}

// Same upper bound as the current detection head. A smaller query budget must
// be supplied explicitly by the caller, never handled by truncating targets.
export const MAX_BOXES = 300;
const validId = (id: string) => typeof id === 'string' && id.trim().length > 0;

/** Construct once per class schema, using stable IDs in the intended output order. */
export function createTargetEncoder(classIds: readonly string[], queries = MAX_BOXES) {
  if (!Array.isArray(classIds) || !classIds.length || new Set(classIds).size !== classIds.length
    || !Array.from(classIds).every(validId)) throw new Error('クラスIDが空か重複しています。');
  if (!Number.isInteger(queries) || queries < 1 || queries > MAX_BOXES) throw new Error('枠数の上限が不正です。');
  const order = Object.freeze([...classIds]);
  const index = new Map(order.map((id, i) => [id, i]));

  function toDetectionTargets({ review, boxes }: Annotation): DetectionTargets {
    if (review !== 'complete' && review !== 'empty') throw new Error('未確認の画像は正解に使えません。');
    if (!Array.isArray(boxes) || (review === 'empty') !== (boxes.length === 0)) {
      throw new Error('確認状態と枠の数が一致しません。');
    }
    if (boxes.length > queries) throw new Error(`1枚の枠数が上限（${queries}個）を超えています。`);
    const ids = new Set<string>();
    const targets = { labels: new Int32Array(boxes.length), boxes: new Float32Array(4 * boxes.length) };
    for (const [i, box] of boxes.entries()) {
      if (!box || !validId(box.id) || ids.has(box.id)) throw new Error('枠IDが空か重複しています。');
      ids.add(box.id);
      const label = index.get(box.classId);
      if (label === undefined) throw new Error('未登録のクラスIDがあります。');
      if (!validBounds(box)) throw new Error('枠の座標か面積が不正です。');
      const { x0, y0, x1, y1 } = box;
      targets.labels[i] = label;
      targets.boxes.set([(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0], 4 * i);
    }
    // Validate after rounding to FP32 as well (a tiny extent could become zero).
    validateDetectionTargets(targets, order.length);
    return targets;
  }
  return { classIds: order, toDetectionTargets };
}
