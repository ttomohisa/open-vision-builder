import { MAX_IMAGE_PIXELS, MAX_IMAGES, validateImageSelection } from '../project-images';
import { categoryName, MAX_CLASSES, type Category, type Project } from './editor';
import { createTargetEncoder, MAX_BOXES, validBounds, type Annotation } from './rectangles';

const KIND = 'open-vision-rectangle-annotations';
export const MAX_ANNOTATION_BYTES = 8 * 1024 * 1024;
const hashPattern = /^[a-f0-9]{64}$/;

interface Entry extends Annotation {
  id: string;
  sha256: string;
  width: number;
  height: number;
}

interface Manifest {
  kind: typeof KIND;
  schemaVersion: 1;
  classes: readonly Category[];
  images: readonly Entry[];
}

async function sha256(blob: Blob) {
  const hash = await crypto.subtle.digest('SHA-256', await blob.arrayBuffer());
  return Array.from(new Uint8Array(hash), byte => byte.toString(16).padStart(2, '0')).join('');
}

function fields(value: unknown, keys: string[]): asserts value is Record<string, unknown> {
  if (!value || typeof value !== 'object' || Array.isArray(value)
    || Object.keys(value).length !== keys.length || !keys.every(key => Object.hasOwn(value, key))) {
    throw new Error('注釈JSONの項目が不足しているか、未対応の項目があります。');
  }
}

function uniqueId(id: unknown, ids: Set<string>) {
  if (typeof id !== 'string' || !/^[\w-]{1,64}$/.test(id) || ids.has(id)) {
    throw new Error('注釈のIDが不正か重複しています。');
  }
  ids.add(id);
}

// Validate the same schema on both paths. Unreviewed work can contain real boxes.
function validate(data: unknown): asserts data is Manifest {
  fields(data, ['kind', 'schemaVersion', 'classes', 'images']);
  if (data.kind !== KIND || data.schemaVersion !== 1) throw new Error('注釈JSONの形式または版に対応していません。');
  if (!Array.isArray(data.classes) || data.classes.length > MAX_CLASSES) {
    throw new Error(`クラスは${MAX_CLASSES}件までです。`);
  }
  if (!Array.isArray(data.images) || data.images.length > MAX_IMAGES) throw new Error(`画像は${MAX_IMAGES}枚までです。`);
  if (!data.classes.length && !data.images.length) throw new Error('クラスも画像もありません。');

  const classIds = new Set<string>();
  const names = new Set<string>();
  for (const category of data.classes) {
    fields(category, ['id', 'name']);
    uniqueId(category.id, classIds);
    const { name } = category;
    if (typeof name !== 'string' || name !== categoryName(name) || names.has(name)) {
      throw new Error('クラス名が不正か重複しています。');
    }
    names.add(name);
  }

  const encoder = classIds.size ? createTargetEncoder([...classIds]) : null;
  const imageIds = new Set<string>();
  const hashes = new Set<string>();
  const boxIds = new Set<string>();
  for (const image of data.images) {
    fields(image, ['id', 'sha256', 'width', 'height', 'review', 'boxes']);
    uniqueId(image.id, imageIds);
    const { sha256, width, height, review, boxes } = image;
    if (typeof sha256 !== 'string' || !hashPattern.test(sha256)) throw new Error('画像の照合情報が不正です。');
    if (hashes.has(sha256)) throw new Error('注釈JSONに同じ内容の画像が重複しています。');
    hashes.add(sha256);
    if (typeof width !== 'number' || typeof height !== 'number' || !Number.isInteger(width) || !Number.isInteger(height)
      || width < 1 || height < 1 || width * height > MAX_IMAGE_PIXELS) throw new Error('画像の寸法が不正です。');
    if (!Array.isArray(boxes) || boxes.length > MAX_BOXES) throw new Error(`枠は1枚に${MAX_BOXES}個までです。`);
    for (const box of boxes) {
      fields(box, ['id', 'classId', 'x0', 'y0', 'x1', 'y1']);
      uniqueId(box.id, boxIds);
      const { classId, x0, y0, x1, y1 } = box;
      if (typeof classId !== 'string' || !classIds.has(classId)) throw new Error('未登録のクラスの枠があります。');
      if (typeof x0 !== 'number' || typeof y0 !== 'number' || typeof x1 !== 'number' || typeof y1 !== 'number'
        || !validBounds({ x0, y0, x1, y1 })) throw new Error('枠の座標が不正です。');
    }
    if (review === 'unreviewed') continue;
    if (!encoder || (review !== 'complete' && review !== 'empty')) throw new Error('確認状態が不正です。');
    encoder.toDetectionTargets({ review, boxes });
  }
}

// Reject ambiguous originals before editing as well as on save and restore.
// Bound the whole selection before any decode. Hash only one file at a time.
export async function inspectOriginals(files: readonly File[], existing: Project['images'] = [], signal?: AbortSignal) {
  const sizes = await validateImageSelection(existing, files, signal);
  const hashes = new Set<string>();
  async function add(file: File) {
    signal?.throwIfAborted();
    const hash = await sha256(file);
    if (hashes.has(hash)) throw new Error('同じ内容の画像が重複しています。元画像を1枚ずつ選んでください。');
    hashes.add(hash);
    return hash;
  }
  for (const { file } of existing) {
    if (files.some(other => other.size === file.size)) await add(file);
  }
  const identities = [];
  for (const [i, file] of files.entries()) {
    identities.push({ ...sizes[i], sha256: await add(file) });
  }
  return identities;
}

function checksum(data: Manifest) {
  return sha256(new Blob([JSON.stringify(data)]));
}

/** Snapshot only allowed fields before any asynchronous I/O. Files never enter the JSON. */
export async function saveAnnotations(project: Project): Promise<Blob> {
  const classes = project.classes.map(({ id, name }) => ({ id, name }));
  const images = project.images.map(({ id, review, boxes }) => ({
    id, review, boxes: boxes.map(({ id, classId, x0, y0, x1, y1 }) => ({ id, classId, x0, y0, x1, y1 })),
  }));
  const identities = await inspectOriginals(project.images.map(image => image.file));
  const data: Manifest = {
    kind: KIND, schemaVersion: 1, classes,
    images: images.map((image, i) => ({ ...image, ...identities[i] })),
  };
  validate(data);
  const json = JSON.stringify({ ...data, contentSha256: await checksum(data) });
  const blob = new Blob([json], { type: 'application/json' });
  if (blob.size > MAX_ANNOTATION_BYTES) throw new Error('注釈JSONが上限の8 MiBを超えています。');
  return blob;
}

export async function readAnnotations(file: Blob) {
  if (file.size > MAX_ANNOTATION_BYTES) throw new Error('注釈JSONが上限の8 MiBを超えています。');
  let raw: unknown;
  try {
    raw = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(await file.arrayBuffer()));
  } catch {
    throw new Error('注釈JSONを読み込めません。保存したファイルを選び直してください。');
  }
  fields(raw, ['kind', 'schemaVersion', 'classes', 'images', 'contentSha256']);
  const { contentSha256, ...data } = raw;
  validate(data);
  if (contentSha256 !== await checksum(data)) throw new Error('注釈JSONが変更または破損しています。');

  // Keep validated records private until the entire original set matches.
  const { classes, images } = data;
  async function restore(selection: readonly File[], signal?: AbortSignal): Promise<Project> {
    if (selection.length !== images.length) throw new Error(`元画像が計${images.length}枚必要です。`);
    const files = [...selection];
    const identities = await inspectOriginals(files, [], signal);
    signal?.throwIfAborted();
    const byHash = new Map(identities.map((item, i) => [item.sha256, i]));
    return {
      classes: classes.map(item => ({ ...item })),
      images: images.map(({ id, sha256, width, height, review, boxes }, position) => {
        const index = byHash.get(sha256);
        if (index === undefined) throw new Error(`画像${position + 1}と一致する元画像がありません。保存時の画像を選んでください。`);
        if (identities[index].width !== width || identities[index].height !== height) {
          throw new Error(`画像${position + 1}の向き補正後の寸法が一致しません。`);
        }
        return { id, file: files[index], review, boxes: boxes.map(box => ({ ...box })), past: [], future: [] };
      }),
    };
  }
  // The development screen can regenerate its own samples. Only exact originals
  // qualify, and restore() still checks the complete selection, including these.
  async function matchingSamples(samples: readonly File[]) {
    const matches: File[] = [];
    const expected = new Set(images.map(image => image.sha256));
    for (const sample of samples) {
      if (expected.has(await sha256(sample))) matches.push(sample);
    }
    return matches;
  }
  return { imageCount: images.length, classCount: classes.length, restore, matchingSamples };
}
