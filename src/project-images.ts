import { checkEncodedDimensions } from './ml/decode';

export const MAX_IMAGES = 64;
export const MAX_FILE_BYTES = 20 * 1024 * 1024;
export const MAX_IMAGE_PIXELS = 16_000_000;
export const IMAGE_TYPES: ReadonlySet<string> = new Set(['image/png', 'image/jpeg', 'image/webp']);

export const MAX_PROJECT_BYTES = 512 * 1024 * 1024;
export const MAX_MANIFEST_BYTES = 64 * 1024;
// The v1 writer reserves room for the manifest and ZIP headers. Existing
// drafts and archives still use their original 512 MiB read limits.
const MAX_ZIP_IMAGE_BYTES = MAX_PROJECT_BYTES - MAX_MANIFEST_BYTES - 16 * 1024;
type SizedFile = Pick<Blob, 'size'>;

export function fitsProjectZip(samples: readonly { file: SizedFile }[], additions: readonly SizedFile[] = []): boolean {
  const existing = samples.reduce((sum, sample) => sum + sample.file.size, 0);
  return additions.reduce((sum, file) => sum + file.size, existing) <= MAX_ZIP_IMAGE_BYTES;
}

export function validateImageName(name: unknown): name is string {
  return typeof name === 'string' && name.length > 0 && name.length <= 255
    && !/[\x00-\x1f\x7f]/.test(name);
}

// Check the entire batch's metadata before reading or decoding any file.
export async function validateImageSelection(samples: readonly { file: Blob }[], files: readonly File[], signal?: AbortSignal) {
  if (samples.length + files.length > MAX_IMAGES) throw new Error('画像は合計64枚までです。追加する枚数を減らしてください。');
  for (const file of files) {
    if (!validateImageName(file.name)) throw new Error('ファイル名は制御文字を含まない1〜255文字にしてください。');
    if (!IMAGE_TYPES.has(file.type)) throw new Error(`「${file.name}」は対応していない形式です。PNG・JPEG・WebPを選んでください。`);
    if (!file.size) throw new Error(`「${file.name}」は空です。別のファイルを選んでください。`);
    if (file.size > MAX_FILE_BYTES) throw new Error(`「${file.name}」は20MiBを超えています。画像を小さくしてください。`);
  }
  if (!fitsProjectZip(samples, files)) {
    throw new Error('画像の合計がプロジェクトZIPの上限（管理情報を含めて512MiB）を超えます。追加する枚数を減らすか、画像を小さくしてください。');
  }
  const dimensions = [];
  for (const file of files) {
    signal?.throwIfAborted();
    // Check the training decoder's size fields before allocating decoded pixels.
    // PNG dimensions end at byte 24. JPEG and WebP use variable-length segments.
    const encoded = file.type === 'image/png' ? file.slice(0, 24) : file;
    const unreadable = () => { throw new Error(`「${file.name}」を画像として読み込めませんでした。別のファイルを選んでください。`); };
    const data = await encoded.arrayBuffer().catch(unreadable);
    try { checkEncodedDimensions(new Uint8Array(data), file.type); }
    catch (caught) {
      throw new Error(`「${file.name}」を読み込めませんでした。${caught instanceof Error ? caught.message : ''}`);
    }
    signal?.throwIfAborted();
    const bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' }).catch(unreadable);
    const { width, height } = bitmap;
    bitmap.close();
    if (width * height > MAX_IMAGE_PIXELS) throw new Error(`「${file.name}」は16メガピクセルを超えています。画像を縮小してください。`);
    dimensions.push({ width, height });
  }
  return dimensions;
}
