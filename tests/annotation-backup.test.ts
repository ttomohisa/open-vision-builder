import { createHash } from 'node:crypto';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { MAX_ANNOTATION_BYTES, readAnnotations, saveAnnotations } from '../src/annotations/backup';
import { editBox, MAX_CLASSES, newImage, reviewImage, saveCategory, type Project } from '../src/annotations/editor';
import { MAX_BOXES } from '../src/annotations/rectangles';
import { MAX_FILE_BYTES } from '../src/project-images';

// Small synthetic PNG headers. Only the browser tests exercise real image decoding and EXIF.
function png(value: number, name = 'same.png') {
  const bytes = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13,
    73, 72, 68, 82, 0, 0, 0, 4, 0, 0, 0, 2, value);
  return new File([bytes], name, { type: 'image/png' });
}

const classes = [{ id: 'z', name: 'ナット' }, { id: 'a', name: 'ワッシャー' }];
const box = { id: 'first', classId: 'z', x0: 0, y0: 0.125, x1: 0.375, y1: 1 };
function example(): Project {
  const first = editBox(newImage(png(1)), box.id, box);
  const pair = editBox(first, 'second', { ...box, id: 'second', x0: 0.7, x1: 1 });
  const negative = reviewImage(newImage(png(2)), classes, 'empty');
  const unfinished = editBox(newImage(png(3)), 'third', { ...box, id: 'third', classId: 'a' });
  return { classes, images: [reviewImage(pair, classes, 'complete'), negative, unfinished] };
}

const bitmap = vi.fn(async () => ({ width: 4, height: 2, close: vi.fn() }));
beforeEach(() => vi.stubGlobal('createImageBitmap', bitmap));
afterEach(() => { vi.unstubAllGlobals(); bitmap.mockClear(); });

describe('portable rectangle annotations', () => {
  it('matches by original bytes, retains IDs, class order and drafts, and starts a fresh undo history', async () => {
    const source = example();
    const file = await saveAnnotations(source);
    const text = await file.text();
    const data = JSON.parse(text);
    expect(data).toMatchObject({ kind: 'open-vision-rectangle-annotations', schemaVersion: 1, classes });
    expect(text).not.toMatch(/same\.png|image\/png|past|future|lastModified|path|weights|base64/);
    expect(data.images[0]).toMatchObject({ width: 4, height: 2, sha256: expect.stringMatching(/^[a-f0-9]{64}$/) });
    expect(Object.keys(data.images[0]).sort()).toEqual(['boxes', 'height', 'id', 'review', 'sha256', 'width']);
    const backup = await readAnnotations(file);
    const files = [png(3), png(2), png(1, 'renamed.png')];
    const restored = await backup.restore(files);
    expect(restored.classes).toEqual(classes);
    for (const [i, item] of restored.images.entries()) {
      expect(item.file).toBe(files[2 - i]);
      expect(item).toMatchObject({ ...source.images[i], file: item.file, past: [], future: [] });
    }
    expect(source.images[0].past.length).toBe(2);
    expect(await (await saveAnnotations(restored)).text()).toBe(text);
    for (const result of bitmap.mock.results) expect((await result.value).close).toHaveBeenCalledOnce();
  });

  it('allows class-only and unlabelled work without inventing a review', async () => {
    const onlyClasses = await readAnnotations(await saveAnnotations({ classes, images: [] }));
    expect(await onlyClasses.restore([])).toEqual({ classes, images: [] });
    const image = newImage(png(1));
    const onlyImages = await readAnnotations(await saveAnnotations({ classes: [], images: [image] }));
    expect((await onlyImages.restore([image.file])).images[0]).toEqual(image);
    await expect(saveAnnotations({ classes: [], images: [] })).rejects.toThrow();
  });

  it('captures classes, files and work at the start of each operation', async () => {
    const item = editBox(newImage(png(1)), box.id, { ...box });
    const category = { ...classes[0] };
    const pending = saveAnnotations({ classes: [category], images: [item] });
    category.name = '変更後';
    item.boxes[0].x1 = 1;
    item.review = 'complete';
    item.file = png(2);
    const backup = await readAnnotations(await pending);
    const original = png(1);
    const selected = [original];
    const reading = backup.restore(selected);
    selected[0] = png(2);
    const result = await reading;
    expect(result.classes).toEqual([classes[0]]);
    expect(result.images[0].file).toBe(original);
    expect(result.images[0]).toMatchObject({ review: 'unreviewed', boxes: [box] });
  });

  it('refuses missing, extra, substituted or ambiguous originals and mismatched oriented dimensions', async () => {
    const backup = await readAnnotations(await saveAnnotations(example()));
    await expect(backup.restore([png(1), png(2)])).rejects.toThrow('3枚');
    await expect(backup.restore([png(1), png(2), png(3), png(4)])).rejects.toThrow('3枚');
    await expect(backup.restore([png(1), png(2), png(4)])).rejects.toThrow('一致');
    await expect(backup.restore([png(1), png(1, 'different.png'), png(3)])).rejects.toThrow('同じ');
    bitmap.mockResolvedValueOnce({ width: 2, height: 4, close: vi.fn() });
    await expect(backup.restore([png(1), png(2), png(3)])).rejects.toThrow('寸法');
    await expect(backup.restore([png(1), png(2), png(3)])).resolves.toMatchObject({ classes });
    await expect(saveAnnotations({ classes, images: [newImage(png(1)), newImage(png(1, 'other.png'))] }))
      .rejects.toThrow('同じ');
  });

  it('bounds file sizes before reading and rejects malformed UTF-8, JSON and unsupported versions', async () => {
    const large = new Blob([new Uint8Array(MAX_ANNOTATION_BYTES + 1)]);
    const read = vi.spyOn(large, 'arrayBuffer');
    await expect(readAnnotations(large)).rejects.toThrow('MiB');
    expect(read).not.toHaveBeenCalled();
    for (const malformed of ['{', 'null', '[]', '{}', Uint8Array.of(0xff, 0xfe)]) {
      await expect(readAnnotations(new Blob([malformed]))).rejects.toThrow();
    }
    const original = JSON.parse(await (await saveAnnotations(example())).text());
    const change = (fields: object) => readAnnotations(new Blob([JSON.stringify({ ...original, ...fields })]));
    await expect(change({ schemaVersion: 2 })).rejects.toThrow('版');
    await expect(change({ kind: 'open-vision-classification-project' })).rejects.toThrow();
    await expect(change({ extra: 'ignored?' })).rejects.toThrow();
    await expect(change({ classes: [...classes].reverse() })).rejects.toThrow('破損');
  });

  it('checks schema and references on import even when the edited document has a matching checksum', async () => {
    const original = JSON.parse(await (await saveAnnotations(example())).text());
    const [first, negative, draft] = original.images;
    const changes = [
      { classes: [{ id: 'a', name: 'ワッシャー' }] },
      { classes: [classes[0], { id: 'a', name: '印\n刷' }] },
      { images: [{ ...first, path: 'example' }] },
      { images: [{ ...first, sha256: 'bad' }] },
      { images: [{ ...first, width: 0 }] },
      { images: [first, { ...negative, sha256: first.sha256 }] },
      { images: [{ ...negative, review: 'complete' }] },
      { images: [{ ...negative, review: 'undecided' }] },
      { images: [{ ...draft, boxes: [{ ...draft.boxes[0], x0: '0' }] }] },
      { images: [first, { ...draft, boxes: [first.boxes[0]] }] },
      { images: [{ ...draft, boxes: Array(301).fill(box) }] },
      { images: Array(65).fill(first) },
    ];
    for (const change of changes) {
      const data = { ...original, ...change };
      delete data.contentSha256;
      const contentSha256 = createHash('sha256').update(JSON.stringify(data)).digest('hex');
      await expect(readAnnotations(new Blob([JSON.stringify({ ...data, contentSha256 })]))).rejects.toThrow();
    }
  });

  it('validates every image and box on save, even an unreviewed one', async () => {
    const source = example();
    const [first, empty, draft] = source.images;
    for (const invalid of [
      { ...draft, id: first.id }, { ...draft, review: 'empty' as const },
      { ...empty, review: 'complete' as const }, { ...draft, boxes: [box, box] },
      ...[{ classId: '?' }, { id: ' ' }, { x0: NaN }, { x0: -1 }, { y1: 0 }, { x1: 1.1 }]
        .map(change => ({ ...draft, boxes: [{ ...draft.boxes[0], ...change }] })),
    ]) {
      await expect(saveAnnotations({ classes, images: [first, invalid] })).rejects.toThrow();
    }
    for (const invalid of [
      [classes[0], classes[0]], [classes[0], { id: 'b', name: classes[0].name }],
      [{ id: ' ', name: 'A' }], [{ id: 'b', name: '  ' }], [{ id: 'b', name: 'x'.repeat(81) }],
    ]) await expect(saveAnnotations({ classes: invalid, images: [] })).rejects.toThrow();
  });

  it('lets the editor rename and save the maximum class list but refuses the next addition', async () => {
    const full = { classes: Array.from({ length: MAX_CLASSES }, (_, i) => ({ id: String(i), name: String(i) })), images: [] };
    const renamed = saveCategory(full, '変更', '0');
    const saved = await readAnnotations(await saveAnnotations(renamed));
    expect(await saved.restore([])).toEqual(renamed);
    expect(() => saveCategory(renamed, '追加')).toThrow('1000');
    await expect(saveAnnotations({ classes: [...full.classes, classes[0]], images: [] })).rejects.toThrow('1000');
  });

  it('keeps all 300 rectangles and rejects excess boxes, files and pixel counts', async () => {
    const all = Array.from({ length: MAX_BOXES }, (_, i) => ({ ...box, id: String(i) }));
    const full = { ...newImage(png(1)), boxes: all };
    const backup = await readAnnotations(await saveAnnotations({ classes, images: [full] }));
    expect((await backup.restore([full.file])).images[0].boxes).toHaveLength(300);
    await expect(saveAnnotations({ classes, images: [{ ...full, boxes: [...all, box] }] })).rejects.toThrow('300');
    const images = Array.from({ length: 65 }, (_, i) => newImage(png(i)));
    await expect(saveAnnotations({ classes, images })).rejects.toThrow('64');
    bitmap.mockResolvedValueOnce({ width: 4001, height: 4000, close: vi.fn() });
    await expect(backup.restore([full.file])).rejects.toThrow('16');
  });

  it('checks all original file sizes and the total budget before decoding a single replacement', async () => {
    const images = Array.from({ length: 26 }, (_, i) => newImage(png(i)));
    const backup = await readAnnotations(await saveAnnotations({ classes, images }));
    const files = images.map(image => image.file);
    bitmap.mockClear();
    Object.defineProperty(files.at(-1)!, 'size', { value: MAX_FILE_BYTES + 1, configurable: true });
    await expect(backup.restore(files)).rejects.toThrow('20MiB');
    for (const file of files) Object.defineProperty(file, 'size', { value: MAX_FILE_BYTES });
    await expect(backup.restore(files)).rejects.toThrow('512MiB');
    expect(bitmap).not.toHaveBeenCalled();
  });
});
