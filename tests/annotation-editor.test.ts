import { describe, expect, it } from 'vitest';
import {
  editBox, newImage, planRemoval, replaceWork, reviewImage, saveCategory, stepHistory,
  type ImageWork, type Project,
} from '../src/annotations/editor';
import { createTargetEncoder, MAX_BOXES } from '../src/annotations/rectangles';

const classes = [{ id: 'a', name: 'リンゴ' }, { id: 'b', name: '葉' }];
const box = { id: 'one', classId: 'a', x0: 0.1, y0: 0, x1: 0.9, y1: 1 };
const leaf = { ...box, id: 'two', classId: 'b' };
const fresh = () => newImage(new File([], 'same-name.png'));
const drawn = () => editBox(fresh(), box.id, box);
const confirm = (image: ImageWork) => reviewImage(image, classes, 'complete');
const negative = () => reviewImage(fresh(), classes, 'empty');

describe('per-image decisions and history', () => {
  it('requires an explicit decision even after deleting the final instance or undoing reviewable work', () => {
    const image = confirm(drawn());
    expect(editBox(image, box.id, { ...box })).toBe(image);
    const cleared = editBox(image, box.id, null);
    expect(cleared).toMatchObject({ review: 'unreviewed', boxes: [] });
    expect(() => confirm(cleared)).toThrow();
    expect(() => reviewImage(image, classes, 'empty')).toThrow();
    const empty = reviewImage(cleared, classes, 'empty');
    expect(empty.review).toBe('empty');
    const undo = stepHistory(empty, 'past');
    expect(undo).toMatchObject({ review: 'unreviewed', boxes: [box] });
    expect(stepHistory(confirm(undo), 'future')).toMatchObject({ review: 'unreviewed', boxes: [] });
    expect(editBox(empty, box.id, box).review).toBe('unreviewed');
  });

  it('separates identically named files and clears only the edited redo branch', () => {
    const image = confirm(drawn());
    const other = editBox(fresh(), leaf.id, leaf);
    const original = { classes, images: [image, other] };
    const project = replaceWork(original, image.id, stepHistory(image, 'past'));
    expect(project.images[1]).toBe(other);
    const changed = editBox(project.images[0], leaf.id, leaf);
    expect(stepHistory(changed, 'future')).toBe(changed);
    const replaced = replaceWork(project, image.id, fresh());
    expect(replaced.images[0]).toMatchObject({ boxes: [], past: [], future: [], review: 'unreviewed' });
    expect(replaced.images[0].id).not.toBe(image.id);
    expect(replaced.images[1]).toBe(other);
    expect(original.images[0].boxes).toEqual([box]);
  });

  it('reopens edits and label changes but does not commit a degenerate gesture or overflow', () => {
    const image = confirm(drawn());
    expect(editBox(image, box.id, { ...box, x0: 0.2 }).review).toBe('unreviewed');
    expect(editBox(image, box.id, { ...box, classId: 'b' }).review).toBe('unreviewed');
    expect(() => editBox(image, box.id, { ...box, y1: 0 })).toThrow();
    const full = { ...image, boxes: Array.from({ length: MAX_BOXES }, (_, i) => ({ ...box, id: String(i) })) };
    expect(() => editBox(full, leaf.id, leaf)).toThrow(/300/);
    expect(editBox(full, '0', { ...leaf, id: '0' }).boxes).toHaveLength(MAX_BOXES);
    expect(image.review).toBe('complete');
  });
});

describe('changes to the target classes', () => {
  const project: Project = { classes, images: [confirm(drawn()), negative()] };

  it('recognizes canonically equivalent Japanese names without changing prior decisions', () => {
    const renamed = saveCategory(project, ' カ\u3099ラス ', 'a');
    expect(renamed.classes[0].name).toBe('ガラス');
    expect(() => saveCategory(renamed, 'ガラス')).toThrow(/同じ名前/);
    expect(() => saveCategory(renamed, 'カ\u3099ラス', 'b')).toThrow(/同じ名前/);
    expect(renamed.images).toBe(project.images);
  });

  it('preserves the ID, review and output order on a rename but reopens positives and negatives on addition', () => {
    const renamed = saveCategory(project, '  青りんご ', 'a');
    expect(renamed.classes[0]).toEqual({ id: 'a', name: '青りんご' });
    expect(renamed.images).toBe(project.images);
    expect(createTargetEncoder(renamed.classes.map(c => c.id)).toDetectionTargets(renamed.images[0]).labels[0]).toBe(0);
    const more = saveCategory(renamed, '果物');
    expect(more.images.map(i => i.review)).toEqual(['unreviewed', 'unreviewed']);
    expect(more.images[0].boxes).toEqual([box]);
    expect(more.images[0].past).toEqual(project.images[0].past);
    expect(project.images.map(i => i.review)).toEqual(['complete', 'empty']);
    for (const name of ['', '　', ' 葉 ', 'a'.repeat(81)]) expect(() => saveCategory(project, name)).toThrow();
  });

  it('previews destructive changes, prevents undo reviving deleted classes and keeps unrelated history', () => {
    const both = confirm(editBox(drawn(), leaf.id, leaf));
    const undone = stepHistory(drawn(), 'past');
    const untouched = confirm(editBox(fresh(), leaf.id, leaf));
    const before = { classes, images: [both, undone, untouched, negative()] };
    const { project: next, message } = planRemoval(before, classes[0]);
    expect(message).toContain('1枚から1個');
    expect(message).toContain('2枚の枠の操作履歴');
    expect(before.images[0].boxes).toEqual([box, leaf]);
    expect(next.images[0]).toMatchObject({ boxes: [leaf], review: 'unreviewed', past: [] });
    expect(stepHistory(next.images[1], 'future').boxes).toEqual([]);
    expect(next.images[2]).toBe(untouched);
    expect(next.images[3]).toBe(before.images[3]);
    expect(planRemoval(next, classes[1]).project.images.every(i => i.review === 'unreviewed')).toBe(true);
  });
});
