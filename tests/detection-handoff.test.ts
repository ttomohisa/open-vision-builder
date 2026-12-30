import { describe, expect, it } from 'vitest';
import { createDetectionHandoff } from '../src/annotations/detection-job';
import {
  editBox, newImage, planRemoval, replaceWork, reviewImage, saveCategory, stepHistory, type ImageWork, type Project,
} from '../src/annotations/editor';
import { outputs } from './fixtures/custom-detector';

const classes = [{ id: 'z', name: 'Z' }, { id: 'a', name: 'A' }];
const one = classes.slice(0, 1);
const left = { id: 'first', classId: 'z', x0: 0, y0: 0, x1: 0.25, y1: 0.5 };
const right = { id: 'last', classId: 'z', x0: 0.75, y0: 0.5, x1: 1, y1: 1 };

// Raw 4×2 pixels with deliberately identical filenames. No browser decoder or model needed.
function image(first = 0, last = 0) {
  return newImage(new File([Uint8Array.of(first, 0, 0, 0, 0, 0, 0, last)], 'same.gray'));
}

function reviewed(schema = one) {
  const work = editBox(image(1), left.id, left);
  return reviewImage(work, schema, 'complete');
}

function reply(jobId: string, imageId: string, first = 1, last = 0) {
  return { jobId, imageId, classIds: ['z'], outputs: outputs(1, first, last) };
}

describe('reviewed editor images to custom detector loss targets', () => {
  it('joins replies by ID, keeping one, both or no instances and skipping both kinds of unreviewed images', () => {
    const single = reviewed();
    const draft = editBox(image(1, 1), left.id, left);
    const pair = reviewImage(editBox(draft, right.id, right), one, 'complete');
    const unfinished = editBox(image(1), left.id, left);
    const negative = reviewImage(image(), one, 'empty');
    const project = { classes: one, images: [single, unfinished, pair, image(), negative] };
    const handoff = createDetectionHandoff();
    const { images, jobId } = handoff.start(project);
    expect(images.map(i => i.imageId)).toEqual([single.id, pair.id, negative.id]);
    [single, pair, negative].forEach((item, i) => expect(images[i].file).toBe(item.file));
    expect(() => handoff.receive(project, reply(jobId, unfinished.id))).toThrow('image ID');
    const empty = handoff.receive(project, reply(jobId, negative.id, 0))!;
    expect(empty.loss.matches.targetIndices).toHaveLength(0);
    expect(empty.loss.vflWeights.every(weight => weight > 0)).toBe(true);
    expect(() => handoff.receive(project, reply(jobId, negative.id, 0))).toThrow('image ID');
    const both = handoff.receive(project, reply(jobId, pair.id, 1, 1))!;
    expect(both.loss.matches.predictionIndices).toEqual(Int32Array.of(0, 299));
    expect(both.loss.matchedBoxes).toEqual(Float32Array.of(0.125, 0.25, 0.25, 0.5, 0.875, 0.75, 0.25, 0.5));
    expect(both.loss.normalizer).toBe(2);
    expect(handoff.receive(project, reply(jobId, single.id))!.loss.matches.predictionIndices).toEqual(Int32Array.of(0));
  });

  it('uses stable columns for reversed annotations, retaining the snapshot and returning the new name', () => {
    const draft = editBox(image(1, 2), right.id, { ...right, classId: 'a' });
    const pair = reviewImage(editBox(draft, left.id, left), classes, 'complete');
    const project = { classes, images: [pair] };
    const handoff = createDetectionHandoff();
    const job = handoff.start(project);
    const renamed = saveCategory(project, 'new name', 'z');
    const response = { jobId: job.jobId, imageId: pair.id, classIds: ['z', 'a'], outputs: outputs(2, 1, 2) };
    expect(() => handoff.receive(renamed, { ...response, classIds: ['a', 'z'] })).toThrow('class ID');
    const result = handoff.receive(renamed, response)!;
    expect(job.classes).toEqual(classes);
    expect(job.classes[0]).not.toBe(classes[0]);
    expect(result.classes).toEqual([{ id: 'z', name: 'new name' }, classes[1]]);
    expect(result.loss.matches.targetIndices).toEqual(Int32Array.of(1, 0));
    expect(result.loss.targetScores.slice(0, 2)).toEqual(Float32Array.of(1, 0));
    expect(result.loss.targetScores.slice(-2)).toEqual(Float32Array.of(0, 1));
  });

  it('rejects ambiguous image IDs, unsupported class counts and invalid confirmed work before starting', () => {
    const handoff = createDetectionHandoff();
    const item = reviewed(classes);
    const start = (images: Project['images']) => () => handoff.start({ classes, images });
    expect(start([item, { ...image(), id: item.id }])).toThrow('image ID');
    expect(start([{ ...item, id: ' ' }])).toThrow('image ID');
    expect(start([image()])).toThrow('reviewed');
    expect(start([item, { ...item, id: 'other', boxes: [{ ...left, classId: '?' }] }])).toThrow('クラスID');
    expect(start([{ ...item, boxes: [{ ...left, x0: NaN }] }])).toThrow('座標');
    expect(start([{ ...item, boxes: [left, left] }])).toThrow('枠ID');
    expect(() => handoff.start({ classes: [classes[0], classes[0]], images: [item] })).toThrow('クラスID');
    expect(() => handoff.start({ classes: [...classes, { id: 'x', name: 'X' }], images: [item] })).toThrow('class');
  });

  it('keeps all 300 matches and rejects a 301st box at the editor boundary', () => {
    const handoff = createDetectionHandoff();
    const boxes = Array.from({ length: 300 }, (_, i) => ({ ...left, id: String(i) }));
    const full = { ...reviewed(), boxes };
    const project = { classes: one, images: [full] };
    const { jobId } = handoff.start(project);
    const loss = handoff.receive(project, reply(jobId, full.id))!.loss;
    expect(new Set(loss.matches.targetIndices).size).toBe(300);
    expect(loss.normalizer).toBe(300);
    const excess = { ...full, boxes: [...boxes, right] };
    expect(() => handoff.start({ ...project, images: [excess] })).toThrow('300');
  });
});

describe('detection job lifetime', () => {
  it('cannot pair the old targets with a file, review or box mutated in place', () => {
    const changes: ((item: ImageWork) => void)[] = [
      item => { item.file = image().file; },
      item => { item.review = 'unreviewed'; },
      item => { item.boxes[0].x1 = 0.5; },
      item => { item.boxes[0].classId = 'a'; },
    ];
    for (const change of changes) {
      const item = { ...reviewed(classes), boxes: [{ ...left }] };
      const project = { classes, images: [item] };
      const handoff = createDetectionHandoff();
      const { jobId } = handoff.start(project);
      change(item);
      const late = { jobId, imageId: item.id, classIds: ['z', 'a'], outputs: outputs(2, 1) };
      expect(handoff.receive(project, late)).toBeNull();
    }
  });

  it('leaves no pending images after an incomplete start and only accepts new work once', () => {
    const item = reviewed();
    const project = { classes: one, images: [item] };
    const handoff = createDetectionHandoff();
    const old = handoff.start(project);
    const inconsistent = { ...reviewed(), boxes: [] };
    expect(() => handoff.start({ ...project, images: [item, inconsistent] })).toThrow('確認状態');
    expect(handoff.receive(project, reply(old.jobId, item.id))).toBeNull();
    const { jobId } = handoff.start(project);
    const response = reply(jobId, item.id);
    expect(handoff.receive(project, response)!.imageId).toBe(item.id);
    expect(handoff.receive(project, response)).toBeNull();
  });

  it('drops late results after edits, undo and re-review, replacement or a changed class schema', () => {
    const item = reviewed(classes);
    const project = { classes, images: [item] };
    const edited = editBox(item, left.id, { ...left, x1: 0.5 });
    const reverted = reviewImage(stepHistory(edited, 'past'), classes, 'complete');
    for (const next of [
      replaceWork(project, item.id, edited),
      replaceWork(project, item.id, reverted),
      replaceWork(project, item.id, reviewed(classes)),
      replaceWork(project, item.id, { ...item, file: image().file }),
      saveCategory(project, 'X'),
      planRemoval(project, classes[1]).project,
      { ...project, classes: [...classes].reverse() },
      { ...project, classes: [classes[0], { id: 'x', name: 'A' }] },
    ]) {
      const handoff = createDetectionHandoff();
      const { jobId } = handoff.start(project);
      const late = { jobId, imageId: item.id, classIds: ['z', 'a'], outputs: outputs(2, 1) };
      expect(handoff.receive(next, late)).toBeNull();
      expect(handoff.receive(project, late)).toBeNull();
    }
  });

  it('only takes a re-confirmed edit from a new job, even if the earlier reply arrives last', () => {
    const item = reviewed();
    const project = { classes: one, images: [item] };
    const handoff = createDetectionHandoff();
    const old = handoff.start(project);
    const changed = editBox(item, left.id, { ...left, x1: 0.5 });
    const next = replaceWork(project, item.id, reviewImage(changed, project.classes, 'complete'));
    const current = handoff.start(next);
    const accepted = handoff.receive(next, reply(current.jobId, item.id))!;
    expect(accepted.loss.matchedBoxes).toEqual(Float32Array.of(0.25, 0.25, 0.5, 0.5));
    expect(handoff.receive(next, reply(old.jobId, item.id))).toBeNull();
  });

  it('ignores cancelled and superseded jobs without discarding the new job for the same image', () => {
    const item = reviewed();
    const project = { classes: one, images: [item] };
    const handoff = createDetectionHandoff();
    const first = handoff.start(project);
    handoff.cancel();
    expect(handoff.receive(project, reply(first.jobId, item.id))).toBeNull();
    const second = handoff.start(project);
    const current = handoff.start(project);
    expect(handoff.receive(project, reply(first.jobId, item.id))).toBeNull();
    expect(handoff.receive(project, reply(second.jobId, item.id))).toBeNull();
    expect(handoff.receive(project, reply(current.jobId, item.id))!.loss.normalizer).toBe(1);
  });
});
