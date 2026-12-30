import {
  checkCustomClassCount, CUSTOM_QUERIES, receiveCustomTargets, type CustomPrediction, type EncodedImage,
} from '../ml/detection/custom-targets';
import type { Project } from './editor';
import { createTargetEncoder, type Rectangle } from './rectangles';

interface DetectionReply extends CustomPrediction {
  jobId: string;
  imageId: string;
}

interface PendingImage extends EncodedImage {
  index: number;
  file: File;
  boxes: readonly Rectangle[];
}

function copyClasses({ classes }: Project) {
  return Object.freeze(classes.map(({ id, name }) => Object.freeze({ id, name })));
}

// Defend against in-place changes to the submitted image, even if a caller reused the editor's list.
function stillMatches(current: Project, imageId: string, input: PendingImage) {
  const image = current.images[input.index];
  return image?.id === imageId && image.file === input.file && image.review === input.review
    && image.boxes.length === input.boxes.length && input.boxes.every((box, i) => {
      const next = image.boxes[i];
      return next?.id === box.id && next.classId === box.classId
        && next.x0 === box.x0 && next.x1 === box.x1 && next.y0 === box.y0 && next.y1 === box.y1;
    });
}

function prepare(project: Project) {
  const classes = copyClasses(project);
  checkCustomClassCount(classes.length);
  const encoder = createTargetEncoder(classes.map(c => c.id), CUSTOM_QUERIES);
  const seen = new Set<string>();
  const pending = new Map<string, PendingImage>();
  const images = [];
  for (const [index, image] of project.images.entries()) {
    const { id, file, review } = image;
    if (typeof id !== 'string' || !id.trim() || seen.has(id)) throw new Error('Invalid or duplicate image ID.');
    seen.add(id);
    if (review === 'unreviewed') continue;
    if (!(file instanceof File)) throw new Error('Missing image file.');
    pending.set(id, {
      index, file, review, classIds: encoder.classIds, targets: encoder.toDetectionTargets(image),
      boxes: image.boxes.map(box => ({ ...box })),
    });
    images.push(Object.freeze({ imageId: id, file }));
  }
  if (!images.length) throw new Error('No reviewed images.');
  const request = Object.freeze({ jobId: crypto.randomUUID(), classes, images: Object.freeze(images) });
  return { request, pending, version: project.images };
}

/** One active pass. Keep the encoded arrays private and pair replies by job and image, never by filename or position. */
export function createDetectionHandoff() {
  let active: ReturnType<typeof prepare> | undefined;

  function cancel() {
    active = undefined;
  }

  function start(project: Project) {
    cancel();
    active = prepare(project);
    return active.request;
  }

  function receive(current: Project, reply: DetectionReply) {
    if (!active || reply.jobId !== active.request.jobId) return null;
    const { request, pending, version } = active;
    // The immutable editor replaces the image list on every edit (including undo and re-review).
    // A rename alone retains it and the ordered IDs. Use the latest names in that case.
    if (version !== current.images || request.classes.length !== current.classes.length
      || request.classes.some((c, i) => c.id !== current.classes[i].id)) {
      cancel();
      return null;
    }
    const input = pending.get(reply.imageId);
    if (!input) throw new Error('Unexpected image ID.');
    if (!stillMatches(current, reply.imageId, input)) {
      cancel();
      return null;
    }
    const loss = receiveCustomTargets(input, reply);
    pending.delete(reply.imageId);
    if (!pending.size) cancel();
    return { imageId: reply.imageId, classes: copyClasses(current), loss };
  }

  return { start, receive, cancel };
}
