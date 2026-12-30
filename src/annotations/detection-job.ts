import {
  checkCustomClassCount, CUSTOM_QUERIES, receiveCustomTargets, type CustomPrediction, type EncodedImage,
} from '../ml/detection/custom-targets';
import type { Project } from './editor';
import { createTargetEncoder } from './rectangles';

interface DetectionReply extends CustomPrediction {
  jobId: string;
  imageId: string;
}

function copyClasses({ classes }: Project) {
  return Object.freeze(classes.map(({ id, name }) => Object.freeze({ id, name })));
}

function prepare(project: Project) {
  const classes = copyClasses(project);
  checkCustomClassCount(classes.length);
  const encoder = createTargetEncoder(classes.map(c => c.id), CUSTOM_QUERIES);
  const seen = new Set<string>();
  const pending = new Map<string, EncodedImage>();
  const images = [];
  for (const image of project.images) {
    const { id, file, review } = image;
    if (typeof id !== 'string' || !id.trim() || seen.has(id)) throw new Error('Invalid or duplicate image ID.');
    seen.add(id);
    if (review === 'unreviewed') continue;
    if (!(file instanceof File)) throw new Error('Missing image file.');
    pending.set(id, { classIds: encoder.classIds, review, targets: encoder.toDetectionTargets(image) });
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
    const encoded = pending.get(reply.imageId);
    if (!encoded) throw new Error('Unexpected image ID.');
    const loss = receiveCustomTargets(encoded, reply);
    pending.delete(reply.imageId);
    if (!pending.size) cancel();
    return { imageId: reply.imageId, classes: copyClasses(current), loss };
  }

  return { start, receive, cancel };
}
