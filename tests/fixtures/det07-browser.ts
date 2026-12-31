// Private DET-07 harness. No reference tensors or negative-region annotations are inputs.
import { grad, numpy as np, tree } from '@jax-js/jax';
import * as ort from 'onnxruntime-web/wasm';
import {
  computeDFineHeadGradients, DFINE_FROZEN_NAMES, DFINE_TRAINABLE_NAMES as names, predictDFineHead,
  type DFineHeadConfig, type DFineHeadFeatures, type DFinePrediction, type DFineWeights,
} from '../../src/ml/detection/head';
import { det07Sgd, det07Weights } from '../../src/ml/detection/det07';
import { receiveCustomTargets, type EncodedImage } from '../../src/ml/detection/custom-targets';
import { dFineLoss, makeDFineLossArrays } from '../../src/ml/detection/loss';
import { exportCustomK1Onnx, type CustomK1Recipe } from '../../src/ml/detection/export';

const classIds = ['red-cross-tile'];
const rawDims = { logits: 1, boxes: 4 };
const featureDims = { bboxInput: 128, classInput: 128, residualCorners: 132, references: 4 };
type Raw = Pick<DFinePrediction, 'boxes' | 'logits'>;
type Schedule = {
  experiment: string; order: number[]; train: number[]; evaluation: number[];
  controls: [number, number][]; optimizer: { classification: number; localization: number };
};
type Recipe = CustomK1Recipe & {
  files: Record<string, string>; schedule: Schedule; frozenLqe: Record<string, string>; projection: string;
  parameters: (CustomK1Recipe['parameters'][number] & { sha256: string })[];
};
type Teacher = { classIds: string[]; review: EncodedImage['review']; targets: { labels: number[]; boxes: number[] } };
const cache = new Map<number, { values: DFineHeadFeatures; hashes: string[] }>();
const teachers = new Map<number, EncodedImage>();
let config: DFineHeadConfig, recipe: Recipe, initial: DFineWeights, current: DFineWeights;
let prefix: ort.InferenceSession, complete: Uint8Array;
let step = 0, controls = 0, open = false;

function check(condition: unknown, reason: string): asserts condition {
  if (!condition) throw new Error(reason);
}

function setup() {
  check(new Uint8Array(new Uint16Array([1]).buffer)[0] === 1, 'Expected little endian');
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  ort.env.wasm.wasmPaths = new URL('./runtime/', location.href).href;
}

async function sha(data: Float32Array | Uint8Array) {
  const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  const digest = await crypto.subtle.digest('SHA-256', bytes.slice());
  return Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, '0')).join('');
}

async function read(file: string, expected = recipe.files[file]) {
  const response = await fetch('./' + file, { cache: 'no-store', redirect: 'error' });
  const data = new Uint8Array(await response.arrayBuffer());
  check(response.ok && expected && await sha(data) === expected, file);
  return data;
}

function packed(data: Float32Array, shape: number[]) {
  check(data instanceof Float32Array && data.every(Number.isFinite)
    && data.length === shape.reduce((a, b) => a*b, 1), 'Invalid FP32');
  const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  let binary = '';
  for (let i = 0; i < bytes.length; i += 8192) binary += String.fromCharCode(...bytes.subarray(i, i+8192));
  return { shape, fp32: btoa(binary) };
}
const serialize = (w: DFineWeights) => Object.fromEntries(names.map(n => [n, packed(w[n].data, w[n].shape)]));
const raw = (p: Raw) => ({ logits: packed(p.logits, [300, 1]), boxes: packed(p.boxes, [300, 4]) });
const full = (p: DFinePrediction) => ({ ...raw(p), corners: packed(p.corners, [300, 132]) });

function teacher(data: Teacher): EncodedImage {
  check(data.targets.labels.every(n => n === 0) && data.targets.boxes.every(Number.isFinite), 'Teacher fields');
  return { classIds: data.classIds, review: data.review, targets: {
    boxes: Float32Array.from(data.targets.boxes), labels: Int32Array.from(data.targets.labels),
  } };
}
function receive(item: EncodedImage, p: Raw) {
  return receiveCustomTargets(item, { classIds, outputs: {
    logits: { type: 'float32', dims: [1, 300, 1], data: p.logits },
    boxes: { type: 'float32', dims: [1, 300, 4], data: p.boxes },
  } });
}

// DET-01 validation before the first real assignment. Only box annotations and
// dummy predictions, never images, model weights or a training session.
export function checkTeachers(items: Teacher[]) {
  check((!recipe && items.length === 32) || (recipe && !open && step === 128 && controls === 6 && items.length === 16),
    'Unexpected teachers');
  const dummy = { logits: new Float32Array(300), boxes: new Float32Array(1200).fill(.5) };
  return items.map(item => {
    const encoded = teacher(item);
    const base = receive(encoded, dummy);
    det07Weights(dummy, encoded.targets, encoded.review, base);
    return base.matches.targetIndices.length;
  });
}

async function infer(session: ort.InferenceSession, bytes: Uint8Array, dims: Record<string, number>) {
  const input = new ort.Tensor('float32', new Float32Array(bytes.slice().buffer), [1, 3, 640, 640]);
  let values: ort.InferenceSession.OnnxValueMapType | undefined;
  try {
    values = await session.run({ images: input });
    check(Object.keys(values).length === Object.keys(dims).length, 'Output set');
    return Object.fromEntries(Object.entries(dims).map(([name, width]) => {
      const v = values![name];
      check(v?.type === 'float32' && v.data instanceof Float32Array && v.data.every(Number.isFinite)
        && v.dims.join() === [1, 300, width].join(), name);
      return [name, v.data.slice()];
    }));
  } finally {
    input.dispose();
    if (values) Object.values(values).forEach(v => v.dispose());
  }
}

async function frozen() {
  check(await sha(config.projection) === recipe.projection, 'Projection');
  for (const n of DFINE_FROZEN_NAMES) check(await sha(current[n].data) === recipe.frozenLqe[n], n);
  for (const { values, hashes } of cache.values()) {
    check((await Promise.all(Object.values(values).map(sha))).join() === hashes.join(), 'Frozen features');
  }
}

export async function initialize(hash: string) {
  check(!recipe, 'Already initialized');
  setup();
  const json = async (name: string, expected?: string) => JSON.parse(new TextDecoder().decode(await read(name, expected)));
  recipe = await json('recipe.json', hash);
  const plan = recipe.schedule;
  check(recipe.id === 'dfine-nano-custom-k1-v1' && recipe.classes === 1 && recipe.parameters.length === 8
    && JSON.stringify(recipe.classIds) === JSON.stringify(classIds) && plan.experiment === 'det07-k1-hard-negatives-v1'
    && plan.train.length === 32 && plan.evaluation.length === 16 && plan.order.length === 128
    && plan.controls.length === 6, 'Paired contract');
  const head = await json('head.json');
  config = { ...head.config, projection: Float32Array.from(head.config.projection) };
  check(config.classes === 1 && config.queries === 300 && Object.keys(head.weights).length === 12, 'Head');
  initial = Object.fromEntries([...names, ...DFINE_FROZEN_NAMES].map(n =>
    [n, { shape: head.weights[n].shape, data: Float32Array.from(head.weights[n].data) }]));
  current = { ...initial };
  for (const [j, n] of names.entries()) {
    const param = recipe.parameters[j];
    check(param.parameter === n && param.shape.join() === initial[n].shape.join()
      && await sha(initial[n].data) === param.sha256, n);
  }
  await frozen();
  for (const i of plan.train) teachers.set(i, teacher(await json(i + '.json')));
  complete = await read('complete.onnx');
  prefix = await ort.InferenceSession.create(await read('prefix.onnx'), { executionProviders: ['wasm'] });
  return serialize(current);
}

async function sample(i: number) {
  const plan = recipe.schedule;
  check(plan.train.includes(i) || (open && plan.evaluation.includes(i)), 'Sealed evaluation');
  if (!cache.has(i)) {
    const values = await infer(prefix, await read(i + '.f32'), featureDims) as unknown as DFineHeadFeatures;
    cache.set(i, { values, hashes: await Promise.all(Object.values(values).map(sha)) });
  }
  return cache.get(i)!.values;
}

// Audit dL/dbox at fixed logits. The actual parameter gradients still include LQE.
async function direct(p: Raw, labels: ReturnType<typeof receive>) {
  const arrays = makeDFineLossArrays(labels, config, 'wasm');
  const options = { dtype: np.float32, device: 'wasm' as const };
  try {
    const derivative = grad((boxes: np.Array) => {
      const logits = np.array(p.logits.slice(), { ...options, shape: [300, 1] });
      const [total, parts] = dFineLoss(logits, boxes, tree.ref(arrays));
      parts.dispose();
      return total;
    })(np.array(p.boxes.slice(), { ...options, shape: [300, 4] }));
    return packed(new Float32Array(await derivative.data()), [300, 4]);
  } finally { tree.dispose(arrays); }
}

async function gradients(i: number, x: DFineHeadFeatures, w: DFineWeights) {
  const item = teachers.get(i);
  check(item && !open, 'Training data only');
  const result = await computeDFineHeadGradients(x, item.targets, w, config, { det07: { review: item.review } });
  const checked = receive(item, result.prediction);
  check(Object.values(result.losses).every(Number.isFinite)
    && checked.matches.predictionIndices.join() === result.matches.predictionIndices.join()
    && checked.matches.targetIndices.join() === result.matches.targetIndices.join(), 'Assignment or loss');
  check(result.det07, 'Missing actual weight buffers');
  const { base, applied } = result.det07;
  const expected = det07Weights(result.prediction, item.targets, item.review, checked);
  check(base.every((v, q) => Object.is(v, checked.vflWeights[q]))
    && applied.every((v, q) => Object.is(v, expected.applied[q])), 'VFL weight mismatch');
  const weights = { base: packed(base, [300, 1]), applied: packed(applied, [300, 1]) };
  const matches = { predictionIndices: [...result.matches.predictionIndices], targetIndices: [...result.matches.targetIndices] };
  return { result, checked: { ...checked, vflWeights: applied }, weights, matches };
}

export async function update(i: number, control: boolean) {
  const plan = recipe.schedule, nextControl = plan.controls[controls];
  check(!open && (control ? nextControl?.[0] === step && nextControl[1] === i
    : nextControl?.[0] !== step && plan.order[step] === i), 'Out-of-order update or control');
  const x = await sample(i);
  const { result, checked, weights, matches } = await gradients(i, x, current);
  const next = { ...current };
  for (const n of names) {
    const rate = n.includes('.class_embed.') ? plan.optimizer.classification : plan.optimizer.localization;
    next[n] = { shape: current[n].shape, data: det07Sgd(current[n].data, result.gradients[n].data, rate) };
  }
  const after = await predictDFineHead(x, next, config);
  const proposal = {
    step, image: i, prediction: full(result.prediction), losses: result.losses,
    matches, weights,
    gradients: serialize(result.gradients), updated: serialize(next), after: full(after),
    directBoxGradient: await direct(result.prediction, checked),
  };
  if (control) controls++;
  else { current = next; step++; }
  await frozen();
  return proposal;
}

function detections(p: Raw) {
  return Array.from(p.logits, (value, query) => {
    const [x, y, w, h] = p.boxes.subarray(4*query, 4*query+4);
    return { query, classId: classIds[0], score: 1 / (1 + Math.exp(-value)),
      xyxy: [320*(x-w/2), 240*(y-h/2), 320*(x+w/2), 240*(y+h/2)] };
  }).sort((a, b) => b.score-a.score || a.query-b.query).slice(0, 100).filter(row => row.score >= .3);
}

// Read the linear term using the same WASM dense operation as head.ts.
async function linear(x: DFineHeadFeatures, w: DFineWeights) {
  const array = (data: Float32Array, shape: number[]) => np.array(data.slice(), { shape, dtype: np.float32, device: 'wasm' });
  const weight = w[names[6]], bias = w[names[7]];
  const y = np.matmul(array(x.classInput, [300, 128]), array(weight.data, weight.shape).transpose())
    .add(array(bias.data, bias.shape));
  const data = await y.data();
  check(data instanceof Float32Array, 'Linear score type');
  return packed(data, [300, 1]);
}

export async function inspect(i: number, final: boolean) {
  check((!final && !open && step === 0) || (step === 128 && controls === 6 && (open || final)), 'Checkpoint');
  const x = await sample(i), w = final ? current : initial;
  check(open === recipe.schedule.evaluation.includes(i), 'Wrong split');
  const measured = teachers.has(i) ? await gradients(i, x, w) : undefined;
  const p = measured?.result.prediction ?? await predictDFineHead(x, w, config);
  await frozen();
  return { features: Object.fromEntries(Object.entries(x).map(([k, v]) =>
    [k, packed(v, [300, featureDims[k as keyof typeof featureDims]])])),
    raw: raw(p), linear: await linear(x, w), detections: detections(p), loss: measured?.result.losses.total,
    weights: measured?.weights, matches: measured?.matches };
}

export function openEvaluation(items: Teacher[]) {
  check(!open && step === 128 && controls === 6 && cache.size === 32, 'Evaluation order');
  checkTeachers(items);
  open = true;
  return true;
}

export async function exportModel() {
  check(open && cache.size === 48 && await sha(complete) === recipe.files['complete.onnx'], 'Export order or graph');
  await frozen();
  await prefix.release();
  const updates = Object.fromEntries(names.map(n => [n, current[n]]));
  const bytes = exportCustomK1Onnx(complete, recipe, updates, classIds);
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([bytes.slice().buffer], { type: 'application/octet-stream' }));
  a.download = 'model.onnx';
  a.click();
  return { sha256: await sha(bytes), bytes: bytes.length };
}

export async function reload(hash: string, inputs: string[]) {
  check(!recipe && !prefix && !current && !cache.size && inputs.length === 48, 'Fresh browser only');
  setup();
  const session = await ort.InferenceSession.create(await read('model.onnx', hash), { executionProviders: ['wasm'] });
  try {
    const results = [];
    for (const [i, expected] of inputs.entries()) {
      const p = await infer(session, await read(i + '.f32', expected), rawDims) as unknown as Raw;
      results.push({ raw: raw(p), detections: detections(p) });
    }
    return results;
  } finally { await session.release(); }
}
