// DET-05 only. No native features, matches, gradients or predictions enter this module.
import * as ort from 'onnxruntime-web/wasm';
import { grad, numpy as np, tree } from '@jax-js/jax';
import {
  computeDFineHeadGradients, DFINE_FROZEN_NAMES, DFINE_TRAINABLE_NAMES, predictDFineHead,
  type DFineHeadConfig, type DFineHeadFeatures, type DFinePrediction, type DFineWeights,
} from '../../src/ml/detection/head';
import { receiveCustomTargets, type EncodedImage } from '../../src/ml/detection/custom-targets';
import { dFineLoss, makeDFineLossArrays } from '../../src/ml/detection/loss';
import { exportCustomK1Onnx, type CustomK1Recipe } from '../../src/ml/detection/export';
import plan from './det05-plan.json';

type Recipe = CustomK1Recipe & {
  files: Record<string, string>; projection: string; frozenLqe: Record<string, string>;
  parameters: (CustomK1Recipe['parameters'][number] & { sha256: string })[];
};
type Raw = Pick<DFinePrediction, 'logits' | 'boxes'>;
const features = { bboxInput: 128, classInput: 128, residualCorners: 132, references: 4 };
const outputs = { logits: 1, boxes: 4 };
const trainable = DFINE_TRAINABLE_NAMES;
const cached = new Map<number, DFineHeadFeatures>();
const frozenHashes = new Map<number, string[]>();
let config: DFineHeadConfig, recipe: Recipe, initial: DFineWeights, current: DFineWeights;
let prefix: ort.InferenceSession, complete: Uint8Array;
let step = 0;

function check(ok: unknown, detail: string): asserts ok {
  if (!ok) throw new Error(detail);
}

async function sha(bytes: Uint8Array | Float32Array) {
  const data = new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const hash = await crypto.subtle.digest('SHA-256', data.slice());
  return Array.from(new Uint8Array(hash), b => b.toString(16).padStart(2, '0')).join('');
}

async function read(file: string, expected = recipe.files[file]) {
  const response = await fetch('./' + file, { cache: 'no-store', redirect: 'error' });
  const data = new Uint8Array(await response.arrayBuffer());
  check(response.ok && expected && await sha(data) === expected, file);
  return data;
}

const json = async (file: string, hash?: string) => JSON.parse(new TextDecoder().decode(await read(file, hash)));

function tensor(data: Float32Array, shape: number[]) {
  check(data instanceof Float32Array && data.length === shape.reduce((a, b) => a * b, 1)
    && data.every(Number.isFinite), 'Expected finite FP32');
  const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  let binary = '';
  for (let i = 0; i < bytes.length; i += 8192) binary += String.fromCharCode(...bytes.subarray(i, i + 8192));
  return { shape, fp32: btoa(binary) }; // keep signed zero and the original order
}

const serialize = (weights: DFineWeights) => Object.fromEntries(trainable.map(n =>
  [n, tensor(weights[n].data, weights[n].shape)]));
const raw = (p: Raw) => ({ logits: tensor(p.logits, [300, 1]), boxes: tensor(p.boxes, [300, 4]) });
const prediction = (p: DFinePrediction) => ({ ...raw(p), corners: tensor(p.corners, [300, 132]) });

function setup() {
  check(new Uint8Array(new Uint16Array([1]).buffer)[0] === 1, 'Expected little endian');
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  ort.env.wasm.wasmPaths = new URL('./runtime/', location.href).href;
}

async function infer(session: ort.InferenceSession, bytes: Uint8Array, spec: Record<string, number>) {
  const input = new ort.Tensor('float32', new Float32Array(bytes.slice().buffer), [1, 3, 640, 640]);
  let values: ort.InferenceSession.OnnxValueMapType | undefined;
  try {
    values = await session.run({ images: input });
    check(Object.keys(values).length === Object.keys(spec).length, 'Output count');
    return Object.fromEntries(Object.entries(spec).map(([n, width]) => {
      const result = values![n];
      check(result?.type === 'float32' && result.data instanceof Float32Array
        && result.dims.join() === [1, 300, width].join() && result.data.every(Number.isFinite), n);
      return [n, result.data.slice()];
    }));
  } finally {
    input.dispose();
    if (values) Object.values(values).forEach(t => t.dispose());
  }
}

async function verifyFrozen() {
  check(await sha(config.projection) === recipe.projection, 'Projection');
  for (const n of DFINE_FROZEN_NAMES) check(await sha(current[n].data) === recipe.frozenLqe[n], n);
  for (const [i, x] of cached) {
    const hashes = await Promise.all(Object.values(x).map(sha));
    check(hashes.join() === frozenHashes.get(i)?.join(), 'Frozen features');
  }
}

export async function initialize(recipeHash: string) {
  check(!recipe, 'Already initialized');
  setup();
  recipe = await json('recipe.json', recipeHash);
  check(recipe.id === plan.id && recipe.classes === 1 && JSON.stringify(recipe.classIds) === JSON.stringify(plan.classIds)
    && recipe.parameters.length === 8, 'K=1 recipe');
  const head = await json('head.json');
  config = { ...head.config, projection: new Float32Array(head.config.projection) };
  check(config.classes === 1 && config.queries === 300 && Object.keys(head.weights).length === 12, 'Unexpected head');
  initial = Object.fromEntries([...trainable, ...DFINE_FROZEN_NAMES].map(n =>
    [n, { shape: head.weights[n].shape, data: new Float32Array(head.weights[n].data) }]));
  current = { ...initial };
  for (const [index, name] of trainable.entries()) {
    const binding = recipe.parameters[index];
    check(name === binding.parameter && binding.shape.join() === initial[name].shape.join()
      && await sha(initial[name].data) === binding.sha256, name);
  }
  await verifyFrozen();
  complete = await read('complete.onnx');
  prefix = await ort.InferenceSession.create(await read('prefix.onnx'), { executionProviders: ['wasm'] });
  return serialize(current);
}

async function sample(i: number) {
  check(plan.train.includes(i) || (step === plan.order.length && plan.evaluation.includes(i)), 'Holdout sealed');
  if (!cached.has(i)) {
    const values = await infer(prefix, await read(i + '.f32'), features);
    cached.set(i, values as unknown as DFineHeadFeatures);
    frozenHashes.set(i, await Promise.all(Object.values(values).map(sha)));
  }
  return cached.get(i)!;
}

async function encoded(i: number): Promise<EncodedImage> {
  check(plan.train.includes(i), 'Training labels only');
  const { classIds, review, targets } = await json(i + '.json');
  return { classIds, review, targets: { boxes: new Float32Array(targets.boxes), labels: new Int32Array(targets.labels) } };
}

// Differentiate with logits held constant. The LQE contribution is intentionally
// still present in the actual eight parameter gradients.
async function directGradient(p: DFinePrediction, labels: ReturnType<typeof receiveCustomTargets>) {
  const options = { dtype: np.float32, device: 'wasm' as const };
  const arrays = makeDFineLossArrays(labels, config, 'wasm');
  try {
    const derivative = grad((boxes: np.Array) => {
      const logits = np.array(p.logits.slice(), { ...options, shape: [300, 1] });
      const [value, parts] = dFineLoss(logits, boxes, tree.ref(arrays));
      parts.dispose();
      return value;
    })(np.array(p.boxes.slice(), { ...options, shape: [300, 4] }));
    return tensor(new Float32Array(await derivative.data()), [300, 4]);
  } finally { tree.dispose(arrays); }
}

async function losses(i: number, weights: DFineWeights) {
  const data = await encoded(i);
  const result = await computeDFineHeadGradients(await sample(i), data.targets, weights, config);
  const labels = receiveCustomTargets(data, { classIds: recipe.classIds, outputs: {
    logits: { type: 'float32', dims: [1, 300, 1], data: result.prediction.logits },
    boxes: { type: 'float32', dims: [1, 300, 4], data: result.prediction.boxes },
  } });
  check(Object.values(result.losses).every(Number.isFinite)
    && labels.matches.predictionIndices.join() === result.matches.predictionIndices.join()
    && labels.matches.targetIndices.join() === result.matches.targetIndices.join(), 'Loss or assignment');
  return { result, labels, empty: data.review === 'empty' };
}

export async function update(i: number, control: boolean) {
  check(control ? plan.control.steps.includes(step) && i === plan.control.image : plan.order[step] === i, 'Order');
  const { result, labels, empty } = await losses(i, current);
  const next = { ...current };
  for (const name of trainable) {
    const rate = Math.fround(name.includes('.class_embed.') ? plan.optimizer.classification : plan.optimizer.localization);
    const g = result.gradients[name].data;
    const old = current[name];
    next[name] = { shape: old.shape, data: old.data.map((v, j) => v - Math.fround(rate * g[j])) };
  }
  const after = await predictDFineHead(await sample(i), next, config);
  const record = {
    step, image: i, prediction: prediction(result.prediction), losses: result.losses,
    matches: { predictionIndices: Array.from(result.matches.predictionIndices), targetIndices: Array.from(result.matches.targetIndices) },
    gradients: serialize(result.gradients), updated: serialize(next), after: prediction(after),
    directBoxGradient: empty ? await directGradient(result.prediction, labels) : null,
  };
  if (!control) { current = next; step++; }
  await verifyFrozen();
  return record;
}

function detections(p: Raw) {
  return Array.from(p.logits, (v, query) => {
    const [x, y, w, h] = p.boxes.subarray(4 * query, 4 * query + 4);
    return { query, classId: plan.classIds[0], score: 1 / (1 + Math.exp(-v)),
      xyxy: [320 * (x - w / 2), 240 * (y - h / 2), 320 * (x + w / 2), 240 * (y + h / 2)] };
  }).sort((a, b) => b.score - a.score || a.query - b.query).slice(0, plan.criteria.top)
    .filter(d => d.score >= plan.criteria.score);
}

export async function inspect(i: number, final: boolean) {
  check(!final || step === plan.order.length, 'Incomplete training');
  const x = await sample(i), weights = final ? current : initial;
  const measured = plan.train.includes(i) ? (await losses(i, weights)).result : undefined;
  const p = measured?.prediction ?? await predictDFineHead(x, weights, config);
  await verifyFrozen();
  return { features: Object.fromEntries(Object.entries(x).map(([k, v]) =>
    [k, tensor(v, [300, features[k as keyof typeof features]])])),
    raw: raw(p), detections: detections(p), loss: measured?.losses.total };
}

export async function exportModel() {
  check(step === plan.order.length && await sha(complete) === recipe.files['complete.onnx'], 'Export source');
  await verifyFrozen();
  await prefix.release();
  const updates = Object.fromEntries(trainable.map(n => [n, current[n]]));
  const bytes = exportCustomK1Onnx(complete, recipe, updates, plan.classIds);
  const anchor = document.createElement('a');
  anchor.href = URL.createObjectURL(new Blob([bytes.slice().buffer], { type: 'application/octet-stream' }));
  anchor.download = 'model.onnx';
  anchor.click();
  return { sha256: await sha(bytes), bytes: bytes.length };
}

export async function reload(hash: string, inputs: string[]) {
  check(!recipe && !prefix && !current && !cached.size && inputs.length === 8, 'Expected fresh browser');
  setup();
  const session = await ort.InferenceSession.create(await read('model.onnx', hash), { executionProviders: ['wasm'] });
  try {
    const results = [];
    for (const [i, expected] of inputs.entries()) {
      const p = await infer(session, await read(i + '.f32', expected), outputs) as unknown as Raw;
      results.push({ raw: raw(p), detections: detections(p) });
    }
    return results;
  } finally { await session.release(); }
}
