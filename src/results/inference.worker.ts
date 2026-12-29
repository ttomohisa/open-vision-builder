/// <reference lib="webworker" />
import * as ort from 'onnxruntime-web/wasm';
import { decodeImage } from '../ml/decode';
import { preprocessRgba } from '../ml/preprocess';

export type InferenceRequest =
  | { type: 'load'; model: ArrayBuffer }
  | { type: 'predict'; id: number; file: Blob }
  | { type: 'dispose' };
export type InferenceReply =
  | { id: number; logits: Float32Array }
  | { id: number; error: string; stage: 'decode' | 'inference' };

const worker = self as unknown as DedicatedWorkerGlobalScope;
const base = new URL(import.meta.env.BASE_URL, worker.location.origin);
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;
ort.env.wasm.wasmPaths = new URL('runtime/onnxruntime/', base).href;

// Reuse a session for selections made with the same trained model.
let model: ArrayBuffer | undefined;
let session: ort.InferenceSession | undefined;
let latest: number | null = null;
let queue = Promise.resolve();

function reply(message: InferenceReply) {
  if (message.id === latest) worker.postMessage(message);
}

async function predict(id: number, file: Blob) {
  if (latest !== id) return;
  let image;
  try {
    image = await decodeImage(file);
  } catch (error) {
    const message = error instanceof Error && !(error instanceof DOMException)
      ? error.message : '画像を読み込めませんでした。別の画像を選んでください。';
    reply({ id, stage: 'decode', error: message });
    return;
  }
  if (latest !== id) return;
  if (!session) {
    if (!model) throw new Error('Missing classifier');
    session = await ort.InferenceSession.create(new Uint8Array(model), {
      executionProviders: ['wasm'], graphOptimizationLevel: 'all',
    });
    model = undefined;
  }
  if (latest !== id) return;
  const pixels = preprocessRgba(image.rgba, image.width, image.height);
  const input = new ort.Tensor('float32', pixels, [1, 3, 224, 224]);
  let outputs: ort.InferenceSession.OnnxValueMapType | undefined;
  try {
    outputs = await session.run({ [session.inputNames[0]]: input });
    const logits = outputs.logits;
    if (!(logits?.data instanceof Float32Array) || logits.dims.length !== 2 || logits.dims[0] !== 1) {
      throw new Error('Invalid classifier output');
    }
    reply({ id, logits: logits.data });
  } finally {
    input.dispose();
    if (outputs) Object.values(outputs).forEach(value => value.dispose());
  }
}

worker.onmessage = ({ data }: MessageEvent<InferenceRequest>) => {
  if (data.type === 'load') {
    model = data.model;
  } else if (data.type === 'dispose') {
    latest = null;
    worker.onmessage = null;
    // Avoid releasing the session while an asynchronous run is still using it.
    void queue.then(() => session?.release()).finally(() => worker.close());
  } else {
    latest = data.id;
    queue = queue.then(() => predict(data.id, data.file)).catch(() => {
      reply({ id: data.id, stage: 'inference', error: '画像を判定できませんでした。もう一度お試しください。' });
    });
  }
};
