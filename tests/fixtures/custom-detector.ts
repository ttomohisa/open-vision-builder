import { Tensor } from 'onnxruntime-web/wasm';

const queries = 300;

// A generated 4×2 grayscale image. Each lit pixel represents one object.
// Synthesize raw outputs only. No session, detector weights or training.
export function outputs(k: 1 | 2, first = 0, last = 0) {
  const pixels = Uint8Array.of(first, 0, 0, 0, 0, 0, 0, last);
  const logits = new Float32Array(queries * k).fill(-8);
  const boxes = new Float32Array(queries * 4);
  for (let q = 0; q < queries; q++) boxes.set([0.5, 0.5, 0.1, 0.1], q * 4);
  pixels.forEach((value, i) => {
    if (!value) return;
    const q = i === 0 ? 0 : queries - 1;
    logits[q * k + value - 1] = 8;
    boxes.set([(i % 4 + 0.5) / 4, (Math.floor(i / 4) + 0.5) / 2, 1 / 4, 1 / 2], q * 4);
  });
  return {
    logits: new Tensor('float32', logits, [1, queries, k]),
    boxes: new Tensor('float32', boxes, [1, queries, 4]),
  };
}
