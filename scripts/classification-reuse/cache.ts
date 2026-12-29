// Only imported into the experimental Worker. Structured cloning isolates the
// tab's last complete snapshot from work in flight, including a cancelled job.
export type Snapshot = {
  model: string;
  preprocessing: string;
  vectors: Map<string, Float32Array>;
  hits: number;
};

export function featureStore(previous: Snapshot | undefined, model: string, preprocessing: string, size: number) {
  const source = previous?.model === model && previous.preprocessing === preprocessing ? previous.vectors : undefined;
  const next: Snapshot = { model, preprocessing, vectors: new Map(), hits: 0 };
  const valid = (v?: Float32Array) => v instanceof Float32Array && v.length === size && v.every(Number.isFinite);

  async function get(inputHash: string, infer: () => Promise<Float32Array>) {
    if (next.vectors.size >= 64 || next.vectors.has(inputHash)) throw new Error('Unexpected input set');
    const cached = source?.get(inputHash);
    let features: Float32Array;
    if (cached && valid(cached)) {
      next.hits++;
      features = cached;
    } else {
      features = await infer();
      if (!valid(features)) throw new Error('Invalid frozen features');
    }
    next.vectors.set(inputHash, features);
    return features;
  }
  return { next, get };
}
