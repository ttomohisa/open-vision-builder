import type { ModelManifest } from './types';

export type FrozenFeature = {
  space: string;
  inputHash: string;
  values: Float32Array<ArrayBuffer>;
};
export type FeatureUpdate = { index: number; feature: FrozenFeature };

const maxEntries = 64;
const maxVectorBytes = 320 * 1024;
const digest = /^[0-9a-f]{64}$/;

// Hash only after checking the actual ONNX bytes and its reference output.
// Names, labels, train/test assignment and optimizer settings are not inputs
// to the frozen graph. The post-preprocessing input hash is checked separately.
export function featureSpace(manifest: Pick<ModelManifest, 'artifact' | 'features' | 'input'>) {
  const { artifact, input, features } = manifest;
  return JSON.stringify([
    artifact.sha256, 'rgba-white-nchw-fp32-v1', input.name, input.shape, input.resize,
    input.mean, input.std, features.name, [1, features.size], 'float32',
  ]);
}

export function validVector(values: Float32Array): values is Float32Array<ArrayBuffer> {
  return values instanceof Float32Array && values.length === 1280 &&
    values.buffer instanceof ArrayBuffer && !('resizable' in values.buffer && values.buffer.resizable) &&
    values.buffer.byteLength === values.byteLength && values.every(Number.isFinite);
}

export function lookup(previous: FrozenFeature | undefined, space: string, inputHash: string) {
  if (previous?.space === space && previous.inputHash === inputHash && digest.test(space) && digest.test(inputHash) && validVector(previous.values)) {
    return previous.values;
  }
}

type Item = { file: Blob };

// Blob identity only selects a candidate. The Worker rechecks the actual
// input and feature space. Never store vectors on samples, drafts or results.
export class TabFeatures {
  private entries = new Map<Blob, FrozenFeature>();

  select(samples: Item[]) {
    return samples.map(({ file }) => this.entries.get(file));
  }

  remove(file: Blob) {
    this.entries.delete(file);
  }

  clear() {
    this.entries.clear();
  }

  // Publish only a complete, bounded snapshot from a successful current job.
  // Missing, duplicated or malformed updates leave no cache for the next job.
  publish(samples: Item[], updates: FeatureUpdate[]) {
    const previous = this.entries;
    this.entries = new Map();
    if (samples.length > maxEntries || updates.length > samples.length) return;
    const next = new Map<Blob, FrozenFeature>();
    const features = samples.map(({ file }) => previous.get(file));
    const changed = new Set<number>();
    for (const { index, feature } of updates) {
      if (!Number.isInteger(index) || index < 0 || index >= samples.length || changed.has(index)) return;
      changed.add(index);
      features[index] = feature;
    }
    let bytes = 0;
    for (const [i, feature] of features.entries()) {
      if (!feature || feature.space !== features[0]?.space || !digest.test(feature.space) ||
          !digest.test(feature.inputHash) || !validVector(feature.values)) return;
      bytes += feature.values.byteLength;
      if (bytes > maxVectorBytes) return;
      next.set(samples[i].file, feature);
    }
    if (next.size === samples.length) this.entries = next;
  }
}
