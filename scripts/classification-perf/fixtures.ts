import { createHash } from 'node:crypto';
import { crc32, deflateSync } from 'node:zlib';
import { preprocessRgba } from '../../src/ml/preprocess.ts';

export const seed = 20261229;
export const width = 640, height = 480;
export const counts = [12, 32, 64] as const;
export const recipe = { labels: ['amber', 'blue'], epochs: 40, learningRate: 0.01 };

export const sha = (data: Uint8Array | string) => createHash('sha256').update(data).digest('hex');

function chunk(type: string, data: Buffer) {
  const bytes = Buffer.concat([Buffer.alloc(4), Buffer.from(type), data, Buffer.alloc(4)]);
  bytes.writeUInt32BE(data.length);
  bytes.writeUInt32BE(crc32(bytes.subarray(4, -4)), bytes.length - 4);
  return bytes;
}

// Opaque RGB PNG with fixed scanline filters. The spatial pattern, including
// its low-frequency colour, varies by image even after the app's 224px resize.
export function fixture(index: number) {
  let state = seed + index;
  const rows = Buffer.alloc((1 + 3 * width) * height);
  const rgba = new Uint8ClampedArray(width * height * 4);
  for (let y = 0, p = 0, q = 0; y < height; y++) {
    p++; // filter 0
    for (let x = 0; x < width; x++) {
      state ^= state << 13;
      state ^= state >>> 17;
      state ^= state << 5;
      const stripe = ((x + 11 * index + (index % 5) * y) >> 6) & 1;
      rgba[q++] = rows[p++] = (index < 32 ? 160 : 24) + stripe * 24 + (state & 63);
      rgba[q++] = rows[p++] = 32 + ((x + y + 17 * index) % 128) + ((state >>> 8) & 31);
      rgba[q++] = rows[p++] = (index < 32 ? 24 : 160) + stripe * 24 + ((state >>> 16) & 63);
      rgba[q++] = 255;
    }
  }
  const header = Buffer.alloc(13);
  header.writeUInt32BE(width);
  header.writeUInt32BE(height, 4);
  header.set([8, 2], 8);
  const bytes = Buffer.concat([
    Buffer.from('89504e470d0a1a0a', 'hex'), chunk('IHDR', header),
    chunk('IDAT', deflateSync(rows, { level: 1 })), chunk('IEND', Buffer.alloc(0)),
  ]);
  const input = preprocessRgba(rgba, width, height);
  return { bytes, inputSha256: sha(new Uint8Array(input.buffer)) };
}

// All larger sets are supersets. Indices 24–31 within each class are held out.
export function split(count: typeof counts[number]) {
  const test = count === 12 ? 2 : count / 8;
  return [0, 1].flatMap(label => (['train', 'test'] as const).flatMap(group =>
    Array.from({ length: group === 'train' ? count / 2 - test : test }, (_, i) => {
      const index = 32 * label + (group === 'test' ? 24 : 0) + i;
      return { index, label, split: group, name: `pattern-${index}.png` };
    })));
}
