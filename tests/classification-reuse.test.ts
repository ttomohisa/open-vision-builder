import { readFileSync } from 'node:fs';
import { describe, expect, it, vi } from 'vitest';
import { featureStore } from '../scripts/classification-reuse/cache.ts';
import { connectTab, instrument } from '../scripts/classification-reuse/instrument.ts';
import { comparePairs, order, type Case, type Mode } from '../scripts/classification-reuse/comparison.ts';

const vector = () => Promise.resolve(Float32Array.of(4, 5));

describe('per-tab frozen features', () => {
  it('matches the preprocessed input and verified model, and replaces only on a full success', async () => {
    const first = featureStore(undefined, 'model', 'pre', 2);
    const infer = vi.fn(vector);
    await first.get('a', infer);
    await first.get('b', infer);
    const next = featureStore(structuredClone(first.next), 'model', 'pre', 2);
    expect(await next.get('b', infer)).toEqual(Float32Array.of(4, 5));
    await next.get('c', infer);
    expect(next.next.hits).toBe(1);
    expect(infer).toHaveBeenCalledTimes(3);
    expect([...next.next.vectors.keys()]).toEqual(['b', 'c']);
    expect([...first.next.vectors.keys()]).toEqual(['a', 'b']);
    await expect(next.get('b', infer)).rejects.toThrow('input set');
    await featureStore(first.next, 'changed', 'pre', 2).get('a', infer);
    await featureStore(first.next, 'model', 'changed', 2).get('a', infer);
    expect(infer).toHaveBeenCalledTimes(5);
  });

  it('will not reuse a malformed feature or publish a non-finite result', async () => {
    const first = featureStore(undefined, 'm', 'p', 2);
    first.next.vectors.set('x', Float32Array.of(1));
    first.next.vectors.set('y', Float32Array.of(1, NaN));
    const next = featureStore(first.next, 'm', 'p', 2);
    await next.get('x', vector);
    await next.get('y', vector);
    expect(next.next.hits).toBe(0);
    await expect(next.get('z', async () => Float32Array.of(0, Infinity))).rejects.toThrow('Invalid');
    expect(next.next.vectors.size).toBe(2);
    for (let i = 2; i < 64; i++) await next.get(String(i), vector);
    await expect(next.get('extra', vector)).rejects.toThrow('input set');
  });

  it('keeps a terminated worker or a mismatched job from replacing the previous snapshot', () => {
    class FakeWorker extends EventTarget {
      sent?: unknown;
      postMessage(message: unknown) { this.sent = structuredClone(message); }
      terminate() {}
    }
    vi.stubGlobal('Worker', FakeWorker);
    vi.stubGlobal('window', globalThis);
    try {
      connectTab();
      const send = (id: number) => {
        const worker = new Worker('unused');
        worker.postMessage({ type: 'run', id });
        return worker;
      };
      const deliver = (worker: Worker, id: number) => worker.dispatchEvent(new MessageEvent('message', {
        data: { type: 'result', id, snapshot: { vectors: new Map([[String(id), Float32Array.of(1)]]), hits: 0 } },
      }));
      const first = send(1);
      deliver(first, 1);
      first.terminate();
      const stale = send(2);
      deliver(stale, 3);
      stale.terminate();
      deliver(stale, 2);
      const last = send(4) as unknown as FakeWorker;
      expect(window.__reuse).toEqual({ hits: 0, bytes: 4, entries: 1, publications: 1 });
      expect(last.sent).toMatchObject({ snapshot: { vectors: new Map([['1', Float32Array.of(1)]]) } });
    } finally {
      delete window.__reuse;
      vi.unstubAllGlobals();
    }
  });

  it('instruments only the sample inference after the real duplicate check', () => {
    const worker = readFileSync('src/worker.ts', 'utf8');
    const modified = instrument(worker, 'test');
    expect(modified.indexOf('store.get(imageHash')).toBeGreaterThan(modified.indexOf('seenImages.add(imageHash)'));
    expect(modified).toContain('await infer(fresh, model.manifest.input.name, sample.input)');
    expect(modified).toContain('await infer(session, manifest.input.name, referenceInput)');
    expect(modified).toContain('await trainHead(');
    expect(() => instrument(worker + worker, 'test')).toThrow();
    expect(() => instrument(worker.replace('seenImages.add(imageHash);', ''), 'test')).toThrow();
  });
});

function cases(): Case[] {
  return order.flatMap((modes, i) => [...modes].map(mode => {
    const timing = { hits: 0, vectorBytes: 0, frameP95: 100, frameMax: 500, worker: { features: 1 } };
    return {
      count: 64, mode: mode as Mode, pair: i + 1, peak: { rss: 2 ** 31, pageHeap: 1 },
      first: { ...timing, total: mode === 'A' ? 10000 : 11000 },
      repeat: { ...timing, total: mode === 'A' ? 10000 : 8000 },
    };
  }));
}

describe('paired comparison', () => {
  it('accepts the exact boundaries and rejects missing cases or shuffled arms', () => {
    const rows = cases();
    expect(comparePairs(64, rows).outside).toEqual([]);
    expect(() => comparePairs(64, rows.slice(1))).toThrow();
    expect(() => comparePairs(64, rows.reverse())).toThrow();
  });

  it('takes the midpoint of the two central paired effects and includes losses', () => {
    const rows = cases();
    for (const row of rows) row.repeat.total =
      (row.mode === 'A' ? [5000, 22000, 14000, 3000] : [6000, 10000, 12000, 1000])[row.pair - 1];
    const result = comparePairs(64, rows);
    expect(result.gains).toEqual([-1000, 12000, 2000, 2000]);
    expect(result.savedMs).toEqual([-1000, 2000, 12000]);
    expect(result.fraction[1]).toBeCloseTo((12 / 22 + 2 / 14) / 2);
    expect(result.wins).toBe(3);
  });

  it('reports missing RSS, regressions and outliers independently of savings', () => {
    const rows = cases();
    for (const row of rows.filter(r => r.mode === 'B')) {
      row.first.total++;
      row.repeat.total = 10001;
    }
    rows[1].peak.rss = null;
    rows[1].repeat.frameMax++;
    rows[1].first.frameP95++;
    expect(comparePairs(64, rows).outside).toEqual([
      'savedMs', 'fraction', 'wins', 'firstRatio', 'repeat', 'rss', 'frameP95', 'frameMax',
    ]);
  });
});
