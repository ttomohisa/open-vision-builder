import assert from 'node:assert/strict';

export type Mode = 'A' | 'B';
export type Timing = {
  total: number;
  worker: Record<string, number>;
  hits: number;
  vectorBytes: number;
  frameP95: number;
  frameMax: number;
};
export type Case = {
  count: number; pair: number; mode: Mode;
  first: Timing; repeat: Timing;
  peak: { rss: number | null; pageHeap: number | null };
};

export const order = ['AB', 'BA', 'BA', 'AB'] as const;
export const criteria = {
  minMs: 2000, minFraction: 0.20, minWins: 3, maxColdRatio: 1.1, repeatMs: 10_000,
  maxRss: 2 * 2 ** 30, frameP95: 100, frameMax: 500, cancelMs: 250,
};

function range(xs: number[]) {
  assert(xs.length && xs.every(Number.isFinite));
  const sorted = [...xs].sort((a, b) => a - b);
  const m = (sorted.length - 1) / 2;
  return [sorted[0], (sorted[Math.floor(m)] + sorted[Math.ceil(m)]) / 2, sorted.at(-1)!];
}

function peak(xs: (number | null)[]) {
  return xs.every(v => v !== null) ? Math.max(...xs) : null;
}

function describe(cases: Case[]) {
  function times(which: 'first' | 'repeat') {
    const passes = cases.map(c => c[which]);
    return {
      total: range(passes.map(t => t.total)),
      features: range(passes.map(t => t.worker.features)),
      hits: passes.map(t => t.hits),
      vectorBytes: Math.max(...passes.map(t => t.vectorBytes)),
    };
  }
  const all = cases.flatMap(c => [c.first, c.repeat]);
  return {
    first: times('first'), repeat: times('repeat'),
    frameP95: Math.max(...all.map(t => t.frameP95)), frameMax: Math.max(...all.map(t => t.frameMax)),
    rss: peak(cases.map(c => c.peak.rss)), pageHeap: peak(cases.map(c => c.peak.pageHeap)),
  };
}

// Calculate per-pair effects before taking the median. Do not subtract
// marginal medians, pool counts or throw away a slow/negative observation.
export function comparePairs(count: number, cases: Case[]) {
  assert.equal(cases.length, 2 * order.length);
  assert(cases.every(c => c.count === count));
  const pairs = order.map((modes, i) => {
    const pair = cases.slice(2 * i, 2 * i + 2);
    assert(pair.every((c, j) => c.pair === i + 1 && c.mode === modes[j]), 'Out-of-order or missing case');
    const [a, b] = modes === 'AB' ? pair : pair.reverse();
    const x = a.repeat.total, y = b.repeat.total;
    assert(x > 0 && y > 0);
    return { a, b, ms: x - y, fraction: (x - y) / x };
  });
  const A = describe(pairs.map(p => p.a)), B = describe(pairs.map(p => p.b));
  const gains = pairs.map(p => p.ms);
  const wins = gains.filter(ms => ms > 0).length;
  const savedMs = range(gains), fraction = range(pairs.map(p => p.fraction));
  const coldRatio = B.first.total[1] / A.first.total[1];
  const outside: string[] = [];
  if (count === 64) {
    if (savedMs[1] < criteria.minMs) outside.push('savedMs');
    if (fraction[1] < criteria.minFraction) outside.push('fraction');
    if (wins < criteria.minWins) outside.push('wins');
  }
  if (!(coldRatio <= criteria.maxColdRatio)) outside.push('firstRatio');
  if (B.repeat.total[1] > criteria.repeatMs) outside.push('repeat');
  if (B.rss === null || B.rss > criteria.maxRss) outside.push('rss');
  if (!(B.frameP95 <= criteria.frameP95)) outside.push('frameP95');
  if (!(B.frameMax <= criteria.frameMax)) outside.push('frameMax');
  return { count, A, B, gains, savedMs, fraction, wins, coldRatio, outside };
}
