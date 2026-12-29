import assert from 'node:assert/strict';

export const guard = { rssDelta: 128 * 2 ** 20, operationMs: 2_000, slackMs: 250, slackFraction: 0.15, cancelMs: 250 };
export const operations = ['save', 'edit', 'reload', 'backup', 'restore'] as const;
type Row = { ms: Record<string, number>; peak: { rss: number | null; pageHeap: number | null } };

export function range(values: number[]) {
  assert(values.length && values.every(v => Number.isFinite(v) && v >= 0), 'Missing measurement');
  const sorted = [...values].sort((a, b) => a - b);
  const i = (sorted.length - 1) / 2;
  return [sorted[0], (sorted[Math.floor(i)] + sorted[Math.ceil(i)]) / 2, sorted.at(-1)!];
}

export function effects(a: Row[], b: Row[]) {
  assert(a.length === 4 && b.length === 4);
  const outside: string[] = [];
  const storage = Object.fromEntries(operations.map(name => {
    const A = range(a.map(row => row.ms[name])), B = range(b.map(row => row.ms[name]));
    if (B[1] > guard.operationMs || B[1] - A[1] > Math.max(guard.slackMs, guard.slackFraction * A[1])) outside.push(name);
    return [name, { A, B }];
  }));
  const cancel = { A: range(a.map(row => row.ms.cancel)), B: range(b.map(row => row.ms.cancel)) };
  if (cancel.B[2] > guard.cancelMs) outside.push('cancel');
  const peak = (rows: Row[]) => rows.every(r => r.peak.rss !== null && r.peak.pageHeap !== null)
    ? Math.max(...rows.map(r => r.peak.rss!)) : null;
  const A = peak(a), B = peak(b);
  const delta = A === null || B === null ? null : B - A;
  if (delta === null || delta > guard.rssDelta) outside.push('memory');
  return { storage, cancel, rssDelta: delta, outside };
}
