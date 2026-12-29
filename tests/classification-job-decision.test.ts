import { expect, it } from 'vitest';
import { effects, guard } from '../scripts/classification-job-cache/decision';

function cases(rss = 1e9, save = 500) {
  return Array.from({ length: 4 }, () => ({
    peak: { rss: rss as number | null, pageHeap: 128 }, ms: { save, edit: 1750, reload: 500, backup: 500, restore: 500, cancel: 250 },
  }));
}

it('uses the median for each operation, the worst interruption and the peak RSS difference', () => {
  const a = cases(), b = cases(1e9 + guard.rssDelta, 750);
  b[0].ms.edit = b[1].ms.edit = b[2].ms.edit = 2000;
  b[3].ms.edit = 5000;
  expect(effects(a, b).outside).toEqual([]);
  b[0].ms.save++;
  b[1].ms.save++;
  b[2].ms.edit++;
  b[3].ms.cancel++;
  b[3].peak.rss!++;
  expect(effects(a, b).outside).toEqual(['save', 'edit', 'cancel', 'memory']);
});

it('never treats missing operations, memory or incomplete pairs as passing', () => {
  const a = cases(), b = cases();
  a[0].peak.rss = null;
  expect(effects(a, b).outside).toEqual(['memory']);
  expect(() => effects(a.slice(1), b)).toThrow();
  b[0].ms.restore = NaN;
  expect(() => effects(a, b)).toThrow('Missing measurement');
});
