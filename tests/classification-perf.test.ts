import { describe, expect, it } from 'vitest';
import { counts, fixture, split } from '../scripts/classification-perf/fixtures.ts';

describe('classification performance inputs', () => {
  it('keeps balanced, disjoint, nested splits as the case grows', () => {
    for (const [i, count] of counts.entries()) {
      const rows = split(count);
      expect(new Set(rows.map(item => item.index)).size).toBe(count);
      expect(rows).toHaveLength(count);
      for (const label of [0, 1]) {
        expect(rows.filter(item => item.label === label && item.split === 'test')).toHaveLength([2, 4, 8][i]);
        expect(rows.filter(item => item.label === label && item.split === 'train')).toHaveLength([4, 12, 24][i]);
      }
      if (i) expect(rows).toEqual(expect.arrayContaining(split(counts[i - 1])));
    }
  });

  it('reproduces bytes and changes the real preprocessed tensor, including within a class', () => {
    const first = fixture(0);
    expect(first.bytes.equals(fixture(0).bytes)).toBe(true);
    expect(new Set([first, fixture(1), fixture(24)].map(item => item.inputSha256)).size).toBe(3);
  });
});
