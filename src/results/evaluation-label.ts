import type { Sample } from '../protocol';

export function correctEvaluationLabel<T extends Sample>(
  samples: readonly T[], id: string, label: number, classCount: number,
): T[] | null {
  if (!Number.isInteger(label) || label < 0 || label >= classCount) return null;
  const index = samples.findIndex(sample => sample.id === id && sample.split === 'test');
  if (index < 0 || samples[index].label === label) return null;

  const next = [...samples];
  next[index] = { ...samples[index], label };
  return next;
}
