import type { Prediction } from '../protocol';

export type ConfusionCell = Pick<Prediction, 'actual' | 'predicted'>;

export function confusionMatrix(classCount: number, predictions: readonly ConfusionCell[]) {
  const counts = Array.from({ length: classCount }, () => Array<number>(classCount).fill(0));
  for (const { actual, predicted } of predictions) counts[actual][predicted]++;
  return counts;
}
