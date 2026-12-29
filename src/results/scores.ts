import type { Prediction } from '../protocol';

/** Match the evaluation worker's softmax and first-maximum tie break in model label order. */
export function classify(logits: Float32Array, classCount: number): Pick<Prediction, 'predicted' | 'scores'> {
  if (classCount < 2 || logits.length !== classCount || !logits.every(Number.isFinite)) {
    throw new Error('分類モデルの出力を確認できませんでした。');
  }
  const max = Math.max(...logits);
  const exp = Array.from(logits, value => Math.exp(value - max));
  const total = exp.reduce((a, b) => a + b, 0);
  const scores = exp.map(value => value / total);
  return { predicted: scores.indexOf(Math.max(...scores)), scores };
}

export function formatScore(score: number) {
  return `${(score * 100).toFixed(1)}%`;
}
