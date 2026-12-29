import type { Prediction, Sample } from '../protocol';

type Answer = Pick<Prediction, 'actual' | 'predicted' | 'inputSha256'>;
export interface RunSnapshot {
  labels: readonly string[];
  backboneSha256: string;
  answers: ReadonlyMap<string, Answer>;
  files: WeakMap<Blob, string>;
}

export type RunComparison = { reason: string } | {
  previousCorrect: number;
  currentCorrect: number;
  gained: number;
  lost: number;
  previousPredictions: ReadonlyMap<string, number>;
};

export function snapshotRun(labels: string[], samples: readonly Sample[],
  result: { backboneSha256: string; summary: { predictions: Prediction[] } }): RunSnapshot {
  // A project keeps the same immutable Blob across edits. Weak keys let removed images
  // go, and reject a different original even if resizing yielded the same input.
  const files = new WeakMap<Blob, string>();
  for (const sample of samples) if (sample.split === 'test') files.set(sample.file, sample.id);
  const answers = new Map<string, Answer>();
  for (const { id, actual, predicted, inputSha256 } of result.summary.predictions) {
    answers.set(id, { actual, predicted, inputSha256 });
  }
  return { labels: [...labels], backboneSha256: result.backboneSha256, answers, files };
}

// Also used while editing, before the next successful run supplies input hashes.
export function evaluationChange(previous: RunSnapshot, labels: readonly string[], samples: readonly Sample[]) {
  if (labels.length !== previous.labels.length || labels.some((name, i) => name !== previous.labels[i])) {
    return 'クラス名または順序が変わりました。';
  }
  const tests = samples.filter(sample => sample.split === 'test');
  if (tests.length !== previous.answers.size || tests.some(({ file, id }) =>
    previous.files.get(file) !== id || !previous.answers.has(id))) {
    return '評価画像が変わりました。';
  }
  if (tests.some(({ id, label }) => previous.answers.get(id)?.actual !== label)) {
    return '評価画像の正解ラベルが変わりました。';
  }
  return null;
}

const verifiedHash = (value: string) => typeof value === 'string' && /^[0-9a-f]{64}$/.test(value);

export function compareRuns(previous: RunSnapshot, current: RunSnapshot, samples: readonly Sample[]): RunComparison {
  const reason = evaluationChange(previous, current.labels, samples);
  if (reason) return { reason };
  if (!verifiedHash(previous.backboneSha256) || !verifiedHash(current.backboneSha256)) {
    return { reason: '基盤ONNXの版を確認できません。' };
  }
  if (previous.backboneSha256 !== current.backboneSha256) return { reason: '基盤ONNXの版が変わりました。' };

  const unknown = { reason: '同じ評価画像か確認できません。' };
  if (!current.answers.size || previous.answers.size !== current.answers.size) return unknown;
  let previousCorrect = 0, currentCorrect = 0, gained = 0, lost = 0;
  const previousPredictions = new Map<string, number>();
  for (const [id, answer] of current.answers) {
    const before = previous.answers.get(id);
    if (!before || before.actual !== answer.actual || !verifiedHash(before.inputSha256)
      || !verifiedHash(answer.inputSha256)) return unknown;
    if (before.inputSha256 !== answer.inputSha256) return { reason: '評価画像の内容が変わりました。' };
    const wasCorrect = before.predicted === answer.actual;
    const correct = answer.predicted === answer.actual;
    if (wasCorrect) previousCorrect++;
    if (correct) currentCorrect++;
    if (!wasCorrect && correct) gained++;
    if (wasCorrect && !correct) lost++;
    if (before.predicted !== answer.predicted) previousPredictions.set(id, before.predicted);
  }
  return { previousCorrect, currentCorrect, gained, lost, previousPredictions };
}
