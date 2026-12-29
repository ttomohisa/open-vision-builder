import { useState } from 'react';
import type { Prediction, Sample } from '../protocol';
import { formatScore } from './scores';
import { LabelCorrection } from './LabelCorrection';
import './evaluation.css';

interface Props {
  labels: string[];
  predictions: Prediction[];
  samples: (Pick<Sample, 'id' | 'name' | 'split'> & { preview: string })[];
  onCorrect?: (id: string, label: number) => void;
}

export function Evaluation({ labels, predictions, samples, onCorrect }: Props) {
  const [mistakesOnly, setMistakesOnly] = useState(true);
  const [editing, setEditing] = useState<{ image: Props['samples'][number]; actual: number } | null>(null);
  const [expanded, setExpanded] = useState<string | null>(null);
  // The dataset owns these URLs. Names can repeat, even within the same class.
  const images = new Map(samples.filter(sample => sample.split === 'test').map(sample => [sample.id, sample]));
  const totals = labels.map(() => ({ correct: 0, count: 0 }));
  const rows = predictions.map((prediction, index) => {
    const { actual, predicted, id } = prediction;
    const correct = actual === predicted;
    totals[actual].count++;
    if (correct) totals[actual].correct++;
    return { prediction, image: images.get(id), number: index + 1, correct };
  });
  const mistakes = rows.filter(row => !row.correct);
  const visible = mistakesOnly ? mistakes : rows;

  return (
    <section className="evaluation" aria-labelledby="evaluation-heading">
      <div className="evaluation-heading">
        <h3 id="evaluation-heading">評価画像を確認</h3>
        <div role="group" aria-label="評価画像の絞り込み">
          <button type="button" aria-pressed={!mistakesOnly} onClick={() => setMistakesOnly(false)}>
            すべて <span>{rows.length}</span>
          </button>
          <button type="button" aria-pressed={mistakesOnly} onClick={() => setMistakesOnly(true)}>
            誤分類のみ <span>{mistakes.length}</span>
          </button>
        </div>
      </div>
      <p>クラス別の正解数 / 評価枚数</p>
      <dl className="evaluation-totals">
        {totals.map(({ correct, count }, index) => <div key={index}>
          <dt>{labels[index]}</dt><dd>{correct} / {count} 枚</dd>
        </div>)}
      </dl>
      {visible.length === 0 ? <p role="status" className="evaluation-empty">誤分類はありません。</p> :
        <ol aria-label="画像ごとの評価">
          {visible.map(({ prediction, image, number, correct }) => (
            <li key={prediction.id} value={number}>
              {image ? (
                <button type="button" className="evaluation-photo" aria-expanded={expanded === image.id}
                  aria-label={`評価画像${number}を${expanded === image.id ? '縮小' : '拡大'}`}
                  onClick={() => setExpanded(expanded === image.id ? null : image.id)}>
                  <img src={image.preview} loading="lazy" alt={`評価画像${number}`} />
                  <span aria-hidden="true">{expanded === image.id ? '−' : '＋'}</span>
                </button>
              ) : <span>画像なし</span>}
              <div>
                <div className="evaluation-file">
                  <span>{image?.name ?? prediction.id}</span>
                  <strong className={correct ? 'match' : 'mistake'}>{correct ? '一致' : '誤分類'}</strong>
                </div>
                <dl>
                  <div><dt>正解</dt><dd>{labels[prediction.actual]}</dd></div>
                  <div><dt>予測</dt><dd>{labels[prediction.predicted]}</dd></div>
                  <div><dt>予測スコア</dt><dd>{formatScore(prediction.scores[prediction.predicted])}</dd></div>
                </dl>
                {image && <button type="button" className="text-button correct-label" aria-haspopup="dialog"
                  aria-label={`評価画像${number}の正解ラベルを訂正`} disabled={!onCorrect}
                  onClick={() => setEditing({ image, actual: prediction.actual })}>正解ラベルを訂正</button>}
              </div>
            </li>
          ))}
        </ol>}
      {editing && <LabelCorrection labels={labels} actual={editing.actual} image={editing.image}
        lastInClass={predictions.filter(item => item.actual === editing.actual).length === 1}
        disabled={!onCorrect} onCancel={() => setEditing(null)}
        onConfirm={label => onCorrect?.(editing.image.id, label)} />}
    </section>
  );
}
