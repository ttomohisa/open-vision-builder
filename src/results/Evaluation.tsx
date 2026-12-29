import { useState } from 'react';
import type { Prediction, Sample } from '../protocol';
import { ConfusionMatrix } from './ConfusionMatrix';
import type { ConfusionCell } from './confusion-matrix';
import type { RunComparison } from './run-comparison';
import { formatScore } from './scores';
import { LabelCorrection } from './LabelCorrection';
import './evaluation.css';

interface Props {
  labels: string[];
  predictions: Prediction[];
  comparison: RunComparison | null;
  samples: (Pick<Sample, 'id' | 'name' | 'split'> & { preview: string })[];
  onCorrect?: (id: string, label: number) => void;
}

type Filter = 'all' | 'mistakes' | 'changed' | ConfusionCell;

export function Evaluation({ labels, predictions, comparison, samples, onCorrect }: Props) {
  const [filter, setFilter] = useState<Filter>('mistakes');
  const [editing, setEditing] = useState<{ image: Props['samples'][number]; actual: number } | null>(null);
  const [expanded, setExpanded] = useState<string | null>(null);
  const selected = typeof filter === 'object' ? filter : null;
  const changes = comparison && 'previousPredictions' in comparison ? comparison.previousPredictions : null;

  // HTML and accessible names can collapse distinct runs of whitespace.
  const numbered = labels.some(label => label.length > 8)
    || new Set(labels.map(label => label.replace(/\s+/g, ' '))).size !== labels.length;
  const displayLabels = numbered ? labels.map((label, i) => `#${i + 1} ${label}`) : labels;

  function select(next: Filter) {
    setFilter(next);
    setExpanded(null);
  }

  // The dataset owns these URLs. Names can repeat, even within the same class.
  const images = new Map(samples.filter(sample => sample.split === 'test').map(sample => [sample.id, sample]));
  const rows = predictions.map((prediction, index) => ({
    prediction, image: images.get(prediction.id), number: index + 1, correct: prediction.actual === prediction.predicted,
    previous: changes?.get(prediction.id),
  }));
  const mistakes = rows.filter(row => !row.correct);
  const visible = selected
    ? rows.filter(({ prediction }) => prediction.actual === selected.actual && prediction.predicted === selected.predicted)
    : filter === 'changed' ? rows.filter(row => row.previous !== undefined)
    : filter === 'mistakes' ? mistakes : rows;

  return (
    <section className="evaluation" aria-labelledby="evaluation-heading">
      <div className="evaluation-heading">
        <h3 id="evaluation-heading">評価画像を確認</h3>
        <div role="group" aria-label="評価画像の絞り込み">
          <button type="button" aria-pressed={filter === 'all'} onClick={() => select('all')}>
            すべて <span>{rows.length}</span>
          </button>
          <button type="button" aria-pressed={filter === 'mistakes'} onClick={() => select('mistakes')}>
            誤分類のみ <span>{mistakes.length}</span>
          </button>
          {changes && <button type="button" aria-pressed={filter === 'changed'} disabled={!changes.size}
            onClick={() => select('changed')}>予測が変化 <span>{changes.size}</span></button>}
        </div>
      </div>
      {comparison && ('reason' in comparison
        ? <p className="comparison-note">{comparison.reason}前回とは比較せず、今回の結果を次の基準にします。</p>
        : <section className="run-comparison" aria-labelledby="comparison-heading">
            <h4 id="comparison-heading">前回の学習と比較</h4>
            <dl>
              <div><dt>前回の正解数</dt><dd>{comparison.previousCorrect} / {rows.length} 枚</dd></div>
              <div><dt>今回の正解数</dt><dd>{comparison.currentCorrect} / {rows.length} 枚</dd></div>
              <div><dt>誤り → 正解</dt><dd>{comparison.gained} 枚</dd></div>
              <div><dt>正解 → 誤り</dt><dd>{comparison.lost} 枚</dd></div>
            </dl>
            <p>{comparison.previousPredictions.size
              ? '「予測が変化」で、予測クラスが変わった画像だけを確認できます。'
              : '予測クラスが変わった画像はありません。'}</p>
          </section>)}
      <ConfusionMatrix labels={displayLabels} numbered={numbered} predictions={predictions} selected={selected}
        onSelect={cell => select(cell ?? 'all')} />
      {visible.length === 0 ? <p role="status" className="evaluation-empty">誤分類はありません。</p> :
        <ol aria-label="画像ごとの評価">
          {visible.map(({ prediction, image, number, correct, previous }) => (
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
                  <div><dt>正解</dt><dd>{displayLabels[prediction.actual]}</dd></div>
                  <div><dt>予測</dt><dd>{displayLabels[prediction.predicted]}</dd></div>
                  <div><dt>予測スコア</dt><dd>{formatScore(prediction.scores[prediction.predicted])}</dd></div>
                </dl>
                {previous !== undefined && <p className="previous-prediction">
                  前回の予測 <strong>{displayLabels[previous]}</strong>（{previous === prediction.actual ? '正解' : '誤り'}）
                </p>}
                {image && <button type="button" className="text-button correct-label" aria-haspopup="dialog"
                  aria-label={`評価画像${number}の正解ラベルを訂正`} disabled={!onCorrect}
                  onClick={() => setEditing({ image, actual: prediction.actual })}>正解ラベルを訂正</button>}
              </div>
            </li>
          ))}
        </ol>}
      {editing && <LabelCorrection labels={displayLabels} actual={editing.actual} image={editing.image} imageCount={samples.length}
        lastInClass={predictions.filter(item => item.actual === editing.actual).length === 1}
        disabled={!onCorrect} onCancel={() => setEditing(null)}
        onConfirm={label => onCorrect?.(editing.image.id, label)} />}
    </section>
  );
}
