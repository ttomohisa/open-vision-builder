import { useRef } from 'react';
import { confusionMatrix, type ConfusionCell } from './confusion-matrix';
import './confusion-matrix.css';

interface Props {
  labels: string[];
  predictions: ConfusionCell[];
  selected: ConfusionCell | null;
  onSelect: (cell: ConfusionCell | null) => void;
}

export function ConfusionMatrix({ labels, predictions, selected, onSelect }: Props) {
  const counts = confusionMatrix(labels.length, predictions);
  const selectedButton = useRef<HTMLButtonElement>(null);
  // Give long, potentially identical prefixes unambiguous keys on both axes.
  const numbered = labels.some(label => label.length > 8);
  const axis = (index: number) => numbered ? `#${index + 1}` : labels[index];

  return (
    <>
      <p>クラス別の正解数 / 評価枚数</p>
      <dl className="evaluation-totals">
        {counts.map((row, index) => <div key={index}>
          <dt>{numbered && <span className="matrix-key">{axis(index)}</span>}{labels[index]}</dt>
          <dd>{row[index]} / {row.reduce((sum, count) => sum + count)} 枚</dd>
        </div>)}
      </dl>
      <div className="confusion-matrix">
        <div className="matrix-heading">
          <h4 id="matrix-heading">混同行列</h4>
          <span className="matrix-match">一致</span>
          <span className="matrix-mistake">誤分類</span>
        </div>
        <div className="matrix-scroll">
          <table aria-labelledby="matrix-heading">
            <thead>
              <tr>
                <th className="matrix-axes">正解 ↓　予測 →</th>
                {labels.map((label, index) =>
                  <th key={index} scope="col" title={label} aria-label={`予測 ${label}`}>{axis(index)}</th>)}
              </tr>
            </thead>
            <tbody>
              {counts.map((row, actual) => (
                <tr key={actual}>
                  <th scope="row" title={labels[actual]} aria-label={`正解 ${labels[actual]}`}>{axis(actual)}</th>
                  {row.map((count, predicted) => {
                    const pressed = selected?.actual === actual && selected.predicted === predicted;
                    return (
                      <td key={predicted}>
                        <button type="button" ref={pressed ? selectedButton : null}
                          className={actual === predicted ? 'matrix-match' : 'matrix-mistake'}
                          disabled={count === 0} aria-pressed={pressed}
                          aria-label={`正解 ${labels[actual]}、予測 ${labels[predicted]}、${count}枚`}
                          onClick={() => onSelect(pressed ? null : { actual, predicted })}>
                          {count}
                        </button>
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="matrix-selection">
          <p role="status">
            {selected
              ? <>正解 <strong>{labels[selected.actual]}</strong> → 予測 <strong>{labels[selected.predicted]}</strong> · {counts[selected.actual][selected.predicted]}枚</>
              : '枚数を選ぶと、該当する画像に絞り込めます。'}
          </p>
          {selected && <button type="button" className="text-button" onClick={() => {
            selectedButton.current?.focus();
            onSelect(null);
          }}>選択を解除</button>}
        </div>
      </div>
    </>
  );
}
