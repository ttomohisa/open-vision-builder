import { useLayoutEffect, useRef, useState } from 'react';
import { MAX_IMAGES } from '../project-images';
import './label-correction.css';

interface Props {
  labels: string[];
  actual: number;
  image: { name: string; preview: string };
  imageCount: number;
  lastInClass: boolean;
  disabled: boolean;
  onCancel: () => void;
  onConfirm: (label: number) => void;
}

export function LabelCorrection({ labels, actual, image, imageCount, lastInClass, disabled, onCancel, onConfirm }: Props) {
  const dialog = useRef<HTMLDialogElement>(null);
  // A prediction is not a suggested ground truth. Require an explicit choice.
  const [choice, setChoice] = useState<number | null>(null);
  useLayoutEffect(() => {
    const element = dialog.current!;
    element.showModal();
    return () => element.close();
  }, []);

  return (
    <dialog className="label-correction" ref={dialog} aria-labelledby="correction-title"
      aria-describedby="correction-note" onCancel={onCancel}>
      <h3 id="correction-title">正解ラベルを訂正</h3>
      <p>ラベルの付け間違いがあるときだけ変更してください。画像は評価用のままです。</p>
      <div className="correction-image">
        <img src={image.preview} alt="訂正する評価画像" />
        <div><p>{image.name}</p>現在の正解　<strong>{labels[actual]}</strong></div>
      </div>
      <fieldset disabled={disabled}>
        <legend>新しい正解ラベル</legend>
        {labels.map((label, index) => index !== actual && (
          <label key={index}>
            <input type="radio" name="correct-label" checked={choice === index} onChange={() => setChoice(index)} />
            {label}
          </label>
        ))}
      </fieldset>
      <div id="correction-note">
        {lastInClass && <p>
          「{labels[actual]}」の評価画像が0枚になります。再学習には、このクラスの評価画像を追加してください。
          {imageCount >= MAX_IMAGES && `現在は上限の${MAX_IMAGES}枚です。追加するには1枚分の空きが必要です。`}
        </p>}
        <p>確定すると今の学習結果と1枚判定が消えます。モデルが必要な場合は、先にダウンロードしてください。</p>
      </div>
      <div className="correction-actions">
        <button className="button button-secondary" type="button" onClick={onCancel}>キャンセル</button>
        <button className="button button-primary" type="button" disabled={disabled || choice === null}
          onClick={() => { if (choice !== null) onConfirm(choice); }}>訂正を確定</button>
      </div>
    </dialog>
  );
}
