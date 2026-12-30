import { useEffect, type ComponentProps } from 'react';
import type { WorkerResponse } from '../protocol';
import { Evaluation } from '../results/Evaluation';
import type { RunComparison } from '../results/run-comparison';
import { TryImage } from '../results/TryImage';
import { Icon } from './Icon';

export type Result = Extract<WorkerResponse, { type: 'result' }> & { comparison: RunComparison | null };

interface Props extends Pick<ComponentProps<typeof Evaluation>, 'samples' | 'onCorrect' | 'labels'> {
  result: Result;
  hasSyntheticImages: boolean;
  downloadModel: () => void;
}

function formatDuration(ms: number) {
  const seconds = ms / 1000;
  return seconds < 60 ? `${seconds.toFixed(1)}秒` : `${Math.floor(seconds / 60)}分${Math.round(seconds % 60)}秒`;
}

export function ResultPanel({ result, labels, samples, onCorrect, hasSyntheticImages, downloadModel }: Props) {
  const { summary, model, comparison } = result;
  const correct = summary.predictions.filter(item => item.actual === item.predicted).length;

  useEffect(() => {
    document.getElementById('result-heading')?.focus({ preventScroll: true });
    document.getElementById('top')?.scrollIntoView();
  }, []);

  return <section className="panel result-panel" id="result" aria-labelledby="result-heading">
    <div className="result-title">
      <h2 id="result-heading" tabIndex={-1}>評価結果<span><Icon kind="check" />モデルを書き出せます</span></h2>
      <a href="#dataset">クラスと画像へ</a>
    </div>
    <div className="result-overview">
      <div className="result-metrics">
        <div className="accuracy-metric">
          <span>評価用画像の正解率</span>
          <strong>{(summary.accuracy * 100).toFixed(1)}<small>%</small></strong>
          <p>{correct} / {summary.testCount}枚が正解</p>
        </div>
        <dl>
          <div><dt>学習 / 評価</dt><dd>{summary.trainingCount}枚 / {summary.testCount}枚</dd></div>
          <div><dt>学習回数</dt><dd>{summary.epochs}エポック</dd></div>
          <div><dt>処理時間</dt><dd>{formatDuration(summary.durationMs)}</dd></div>
        </dl>
      </div>
      <div className="model-export">
        <button type="button" className="button button-primary download-button" onClick={downloadModel}>
          <Icon kind="download" />モデル一式をダウンロード<span aria-hidden="true">ZIP</span>
        </button>
        <p>再読込を検証した完全なONNX、クラス名、入出力仕様、評価レポート、Python実行例、出典・ライセンスを含みます。</p>
      </div>
    </div>
    {hasSyntheticImages && <p className="sample-result-note">図形サンプルを含む結果です。実際の写真での精度は別途確認してください。</p>}
    <TryImage model={model} labels={labels} />
    <Evaluation labels={labels} samples={samples} predictions={summary.predictions}
      comparison={comparison} onCorrect={onCorrect} />
    <details className="verification-details">
      <summary>数値検証の詳細</summary>
      <dl className="verification-values">
        <div><dt>元モデルとの最大絶対誤差</dt><dd>{summary.nativeMaxAbsError.toExponential(3)}</dd></div>
        <div><dt>ONNX再読込時の最大絶対誤差</dt><dd>{summary.exportMaxAbsError.toExponential(3)}</dd></div>
        <div><dt>分類部分の重みの変化（L2）</dt><dd>{summary.weightDeltaL2.toExponential(3)}</dd></div>
        <div><dt>最初 / 最後の学習損失</dt><dd>{summary.losses.at(0)?.toFixed(5) ?? '—'} / {summary.losses.at(-1)?.toFixed(5) ?? '—'}</dd></div>
        <div><dt>実行バックエンド</dt><dd>{summary.backend}</dd></div>
        <div><dt>ONNXファイル</dt><dd>{(summary.modelBytes / 1024 / 1024).toFixed(2)} MiB</dd></div>
        <div className="hash-value"><dt>モデルのSHA-256</dt><dd>{summary.modelSha256}</dd></div>
      </dl>
      <p>この画面ではブラウザ内の独立したONNX実行と比較します。Python環境での比較用データは評価レポートに含まれます。</p>
    </details>
  </section>;
}
