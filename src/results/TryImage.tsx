import { useEffect, useRef, useState } from 'react';
import type { InferenceReply, InferenceRequest } from './inference.worker';
import { classify, formatScore } from './scores';
import './try-image.css';

type Trial =
  | { status: 'pending'; name: string }
  | { status: 'ready'; file: File; scores: number[]; predicted: number }
  | { status: 'error'; message: string };

function Preview({ file, clear }: { file: File; clear: () => void }) {
  const image = useRef<HTMLImageElement>(null);
  useEffect(() => {
    const url = URL.createObjectURL(file);
    image.current!.src = url;
    return () => URL.revokeObjectURL(url);
  }, [file]);
  return (
    <figure>
      <img ref={image} alt="選んだ画像" />
      <figcaption>
        {file.name}<br />
        <button type="button" className="text-button" onClick={clear}>判定をクリア</button>
      </figcaption>
    </figure>
  );
}

export function TryImage({ model, labels }: { model: ArrayBuffer; labels: string[] }) {
  const [trial, setTrial] = useState<Trial | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const choose = useRef<HTMLButtonElement>(null);
  const inference = useRef<{ worker: Worker; pending: boolean } | null>(null);
  const requestId = useRef(0);

  function dispose() {
    const active = inference.current;
    inference.current = null;
    if (!active) return;
    // A dispose message can wait forever behind a stalled worker script or WASM load.
    // Stop in-flight work with its private WASM heap. An idle session can release normally.
    if (active.pending) active.worker.terminate();
    else active.worker.postMessage({ type: 'dispose' } satisfies InferenceRequest);
  }

  useEffect(() => dispose, [model]);

  function clear() {
    dispose();
    setTrial(null);
    choose.current?.focus();
  }

  function predict(file: File) {
    const id = ++requestId.current;
    setTrial({ status: 'pending', name: file.name });
    function fail() {
      if (id !== requestId.current) return;
      inference.current?.worker.terminate();
      inference.current = null;
      setTrial({ status: 'error', message: '判定を開始できませんでした。もう一度お試しください。' });
    }
    try {
      if (!inference.current) {
        const worker = new Worker(new URL('./inference.worker.ts', import.meta.url), { type: 'module' });
        inference.current = { worker, pending: false };
        // Structured clone once per model. Never transfer the training result's buffer.
        worker.postMessage({ type: 'load', model } satisfies InferenceRequest);
      }
      const active = inference.current;
      const { worker } = active;
      active.pending = true;
      worker.onerror = event => {
        event.preventDefault();
        if (inference.current === active) fail();
      };
      worker.onmessageerror = () => { if (inference.current === active) fail(); };
      worker.onmessage = ({ data }: MessageEvent<InferenceReply>) => {
        if (inference.current !== active || id !== requestId.current || data.id !== id) return;
        active.pending = false;
        worker.onmessage = null;
        if ('error' in data) {
          // ORT caches a failed WASM initialization in this worker. Retry in a fresh one.
          if (data.stage === 'inference') dispose();
          setTrial({ status: 'error', message: data.error });
          return;
        }
        try {
          setTrial({ status: 'ready', file, ...classify(data.logits, labels.length) });
        } catch {
          dispose();
          setTrial({ status: 'error', message: 'モデルの出力とクラスを確認できませんでした。' });
        }
      };
      worker.postMessage({ type: 'predict', id, file } satisfies InferenceRequest);
    } catch {
      fail();
    }
  }

  return (
    <section className="try-image" aria-labelledby="try-heading">
      <div className="try-heading">
        <div>
          <h3 id="try-heading">新しい画像で試す</h3>
          <p>PNG・JPEG・WebP · 20 MiB / 16 MPまで</p>
        </div>
        <button ref={choose} type="button" className="button button-secondary" onClick={() => input.current?.click()}>
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" aria-hidden="true">
            <rect x="3" y="3" width="18" height="18" rx="3" /><circle cx="8" cy="8" r="1.5" /><path d="m4 17 5-5 4 4 3-3 5 5" />
          </svg>
          {trial ? '別の画像を選ぶ' : '画像を1枚選ぶ'}
        </button>
        <input hidden ref={input} type="file" accept="image/png,image/jpeg,image/webp" aria-label="判定する画像を選択"
          onChange={event => {
            const file = event.currentTarget.files?.[0];
            event.currentTarget.value = '';
            if (file) predict(file);
          }} />
      </div>
      <p>この端末で判定します。画像は学習・評価に使わず、保存もしません。</p>
      <div role="status">
        {trial?.status === 'pending' && <p className="try-pending">{trial.name} を判定中…</p>}
        {trial?.status === 'ready' && <div className="try-output">
          <Preview file={trial.file} clear={clear} />
          <div>
            <p className="try-prediction">予測クラス <strong>{labels[trial.predicted]}</strong></p>
            <ul aria-label="クラス別スコア">
              {trial.scores.map((score, index) => (
                <li key={index} className={index === trial.predicted ? 'try-highest' : ''}>
                  <span>{labels[index]}</span><strong>{formatScore(score)}</strong>
                  <meter min="0" max="1" value={score} aria-label={`${labels[index]}のスコア`} />
                </li>
              ))}
            </ul>
            <p>スコアはこの1枚に対するモデルの出力です。</p>
          </div>
        </div>}
      </div>
      {trial?.status === 'error' && <p role="alert" className="inline-error">{trial.message}</p>}
      {trial && trial.status !== 'ready' && (
        <button type="button" className="text-button" onClick={clear}>
          {trial.status === 'pending' ? '判定を中止' : '判定をクリア'}
        </button>
      )}
    </section>
  );
}
