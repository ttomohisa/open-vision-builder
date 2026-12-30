import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { ImageRows } from './workspace/ImageRows';
import { Icon } from './workspace/Icon';
import { ResultPanel, type Result } from './workspace/ResultPanel';
import { correctEvaluationLabel } from './results/evaluation-label';
import { compareRuns, evaluationChange, snapshotRun, type RunSnapshot } from './results/run-comparison';
import type { Sample, Split, WorkerRequest, WorkerResponse } from './protocol';
import { fitsProjectZip, MAX_IMAGES, validateImageSelection } from './project-images';
import { checkRestoredImageDimensions, exportClassificationProject, importClassificationProject, MAX_PROJECT_ARCHIVE_BYTES } from './project-backup';
import { DraftConflictError, describeStorage, loadWorkingDraft, requestPersistentStorage, saveWorkingDraft } from './local-draft';
import type { LoadedDraft, WorkingDraft } from './local-draft';

const INITIAL_LABELS = ['クラス1', 'クラス2'];
const INITIAL_EPOCHS = '40';
const INITIAL_LEARNING_RATE = '0.01';
const AUTOSAVE_DELAY_MS = 700;
type PreviewSample = Sample & { preview: string; synthetic: boolean };
type Progress = Extract<WorkerResponse, { type: 'progress' }>;
type BuildInfo = { commit?: string; sha?: string; pr?: number | string };

function syntheticImage(label: number, index: number): Promise<Blob> {
  const canvas = document.createElement('canvas');
  canvas.width = 224;
  canvas.height = 224;
  const context = canvas.getContext('2d');
  if (!context) return Promise.reject(new Error('サンプル画像を作成できませんでした。'));
  context.fillStyle = '#ffffff';
  context.fillRect(0, 0, 224, 224);
  const colors = label === 0
    ? ['#e85331', '#ec7829', '#d84240', '#ed6635', '#dc5540', '#e98633']
    : ['#2764c7', '#257fae', '#3b58bc', '#2671cb', '#315eb9', '#3287b2'];
  context.fillStyle = colors[index];
  const x = 106 + ((index * 13) % 29) - 14;
  const y = 110 + ((index * 17) % 23) - 11;
  const size = 62 + (index % 3) * 5;
  if (index % 2 === 0) {
    context.beginPath();
    context.arc(x, y, size, 0, Math.PI * 2);
    context.fill();
  } else {
    context.fillRect(x - size, y - size, size * 2, size * 2);
  }
  return new Promise((resolve, reject) => canvas.toBlob(blob => {
    if (blob) resolve(blob);
    else reject(new Error('サンプル画像を作成できませんでした。'));
  }, 'image/png'));
}

function sameDraft(a: WorkingDraft, b: WorkingDraft): boolean {
  return a.epochs === b.epochs && a.learningRate === b.learningRate
    && a.labels.length === b.labels.length && a.labels.every((name, i) => name === b.labels[i])
    && a.syntheticIds.length === b.syntheticIds.length
    && a.syntheticIds.every((id, i) => id === b.syntheticIds[i])
    && a.samples.length === b.samples.length
    && a.samples.every((item, i) => {
      const other = b.samples[i];
      return item.id === other.id && item.name === other.name && item.label === other.label
        && item.split === other.split && item.file === other.file;
    });
}

function jumpTo(id: string) {
  const target = document.getElementById(id);
  target?.focus({ preventScroll: true });
  target?.scrollIntoView({ block: 'center' });
}

export default function App() {
  const [labels, setLabels] = useState(INITIAL_LABELS);
  const [samples, setSamples] = useState<PreviewSample[]>([]);
  const [epochs, setEpochs] = useState(INITIAL_EPOCHS);
  const [learningRate, setLearningRate] = useState(INITIAL_LEARNING_RATE);
  const [busy, setBusy] = useState(false);
  const [preparing, setPreparing] = useState(false);
  const [progress, setProgress] = useState<Progress | null>(null);
  const [result, setResult] = useState<Result | null>(null);
  const [lastRun, setLastRun] = useState<RunSnapshot | null>(null);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [importError, setImportError] = useState('');
  const [backupError, setBackupError] = useState('');
  const [backupNotice, setBackupNotice] = useState('');
  const [buildInfo, setBuildInfo] = useState<BuildInfo | null>(null);
  const [storageReady, setStorageReady] = useState(false);
  const [storageBlocked, setStorageBlocked] = useState(false);
  const [storageMessage, setStorageMessage] = useState('ブラウザ内の保存を確認しています…');
  const [protectionMessage, setProtectionMessage] = useState('');
  const [storageInfo, setStorageInfo] = useState<{ used: number | null; quota: number | null; persisted: boolean | null } | null>(null);
  const committedDraftRef = useRef<(LoadedDraft & { message: string }) | null>(null);
  const draftSaveTicketRef = useRef(0);
  const draftWriteRef = useRef<Promise<void>>(Promise.resolve());
  const workerRef = useRef<Worker | null>(null);
  const projectInputRef = useRef<HTMLInputElement | null>(null);
  const selectNewClassRef = useRef(false);
  const jobIdRef = useRef(0);
  const samplesRef = useRef<PreviewSample[]>([]);
  const urlsRef = useRef(new Set<string>());
  const mountedRef = useRef(false);

  useEffect(() => {
    mountedRef.current = true;
    const controller = new AbortController();
    fetch(`${import.meta.env.BASE_URL}build-info.json`, { signal: controller.signal })
      .then(response => response.ok ? response.json() : null)
      .then((value: unknown) => {
        if (value && typeof value === 'object' && mountedRef.current) {
          const info = value as Record<string, unknown>;
          setBuildInfo({
            commit: typeof info.commit === 'string' ? info.commit : undefined,
            sha: typeof info.sha === 'string' ? info.sha : undefined,
            pr: typeof info.pullRequest === 'number' || typeof info.pullRequest === 'string' ? info.pullRequest : undefined,
          });
        }
      }).catch(() => { /* Build metadata is optional in local development. */ });
    return () => {
      mountedRef.current = false;
      controller.abort();
      workerRef.current?.terminate();
      workerRef.current = null;
      jobIdRef.current += 1;
      for (const url of urlsRef.current) URL.revokeObjectURL(url);
      urlsRef.current.clear();
    };
  }, []);

  useEffect(() => {
    let stopped = false;
    void (async () => {
      try {
        const saved = await loadWorkingDraft();
        if (stopped || !mountedRef.current) return;
        if (saved) {
          const message = 'このブラウザに保存した前回の作業を復元しました。';
          committedDraftRef.current = { ...saved, message };
          setLabels(saved.draft.labels);
          setEpochs(saved.draft.epochs);
          setLearningRate(saved.draft.learningRate);
          const synthetic = new Set(saved.draft.syntheticIds);
          updateSamples(saved.draft.samples.map(sample => previewSample(sample, synthetic.has(sample.id))));
          setStorageMessage(message);
        } else {
          setStorageMessage('このブラウザへの自動保存を開始します。');
        }
        const info = await describeStorage();
        if (!stopped && mountedRef.current) setStorageInfo(info);
      } catch (caught) {
        if (!stopped && mountedRef.current) {
          setStorageBlocked(true);
          setStorageMessage(caught instanceof Error ? caught.message : '保存内容を確認できません。ZIPバックアップを利用してください。');
        }
      } finally {
        if (!stopped && mountedRef.current) setStorageReady(true);
      }
    })();
    return () => { stopped = true; };
  }, []);

  useEffect(() => {
    // Invalidate queued work even when training/import temporarily suspends saving.
    const ticket = ++draftSaveTicketRef.current;
    if (!storageReady || storageBlocked || busy || preparing) return;
    const draft: WorkingDraft = {
      labels: [...labels], epochs, learningRate,
      samples: samples.map(({ id, name, label, split, file }) => ({ id, name, label, split, file })),
      syntheticIds: samples.filter(sample => sample.synthetic).map(sample => sample.id),
    };
    const isCurrent = () => mountedRef.current && ticket === draftSaveTicketRef.current;
    const save = async (expectedRevision: number | null) => {
      setStorageMessage('ブラウザに保存しています…');
      try {
        const saved = await saveWorkingDraft(draft, expectedRevision);
        const message = fitsProjectZip(draft.samples)
          ? 'このブラウザに保存済みです。ZIPバックアップも定期的に保存してください。'
          : 'このブラウザに保存済みです。';
        committedDraftRef.current = { ...saved, message };
        if (isCurrent()) {
          setStorageMessage(message);
          // A slow or unavailable quota estimate must not hold up the next write.
          void describeStorage().then(info => {
            if (isCurrent()) setStorageInfo(info);
          }).catch(() => { /* The draft is already committed. */ });
        }
      } catch (caught) {
        if (!mountedRef.current) return;
        if (caught instanceof DraftConflictError) {
          // Stop even a newer edit waiting on this write, before React renders the warning.
          ++draftSaveTicketRef.current;
          setStorageBlocked(true);
          setStorageMessage(caught.message);
        } else if (isCurrent()) {
          const message = caught instanceof Error ? caught.message : '自動保存できませんでした。';
          setStorageMessage(
            caught instanceof DOMException && caught.name === 'QuotaExceededError'
              ? 'ブラウザの容量が不足しています。変更を保存できませんでした。空き容量を確保するか、画像の枚数を減らしてください。'
              : message,
          );
        }
      }
    };

    // An in-flight B may replace the saved A while the user changes back to A.
    // Compare against the committed revision after the write settles, including on abort.
    const due = performance.now() + AUTOSAVE_DELAY_MS;
    let timer: number | undefined;
    void draftWriteRef.current.then(() => {
      if (!isCurrent()) return;
      const committed = committedDraftRef.current;
      if (committed && sameDraft(committed.draft, draft)) {
        setStorageMessage(committed.message);
        return;
      }
      setStorageMessage('変更内容の自動保存を準備しています…');
      timer = window.setTimeout(() => {
        if (isCurrent()) draftWriteRef.current = save(committed?.revision ?? null);
      }, Math.max(0, due - performance.now()));
    });
    return () => window.clearTimeout(timer);
  }, [storageReady, storageBlocked, busy, preparing, labels, samples, epochs, learningRate]);

  const disabled = busy || preparing || !storageReady;
  const trimmedLabels = labels.map(label => label.trim().normalize('NFC'));
  const change = !result && lastRun ? evaluationChange(lastRun, trimmedLabels, samples) : null;
  const labelError = trimmedLabels.some(label => !label)
    ? 'すべてのクラスに名前を付けてください。空白だけの名前は使えません。'
    : trimmedLabels.some(label => label.length > 80)
      ? 'クラス名は80文字以内にしてください。'
      : new Set(trimmedLabels).size !== labels.length
      ? 'クラス名が重複しています。それぞれ異なる名前を付けてください。'
      : '';
  const counts = labels.map((_, label) => ({
    train: samples.filter(sample => sample.label === label && sample.split === 'train').length,
    test: samples.filter(sample => sample.label === label && sample.split === 'test').length,
  }));
  const trainingCount = counts.reduce((sum, count) => sum + count.train, 0);
  const testCount = counts.reduce((sum, count) => sum + count.test, 0);
  const dataReady = counts.every(count => count.train > 0 && count.test > 0);
  const epochCount = Number(epochs);
  const rate = Number(learningRate);
  const parametersValid = Number.isInteger(epochCount) && epochCount >= 1 && epochCount <= 200
    && Number.isFinite(rate) && rate >= 0.001 && rate <= 0.1;
  const canRun = !disabled && !labelError && dataReady && parametersValid;
  const hasProject = samples.length > 0 || result !== null
    || labels.length !== INITIAL_LABELS.length || labels.some((name, i) => name !== INITIAL_LABELS[i])
    || epochs !== INITIAL_EPOCHS || learningRate !== INITIAL_LEARNING_RATE;
  const canFitZip = fitsProjectZip(samples);
  const hasSyntheticImages = samples.some(sample => sample.synthetic);
  const fraction = Math.max(0, Math.min(1, progress?.fraction ?? 0));

  function invalidate() {
    workerRef.current?.terminate();
    workerRef.current = null;
    jobIdRef.current += 1;
    setResult(null);
    setProgress(null);
    setError('');
    setImportError('');
    setNotice('');
  }

  function previewSample(sample: Sample, synthetic: boolean): PreviewSample {
    const preview = URL.createObjectURL(sample.file);
    urlsRef.current.add(preview);
    return { ...sample, preview, synthetic };
  }

  function releasePreview(sample: PreviewSample) {
    URL.revokeObjectURL(sample.preview);
    urlsRef.current.delete(sample.preview);
  }

  function updateSamples(next: PreviewSample[]) {
    const retained = new Set(next.map(sample => sample.preview));
    for (const sample of samplesRef.current) {
      if (!retained.has(sample.preview)) releasePreview(sample);
    }
    samplesRef.current = next;
    setSamples(next);
  }

  async function useSample() {
    if (disabled) return;
    if (hasProject && !window.confirm('現在のクラス・画像・学習結果をサンプルで置き換えますか？自動保存が有効な場合、ブラウザの保存内容も置き換わります。')) return;
    setPreparing(true);
    try {
      const generated = await Promise.all([0, 1].flatMap(label =>
        Array.from({ length: 6 }, async (_, index): Promise<Sample> => ({
          id: `demo-${label}-${index}`,
          name: `${label === 0 ? 'warm' : 'cool'}-${index + 1}.png`,
          label,
          split: index < 4 ? 'train' : 'test',
          file: await syntheticImage(label, index),
        }))));
      if (!mountedRef.current) return;
      invalidate();
      setLabels(['暖色', '寒色']);
      updateSamples(generated.map(sample => previewSample(sample, true)));
      setLastRun(null);
      setNotice('サンプルを用意しました。図形は動作確認用です。');
    } catch (caught) {
      if (mountedRef.current) setError(caught instanceof Error ? caught.message : 'サンプルを用意できませんでした。');
    } finally {
      if (mountedRef.current) setPreparing(false);
    }
  }

  async function importImages(files: File[], label: number, split: Split) {
    if (disabled || !files.length) return;
    setImportError('');
    setPreparing(true);
    const additions: PreviewSample[] = [];
    try {
      await validateImageSelection(samplesRef.current, files);
      if (!mountedRef.current) return;
      for (const file of files) {
        additions.push(previewSample({ id: crypto.randomUUID(), name: file.name, label, split, file }, false));
      }
      invalidate();
      updateSamples([...samplesRef.current, ...additions]);
    } catch (caught) {
      additions.forEach(releasePreview);
      if (mountedRef.current) setImportError(caught instanceof Error ? caught.message : '画像を読み込めませんでした。');
    } finally {
      if (mountedRef.current) setPreparing(false);
    }
  }

  function removeClass(label: number) {
    if (disabled || labels.length <= 2) return;
    const count = counts[label].train + counts[label].test;
    if (count && !window.confirm(`「${trimmedLabels[label] || `クラス${label + 1}`}」と画像${count}枚を削除しますか？現在の学習結果も消えます。`)) return;
    invalidate();
    setLabels(labels.filter((_, index) => index !== label));
    updateSamples(samplesRef.current.filter(sample => sample.label !== label)
      .map(sample => sample.label > label ? { ...sample, label: sample.label - 1 } : sample));
  }

  function cancelRun() {
    workerRef.current?.terminate();
    workerRef.current = null;
    jobIdRef.current += 1;
    setBusy(false);
    setResult(null);
    setProgress(null);
    setError('');
    setNotice('学習を中断しました。');
  }

  function startRun() {
    if (!canRun) return;
    invalidate();
    const id = ++jobIdRef.current;
    setBusy(true);
    setProgress({ type: 'progress', id, stage: '学習の準備をしています', fraction: 0 });
    try {
      const worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
      workerRef.current = worker;
      const isCurrent = () => jobIdRef.current === id && workerRef.current === worker;
      const finish = () => {
        worker.terminate();
        workerRef.current = null;
        setBusy(false);
      };
      worker.onmessage = ({ data }: MessageEvent<WorkerResponse>) => {
        if (!isCurrent() || data.id !== id) return;
        if (data.type === 'progress') setProgress(data);
        else if (data.type === 'result') {
          // Only a current, successful job advances the comparison, even after a change of conditions.
          const current = snapshotRun(trimmedLabels, samples, data);
          setResult({ ...data, comparison: lastRun && compareRuns(lastRun, current, samples) });
          setLastRun(current);
          setProgress(null);
          finish();
        } else if (data.type === 'cancelled') {
          setResult(null);
          setProgress(null);
          setNotice('学習を中断しました。');
          finish();
        } else if (data.type === 'error') {
          setResult(null);
          setProgress(null);
          setError(data.message);
          finish();
        }
      };
      worker.onerror = event => {
        event.preventDefault();
        if (!isCurrent()) return;
        setResult(null);
        setProgress(null);
        setError(`学習を完了できませんでした。${event.message || '画像や設定を確認して、もう一度お試しください。'}`);
        finish();
      };
      worker.onmessageerror = () => {
        if (!isCurrent()) return;
        setResult(null);
        setProgress(null);
        setError('学習結果を読み取れませんでした。もう一度お試しください。');
        finish();
      };
      const request: WorkerRequest = {
        type: 'run', id, labels: trimmedLabels,
        samples: samples.map(({ id: sampleId, name, label, split, file }) => ({ id: sampleId, name, label, split, file })),
        epochs: epochCount, learningRate: rate,
      };
      worker.postMessage(request);
    } catch (caught) {
      workerRef.current?.terminate();
      workerRef.current = null;
      setBusy(false);
      setProgress(null);
      setError(caught instanceof Error ? caught.message : 'このブラウザで学習を開始できませんでした。');
    }
  }

  async function protectStorage() {
    try {
      const allowed = await requestPersistentStorage();
      setStorageInfo(await describeStorage());
      setProtectionMessage(allowed ? '保存保護を許可しました。ブラウザのデータ削除には注意してください。' : '保存保護が許可されませんでした。ZIPバックアップも保存してください。');
    } catch {
      setProtectionMessage('保存保護を設定できません。ZIPバックアップを保存してください。');
    }
  }

  async function downloadProject() {
    if (disabled) return;
    setPreparing(true);
    setBackupError('');
    setBackupNotice('');
    try {
      const archive = await exportClassificationProject({
        labels: trimmedLabels, samples: samplesRef.current, epochs: epochCount,
        learningRate: rate, syntheticIds: samplesRef.current.filter(s => s.synthetic).map(s => s.id),
      });
      if (!mountedRef.current) return;
      const url = URL.createObjectURL(new Blob([new Uint8Array(archive)], { type: 'application/zip' }));
      urlsRef.current.add(url);
      const anchor = document.createElement('a');
      anchor.href = url;
      anchor.download = 'open-vision-project.zip';
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      window.setTimeout(() => {
        URL.revokeObjectURL(url);
        urlsRef.current.delete(url);
      }, 10_000);
      setBackupNotice('プロジェクトZIPを保存しました。バックアップは端末側で保管してください。');
    } catch (caught) {
      if (mountedRef.current) setBackupError(caught instanceof Error ? caught.message : 'プロジェクトを保存できませんでした。');
    } finally {
      if (mountedRef.current) setPreparing(false);
    }
  }

  async function restoreProject(file?: File) {
    if (!file || disabled) return;
    setPreparing(true);
    setBackupError('');
    setBackupNotice('');
    try {
      if (file.size > MAX_PROJECT_ARCHIVE_BYTES) throw new Error('バックアップZIPの上限は512MiBです。');
      const project = await importClassificationProject(new Uint8Array(await file.arrayBuffer()));
      await checkRestoredImageDimensions(project);
      if (!mountedRef.current) return;
      if (!window.confirm('現在のクラス・画像・学習結果を、このバックアップで置き換えますか？')) return;
      // A previous autosave must finish before the imported draft becomes current.
      await draftWriteRef.current;
      invalidate();
      setLabels(project.labels);
      setEpochs(String(project.epochs));
      setLearningRate(String(project.learningRate));
      const synthetic = new Set(project.syntheticIds);
      updateSamples(project.samples.map(sample => previewSample(sample, synthetic.has(sample.id))));
      setLastRun(null);
      setBackupNotice('プロジェクトを復元しました。学習結果はバックアップに含まれないため、必要なら再学習してください。');
    } catch (caught) {
      if (mountedRef.current) setBackupError(caught instanceof Error ? caught.message : 'プロジェクトを復元できませんでした。');
    } finally {
      if (mountedRef.current) setPreparing(false);
    }
  }

  function downloadModel() {
    if (!result) return;
    const url = URL.createObjectURL(new Blob([result.archive], { type: 'application/zip' }));
    urlsRef.current.add(url);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = 'open-vision-model.zip';
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    window.setTimeout(() => {
      URL.revokeObjectURL(url);
      urlsRef.current.delete(url);
    }, 10_000);
  }

  // Select in the same commit. Waiting for a frame can redirect the user's next edit.
  useLayoutEffect(() => {
    if (!selectNewClassRef.current) return;
    selectNewClassRef.current = false;
    document.querySelector<HTMLInputElement>('.class-card:last-of-type .class-name input')?.select();
  }, [labels.length]);

  function addClass() {
    invalidate();
    let next = labels.length + 1;
    while (trimmedLabels.includes(`クラス${next}`)) next += 1;
    selectNewClassRef.current = true;
    setLabels([...labels, `クラス${next}`]);
  }

  const errorTarget = labelError ? 'label-error' : importError ? 'import-error' : !parametersValid ? 'settings-error'
    : error ? 'training-error' : backupError ? 'backup-error' : !canFitZip ? 'zip-error' : null;

  return (
    <div className="app-shell" onDragOver={event => {
      if (event.dataTransfer.types.includes('Files')) event.preventDefault();
    }} onDrop={event => event.preventDefault()}>
      <header className="site-header" id="top">
        <div className="header-inner">
          <div className="brand"><span className="brand-mark" aria-hidden="true"><i /></span>Open Vision Builder</div>
          <h1>画像分類</h1>
          <span className="local-badge"><Icon kind="shield" />画像はこの端末で処理</span>
          <a href="#storage" className={storageBlocked ? 'storage-link blocked' : 'storage-link'}>
            {storageBlocked ? '保存停止' : '保存・復元'}
          </a>
        </div>
      </header>

      <main className="workbench">
        <div className="work-area">
          {result && <ResultPanel key={result.id} result={result} labels={trimmedLabels} samples={samples}
            hasSyntheticImages={hasSyntheticImages} downloadModel={downloadModel}
            onCorrect={disabled ? undefined : (id, label) => {
              const next = correctEvaluationLabel(samplesRef.current, id, label, trimmedLabels.length);
              if (!next) return;
              invalidate();
              updateSamples(next);
              setBackupNotice('');
              setNotice('評価画像の正解ラベルを訂正しました。新しい評価結果を確認するには再学習してください。');
              // Both the dialog and its trigger disappear when the old evaluation is discarded.
              requestAnimationFrame(() => {
                if (document.activeElement === document.body) document.getElementById('result-heading')?.focus();
              });
            }} />}
          {change && <p className="comparison-note" id="result-heading" tabIndex={-1} role="status">
            {change}前回とは比較せず、次に完了した学習を基準にします。
          </p>}
          <section id="dataset" aria-labelledby="dataset-heading">
            <div className="dataset-heading">
              <h2 id="dataset-heading">クラスと画像</h2>
              <span className="image-count">{samples.length} / {MAX_IMAGES} 枚</span>
              <button type="button" className="button button-secondary sample-button" disabled={disabled} onClick={useSample}>
                <Icon kind="stack" />サンプルで試す
              </button>
            </div>
            {!samples.length && <p className="start-hint">クラス名を決め、学習用と評価用に別の画像を追加します。</p>}
            {labelError && <p id="label-error" tabIndex={-1} className="inline-error" role="alert">{labelError}</p>}
            {importError && <p id="import-error" tabIndex={-1} className="inline-error" role="alert">画像を追加できませんでした。{importError}</p>}
            <ImageRows labels={labels} trimmedLabels={trimmedLabels} samples={samples} disabled={disabled}
              rename={(i, name) => { invalidate(); setLabels(labels.map((label, j) => j === i ? name : label)); }}
              removeClass={removeClass} add={importImages}
              remove={id => { invalidate(); updateSamples(samplesRef.current.filter(item => item.id !== id)); }} />
            <div className="dataset-footer">
              <button type="button" className="button button-secondary" disabled={disabled || labels.length >= 8} onClick={addClass}>
                <Icon kind="plus" />クラスを追加<span>最大8</span>
              </button>
              <p>PNG・JPEG・WebP　1枚20MiB / 16MPまで</p>
            </div>
            {preparing && <p className="status-notice" role="status">読み書きしています…</p>}
          </section>
        </div>

        <aside className="sidebar" aria-label="学習と保存">
          <section className="panel training-panel" id="training" aria-labelledby="training-heading">
            <h2 id="training-heading">学習</h2>
            <div className="dataset-totals">
              <div><span>クラス</span><strong>{labels.length}</strong></div>
              <div><span>学習用</span><strong>{trainingCount}</strong></div>
              <div><span>評価用</span><strong>{testCount}</strong></div>
            </div>
            <details className="settings">
              <summary id="settings-heading">
                <Icon kind="settings" />学習の設定<span>{epochs || '—'}エポック</span><Icon kind="next" />
              </summary>
              <div className="settings-fields">
                <label>エポック数
                  <input type="number" min="1" max="200" step="1" value={epochs} disabled={disabled}
                    onChange={event => { invalidate(); setEpochs(event.target.value); }} />
                  <small>学習の回数 1〜200</small>
                </label>
                <label>学習率
                  <input type="number" min="0.001" max="0.1" step="any" value={learningRate} disabled={disabled}
                    onChange={event => { invalidate(); setLearningRate(event.target.value); }} />
                  <small>更新幅 0.001〜0.1</small>
                </label>
              </div>
            </details>
            {!parametersValid && <p className="inline-error" id="settings-error" tabIndex={-1} role="alert">
              エポック数は1〜200の整数、学習率は0.001〜0.1で指定してください。
            </p>}
            {!dataReady && <p className="readiness-note" id="readiness">
              各クラスに学習用・評価用を1枚ずつ以上追加してください。
            </p>}
            {busy && <div className="progress-area" role="status">
              <div className="progress-label"><strong>{progress?.stage}</strong><span>{Math.round(fraction * 100)}%</span></div>
              <progress max="1" value={fraction} aria-label="学習と書き出しの進捗" />
              {progress?.loss !== undefined && <p>現在の損失 {progress.loss.toFixed(5)}</p>}
            </div>}
            <div className="training-actions">
              {storageBlocked && <button type="button" className="dock-link warning" onClick={() => jumpTo('storage-message')}>保存停止</button>}
              {errorTarget && <button type="button" className="dock-link warning" onClick={() => jumpTo(errorTarget)}>エラー</button>}
              <button type="button" className="dock-link" onClick={() => {
                const settings = document.querySelector<HTMLDetailsElement>('details.settings');
                if (settings) settings.open = true;
                jumpTo('settings-heading');
              }}><Icon kind="settings" />設定</button>
              <button type="button" className="button button-primary" disabled={!canRun} onClick={startRun}
                aria-describedby={!dataReady ? 'readiness' : undefined}>
                <Icon kind="play" />{busy ? `学習中 ${Math.round(fraction * 100)}%` : '学習してONNXを作成'}
              </button>
              {busy && <button type="button" className="button button-secondary button-cancel" onClick={cancelRun}>中断</button>}
            </div>
            {notice && <p className="status-notice" role="status">{notice}</p>}
            {error && <div id="training-error" tabIndex={-1} className="inline-error" role="alert">
              <strong>処理を完了できませんでした</strong><p>{error}</p>
            </div>}
          </section>

          <section className="panel storage-panel" id="storage" tabIndex={-1} aria-labelledby="storage-heading">
            <h2 id="storage-heading">自動保存</h2>
            <div className="local-storage-status">
              <p id="storage-message" tabIndex={-1} className={storageBlocked ? 'inline-error' : undefined} role="status">{storageMessage}</p>
              {storageInfo && <p className="storage-usage">
                推定使用量 {storageInfo.used === null ? '不明' : (storageInfo.used / 1024 / 1024).toFixed(1) + ' MiB'}
                {' / '}{storageInfo.quota === null ? '不明' : (storageInfo.quota / 1024 / 1024).toFixed(0) + ' MiB'}
                <span>保存保護 {storageInfo.persisted === true ? '有効' : storageInfo.persisted === false ? '未許可' : '不明'}</span>
              </p>}
              {storageReady && storageInfo?.persisted !== true && <button type="button" className="text-button"
                onClick={() => void protectStorage()}>保存保護をリクエスト</button>}
              {protectionMessage && <p role="status">{protectionMessage}</p>}
            </div>
            <div className="project-actions">
              <h3>プロジェクトZIP</h3>
              <p>画像・ラベル・設定を保存します。上限512MiB。学習済みモデルは含みません。</p>
              <button type="button" className="button button-secondary" disabled={disabled || !canFitZip} onClick={() => void downloadProject()}>
                <Icon kind="download" />プロジェクトをバックアップ
              </button>
              <button type="button" className="button button-secondary" disabled={disabled} onClick={() => projectInputRef.current?.click()}>
                <Icon kind="restore" />バックアップを復元
              </button>
              <input ref={projectInputRef} type="file" hidden accept=".zip,application/zip" aria-label="プロジェクトZIPを選択" onChange={event => {
                const file = event.currentTarget.files?.[0];
                event.currentTarget.value = '';
                void restoreProject(file);
              }} />
            </div>
            {!canFitZip && <p id="zip-error" tabIndex={-1} className="inline-error" role="alert">
              この作業はプロジェクトZIPの上限（管理情報を含めて512MiB）を超えています。バックアップするには画像を減らしてください。
            </p>}
            {backupNotice && <p className="status-notice" role="status">{backupNotice}</p>}
            {backupError && <p id="backup-error" tabIndex={-1} className="inline-error" role="alert">{backupError}</p>}
          </section>
        </aside>
      </main>
      <footer className="site-footer">
        <span>画像分類の検証版 · MobileNetV4 Conv Small の分類部分をブラウザ内で学習します。</span>
        {(buildInfo?.commit || buildInfo?.sha) && <code>commit {(buildInfo.commit || buildInfo.sha)!.slice(0, 8)}</code>}
        {buildInfo?.pr && <span>PR #{buildInfo.pr}</span>}
        <a href={`${import.meta.env.BASE_URL}runtime/THIRD_PARTY_LICENSES.txt`} target="_blank" rel="noopener">ライセンス表示</a>
      </footer>
    </div>
  );
}
