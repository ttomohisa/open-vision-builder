import { useEffect, useRef, useState } from 'react';
import { readAnnotations, saveAnnotations } from '../../src/annotations/backup';
import type { Project } from '../../src/annotations/editor';
import { Icon } from '../../src/workspace/Icon';

type Backup = Awaited<ReturnType<typeof readAnnotations>>;

function message(reason: unknown) {
  return reason instanceof Error ? reason.message : 'ファイルを処理できませんでした。';
}

export function SaveAnnotations({ project, busy, setBusy }: {
  project: Project; busy: boolean; setBusy: (value: boolean) => void;
}) {
  const [notice, setNotice] = useState<{ error?: string }>();
  useEffect(() => setNotice(undefined), [project]);
  async function save() {
    if (busy) return;
    setBusy(true);
    setNotice(undefined);
    try {
      const blob = await saveAnnotations(project);
      const link = document.createElement('a');
      link.download = 'open-vision-annotations.json';
      link.href = URL.createObjectURL(blob);
      try { link.click(); }
      finally { window.setTimeout(() => URL.revokeObjectURL(link.href), 10_000); }
      setNotice({});
    } catch (error) {
      setNotice({ error: message(error) });
    } finally { setBusy(false); }
  }

  return <>
    <button type="button" aria-label="注釈を保存" aria-describedby="file-help"
      disabled={busy || !(project.images.length || project.classes.length)} onClick={save}>
      <Icon kind="download" /><span><span className="file-prefix">注釈を</span>保存</span>
    </button>
    {notice && <div className="file-notice" role={notice.error ? 'alert' : 'status'}>
      {notice.error || '注釈JSONのダウンロードを開始しました。元画像も保管してください。'}
      <button type="button" onClick={() => setNotice(undefined)}>閉じる</button>
    </div>}
  </>;
}

export function RestoreAnnotations({ examples, onRestore, onClose }: {
  examples: () => Promise<File[]>; onRestore: (next: Project) => void; onClose: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const json = useRef<HTMLInputElement>(null);
  const originals = useRef<HTMLInputElement>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [pending, setPending] = useState<{ backup: Backup; samples: File[] }>();
  const [candidate, setCandidate] = useState<Project>();
  const [controller] = useState(() => new AbortController());
  const { signal } = controller;
  const needed = pending ? pending.backup.imageCount - pending.samples.length : 0;

  useEffect(() => { dialog.current!.showModal(); }, []);

  // Validation only prepares a candidate in this dialog. Closing it discards
  // all intermediate state, including any results still being read.
  async function check(load: () => Promise<Project | undefined>) {
    setLoading(true);
    setCandidate(undefined);
    setError('');
    try { setCandidate(await load()); }
    catch (reason) { setError(message(reason)); }
    finally { setLoading(false); }
  }

  function chooseJson(file: File) {
    setPending(undefined);
    void check(async () => {
      const backup = await readAnnotations(file);
      signal.throwIfAborted();
      // If the browser cannot recreate the samples, manual matching is still available.
      const samples = backup.imageCount ? await backup.matchingSamples(await examples().catch(() => [])) : [];
      signal.throwIfAborted();
      setPending({ backup, samples });
      if (backup.imageCount === samples.length) return backup.restore(samples, signal);
    });
  }

  return <dialog ref={dialog} className="restore-annotations" aria-labelledby="restore-title"
    onClose={() => { controller.abort(); onClose(); }}>
    <h2 id="restore-title">注釈を復元</h2>
    <p>保存したJSONと元画像をこの端末で照合します。画像の名前や選ぶ順番は変わっても構いません。</p>
    <input hidden type="file" aria-label="注釈JSON" ref={json} accept=".json,application/json" disabled={loading}
      onChange={event => {
        const file = event.target.files?.[0];
        event.target.value = '';
        if (file) chooseJson(file);
      }} />
    <div className="restore-line">
      <strong>1　注釈JSON</strong>
      <button type="button" onClick={() => json.current?.click()} disabled={loading}>
        {pending ? 'JSONを選び直す' : 'JSONを選ぶ'}
      </button>
    </div>
    {pending && <>
      <p>{pending.backup.classCount}クラス / 画像{pending.backup.imageCount}枚
        {!!pending.samples.length && `（生成サンプル${pending.samples.length}枚を照合済み）`}</p>
      {needed > 0 && <>
        <input hidden type="file" aria-label="復元用の元画像" ref={originals} multiple disabled={loading}
          accept="image/png,image/jpeg,image/webp" onChange={event => {
            const files = Array.from(event.target.files ?? []);
            event.target.value = '';
            if (files.length) void check(() => {
              if (files.length !== needed) throw new Error(`元画像を${needed}枚選んでください。`);
              return pending.backup.restore([...pending.samples, ...files], signal);
            });
          }} />
        <div className="restore-line">
          <strong>2　元画像 {needed}枚</strong>
          <button type="button" onClick={() => originals.current?.click()} disabled={loading}>
            {candidate ? '元画像を選び直す' : '元画像を選ぶ'}
          </button>
        </div>
      </>}
    </>}
    {loading && <p role="status">ファイルを確認しています…</p>}
    {error && <p role="alert">{error}</p>}
    {candidate && <div className="restore-summary" role="status">
      <strong>照合完了　枠 {candidate.images.reduce((count, image) => count + image.boxes.length, 0)}個</strong>
      <p>現在の画像・クラス・枠を置き換えます。今の作業と取り消し履歴は残りません。</p>
    </div>}
    <footer>
      <button type="button" onClick={() => dialog.current?.close()}>キャンセル</button>
      {candidate && <button className="apply-restore" type="button" onClick={() => {
        dialog.current?.close();
        onRestore(candidate);
      }}>置き換えて復元</button>}
    </footer>
  </dialog>;
}
