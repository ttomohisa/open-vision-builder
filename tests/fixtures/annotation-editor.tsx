import { useState } from 'react';
import { createRoot } from 'react-dom/client';
import { RectangleEditor } from '../../src/annotations/RectangleEditor';
import type { Project } from '../../src/annotations/editor';
import { WorkspaceHeader } from '../../src/workspace/Workspace';
import { Icon } from '../../src/workspace/Icon';
import { RestoreAnnotations, SaveAnnotations } from './annotation-files';
import { AnnotationTargets } from './annotation-targets';
import './annotation-editor.css';

function sample(index: number): Promise<File> {
  const canvas = document.createElement('canvas');
  canvas.width = index === 1 ? 480 : 800;
  canvas.height = index === 1 ? 800 : 480;
  const ctx = canvas.getContext('2d')!;
  ctx.fillStyle = '#f7e7ce';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  function fruit(x: number, y: number, color: string) {
    const gradient = ctx.createRadialGradient(x - 44, y - 52, 4, x - 18, y - 10, 139);
    gradient.addColorStop(0, '#ffc86a');
    gradient.addColorStop(0.5, color);
    gradient.addColorStop(1, '#b4431b');
    ctx.fillStyle = gradient;
    ctx.beginPath();
    ctx.ellipse(x, y, 110, 106, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#2a7758';
    ctx.beginPath();
    ctx.ellipse(x + 28, y - 111, 43, 16, -0.48, 0, Math.PI * 2);
    ctx.fill();
  }
  if (index === 0) { fruit(222, 214, '#fa9319'); fruit(545, 285, '#fa9319'); }
  if (index === 1) { fruit(187, 208, '#fa9319'); fruit(286, 559, '#e64e32'); }
  return new Promise((resolve, reject) => canvas.toBlob(blob => {
    if (blob) resolve(new File([blob], ['みかん.png', '果物.png', '背景.png'][index], { type: 'image/png' }));
    else reject(new Error('サンプルを作成できませんでした。'));
  }));
}

const examples = () => Promise.all([0, 1, 2].map(sample));

function Screen() {
  const [project, setProject] = useState<Project>({ classes: [], images: [] });
  const [busy, setBusy] = useState(false);
  const [restoring, setRestoring] = useState(false);
  const [checking, setChecking] = useState(false);
  const [session, setSession] = useState(0);

  return <>
    <WorkspaceHeader title="枠編集" development>
      <SaveAnnotations {...{ project, busy, setBusy }} />
      <button type="button" aria-label="注釈を復元" aria-describedby="file-help" disabled={busy} onClick={() => setRestoring(true)}>
        <Icon kind="restore" /><span><span className="file-prefix">注釈を</span>復元</span>
      </button>
    </WorkspaceHeader>
    <div className="file-help">
      <p id="file-help">
        クラス・枠<span className="file-prefix">・確認状態・画像の照合情報</span>をJSONに手動保存。
        <span className="file-prefix">画像は含みません。</span>復元には元画像も必要です。
      </p>
      <button type="button" disabled={busy} aria-haspopup="dialog" onClick={() => setChecking(true)}>学習入力を確認</button>
    </div>
    {checking && <AnnotationTargets project={project} onClose={() => setChecking(false)} />}
    {restoring && <RestoreAnnotations examples={examples} onClose={() => setRestoring(false)} onRestore={next => {
      setProject(next);
      // Reset selection, pending gestures and rename inputs even when reloading the same IDs.
      setSession(value => value + 1);
    }} />}
    <main>
      <RectangleEditor key={session} {...{ project, busy, setBusy }} onChange={setProject} exampleImages={examples} />
    </main>
  </>;
}

document.title = '矩形エディター | Open Vision Builder';
createRoot(document.getElementById('root')!).render(<Screen />);
