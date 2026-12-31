import { Fragment, useEffect, useRef, useState } from 'react';
import { createDetectionHandoff } from '../../src/annotations/detection-job';
import type { Project } from '../../src/annotations/editor';
import { CUSTOM_QUERIES, type CustomPrediction } from '../../src/ml/detection/custom-targets';

// One full-frame prediction per query overlaps every valid target. The positive
// score then identifies the matched class column without reading the editor boxes.
function mockOutputs(classes: number): CustomPrediction['outputs'] {
  const boxes = new Float32Array(CUSTOM_QUERIES * 4);
  for (let q = 0; q < CUSTOM_QUERIES; q++) boxes.set([0.5, 0.5, 1, 1], q * 4);
  return {
    logits: { type: 'float32', dims: [1, CUSTOM_QUERIES, classes], data: new Float32Array(CUSTOM_QUERIES * classes) },
    boxes: { type: 'float32', dims: [1, CUSTOM_QUERIES, 4], data: boxes },
  };
}

function inspectTargets(project: Project) {
  if (!project.classes.length) return '囲む対象のクラスを作成してください。';
  if (project.classes.length > 2) return '学習入力の確認は1〜2クラスに対応しています。編集や保存はこのまま続けられます。';
  if (!project.images.length) return '枠を付ける画像を追加してください。';
  if (!project.images.some(image => image.review !== 'unreviewed')) {
    return '画像を選び、「対象ありで確認」または「対象なしで確認」を押してください。';
  }
  const handoff = createDetectionHandoff();
  const { jobId, classes, images } = handoff.start(project);
  const classIds = classes.map(c => c.id);
  const outputs = mockOutputs(classes.length);
  return images.map(({ imageId, file }) => {
    const reply = handoff.receive(project, { jobId, imageId, classIds, outputs });
    if (!reply) throw new Error('学習入力が変更されました。');
    const { loss } = reply;
    const boxes = Array.from(loss.matches.predictionIndices, (query, i) => {
      const labels = reply.classes.filter((_, k) => loss.targetScores[query * classes.length + k] > 0);
      if (labels.length !== 1) throw new Error('枠のクラスを確認できませんでした。');
      const coords = loss.matchedBoxes.subarray(i * 4, i * 4 + 4);
      return { index: loss.matches.targetIndices[i], label: labels[0].name, coords: Array.from(coords, v => v.toFixed(4)) };
    });
    const number = project.images.findIndex(item => item.id === reply.imageId) + 1;
    return { id: reply.imageId, number, name: file.name, boxes: boxes.sort((a, b) => a.index - b.index) };
  });
}

export function AnnotationTargets({ project, onClose }: { project: Project; onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  // The modal blocks editing. Discard this snapshot on close and run a fresh pass on every open.
  const [result] = useState(() => {
    try { return inspectTargets(project); }
    catch { return '学習入力を確認できませんでした。注釈はそのままです。'; }
  });
  useEffect(() => { dialog.current!.showModal(); }, []);

  return <dialog ref={dialog} className="annotation-dialog annotation-targets" aria-labelledby="target-title" onClose={onClose}>
    <header>
      <h2 id="target-title">学習入力の確認</h2>
      <button type="button" onClick={() => dialog.current?.close()}>閉じる</button>
    </header>
    <p>確認済みの画像を模擬出力と照合します。学習や検出は行いません。</p>
    {typeof result === 'string' ? <strong>{result}</strong> : <>
      <strong>確認済み {result.length} / {project.images.length} 枚</strong>
      <p>枠の中心X、中心Y、幅、高さを画像に対する割合で表示します。</p>
      <ol aria-label="学習用の正解">
        {result.map(({ id, number, name, boxes }) => <li key={id} data-image-id={id} value={number}>
          <strong>{name}</strong>　{boxes.length}枠{!boxes.length && '（対象なし）'}
          {boxes.length > 0 && <dl>{boxes.map(({ index, label, coords }) => <Fragment key={index}>
            <dt>{label}</dt><dd>{coords.join(', ')}</dd>
          </Fragment>)}</dl>}
        </li>)}
      </ol>
    </>}
  </dialog>;
}
