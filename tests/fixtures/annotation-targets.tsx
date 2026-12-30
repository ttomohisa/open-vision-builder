import { Fragment, useEffect, useState } from 'react';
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
  const handoff = createDetectionHandoff();
  const { jobId, classes, images } = handoff.start(project);
  const classIds = classes.map(c => c.id);
  const outputs = mockOutputs(classes.length);
  return images.map(({ imageId, file }) => {
    const reply = handoff.receive(project, { jobId, imageId, classIds, outputs });
    if (!reply) throw new Error('学習入力が変更されました。');
    const { loss } = reply;
    const boxes = Array.from(loss.matches.predictionIndices, (query, i) => {
      const label = reply.classes.find((_, k) => loss.targetScores[query * classes.length + k] > 0);
      if (!label) throw new Error('枠のクラスを確認できませんでした。');
      const coords = loss.matchedBoxes.subarray(i * 4, i * 4 + 4);
      return { index: loss.matches.targetIndices[i], label: label.name, coords: Array.from(coords, v => v.toFixed(4)) };
    });
    return { id: reply.imageId, name: file.name, boxes: boxes.sort((a, b) => a.index - b.index) };
  });
}

export function AnnotationTargets({ project, busy }: { project: Project; busy: boolean }) {
  const [result, setResult] = useState<ReturnType<typeof inspectTargets>>();
  const [error, setError] = useState(false);
  useEffect(() => { setResult(undefined); setError(false); }, [project]);
  const reason = project.classes.length < 1 || project.classes.length > 2 ? '確認できるのはクラスが1〜2種類のときです。'
    : !project.images.some(image => image.review !== 'unreviewed') ? '画像を1枚以上確認してください。' : '';
  function check() {
    try { setResult(inspectTargets(project)); setError(false); }
    catch { setResult(undefined); setError(true); }
  }

  return <section className="annotation-targets" aria-label="学習入力">
    <button type="button" onClick={check} disabled={busy || !!reason} aria-describedby="target-help">学習入力を確認</button>
    <p id="target-help">{reason || '確認済みの画像を模擬出力と照合します。学習や検出は行いません。'}</p>
    {error && <p role="alert">学習入力を確認できませんでした。注釈はそのままです。</p>}
    {result && <>
      <p role="status">確認済み {result.length}枚。枠の中心X、中心Y、幅、高さを画像に対する割合で表示します。</p>
      <ol aria-label="学習用の正解">
        {result.map(({ id, name, boxes }) => <li key={id} data-image-id={id}>
          <strong>{name}</strong>　{boxes.length}枠
          {boxes.length > 0 && <dl>{boxes.map(({ index, label, coords }) => <Fragment key={index}>
            <dt>{label}</dt><dd>{coords.join(', ')}</dd>
          </Fragment>)}</dl>}
        </li>)}
      </ol>
    </>}
  </section>;
}
