import { useState } from 'react';
import { createRoot } from 'react-dom/client';
import { RectangleEditor } from '../../src/annotations/RectangleEditor';
import type { Project } from '../../src/annotations/editor';
import { Icon } from '../../src/annotations/visuals';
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

function Screen() {
  const [project, setProject] = useState<Project>({ classes: [], images: [] });
  return <main>
    <header>
      <span><Icon name="focus" />Open Vision Builder</span>
      <h1>矩形エディター</h1>
      <small>開発用</small>
      <p><Icon name="lock" />このタブ内のみ。再読み込みで作業は消えます。</p>
    </header>
    <RectangleEditor project={project} onChange={setProject} exampleImages={() => Promise.all([0, 1, 2].map(sample))} />
  </main>;
}

document.title = '矩形エディター | Open Vision Builder';
createRoot(document.getElementById('root')!).render(<Screen />);
