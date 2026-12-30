import { useLayoutEffect, useRef, useState, type CSSProperties, type PointerEvent } from 'react';
import { Icon } from '../workspace/Icon';
import type { Category, ImageWork } from './editor';
import {
  displayToImage, fromCorners, imageToDisplay, moveBounds, resizeBounds,
  type Bounds, type Corner, type Point, type Rectangle,
} from './rectangles';
import { accent, Preview } from './visuals';
import s from './editor.module.css';

export type Tool = 'draw' | 'select' | 'pan';
interface Props {
  image: ImageWork;
  drawWith: (category: Category) => void;
  classes: readonly Category[];
  drawing?: Category;
  selected?: Rectangle;
  tool: Tool;
  chooseTool: (tool: Tool) => void;
  select: (id?: string) => void;
  commit: (box: Rectangle) => void;
  step: (direction: 'past' | 'future') => void;
}

type Operation =
  | { kind: 'draw'; anchor: Point; second: boolean }
  | { kind: 'select'; box: Rectangle; corner?: Corner }
  | { kind: 'pan'; left: number; top: number };
type Gesture = { pointer: number; start: Point; frame: DOMRect; operation: Operation };

function placement(box: Bounds): CSSProperties {
  return {
    left: box.x0 * 100 + '%', top: box.y0 * 100 + '%',
    width: (box.x1 - box.x0) * 100 + '%', height: (box.y1 - box.y0) * 100 + '%',
  };
}

function originalPixels(box: Bounds, size: { width: number; height: number }) {
  const rect = { ...size, left: 0, top: 0 };
  const a = imageToDisplay({ x: box.x0, y: box.y0 }, rect);
  const b = imageToDisplay({ x: box.x1, y: box.y1 }, rect);
  return [a.x, a.y, b.x, b.y].map(n => Math.round(n * 10) / 10).join(', ');
}

const position = (event: PointerEvent) => ({ x: event.clientX, y: event.clientY });
const tools = { draw: '囲む', select: '選択・移動', pan: '表示移動' } as const;
const corners: Corner[] = ['nw', 'ne', 'sw', 'se'];

export function ImageStage({ image, drawWith, classes, drawing, selected, tool, chooseTool, select, commit, step }: Props) {
  const viewport = useRef<HTMLDivElement>(null);
  const plane = useRef<HTMLDivElement>(null);
  const gesture = useRef<Gesture | null>(null);
  const [first, setFirst] = useState<Point | null>(null);
  const [preview, setPreview] = useState<Bounds | null>(null);
  const [notice, setNotice] = useState('');
  const [zoom, setZoom] = useState(100);
  const [size, setSize] = useState({ width: 0, height: 0 });
  const [area, setArea] = useState({ width: 0, height: 0 });
  const scale = size.width ? Math.max(0, Math.min((area.width - 40) / size.width, (area.height - 40) / size.height)) * zoom / 100 : 0;

  function cancel() {
    gesture.current = null;
    setFirst(null);
    setPreview(null);
    setNotice('');
  }

  useLayoutEffect(() => {
    const observer = new ResizeObserver(([entry]) => {
      setArea({ width: entry.contentRect.width, height: entry.contentRect.height });
    });
    observer.observe(viewport.current!);
    return () => observer.disconnect();
  }, []);

  useLayoutEffect(() => {
    cancel();
    const view = viewport.current!;
    view.scrollLeft = (view.scrollWidth - view.clientWidth) / 2;
    view.scrollTop = (view.scrollHeight - view.clientHeight) / 2;
  }, [scale]);

  useLayoutEffect(cancel, [image, tool, drawing?.id]);

  function begin(event: PointerEvent<HTMLDivElement>) {
    if (!event.isPrimary || event.button !== 0 || gesture.current || !scale) return;
    const frame = plane.current!.getBoundingClientRect();
    const start = position(event);
    const point = displayToImage(start, frame);
    const target = event.target as HTMLElement;
    let operation: Operation;
    if (tool === 'pan') {
      operation = { kind: 'pan', left: event.currentTarget.scrollLeft, top: event.currentTarget.scrollTop };
    } else if (tool === 'draw') {
      if (!drawing || !point) return;
      operation = { kind: 'draw', anchor: first ?? point, second: !!first };
    } else {
      const id = target.closest<HTMLElement>('[data-box]')?.dataset.box;
      const box = image.boxes.find(item => item.id === id);
      select(box?.id);
      if (!box) return;
      operation = { kind: 'select', box, corner: target.dataset.corner as Corner | undefined };
    }
    event.preventDefault();
    event.currentTarget.focus({ preventScroll: true });
    event.currentTarget.setPointerCapture(event.pointerId);
    gesture.current = { pointer: event.pointerId, start, frame, operation };
    setNotice('');
  }

  function update(event: PointerEvent<HTMLDivElement>, finish: boolean) {
    const active = gesture.current;
    if (!active || active.pointer !== event.pointerId) return;
    const { operation: op, start } = active;
    if (finish) gesture.current = null;
    if (op.kind === 'pan') {
      event.currentTarget.scrollLeft = op.left - (event.clientX - start.x);
      event.currentTarget.scrollTop = op.top - (event.clientY - start.y);
      return;
    }

    // Scrolling can move the image under a captured pointer. Compare the
    // positions relative to the image at each event, including pointerup.
    const frame = plane.current!.getBoundingClientRect();
    const dx = (event.clientX - frame.left) - (start.x - active.frame.left);
    const dy = (event.clientY - frame.top) - (start.y - active.frame.top);
    let bounds: Bounds | null;
    if (op.kind === 'draw') {
      if (!op.second && Math.hypot(dx, dy) < 3) {
        setPreview(null);
        if (finish) setFirst(op.anchor);
        return;
      }
      bounds = fromCorners(op.anchor, displayToImage(position(event), frame, true)!);
    } else if (op.corner) {
      // Preserve the offset within the touch handle: a tap must not resize.
      const x = op.corner.endsWith('w') ? op.box.x0 : op.box.x1;
      const y = op.corner.startsWith('n') ? op.box.y0 : op.box.y1;
      bounds = resizeBounds(op.box, op.corner, {
        x: Math.min(1, Math.max(0, x + dx / frame.width)),
        y: Math.min(1, Math.max(0, y + dy / frame.height)),
      });
    } else {
      bounds = moveBounds(op.box, dx / frame.width, dy / frame.height);
    }
    if (!finish) { setPreview(bounds); return; }
    cancel();
    if (!bounds) { setNotice('幅と高さがある枠を指定してください。'); return; }
    if (op.kind === 'select') commit({ ...op.box, ...bounds });
    else if (drawing) commit({ id: crypto.randomUUID(), classId: drawing.id, ...bounds });
  }

  function interrupted(event: PointerEvent) {
    if (gesture.current?.pointer === event.pointerId) cancel();
  }

  function magnify(value: number) {
    setZoom(value);
    if (value <= 100 && tool === 'pan') chooseTool('select');
  }

  const hint = !drawing ? '囲む対象のクラスを作成してください。'
    : tool === 'pan' ? 'ドラッグして表示位置を変えます。'
    : tool === 'select' ? '枠の中で移動、四隅で大きさを変更できます。'
    : first ? '対角の点を押してください。' : 'ドラッグまたは対角の2点を押して囲みます。';
  const measured = preview ?? selected;

  return <>
    <div className={s.toolbar}>
      <div className={s.tools} role="group" aria-label="操作">
        {(['draw', 'select', 'pan'] as const).map(key =>
          <button key={key} type="button" aria-pressed={tool === key && (!!drawing || key === 'pan')} disabled={key === 'pan' ? zoom <= 100 : !drawing}
            onClick={() => chooseTool(key)}><Icon kind={key} />{tools[key]}</button>)}
      </div>
      <div role="group" aria-label="枠の操作履歴">
        <button type="button" aria-label="元に戻す" title="元に戻す" disabled={!image.past.length} onClick={() => step('past')}><Icon kind="undo" /></button>
        <button type="button" aria-label="やり直す" title="やり直す" disabled={!image.future.length} onClick={() => step('future')}><Icon kind="redo" /></button>
      </div>
      <label className={s.quick} style={drawing && accent(classes.indexOf(drawing))}>
        <span>囲むクラス</span>
        {drawing && <i />}
        <select aria-label="囲むクラス" title={drawing?.name} value={drawing?.id ?? ''} disabled={!drawing}
          onChange={event => drawWith(classes[event.target.selectedIndex])}>
          {!drawing && <option value="">未登録</option>}
          {classes.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
        </select>
      </label>
      <div className={s.magnification} role="group" aria-label="表示倍率">
        <button type="button" aria-label="縮小" disabled={zoom <= 50} onClick={() => magnify(zoom - 25)}><Icon kind="minus" /></button>
        <button type="button" aria-label="全体を表示" title="全体を表示" onClick={() => magnify(100)}>{zoom}%</button>
        <button type="button" aria-label="拡大" disabled={zoom >= 300} onClick={() => magnify(zoom + 25)}><Icon kind="plus" /></button>
      </div>
    </div>
    <div className={s.viewport} ref={viewport} data-tool={drawing || tool === 'pan' ? tool : undefined}
      tabIndex={0} role="group" aria-label="画像上の枠" onKeyDown={event => { if (event.key === 'Escape') cancel(); }}
      onPointerDown={begin} onPointerMove={event => update(event, false)} onPointerUp={event => update(event, true)}
      onPointerCancel={interrupted} onLostPointerCapture={interrupted}>
      <div className={s.rail}>
        <div className={s.plane} ref={plane} style={{ width: size.width * scale, height: size.height * scale }}>
          <Preview file={image.file} alt={image.file.name} onLoad={({ currentTarget: img }) =>
            setSize({ width: img.naturalWidth, height: img.naturalHeight })} />
          {image.boxes.map((box, i) => {
            const index = classes.findIndex(item => item.id === box.classId);
            const active = selected?.id === box.id;
            const rect = active && preview && tool === 'select' ? preview : box;
            return <div key={box.id} data-box={box.id} data-active={active} className={s.box}
              style={{ ...accent(index), ...placement(rect) }}>
              <span className={s.tag} data-right={rect.x0 > 0.5} data-inside={rect.y0 * size.height * scale < 22}>
                {i + 1} · {classes[index].name}
              </span>
              {active && tool === 'select' && corners.map(corner =>
                <i key={corner} className={s.grip} data-corner={corner} />)}
            </div>;
          })}
          {first && <div className={s.pin} style={{ left: first.x * 100 + '%', top: first.y * 100 + '%' }} />}
          {tool === 'draw' && preview && <div className={s.drawing} style={placement(preview)} />}
        </div>
      </div>
    </div>
    <div className={s.readout}>
      <span role="status">{notice || hint}</span>
      {first && <button type="button" onClick={cancel}>描画を中止</button>}
      {size.width > 0 && <span className={s.numbers}>
        {measured && <output aria-label="元画像の左上と右下">{originalPixels(measured, size)} px</output>}
        {size.width} × {size.height}
      </span>}
    </div>
  </>;
}
