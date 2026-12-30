import { useLayoutEffect, useRef, useState, type FormEvent, type KeyboardEvent } from 'react';
import { Icon } from '../workspace/Icon';
import { ImageNavigation, navigateImages } from '../workspace/Workspace';
import { inspectOriginals } from './backup';
import { ImageStage, type Tool } from './ImageStage';
import { accent, Preview } from './visuals';
import {
  editBox, newImage, planRemoval, replaceWork, reviewImage, saveCategory, stepHistory,
  type Category, type ImageWork, type Project,
} from './editor';
import type { Rectangle } from './rectangles';
import s from './editor.module.css';

const reviews = { unreviewed: '未確認', complete: '対象あり確認済み', empty: '対象なし確認済み' };
const accept = 'image/png,image/jpeg,image/webp';

function ImageStrip({ images, index, onMove, onOpen }: {
  images: Project['images']; index: number; onMove: (i: number) => void; onOpen: () => void;
}) {
  const strip = useRef<HTMLDivElement>(null);
  const active = useRef<HTMLButtonElement>(null);

  // Keep the active thumbnail in view without scrolling the whole page away from the image.
  useLayoutEffect(() => {
    const list = strip.current;
    const button = active.current;
    if (!list || !button) return;
    const reveal = () => {
      const item = button.getBoundingClientRect();
      const frame = list.getBoundingClientRect();
      list.scrollBy({
        top: Math.min(0, item.top - frame.top) + Math.max(0, item.bottom - frame.bottom),
        left: Math.min(0, item.left - frame.left) + Math.max(0, item.right - frame.right),
      });
    };
    reveal();
    // The vertical column becomes a horizontal strip on smaller screens.
    const observer = new ResizeObserver(reveal);
    observer.observe(list);
    return () => observer.disconnect();
  }, [images[index]?.id]);

  return <div className={s.thumbnails} ref={strip}>
    {images.map((item, i) => <button key={item.id} type="button" ref={index === i ? active : null} aria-current={index === i}
      onKeyDown={event => navigateImages(event, { index: i, count: images.length, onMove: to => {
        onMove(to);
        strip.current?.querySelectorAll('button')[to].focus({ preventScroll: true });
      } })}
      onClick={() => { onMove(i); onOpen(); }}
      aria-label={`画像${i + 1} ${item.file.name} ${reviews[item.review]} 枠${item.boxes.length}個`}>
      <Preview file={item.file} alt="" loading="lazy" />
      <span><strong title={item.file.name}>{i + 1}. {item.file.name}</strong>
        <small data-review={item.review}>{reviews[item.review]} · {item.boxes.length}枠</small></span>
    </button>)}
    {!images.length && <p>追加した画像をここで切り替えられます。</p>}
  </div>;
}

function ReviewBar({ images, index, reviewed, onCreate, onReview, onAdvance }: {
  images: Project['images']; index: number; reviewed: number;
  onCreate?: () => void; onReview: () => void; onAdvance: (i: number) => void;
}) {
  const current = images[index];
  const confirmed = current.review !== 'unreviewed';
  const remaining = images.length - reviewed;
  const progress = remaining ? `未確認 ${remaining}枚` : 'すべて確認済み';
  const after = images.findIndex((item, i) => i > index && item.review === 'unreviewed');
  const next = after < 0 ? images.findIndex(item => item.review === 'unreviewed') : after;

  return <div className={s.reviewBar}>
    <div className={s.progress}>
      <strong aria-live="polite">{progress}</strong>
      <progress max={images.length} value={reviewed} aria-label="確認の進捗" aria-valuetext={progress} />
    </div>
    <div className={s.state}>
      <strong data-review={current.review}>{reviews[current.review]} · {current.boxes.length}枠</strong>
      <p>{onCreate ? 'まず対象の名前を登録します。'
        : confirmed ? '枠を編集すると未確認に戻ります。'
          : current.boxes.length ? 'すべての対象を囲んでください。' : '対象がない場合だけ確認してください。'}</p>
    </div>
    <div className={s.actions}>
      {onCreate ? <button type="button" className={s.primary} onClick={onCreate}>クラスを作成</button>
        : <button type="button" className={confirmed ? undefined : s.primary} onClick={onReview}>
          {confirmed ? '確認を解除' : <><Icon kind="check" />{current.boxes.length ? '対象ありで確認' : '対象なしで確認'}</>}
        </button>}
      {confirmed && next >= 0 && <button type="button" className={s.primary}
        aria-label={`次の未確認へ 画像${next + 1} ${images[next].file.name}`}
        title={images[next].file.name} onClick={() => onAdvance(next)}>
        次の未確認へ · 画像{next + 1}<Icon kind="next" />
      </button>}
    </div>
  </div>;
}

interface Props {
  project: Project;
  onChange: (project: Project) => void;
  busy: boolean;
  setBusy: (busy: boolean) => void;
  exampleImages?: () => Promise<File[]>;
}

export function RectangleEditor({ project, onChange, busy, setBusy, exampleImages }: Props) {
  const { images, classes } = project;
  const [currentId, setCurrentId] = useState<string>();
  const [drawingId, setDrawingId] = useState<string>();
  const [selectedId, select] = useState<string>();
  const [tool, chooseTool] = useState<Tool>('draw');
  const [renaming, setRenaming] = useState<string>();
  const [name, setName] = useState('');
  const [error, setError] = useState('');
  const add = useRef<HTMLInputElement>(null);
  const replace = useRef<HTMLInputElement>(null);
  const field = useRef<HTMLInputElement>(null);
  const work = useRef<HTMLElement>(null);
  const current = images.find(image => image.id === currentId) ?? images[0];
  const selected = current?.boxes.find(box => box.id === selectedId);
  const drawing = classes.find(item => item.id === drawingId) ?? classes[0];
  const reviewed = images.filter(image => image.review !== 'unreviewed').length;
  const index = images.indexOf(current);

  function fail(reason: unknown) {
    setError(reason instanceof Error ? reason.message : '操作を完了できませんでした。');
  }

  function showImage(id: string) {
    setCurrentId(id);
    select(undefined);
    chooseTool('draw');
    setError('');
  }

  function focusEditor() {
    work.current?.focus({ preventScroll: true });
    work.current?.scrollIntoView({ block: 'nearest' });
  }

  async function load(read: () => Promise<File[]>, replacing?: ImageWork) {
    if (busy) return;
    setBusy(true);
    setError('');
    try {
      const files = await read();
      if (!files.length) return;
      if (replacing && files.length !== 1) throw new Error('置き換える画像を1枚だけ選んでください。');
      const remaining = images.filter(item => item !== replacing);
      await inspectOriginals(files, remaining);
      const prepared = files.map(newImage);
      if (replacing) {
        const scope = `「${replacing.file.name}」を「${prepared[0].file.name}」に置き換えますか？`;
        if (!window.confirm(`${scope}\nこの1枚の枠${replacing.boxes.length}個、確認状態、操作履歴を削除します。同名でも枠は引き継ぎません。ほかの画像は変わりません。`)) return;
        onChange(replaceWork(project, replacing.id, prepared[0]));
      } else {
        onChange({ ...project, images: [...images, ...prepared] });
      }
      showImage(prepared[0].id);
    } catch (reason) { fail(reason); }
    finally { setBusy(false); }
  }

  function drawWith(category: Category) {
    setDrawingId(category.id);
    select(undefined);
    chooseTool('draw');
    setError('');
  }

  function save(event: FormEvent) {
    event.preventDefault();
    try {
      const next = saveCategory(project, name, renaming);
      if (!renaming) {
        const category = next.classes.at(-1)!;
        const negatives = images.filter(item => item.review === 'empty').length;
        if (reviewed && !window.confirm(`対象「${category.name}」を追加しますか？\n新しい対象を探すため、確認済み${reviewed}枚（対象なし${negatives}枚を含む）を未確認に戻します。枠と操作履歴は残ります。`)) return;
        drawWith(category);
        if (!classes.length && current) focusEditor();
      }
      onChange(next);
      setError('');
      setRenaming(undefined);
      setName('');
    } catch (reason) { fail(reason); }
  }

  function removeClass(category: Category) {
    const plan = planRemoval(project, category);
    if (!window.confirm(plan.message)) return;
    onChange(plan.project);
    if (renaming === category.id) { setName(''); setRenaming(undefined); }
    if (drawing?.id === category.id) { setDrawingId(undefined); chooseTool('draw'); }
    if (selected?.classId === category.id) select(undefined);
    setError('');
  }

  function changeImage(next: ImageWork) {
    if (next === current) return;
    onChange(replaceWork(project, current.id, next));
    setError('');
  }

  function commit(box: Rectangle) {
    try {
      const next = editBox(current, box.id, box);
      if (current.review !== 'unreviewed' && next.boxes.length > current.boxes.length
        && !window.confirm('枠を追加しますか？ この画像だけ未確認に戻ります。')) return;
      changeImage(next);
      select(box.id);
    } catch (reason) { fail(reason); }
  }

  function step(direction: 'past' | 'future') {
    const next = stepHistory(current, direction);
    changeImage(next);
    if (next !== current) select(undefined);
  }

  function review() {
    try {
      changeImage(current.review === 'unreviewed'
        ? reviewImage(current, classes, current.boxes.length ? 'complete' : 'empty')
        : { ...current, review: 'unreviewed' });
    } catch (reason) { fail(reason); }
  }

  function shortcut(event: KeyboardEvent) {
    if (busy || !current || event.nativeEvent.isComposing
      || (event.target as Element).closest('input, textarea, select, [contenteditable]')) return;
    const key = event.key.toLowerCase();
    if ((event.ctrlKey || event.metaKey) && (key === 'z' || key === 'y')) {
      event.preventDefault();
      step(event.shiftKey || key === 'y' ? 'future' : 'past');
    }
  }

  return <div className={s.editor} aria-busy={busy} onKeyDown={shortcut}>
    <input type="file" hidden disabled={busy} multiple accept={accept} aria-label="追加する画像" ref={add}
      onChange={event => {
        const files = Array.from(event.target.files ?? []);
        event.target.value = '';
        void load(async () => files);
      }} />
    <input type="file" hidden disabled={busy} accept={accept} aria-label="置き換える画像" ref={replace}
      onChange={event => {
        const files = Array.from(event.target.files ?? []);
        event.target.value = '';
        void load(async () => files, current);
      }} />
    {error && <div role="alert" className={s.error}>{error}<button type="button" onClick={() => setError('')}>閉じる</button></div>}
    {busy && <div role="status" className={s.busy}>画像を確認しています…</div>}
    <div className={s.layout} inert={busy}>
      <section className={s.film} aria-label="画像一覧">
        <div className={s.heading}><h2>画像 <small>{images.length}</small></h2>
          <button type="button" className={s.addImages} onClick={() => add.current?.click()}><Icon kind="plus" />画像を追加</button>
        </div>
        <ImageStrip images={images} index={index} onMove={i => showImage(images[i].id)}
          onOpen={() => { if (work.current!.getBoundingClientRect().top < 0) focusEditor(); }} />
      </section>
      <section ref={work} tabIndex={-1} className={s.work} aria-label="矩形の編集">
        {!current ? <div className={s.empty}>
          <Icon kind="image" />
          <h2>囲みたい画像を選びます</h2>
          <p>PNG・JPEG・WebPを複数選べます。<br/>1枚20 MiB・1600万画素以下、合計64枚まで。</p>
          <button className={s.primary} type="button" onClick={() => add.current?.click()}>手元の画像を選ぶ</button>
          {exampleImages && <button type="button" onClick={() => void load(exampleImages)}><Icon kind="stack" />生成サンプルを試す</button>}
        </div> : <>
          <div className={s.fileBar}>
            <ImageNavigation index={index} count={images.length} onMove={i => showImage(images[i].id)} />
            <strong title={current.file.name}>{current.file.name}</strong>
            <button type="button" aria-label="画像を置換" title="画像を置換" onClick={() => replace.current?.click()}>
              <Icon kind="replace" /><span>画像を置換</span>
            </button>
          </div>
          <ImageStage key={current.id} image={current}
            {...{ classes, drawing, drawWith, selected, tool, chooseTool, select, commit, step }} />
          <ReviewBar images={images} index={index} reviewed={reviewed} onReview={review}
            onCreate={drawing ? undefined : () => field.current?.focus()}
            onAdvance={i => { showImage(images[i].id); focusEditor(); }} />
        </>}
      </section>
      <div className={s.side}>
        <section aria-label="クラス管理">
          <h2>クラス <small>{classes.length}</small></h2>
          <p>{renaming ? 'すべての画像で表示名だけを変更します。' : '囲む対象の名前を登録して選びます。'}</p>
          <form onSubmit={save}>
            <input ref={field} disabled={busy} value={name} onChange={event => { setName(event.target.value); setError(''); }}
              aria-label={renaming ? '新しい表示名' : 'クラス名'} maxLength={80} placeholder="例：りんご" />
            <button className={s.primary} type="submit">{renaming ? '保存' : '追加'}</button>
            {renaming && <button type="button" onClick={() => { setRenaming(undefined); setName(''); setError(''); }}>中止</button>}
          </form>
          <div className={s.categories}>
            {classes.map((item, i) => <div key={item.id} style={accent(i)}>
              <button type="button" aria-pressed={drawing?.id === item.id} onClick={() => drawWith(item)}>
                <i /><span title={item.name}>{item.name}</span>{item.id === drawing?.id && <Icon kind="check" />}</button>
              <button type="button" aria-label={`${item.name}を改名`} title="改名"
                onClick={() => { setRenaming(item.id); setName(item.name); setError(''); field.current?.focus(); }}><Icon kind="edit" /></button>
              <button type="button" className={s.danger} aria-label={`${item.name}を削除`} title="クラスを削除"
                onClick={() => removeClass(item)}><Icon kind="trash" /></button>
            </div>)}
          </div>
        </section>
        <section className={s.inspector} aria-label="枠一覧">
          <h2>この画像の枠 <small>{current?.boxes.length ?? 0}</small></h2>
          <p>{current?.boxes.length ? '重なった枠も一覧から選択できます。' : '囲んだ対象が一覧に並びます。'}</p>
          <div className={s.boxes}>
            {current?.boxes.map((box, i) => {
              const index = classes.findIndex(item => item.id === box.classId);
              return <button type="button" key={box.id} aria-pressed={selected?.id === box.id} style={accent(index)}
                onClick={() => { select(box.id); chooseTool('select'); }}>
                <b>{i + 1}</b><span>{classes[index].name}</span>{selected?.id === box.id && <Icon kind="check" />}
              </button>;
            })}
          </div>
          {selected && <div className={s.assignment}>
            <label>枠 {current.boxes.indexOf(selected) + 1} のクラス
              <select value={selected.classId} onChange={event => commit({ ...selected, classId: event.target.value })}>
                {classes.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
              </select>
            </label>
            <button type="button" className={s.danger} onClick={() => { changeImage(editBox(current, selected.id, null)); select(undefined); }}>
              <Icon kind="trash" />枠を削除</button>
          </div>}
        </section>
      </div>
    </div>
  </div>;
}
