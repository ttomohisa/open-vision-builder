import { useRef, useState, type FormEvent, type KeyboardEvent } from 'react';
import { inspectOriginals } from './backup';
import { ImageStage, type Tool } from './ImageStage';
import { accent, Icon, Preview } from './visuals';
import {
  editBox, newImage, planRemoval, replaceWork, reviewImage, saveCategory, stepHistory,
  type Category, type ImageWork, type Project,
} from './editor';
import type { Rectangle } from './rectangles';
import s from './editor.module.css';

const reviews = { unreviewed: '未確認', complete: '対象あり確認済み', empty: '対象なし確認済み' };
const accept = 'image/png,image/jpeg,image/webp';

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
  const current = images.find(image => image.id === currentId) ?? images[0];
  const selected = current?.boxes.find(box => box.id === selectedId);
  const drawing = classes.find(item => item.id === drawingId) ?? classes[0];
  const reviewed = images.filter(image => image.review !== 'unreviewed').length;

  function fail(reason: unknown) {
    setError(reason instanceof Error ? reason.message : '操作を完了できませんでした。');
  }

  function showImage(id: string) {
    setCurrentId(id);
    select(undefined);
    chooseTool('draw');
    setError('');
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
          <button type="button" className={s.addImages} onClick={() => add.current?.click()}><Icon name="add" />画像を追加</button>
        </div>
        {images.length > 0 && <div className={s.progress}>
          <progress max={images.length} value={reviewed} aria-label="確認の進捗" />
          {reviewed} / {images.length} 枚を確認
        </div>}
        <div className={s.thumbnails}>
          {images.map((item, i) => <button key={item.id} type="button" aria-current={current.id === item.id}
            onClick={() => showImage(item.id)} aria-label={`画像${i + 1} ${item.file.name} ${reviews[item.review]} 枠${item.boxes.length}個`}>
            <Preview file={item.file} alt="" loading="lazy" />
            <span><strong title={item.file.name}>{i + 1}. {item.file.name}</strong>
              <small data-review={item.review}>{reviews[item.review]} · {item.boxes.length}枠</small></span>
          </button>)}
          {!images.length && <p>追加した画像をここで切り替えられます。</p>}
        </div>
      </section>
      <section className={s.work} aria-label="矩形の編集">
        {!current ? <div className={s.empty}>
          <Icon name="image" />
          <h2>囲みたい画像を選びます</h2>
          <p>PNG・JPEG・WebPを複数選べます。<br/>1枚20 MiB・1600万画素以下、合計64枚まで。</p>
          <button className={s.primary} type="button" onClick={() => add.current?.click()}>手元の画像を選ぶ</button>
          {exampleImages && <button type="button" onClick={() => void load(exampleImages)}>生成サンプルを試す</button>}
        </div> : <>
          <div className={s.fileBar}>
            <strong title={current.file.name}>{current.file.name}</strong>
            {drawing && <label className={s.quick} style={accent(classes.indexOf(drawing))}>
              <i /> <span>囲むクラス</span>
              <select aria-label="囲むクラス" value={drawing.id} onChange={event => drawWith(classes[event.target.selectedIndex])}>
                {classes.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
              </select>
            </label>}
            <button type="button" aria-label="画像を置換" title="画像を置換" onClick={() => replace.current?.click()}>
              <Icon name="replace" /><span>画像を置換</span>
            </button>
          </div>
          <ImageStage key={current.id} {...{ classes, drawing, selected, tool, chooseTool, select, commit, step }} image={current} />
          <div className={s.reviewBar}>
            <div><strong data-review={current.review}>{reviews[current.review]}</strong>
              <p>{current.review !== 'unreviewed' ? '枠や割り当てを編集すると未確認に戻ります。'
                : current.boxes.length ? '対象をすべて囲んだら確認してください。' : '対象が写っていない場合だけ確認してください。'}</p>
            </div>
            {!drawing ? <button type="button" className={s.primary} onClick={() => field.current?.focus()}>クラスを作成</button>
              : <button type="button" className={current.review === 'unreviewed' ? s.primary : ''} onClick={review}>
                {current.review === 'unreviewed' ? <><Icon name="check" />{current.boxes.length ? '対象ありで確認' : '対象なしで確認'}</> : '確認を解除'}
              </button>}
          </div>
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
                <i /><span title={item.name}>{item.name}</span>{item.id === drawing?.id && <Icon name="check" />}</button>
              <button type="button" aria-label={`${item.name}を改名`} title="改名"
                onClick={() => { setRenaming(item.id); setName(item.name); setError(''); field.current?.focus(); }}><Icon name="edit" /></button>
              <button type="button" className={s.danger} aria-label={`${item.name}を削除`} title="クラスを削除"
                onClick={() => removeClass(item)}><Icon name="delete" /></button>
            </div>)}
          </div>
        </section>
        <section aria-label="枠一覧">
          <h2>この画像の枠 <small>{current?.boxes.length ?? 0}</small></h2>
          <p>{current?.boxes.length ? '重なった枠も一覧から選択できます。' : '囲んだ対象が一覧に並びます。'}</p>
          <div className={s.boxes}>
            {current?.boxes.map((box, i) => {
              const index = classes.findIndex(item => item.id === box.classId);
              return <button type="button" key={box.id} aria-pressed={selected?.id === box.id} style={accent(index)}
                onClick={() => { select(box.id); chooseTool('select'); }}>
                <b>{i + 1}</b><span>{classes[index].name}</span><Icon name="select" />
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
              <Icon name="delete" />枠を削除</button>
          </div>}
        </section>
      </div>
    </div>
  </div>;
}
