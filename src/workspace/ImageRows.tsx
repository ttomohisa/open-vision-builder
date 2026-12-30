import { useLayoutEffect, useRef, useState } from 'react';
import type { Sample, Split } from '../protocol';
import { MAX_IMAGES } from '../project-images';
import { Icon } from './Icon';
import './images.css';

type Photo = Pick<Sample, 'id' | 'name' | 'label' | 'split'> & { preview: string };

interface Props {
  labels: string[];
  trimmedLabels: string[];
  samples: Photo[];
  disabled: boolean;
  rename: (index: number, name: string) => void;
  removeClass: (index: number) => void;
  add: (files: File[], index: number, split: Split) => void;
  remove: (id: string) => void;
}

const title = { train: '学習用', test: '評価用' };

function Viewer({ images, labels, initial, close }: {
  images: Photo[]; labels: string[]; initial: number; close: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [index, setIndex] = useState(initial);
  const photo = images[index];
  const step = (n: number) => setIndex(i => Math.max(0, Math.min(i + n, images.length - 1)));
  useLayoutEffect(() => {
    const element = dialog.current!;
    element.showModal();
    return () => element.close();
  }, []);

  function navigationButton(direction: -1 | 1) {
    const previous = direction === -1;
    const atEnd = previous ? index === 0 : index === images.length - 1;
    // Native disabled would blur the active button and lose arrow keys at the first or last image.
    return <button type="button" aria-label={previous ? '前の画像' : '次の画像'}
      aria-disabled={atEnd} tabIndex={atEnd ? -1 : 0} onClick={atEnd ? undefined : event => {
        event.currentTarget.focus({ preventScroll: true });
        step(direction);
      }}>
      <Icon kind={previous ? 'previous' : 'next'} />
    </button>;
  }

  return <dialog ref={dialog} className="image-viewer" aria-label="画像を拡大表示" onCancel={close}
    onKeyDown={event => {
      if (event.key === 'ArrowRight' || event.key === 'ArrowLeft') {
        event.preventDefault();
        step(event.key === 'ArrowRight' ? 1 : -1);
      }
    }}>
    <div className="viewer-heading">
      <strong>{labels[photo.label] || `クラス${photo.label + 1}`}</strong>
      <span>{title[photo.split]}</span>
      <button type="button" aria-label="拡大表示を閉じる" onClick={close}><Icon kind="close" /></button>
    </div>
    <img src={photo.preview} alt={photo.name} />
    <div className="viewer-caption">
      {navigationButton(-1)}
      <div aria-live="polite" aria-atomic="true">
        <bdi>{photo.name}</bdi>
        <span>{index + 1} / {images.length} 枚</span>
      </div>
      {navigationButton(1)}
    </div>
  </dialog>;
}

interface GroupProps extends Pick<Props, 'disabled' | 'add' | 'remove'> {
  group: Photo[];
  label: string;
  index: number;
  split: Split;
  full: boolean;
  view: (image: Photo) => void;
}

function ImageGroup({ group, label, index, split, full, disabled, add, remove, view }: GroupProps) {
  const [dragging, setDragging] = useState(false);
  const empty = group.length === 0;
  const name = `クラス${index + 1}の${title[split]}画像を追加`;
  const picker = <label className={`file-picker${empty ? ' empty-images' : ''}`}>
    <Icon kind={empty ? 'image' : 'plus'} />
    {full ? `上限${MAX_IMAGES}枚` : '画像を追加'}
    {empty && !full && <small>またはここにドロップ</small>}
    <input type="file" accept="image/png,image/jpeg,image/webp" multiple aria-label={name}
      disabled={disabled || full} onChange={event => {
        const files = Array.from(event.currentTarget.files ?? []);
        event.currentTarget.value = '';
        add(files, index, split);
      }} />
  </label>;

  return <div className={`image-group ${split}${dragging ? ' is-over' : ''}`}
    onDragOver={event => {
      if (!event.dataTransfer.types.includes('Files')) return;
      event.preventDefault();
      event.dataTransfer.dropEffect = disabled ? 'none' : 'copy';
      setDragging(!disabled);
    }}
    onDragLeave={event => {
      if (event.relatedTarget instanceof Node && event.currentTarget.contains(event.relatedTarget)) return;
      setDragging(false);
    }}
    onDrop={event => {
      event.preventDefault();
      setDragging(false);
      if (!disabled) add(Array.from(event.dataTransfer.files), index, split);
    }}>
    <div className="group-heading">
      <h3>{title[split]}<span>{group.length}枚</span></h3>
      {!empty && picker}
    </div>
    {empty ? picker : <ul className="thumbnail-list" aria-label={`${label}の${title[split]}画像`}>
      {group.map((photo, i) => <li key={photo.id}>
        <button type="button" className="thumbnail" title={photo.name} disabled={disabled}
          aria-label={`${title[split]}${i + 1}枚目の${photo.name}を拡大`} onClick={event => {
            // Safari does not always focus a clicked button. The dialog restores this focus on close.
            event.currentTarget.focus({ preventScroll: true });
            view(photo);
          }}>
          <img src={photo.preview} alt={photo.name} draggable={false} />
        </button>
        <div className="thumbnail-caption">
          <bdi title={photo.name}>{photo.name}</bdi>
          <button type="button" className="remove-image" aria-label={`${photo.name}を削除`}
            disabled={disabled} onClick={() => remove(photo.id)}><Icon kind="close" /></button>
        </div>
      </li>)}
    </ul>}
  </div>;
}

export function ImageRows({ labels, trimmedLabels, samples, disabled, rename, removeClass, add, remove }: Props) {
  const [viewing, setViewing] = useState<Photo | null>(null);
  const rows = labels.map((_, i) => ({
    train: samples.filter(photo => photo.label === i && photo.split === 'train'),
    test: samples.filter(photo => photo.label === i && photo.split === 'test'),
  }));
  // Browse in the visible order, independent of the order used by the training worker.
  const images = rows.flatMap(row => [...row.train, ...row.test]);

  return <div className="class-grid">
    {labels.map((label, i) => <article key={i} className="class-card" aria-label={`クラス${i + 1}`}>
      <div className="class-header">
        <span className="class-number" aria-hidden="true">{String(i + 1).padStart(2, '0')}</span>
        <label className="class-name">
          <input aria-label={`クラス${i + 1}の名前`} value={label} maxLength={80} disabled={disabled}
            placeholder="クラス名" aria-invalid={!trimmedLabels[i] || trimmedLabels.filter(n => n === trimmedLabels[i]).length > 1}
            onChange={event => rename(i, event.target.value)} />
          <Icon kind="edit" />
        </label>
        {labels.length > 2 && <button type="button" className="remove-class" aria-label={`クラス${i + 1}を削除`}
          disabled={disabled} onClick={() => removeClass(i)}><Icon kind="trash" /></button>}
      </div>
      {(['train', 'test'] as const).map(split => <ImageGroup key={split} index={i} split={split}
        label={label || `クラス${i + 1}`} group={rows[i][split]} full={samples.length >= MAX_IMAGES}
        disabled={disabled} add={add} remove={remove} view={setViewing} />)}
    </article>)}
    {viewing && <Viewer images={images} labels={labels} initial={images.indexOf(viewing)} close={() => setViewing(null)} />}
  </div>;
}
