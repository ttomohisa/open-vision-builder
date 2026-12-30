import type { KeyboardEvent, ReactNode } from 'react';
import { Icon } from './Icon';
import './workspace.css';

export function WorkspaceHeader({ title, development, children }: {
  title: string; development?: boolean; children: ReactNode;
}) {
  return <header className="site-header" id="top">
    <div className="header-inner">
      <div className="brand">
        <svg aria-hidden="true" viewBox="0 0 28 28" fill="none">
          <path d="M10 3H5a2 2 0 0 0-2 2v5m15-7h5a2 2 0 0 1 2 2v5M3 18v5a2 2 0 0 0 2 2h5m15-7v5a2 2 0 0 1-2 2h-5"
            stroke="currentColor" strokeWidth="2.4" />
          <circle cx="14" cy="14" r="6" fill="#ff704a" />
        </svg>
        <span>Open Vision Builder</span>
      </div>
      <h1>{title}</h1>
      {development && <small>開発用</small>}
      <div className="header-actions">
        <span className="local-badge"><Icon kind="shield" />この端末で処理</span>
        {children}
      </div>
    </div>
  </header>;
}

interface Navigation {
  index: number;
  count: number;
  onMove: (index: number) => void;
}

// Only bind this to image navigation controls or the modal viewer. In the
// editor arrow keys must remain available to text, selects and the zoomed viewport.
export function navigateImages(event: KeyboardEvent, { index, count, onMove }: Navigation) {
  if (event.defaultPrevented || event.nativeEvent.isComposing || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
  if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
  event.preventDefault();
  const next = index + (event.key === 'ArrowLeft' ? -1 : 1);
  if (next >= 0 && next < count) onMove(next);
}

export function ImageNavigation({ index, count, onMove }: Navigation) {
  function arrow(direction: -1 | 1) {
    const next = index + direction;
    const atEnd = next < 0 || next >= count;
    const previous = direction === -1;
    const label = previous ? '前の画像' : '次の画像';
    // Native disabled would drop focus when the arrow reaches the end.
    return <button type="button" aria-label={label} title={previous ? '前の画像（←）' : '次の画像（→）'}
      aria-keyshortcuts={previous ? 'ArrowLeft' : 'ArrowRight'}
      aria-disabled={atEnd} tabIndex={atEnd ? -1 : 0} onClick={atEnd ? undefined : event => {
        event.currentTarget.focus({ preventScroll: true });
        onMove(next);
      }}>
      <Icon kind={previous ? 'previous' : 'next'} />
    </button>;
  }
  return <div className="image-navigation" role="group" aria-label="画像の移動"
    onKeyDown={event => navigateImages(event, { index, count, onMove })}>
    {arrow(-1)}
    <span aria-live="polite" aria-atomic="true">{index + 1} / {count}</span>
    {arrow(1)}
  </div>;
}
