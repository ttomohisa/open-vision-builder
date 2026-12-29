import type { RunSummary } from '../../src/protocol.ts';
import type { Mark } from './timing.ts';

type Job = {
  start: number; end?: number; frames: number[]; steps: number; cancel?: number; cancelledAtStep?: number;
  result?: { summary: RunSummary; marks: Mark[] }; error?: string;
};
type Observation = {
  imports: number[]; lastChange: number; ready: number; edit: number;
  commits: { revision: number; count: number; start: number; complete: number }[];
  job?: Job; stale: boolean;
};

declare global {
  interface Window { __perf: Observation }
}

// Installed by Playwright in the isolated test context before App mounts.
export function observe() {
  const now = () => performance.now();
  const data: Observation = window.__perf = { imports: [], lastChange: 0, ready: 0, edit: 0, commits: [], stale: false };
  const put = IDBObjectStore.prototype.put;
  IDBObjectStore.prototype.put = function (...args) {
    const start = now();
    const request = put.apply(this, args);
    if (this.name === 'drafts' && args[1] === 'current') {
      const { revision, images } = args[0];
      const count = images.length;
      this.transaction.addEventListener('complete', () => data.commits.push({ revision, count, start, complete: now() }));
    }
    return request;
  };

  const imageCount = () => document.querySelectorAll('.thumbnail-list li').length;
  let expected = 0;
  document.addEventListener('change', event => {
    if (event.target instanceof HTMLInputElement && event.target.multiple) {
      data.lastChange = now();
      expected = imageCount() + event.target.files!.length;
    }
  }, true);
  document.addEventListener('input', () => { data.edit = now(); }, true);
  document.addEventListener('click', event => {
    const button = event.target instanceof Element && event.target.closest('button');
    if (!button) return;
    if (button.matches('.training-actions .button-primary')) {
      const job: Job = data.job = { start: now(), frames: [], steps: 0 };
      const tick = () => {
        job.frames.push(now());
        if (!job.end) requestAnimationFrame(tick);
      };
      tick();
    } else if (button.matches('.button-cancel') && data.job) {
      data.job.cancel = now();
      data.job.cancelledAtStep = data.job.steps;
    }
  }, true);

  window.Worker = class extends Worker {
    constructor(...args: ConstructorParameters<typeof Worker>) {
      super(...args);
      const job = data.job;
      if (!job) return;
      this.addEventListener('message', ({ data: message }) => {
        if (message.type === 'progress' && message.loss !== undefined) job.steps++;
        if (message.type === 'error') job.error = message.message;
        if (message.type === 'result') {
          if (job !== data.job || job.cancel) data.stale = true;
          job.result = { summary: message.summary, marks: message.marks };
        }
      });
    }
  };

  new MutationObserver(() => {
    if (data.lastChange && imageCount() === expected && document.querySelector('.class-name input:enabled')) {
      data.ready = now();
      data.imports.push(data.ready - data.lastChange);
      data.lastChange = 0;
    }
    const job = data.job;
    if (!job || job.end) return;
    if ((job.result && document.querySelector('.download-button')) ||
        (job.cancel && document.querySelector('#training .status-notice')?.textContent?.includes('中断しました'))) {
      job.end = now();
    }
  }).observe(document, { subtree: true, childList: true, attributes: true, characterData: true });
}
