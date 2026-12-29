import { readdirSync, readFileSync } from 'node:fs';
import os from 'node:os';
import type { Browser, Page } from '@playwright/test';

const GiB = 2 ** 30;
export const limits = {
  trials: 3, caseMs: 120_000, suiteMs: 900_000, sampleMs: 50, stopRss: 3 * GiB, reserve: 2 * GiB,
  targetRss: 2 * GiB, operationMs: 2000, runMs: 10000, frameP95Ms: 100, frameMaxMs: 500, cancelMs: 250,
};

function read(path: string) {
  try { return readFileSync(path, 'utf8').trim(); }
  catch { return null; } // e.g. a Chromium child exited between samples
}

const linux = process.platform === 'linux';
const group = '/sys/fs/cgroup/';
const groupLimit = Number(read(group + 'memory.max')) || null;
export const environment = {
  os: read('/etc/os-release')?.match(/^PRETTY_NAME="(.+)"/m)?.[1] ?? os.type(), kernel: os.release(), arch: os.arch(), cpu: os.cpus()[0]?.model,
  logicalCpus: os.cpus().length, cpuMax: read(group + 'cpu.max'),
  osBytes: os.totalmem(), cgroupBytes: groupLimit, node: process.version, zlib: process.versions.zlib,
};

export function remainingMemory() {
  const current = read(group + 'memory.current');
  return Math.min(os.freemem(), groupLimit && current ? groupLimit - Number(current) : Infinity);
}

export function stopReason(rss: number | null, available: number) {
  if (available < limits.reserve) return 'Insufficient OS/cgroup memory remaining';
  if (rss !== null && rss >= limits.stopRss) return 'Chromium RSS limit';
}

// Count only the browser under test and its descendants. This is sampled
// summed RSS, so shared mappings may be counted more than once.
export function treeRss(root: number, processes: Map<number, { ppid: number; rss: number }>) {
  if (!processes.has(root)) return null;
  const children = new Set([root]);
  let total = 0;
  for (const pid of children) {
    total += processes.get(pid)!.rss;
    for (const [id, item] of processes) if (item.ppid === pid) children.add(id);
  }
  return total;
}

function browserRss(root: number) {
  if (!linux) return null;
  const processes = new Map<number, { ppid: number; rss: number }>();
  for (const id of readdirSync('/proc')) {
    if (!/^\d+$/.test(id)) continue;
    const status = read('/proc/' + id + '/status');
    const ppid = status?.match(/^PPid:\s+(\d+)/m);
    const rss = status?.match(/^VmRSS:\s+(\d+) kB/m);
    if (ppid && rss) processes.set(+id, { ppid: +ppid[1], rss: +rss[1] * 1024 });
  }
  return treeRss(root, processes);
}

export type Peak = { rss: number | null; pageHeap: number | null; samples: number };
export const emptyPeak = (): Peak => ({ rss: null, pageHeap: null, samples: 0 });

export async function monitor(browser: Browser, page: Page, peak: Peak,
  perPhase: Record<string, Peak>, phase: () => string, stop: (reason: string) => void) {
  const system = await browser.newBrowserCDPSession();
  const { processInfo } = await system.send('SystemInfo.getProcessInfo');
  const root = processInfo.find(p => p.type === 'browser')!.id;
  const tab = await page.context().newCDPSession(page);
  let pending = false;
  function sample() {
    const rss = browserRss(root);
    const reason = stopReason(rss, remainingMemory());
    const targets = [peak, perPhase[phase()] ??= emptyPeak()];
    for (const target of targets) {
      target.samples++;
      if (rss !== null) target.rss = Math.max(rss, target.rss ?? 0);
    }
    if (reason) return stop(reason);
    // A blocked renderer must not suspend the separate RSS watchdog.
    if (pending) return;
    pending = true;
    void tab.send('Runtime.getHeapUsage').then(({ usedSize }) => {
      for (const target of targets) target.pageHeap = Math.max(usedSize, target.pageHeap ?? 0);
    }).catch(() => { /* target may be navigating or gone */ }).finally(() => { pending = false; });
  }
  sample();
  const timer = setInterval(sample, limits.sampleMs);
  return () => clearInterval(timer);
}
