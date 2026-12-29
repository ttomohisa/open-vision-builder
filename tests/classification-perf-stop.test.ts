import { afterEach, expect, it, vi } from 'vitest';

// Exercise the CLI lifecycle without a build, model, Chromium or real OS signals.
const fake = vi.hoisted(() => ({
  files: new Map<string, string>(), signals: new Map<string, () => void>(),
  build: vi.fn(), launch: vi.fn(), trial: vi.fn(),
}));
vi.mock('node:child_process', () => ({ execFileSync: () => ' ' }));
vi.mock('node:util', () => ({ parseArgs: () => ({ values: { run: true, 'app-ref': 'HEAD' } }) }));
vi.mock('node:fs', () => ({
  existsSync: () => true, mkdirSync: () => {}, mkdtempSync: () => 'test', readdirSync: () => [],
  readFileSync: () => '{}',
  writeFileSync: (path: string, data: string) => fake.files.set(path, data),
  renameSync: (from: string, to: string) => fake.files.set(to, fake.files.get(from)!),
}));
vi.mock('@playwright/test', () => ({ chromium: { launch: fake.launch } }));
vi.mock('../scripts/classification-perf/project.ts', () => ({ prepareImages: () => [{ count: 12 }] }));
vi.mock('../scripts/classification-perf/resources.ts', () => ({
  limits: { trials: 3, caseMs: 120000, suiteMs: 900000 }, environment: {},
  remainingMemory: () => Infinity, stopReason: () => undefined,
}));
vi.mock('../scripts/classification-perf/static.ts', () => ({ buildSite: fake.build }));
vi.mock('../scripts/classification-perf/trial.ts', () => ({ trialRecord: fake.trial }));

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  vi.clearAllMocks();
  fake.files.clear();
  fake.signals.clear();
  vi.resetModules();
});

it.each(['build', 'close'])('preserves the stop during setup (%s) without starting trial 1', async stage => {
  const cli = Object.create(process, {
    exitCode: { value: 0, writable: true },
    once: { value: (name: string, cb: () => void) => fake.signals.set(name, cb) },
  });
  vi.stubGlobal('process', cli);
  vi.spyOn(console, 'log').mockImplementation(() => {});
  vi.spyOn(console, 'error').mockImplementation(() => {});
  const signal = stage === 'build' ? 'SIGTERM' : 'SIGINT';
  const interrupt = () => fake.signals.get(signal)!();
  fake.build.mockImplementation(async () => {
    if (stage === 'build') interrupt();
    return { manifest: {} };
  });
  const close = vi.fn().mockResolvedValue(undefined).mockImplementationOnce(async () => interrupt());
  fake.launch.mockResolvedValue({ version: () => 'test', close });

  await import('../scripts/classification-perf/run.ts');
  expect(cli.exitCode).toBe(1);
  expect(fake.launch).toHaveBeenCalledTimes(stage === 'build' ? 0 : 1);
  expect(fake.trial).not.toHaveBeenCalled();
  const record = [...fake.files].find(([name]) => name.endsWith('run.json'));
  expect(JSON.parse(record![1])).toMatchObject({ status: 'stopped', reason: signal, trials: [] });
  expect([...fake.files.keys()].some(name => name.endsWith('summary.json'))).toBe(false);
});
