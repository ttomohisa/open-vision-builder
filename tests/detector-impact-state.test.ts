import { describe, expect, it } from 'vitest';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { ImpactProgress, validateImpactPlan, remainingTimeoutMs } from '../scripts/detector-impact-state.mjs';
import plan from './fixtures/detector-impact-plan.json';
import adam from './fixtures/detector-head-adamw-plan.json';
import inputs from './fixtures/detector-impact-data.json';
import evidence from '../docs/verification/evidence/2026-12-29-dfine-head-adamw.json';

describe('bounded detector experiment controller', () => {
  it('provides an integer child-process timeout from a fractional monotonic clock', () => {
    expect(remainingTimeoutMs(900000, 4933.208427)).toBe(895066);
    expect(() => remainingTimeoutMs(900000, 900000.5)).toThrow(/budget/);
  });
  it('refuses updates before each successful same-feature control', () => {
    const state = new ImpactProgress(['a', 'b', 'c', 'd']);
    expect(() => state.acceptStep(0, 'a')).toThrow(/control/);
    state.recordControl(0, true);
    for (let i = 0; i < 6; i++) state.acceptStep(i, ['a', 'b', 'c', 'd'][i % 4]);
    expect(() => state.acceptStep(6, 'c')).toThrow(/control/);
    state.recordControl(6, false);
    expect(() => state.recordControl(6, true)).toThrow(/stopped/);
    expect(() => state.acceptStep(6, 'c')).toThrow(/stopped/);
    expect(state.snapshot()).toMatchObject({ status: 'stopped', completedSteps: 6 });
  });

  it('rejects skipped, duplicated or reordered updates and requires the final control', () => {
    const state = new ImpactProgress(['a', 'b', 'c', 'd']);
    state.recordControl(0, true);
    expect(() => state.acceptStep(1, 'b')).toThrow(/order/);
    expect(() => state.acceptStep(0, 'b')).toThrow(/order/);
    for (let i = 0; i < 12; i++) {
      if (i === 6) state.recordControl(6, true);
      state.acceptStep(i, ['a', 'b', 'c', 'd'][i % 4]);
    }
    expect(() => state.finish()).toThrow(/control/);
    state.recordControl(12, true);
    state.finish();
    expect(state.snapshot()).toMatchObject({ status: 'completed', completedSteps: 12 });
    expect(() => state.acceptStep(12, 'a')).toThrow(/completed/);
  });

  it('refuses an unbound plan or a changed experiment schedule', () => {
    const bound = { ...plan, datasetManifestSha256: 'a'.repeat(64) };
    expect(() => validateImpactPlan(bound, 'a'.repeat(64))).not.toThrow();
    expect(() => validateImpactPlan({ ...bound, datasetManifestSha256: null }, 'a'.repeat(64))).toThrow(/digest/);
    expect(() => validateImpactPlan(bound, 'b'.repeat(64))).toThrow(/digest/);
    expect(() => validateImpactPlan({ ...bound, recipe: { ...bound.recipe, steps: 24 } }, 'a'.repeat(64))).toThrow(/recipe/);
    expect(() => validateImpactPlan({ ...bound, controls: { ...bound.controls, checkpoints: [0, 12] } }, 'a'.repeat(64))).toThrow(/control/);
  });

  it('rejects changing the learning or quality decision conditions before a run', () => {
    const bound = { ...plan, datasetManifestSha256: 'a'.repeat(64) };
    for (const key of ['minimumTrainLossReduction', 'maximumOwnLossRelativeGap', 'maximumEvaluationAp50Gap', 'maximumEvaluationAp50Drop']) {
      expect(() => validateImpactPlan({ ...bound, criteria: { ...bound.criteria, [key]: 1 } }, 'a'.repeat(64))).toThrow(/criteria/);
    }
    expect(() => validateImpactPlan({ ...bound, metrics: { ...bound.metrics, scoreThreshold: 0.5 } }, 'a'.repeat(64))).toThrow(/metrics/);
  });
});

describe('native-first head experiment', () => {
  const hash = createHash('sha256').update(readFileSync('tests/fixtures/detector-head-adamw-plan.json')).digest('hex');
  const summary = {
    status: 'completed', steps: 12, planSha256: hash, datasetManifestSha256: adam.datasetManifestSha256,
    frozenUnchanged: true, learning: { trainTotalBefore: 100, trainTotalAfter: 99, parameterDeltaL2: { localization: 1, classification: 2 } },
  };
  const progress = () => new ImpactProgress(['a', 'b', 'c', 'd'], adam);

  it('reconstructs the recorded stop from the four saved endpoints without running a model', () => {
    const { execution, reference, browser } = evidence;
    const train = inputs.images.filter(image => image.split === 'train').map(image => image.id);
    expect(reference.trainingEndpoints.map(row => row.id)).toEqual(train);
    expect(reference.stepsBeforeUpdate.map(row => row.id)).toEqual([...train, ...train, ...train]);
    const mean = (key: 'initial' | 'final') => reference.trainingEndpoints.reduce((sum, row) => sum + row[key].total, 0) / train.length;
    const norm = (group: string) => Math.sqrt(Object.entries(reference.trainedTensors)
      .filter(([name]) => name.includes(group)).reduce((sum, [, tensor]) => sum + tensor.squaredDeltaL2, 0));
    const learning = { trainTotalBefore: mean('initial'), trainTotalAfter: mean('final'),
      parameterDeltaL2: { localization: norm('bbox_embed'), classification: norm('class_embed') } };
    expect(learning).toEqual(execution.native.learning);
    const state = new ImpactProgress(train, adam);
    expect(state.recordNative({ ...execution.native, learning })).toEqual({ passed: false, trainLossReduction: execution.native.trainLossReduction });
    expect(state.snapshot()).toEqual(execution.progress);
    expect(browser).toEqual({ initialImages: 0, steps: 0, finalImages: 0, checkpoints: 0 });
    expect(execution.decision).toBe('native-learning-gate-failure');
  });

  it('binds the exact new plan and rejects optimizer substitution in either experiment', () => {
    expect(() => validateImpactPlan(adam, adam.datasetManifestSha256, hash)).not.toThrow();
    expect(() => validateImpactPlan(adam, adam.datasetManifestSha256, '0'.repeat(64))).toThrow();
    for (const [base, recipe] of [[plan, adam.recipe], [adam, plan.recipe]] as const) {
      expect(() => validateImpactPlan({ ...base, recipe }, base.datasetManifestSha256, hash)).toThrow();
    }
  });

  it('blocks all browser controls until the native result reaches the inclusive 1% boundary', () => {
    const state = progress();
    expect(() => state.recordControl(0, true)).toThrow(/native/i);
    expect(state.recordNative(summary)).toEqual({ passed: true, trainLossReduction: 0.01 });
    expect(() => state.recordNative(summary)).toThrow();
    state.recordControl(0, true);
    state.acceptStep(0, 'a');
  });

  it('stops with zero browser steps when either head is unchanged or the gain is below 1%', () => {
    for (const change of [{ trainTotalAfter: 99.0001 }, { parameterDeltaL2: { localization: 1, classification: 0 } }]) {
      const state = progress();
      expect(state.recordNative({ ...summary, learning: { ...summary.learning, ...change } }).passed).toBe(false);
      expect(state.snapshot()).toEqual({ status: 'stopped', reason: 'native-learning-gate-failure', completedSteps: 0, controls: [] });
      expect(() => state.recordControl(0, true)).toThrow(/stopped/);
      expect(() => state.recordNative(summary)).toThrow(/stopped/);
    }
  });

  it('treats corrupt or incomplete measurements as errors', () => {
    for (const change of [{ status: 'error' }, { steps: 11 }, { planSha256: '0'.repeat(64) },
      { datasetManifestSha256: '0'.repeat(64) }, { frozenUnchanged: false },
      { learning: { ...summary.learning, trainTotalBefore: 0 } }, { learning: { ...summary.learning, trainTotalAfter: NaN } }]) {
      expect(() => progress().recordNative({ ...summary, ...change })).toThrow(/native/i);
    }
  });
});
