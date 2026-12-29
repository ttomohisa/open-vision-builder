export function validateImpactPlan(value: unknown, manifestSha256: string, planSha256?: string): void;
export function remainingTimeoutMs(deadline: number, now: number): number;
export class ImpactProgress {
  constructor(trainIds: string[], plan?: {
    id: string; datasetManifestSha256: string; recipe: { steps: number }; criteria: { minimumTrainLossReduction: number };
  });
  recordNative(summary: unknown): { passed: boolean; trainLossReduction: number };
  recordControl(step: number, passed: boolean): void;
  acceptStep(step: number, id: string): void;
  finish(): void;
  stop(reason: string): void;
  snapshot(): { status: string; completedSteps: number; controls: number[]; reason?: string };
}
