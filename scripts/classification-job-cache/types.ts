// Let the standalone tests use the measured module byte-for-byte. In the
// isolated candidate build the same import resolves to src/ml/types.ts.
export type { ModelManifest } from '../../src/ml/types';
