#!/usr/bin/env bash
# Run from the repository root. Materialize only the pinned helpers under
# ignored artifacts, even when #13 has not yet landed. No implicit network.
set -euo pipefail
helpers=b36cbbbb13496a0fb67a085f6fe165bb019af757
if ! git cat-file -e "$helpers^{commit}" 2>/dev/null; then
  echo 'Fetch the measurement helpers first: git fetch origin refs/pull/13/head' >&2
  exit 1
fi
mkdir -p artifacts/classification-reuse
stage=$(mktemp -d "$PWD/artifacts/classification-reuse/tools-XXXXXX")
git archive "$helpers" scripts/classification-perf docs/verification/evidence/2026-12-29-classification-browser-ef23147.json |
  tar -xf - -C "$stage"
cp -R scripts/classification-reuse "$stage/scripts/"
mkdir -p "$stage/src/ml"
cp src/ml/preprocess.ts "$stage/src/ml/"
cp src/protocol.ts "$stage/src/"
if [[ ${1:-} == --typecheck ]]; then
  exec node_modules/.bin/tsc --ignoreConfig --allowImportingTsExtensions --noEmit --moduleResolution bundler \
    --module esnext --target es2022 --skipLibCheck --strict --types node,vite/client "$stage"/scripts/classification-reuse/*.ts
else
  exec node "$stage/scripts/classification-reuse/run.ts" "$helpers" "$@"
fi
