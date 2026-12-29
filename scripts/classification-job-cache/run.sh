#!/usr/bin/env bash
# From the repository root. No checkout or implicit fetch. Isolate A/B from
# both the current checkout and the previous prototype's Worker instrumentation.
set -euo pipefail
a=91d9e1970e10165f53d66d8f4e5392ef0af3b06f
b=8aa23857f64b75b302488b82404419a1c985acdc
perf=b36cbbbb13496a0fb67a085f6fe165bb019af757
reuse=cb34feca27d29a4f368539368e072deec7f5b883
for sha in "$a" "$b" "$perf" "$reuse"; do
  git cat-file -e "$sha^{commit}" || { echo "Missing commit $sha (see the replay instructions)" >&2; exit 1; }
done
mkdir -p artifacts/classification-job-cache
stage=$(mktemp -d "$PWD/artifacts/classification-job-cache/work-XXXXXX")
git archive "$perf" scripts/classification-perf | tar -xf - -C "$stage"
git archive "$reuse" scripts/classification-reuse/{comparison,verify}.ts | tar -xf - -C "$stage"
cp -R scripts/classification-job-cache "$stage/scripts/"
for mode in A B; do
  ref=$a
  if [[ $mode == B ]]; then ref=$b; fi
  mkdir "$stage/$mode"
  git archive "$ref" src index.html package.json vite.config.ts tsconfig.json | tar -xf - -C "$stage/$mode"
  ln -s "$PWD/public" "$stage/$mode/public"
  ln -s "$PWD/dist" "$stage/$mode/dist"
done
ln -s B/src "$stage/src"
git diff --exit-code "$a" "$b" -- src/ml/preprocess.ts src/ml/decode.ts src/ml/head.ts src/ml/onnx.ts
git diff --exit-code "$a" -- package.json package-lock.json scripts/predict.py
if [[ ${1:-} == --typecheck ]]; then
  exec node_modules/.bin/tsc --ignoreConfig --allowImportingTsExtensions --noEmit --moduleResolution bundler \
    --module esnext --target es2022 --skipLibCheck --strict --types node,vite/client "$stage"/scripts/classification-job-cache/*.ts
fi
exec node "$stage/scripts/classification-job-cache/run.ts" "$stage" "$a" "$b" "$perf" "$reuse" "$@"
