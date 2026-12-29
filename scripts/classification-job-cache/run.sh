#!/usr/bin/env bash
# From the repository root. No checkout or implicit fetch. Isolate A/B from
# both the current checkout and the previous prototype's Worker instrumentation.
set -euo pipefail
a=91d9e1970e10165f53d66d8f4e5392ef0af3b06f
b=8aa23857f64b75b302488b82404419a1c985acdc
perf=b36cbbbb13496a0fb67a085f6fe165bb019af757
reuse=cb34feca27d29a4f368539368e072deec7f5b883
for sha in "$a" "$perf" "$reuse"; do
  git cat-file -e "$sha^{commit}" || { echo "Missing commit $sha (see the replay instructions)" >&2; exit 1; }
done
mkdir -p artifacts/classification-job-cache
stage=$(mktemp -d "$PWD/artifacts/classification-job-cache/work-XXXXXX")
git archive "$perf" scripts/classification-perf | tar -xf - -C "$stage"
git archive "$reuse" scripts/classification-reuse/{comparison,verify}.ts | tar -xf - -C "$stage"
cp -R scripts/classification-job-cache "$stage/scripts/"
for mode in A B; do
  mkdir "$stage/$mode"
  git archive "$a" src index.html package.json vite.config.ts tsconfig.json | tar -xf - -C "$stage/$mode"
  ln -s "$PWD/public" "$stage/$mode/public"
  ln -s "$PWD/dist" "$stage/$mode/dist"
done
# Reconstruct the four exact trial files, even after a squash merge. The
# patch and cache implementation stay outside the normal delivery build.
trial=scripts/classification-job-cache
git apply --whitespace=error --directory="${stage#"$PWD"/}/B" "$trial/wiring.patch"
cp "$trial/job-features.ts" "$stage/B/src/ml/"
(
  cd "$stage/B"
  sha256sum --quiet --check <<'END_HASHES'
536af2a6db1a73e63e2d2121ab33918139a44f6dc86434324c9d35fea09df723  src/App.tsx
88bb3d1d94629b6589694b161b0563e09130f130370cba4382df2ef101628d63  src/worker.ts
8c16f6b947632258fcbc3124dd8f0a86a7ad8cd25acae97cdfd9144d4433bff0  src/protocol.ts
cce996447268c187af8c389ba29899b38d525e79832cf78ea162c67f7feb9e81  src/ml/job-features.ts
END_HASHES
)
ln -s B/src "$stage/src"
git diff --exit-code "$a" -- package.json package-lock.json scripts/predict.py
if [[ ${1:-} == --typecheck ]]; then
  node_modules/.bin/tsc --project "$stage/B/tsconfig.json"
  exec node_modules/.bin/tsc --ignoreConfig --allowImportingTsExtensions --noEmit --moduleResolution bundler \
    --module esnext --target es2022 --skipLibCheck --strict --types node,vite/client "$stage"/scripts/classification-job-cache/*.ts
fi
exec node "$stage/scripts/classification-job-cache/run.ts" "$stage" "$a" "$b" "$perf" "$reuse" "$@"
