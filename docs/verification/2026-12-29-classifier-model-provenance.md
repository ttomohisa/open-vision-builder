# 分類の基盤 ONNX と実測版の照合

比較元は main `1d9092719a4f1000019fdd8c313631eda98fa20f`。対象は [#7 の実測記録](2026-10-25-classification-real-images.md)と [固定した plan](../../tests/fixtures/classification-real-plan.json) にある MobileNetV4 Conv Small の **学習前** の `backbone.onnx`。科学的比較 PASS と元 controller の通信検査 ERROR を保持する。

## 実行前に決めた範囲

- 同じ公開 checkpoint から作った基盤 ONNX が実測版とバイト単位で一致するか。実ファイルの SHA-256 を plan と照合する。manifest と実ファイルのサイズ・SHA-256、元重みの revision・SHA-256 は別々に確認する。照合不能を一致としない。
- 変換時の CPU 演算経路で生成物が変わる可能性を一つの仮説とする。固定依存・同じ公開重み・同じ `prepare_model.py` で、この x86_64 環境の既定と `ATEN_CPU_CAPABILITY=avx2` の各1回を上限に比較する。出力先を分け、既存の合成入力検証と許容差を維持する。
- 実測版の SHA-256 に一致するファイルを確保できれば、配信版とのグラフ構成、initializer の値、メタデータを静的に比較する。構造や値に差があれば変換条件を次の保存対象に含める。メタデータだけでも strict 判定は変えない。取得不能なら未比較とし、次回の採取手順を残す。
- [ADR 0005](../decisions/0005-bound-numerical-investigation.md) に従い、この切り分けは1テーマ、実作業90分以内。比較完了または判定不能で打ち切り、条件探索や花写真の再学習・再推論は行わない。ファイルの差だけでは過去の変換原因や精度差を判断しない。

## 2026-12-29 の判定

**Pages は #7 の実測版と異なる（`different`、終了1）。** ローカルの `public/` と `dist/` は Pages とバイト単位で一致した。一方、[PR #12 の CI](https://github.com/ttomohisa/open-vision-builder/actions/runs/52500776767/job/162421838438) で #7 の固定 SHA-256 に一致する基盤を再取得できた。[照合 JSON](evidence/2026-12-29-classifier-model-provenance.json) はこの再生成物と Pages の実ファイルを比較した結果。どちらも自分の manifest と整合する。

| 段階 | bytes | SHA-256 | 証拠 |
| --- | ---: | --- | --- |
| 公開重み `model.safetensors` | 15,223,016 | `7a7102ec18f62bbfb555b6fe829bbb5af749516b84174926c29ffdfdfc03aec4` | ローカルキャッシュの実測。各 manifest と plan の出典が一致 |
| #7 と同じ SHA-256 の基盤 `backbone.onnx` | 15,069,036 | `eb823aa24c3d3308ae8e3d65074634aa96800831bb238114207315a79d540e8a` | CI 再生成物の実測。[当時の記録](evidence/2026-10-25-classification-real-images.json) と plan に一致 |
| 配信中の基盤 `backbone.onnx` | 15,069,036 | `28857aef081dbba9e038c04cd8f2dabce28f654c66ffa47af1444179194f21d7` | `public/`・`dist/`・Pages の実測。各 `model.json`・`preparation.json` と整合 |
| #7 の学習後の完全な `model.onnx` | 9,970,699 | `cab71ffbd1387c62df00b8af08a74266e1a8f31598a2cf284f024a2cb4639830` | 当時のブラウザ出力。元の1000クラス head を学習済み5クラス head に置換。基盤の照合対象外 |

公開重みは `timm/mobilenetv4_conv_small.e2400_r224_in1k`、revision `331fb803779522b685cf942e15f914fb6741c1eb`。配信側の元重みは manifest の宣言で確認した。Pages は safetensors を配信しない。[build-info.json](https://ttomohisa.github.io/open-vision-builder/build-info.json) の commit は、最初の取得時（10:37 UTC）が [`1d9092719a4f1000019fdd8c313631eda98fa20f`](https://github.com/ttomohisa/open-vision-builder/actions/runs/41597765483)、#10 公開後の再確認時（10:42 UTC）が [`3f474b75622f86dad0d97779ec2987b57ecc93ab`](https://github.com/ttomohisa/open-vision-builder/actions/runs/52502745940)。いずれも基盤は同じ `28857aef…` で、JSON には後者を保存した。URL の内容は次の公開で変わる。

## 2版の静的比較

- **グラフとメタデータは一致**。両方とも IR 8、opset 17、89 ノードで、接続・属性・入出力と、全94個の initializer の名前・型・形状が一致した。producer は PyTorch 2.6.0。ONNX 内のメタデータと、外部の変換環境記録は別に照合した。
- **値は異なる**。埋め込み FP32 の全 3,761,480 要素中 400,550 要素、94 テンソル中 91 個に相違があった。畳み込みの重み46個（399,250 要素）とバイアス45個（1,300 要素）で、全体の最大絶対差は `3.814697265625e-6`。この値を新しい許容差には使わない。
- [比較スクリプト](../../scripts/compare_classifier_onnx.ts) は同名の initializer の `raw_data` / `float_data` を復号し、許容差なしで値を比較する。独立に [Python の既存検査](../../scripts/classification_real_reference.py)（`_model` と ONNX checker）を通し、`numpy_helper.to_array` で差の数を確認した。両ファイルの initializer から `raw_data` を除いた protobuf 全体も一致した。
- **差が生じた原因と精度への影響は未確定**。10月の [Pages build](https://github.com/ttomohisa/open-vision-builder/actions/runs/40149707858/job/121038458115) 本体は期限切れで、今回の再生成物の環境を当時の変換条件とはみなさない。両方で既存の合成入力の検証は成功しているが、花写真での結果は #7 の実測版に限る。

## 1コマンドで照合する

[README](../../README.md) の Node.js 24 と `npm ci --ignore-scripts` を準備する。配信物だけなら次の1行でよい。Python・写真・ブラウザ・ローカルビルドは不要。

```bash
node scripts/check_classifier_provenance.ts --target pages
```

ローカルでも比較する場合は [公開モデル準備](2026-10-24-model-preparation.md) と `npm run build` の後に実行する。既存の基盤を保存したい場合は再変換・再ビルド前に下記の方法で退避する。

```bash
node scripts/check_classifier_provenance.ts --target both
```

引数なし（`--target local`）はオフラインで `public/` と `dist/` を調べる。チェックは標準出力に JSON を返し、ファイルを書かない。Pages を指定した場合だけ、固定サイトの `build-info.json`、`models/mobilenetv4-small/` 下の `model.json`、`preparation.json`、`backbone.onnx` を GET する。取得の前後でビルド情報が変わった場合は判定を保留する。ローカルの画像・ラベル・学習済み重みの読み込みや送信は行わない。

| 終了コード | `status` | 読み方 |
| ---: | --- | --- |
| 0 | `match` | 指定対象の基盤が実測 SHA-256 に一致し、出典とファイルが整合 |
| 1 | `different` | 各 manifest と実物は整合するが、実測値と異なる基盤がある |
| 2 | `inconsistent` | 元重み、manifest、準備記録、`public/` と `dist/` の間に不整合がある |
| 2 | `unavailable` | 必要ファイルの欠損、取得失敗、不正な記録、解析不能など。未比較の値は `null` |

- `gitCommit` は照合コマンドの HEAD。`measurement.commit` は #7 の事前登録 commit。`buildCommit` は `build-info.json` 由来で、通常のローカル build では `null`。変換環境は各 `preparation.json` から読む。今回の変更以降の準備では `preparationCommit`、`prepareScriptSha256` と PyTorch の CPU capability も残す。過去の成果物に現在の環境を補わない。
- `sourceMatchesPlan` は公開重みの宣言、`cachedCheckpoint` は既定のローカルキャッシュがある時だけの実ファイル照合。`actual` は基盤の実測サイズと SHA-256。`manifestMatches` は `model.json` のファイル名・サイズ・SHA-256 との一致、`preparationMatches` は準備記録と manifest の出典・成果物の整合。`measurementModelMatches` は基盤の実ハッシュと plan の比較で、各項目を独立して読む。
- [実装](../../scripts/check_classifier_provenance.ts) は [既存の plan・artifact 検査](../../scripts/classification-real-state.mjs)を共有し、plan 全体の hash と [#7 の比較・元 controller の記録](evidence/2026-10-25-classification-real-images.json)にも照合する。`preparedMatchesBuild` と `buildMatchesPages` は実バイト列の比較。公開や実験の合格を意味しない。

## 保存したビルドから再確認する

### 保全した基盤を使う

Actions の保存期限後も照合できるよう、基盤を版ごとに Git 外に保全した。ZIP の入手先はリポジトリ所有者の非公開保管資料。Git には各 ZIP の SHA-256 を記録した。元の CI ビルド全体とは内容・ハッシュが異なる。

| 用途 | 保全 ZIP（リンクは検査値） | バイト数 | #7 の固定値との照合 |
| --- | --- | ---: | --- |
| 花写真実験 #7 | [`classifier-backbone-eb823aa24c3d.zip`](evidence/classifier-backbone-eb823aa24c3d.zip.sha256) | 13,931,638 | `match`（終了0） |
| 性能計測 #13・#15 | [`classifier-backbone-28857aef081d.zip`](evidence/classifier-backbone-28857aef081d.zip.sha256) | 13,932,572 | `different`（終了1） |

ZIP には基盤とその manifest、`preparation.json`、`build-info.json`、合成入力の検証記録、利用条件、変換時点のスクリプト・依存一覧・固定計画を収録した。`provenance/source.json` から元の CI 成果物を特定できる。利用者のデータ、学習後のモデルは含まない。

初回は結合済みの ZIP を `artifacts/provenance/` に置き、リポジトリ直下で次を実行する（Linux / WSL）。下は性能計測版の例。#7 版は `name=classifier-backbone-eb823aa24c3d` に替える。展開前に Git の検査値と照合し、同名の展開先があれば上書きせず停止する。

```bash
(
  set -eu
  cd artifacts/provenance
  name=classifier-backbone-28857aef081d
  sha256sum --check "../../docs/verification/evidence/$name.zip.sha256"
  test ! -e "$name"
  test ! -L "$name"
  unzip -q "$name.zip"
  cd "$name"
  sha256sum --check SHA256SUMS
)
```

どちらも展開後に15件のハッシュを確認した。`public/` と `dist/` の差し替えや再変換は不要。

### 性能計測版の照合

[#13 の計測記録](evidence/2026-12-29-classification-browser-ef23147.json) と [#15 の計測記録](https://github.com/ttomohisa/open-vision-builder/blob/cb34feca27d29a4f368539368e072deec7f5b883/docs/verification/evidence/2026-12-29-classification-feature-reuse.json) の `appSha` はともに `ef23147362a8c06dc500c4590dc9744826d3ce1b`。この [main のビルド成果物](https://github.com/ttomohisa/open-vision-builder/actions/runs/52509887733/artifacts/18140246267) から保全した。元の ZIP の SHA-256 は GitHub の記録と同じ `deee5f01ae4f9857d3767ae3173093fa93c19fa9aa81d051ba728da73bc5b461`（期限 2027-01-05 11:26:12 UTC）。

復元した基盤は両記録の `source` と `onnx` に整合し、15,069,036 bytes。次の1コマンドで **性能計測版への一致** を確認できる（`OK`、終了0）。

```bash
echo '28857aef081dbba9e038c04cd8f2dabce28f654c66ffa47af1444179194f21d7  artifacts/provenance/classifier-backbone-28857aef081d/models/mobilenetv4-small/backbone.onnx' | sha256sum --check -
```

一方、次は **#7 の固定値** と照合する。`build.manifestMatches`、`build.preparationMatches`、`build.sourceMatchesPlan` はすべて `true`、`build.measurementModelMatches=false` で `different`（終了1）を確認した。終了2は確認成功に含めない。

```bash
node scripts/check_classifier_provenance.ts --build-dir artifacts/provenance/classifier-backbone-28857aef081d
```

配信中の基盤と比較する場合は、上のコマンドに `--target both` を追加して `pages.buildCommit` と `buildMatchesPages` を見る。`true` は保全版と一致、`false` は相違、`null` は未比較。2026-12-29 16:52 UTC の Pages（`ef23147`）と 16:55 UTC の Pages（`8d83898`）はどちらも `true` だった。

保全 ZIP の `provenance/check.json` は 16:52 UTC の配信物と別保管の #7 基盤を含めた照合結果。変換時の Git SHA・スクリプトのハッシュ・CPU capability は当時の `preparation.json` にない。ビルドの commit から取得したコードのハッシュは `provenance/source.json` に分けた。

#### 7d49b7a の変換記録

2026-12-29 16:58 UTC に [#13 反映後の配信](https://github.com/ttomohisa/open-vision-builder/actions/runs/52568518942) と再照合した。[判定 JSON](evidence/2026-12-29-classifier-backbone-28857aef.json) の `build` は復元した `ef23147`、`pages` は `7d49b7a` で、`buildMatchesPages=true`。上の照合コマンドに `--target both --measurement-onnx artifacts/provenance/classifier-backbone-eb823aa24c3d/models/mobilenetv4-small/backbone.onnx` を追加した。`differences` は別保管の #7 基盤との比較を示す。

[新しいビルド成果物](https://github.com/ttomohisa/open-vision-builder/actions/runs/52568518942/artifacts/18163514117) でも `backbone.onnx` と `model.json` は同一だが、`preparation.json` と合成入力の `reference.json` は異なる。変換時の commit とスクリプトの SHA-256 は `7d49b7a` の Git と一致し、PyTorch の CPU capability は AVX2。これらは新しいビルドだけの記録である。

このビルドの記録は [補足 ZIP の SHA-256](evidence/classifier-records-7d49b7a.zip.sha256) で照合できる。補足 ZIP（40,786 bytes）は基盤本体を含まず、性能計測版の復元には不要。同梱の README に従って性能計測版の基盤と組み合わせ、`build-info.json` とモデル関連8ファイルが新しいビルドの原本と一致することを確認した。

### 花写真実験版の照合

#7 版を展開した場合は次の1コマンドで `status=match`、`build.measurementModelMatches=true`（終了0）を確認した。

```bash
node scripts/check_classifier_provenance.ts --build-dir artifacts/provenance/classifier-backbone-eb823aa24c3d
```

同じコマンドに `--target both` を追加すると、保全した基盤と実行時の Pages を照合できる。2026-12-29 11:35 UTC の再確認では、[#11 反映後の配信](https://github.com/ttomohisa/open-vision-builder/actions/runs/52509887733)（`ef23147362a8c06dc500c4590dc9744826d3ce1b`）も `28857aef…` で、判定は `different`（終了1）だった。10:42 UTC の判定 JSON は当時の観測として維持した。

### 保持期間内の CI 成果物を使う

今回確認した [静的ビルド ZIP](https://github.com/ttomohisa/open-vision-builder/actions/runs/52500776767/artifacts/18134823747) は PR の HEAD `1e455f5` に対するテスト用マージ `0cf59dc3868a29dddeee82e198a1026761d60154`。ZIP の SHA-256 は GitHub の記録と同じ `b577e676bbe18ee846e0187b192d728584b3b17c9cd66f1c18f9008e1ddcfe0c`。[保持7日](../DEPLOYMENT.md)で、当該 ZIP の期限は 2027-01-05 10:29:46 UTC。リポジトリ直下で GitHub CLI のダウンロード権限があれば次のように取得できる。

```bash
gh run download 52500776767 --name static-build-0cf59dc3868a29dddeee82e198a1026761d60154-1 --dir artifacts/provenance/ci
```

`--build-dir` には `build-info.json` と `models/` がある展開先を指定する。ローカルの準備物と混ぜずに、保存したビルドから読み込む。今回の [照合 JSON](evidence/2026-12-29-classifier-model-provenance.json) は次のコマンドの出力。配信先は実行時点のものになる。

```bash
node scripts/check_classifier_provenance.ts --target both --build-dir artifacts/provenance/ci
```

指定対象のどれかに実測 SHA-256 と一致するファイルがあれば、それを基準に異なるハッシュごとに `differences` を返す。基準がない場合もハッシュの相違は判定できるが、内部比較は `null`（`measurement-onnx-unavailable`）。保存済みの公開基盤を別に指定することもできる。

```bash
node scripts/check_classifier_provenance.ts --target both --measurement-onnx artifacts/provenance/ci/models/mobilenetv4-small/backbone.onnx
```

指定した基準の SHA-256 が plan と異なれば終了2。対応付け不能な値は未比較のままにし、外部重みを参照しない。内部比較の全項目が一致してもバイト列の判定は変えない。次回も再変換・再公開前に `backbone.onnx`、`model.json`、`preparation.json`、利用条件の文書、配信時の `build-info.json` と取得日時・run URL をまとめて Git 外へ保存する。

## 検証した範囲

- 比較元と同一の `prepare_model.py`（SHA-256 `2ef7a4f49522fd4d6064b9358abe0a64316a370887173f4403edfb0b3e95ccca`）で Git `f48e8b9` 時点に変換。Python 3.12.14、既定 AVX512 と `ATEN_CPU_CAPABILITY=avx2`（別出力先）で各1回とも既存の合成入力検証に成功し、同じ `28857aef…` になった。この2条件では相違を説明できず、追加の条件探索は終了した。
- CI 再生成物は Python 3.12.16、Linux 7.0.0-1021-aws、AVX512。Pages は更新前が Python 3.12.15、Linux 7.0.0-1017-azure、更新後が Python 3.12.16、Linux 7.0.0-1024-azure。両配信版の CPU capability は未記録。ローカル含め torch 2.6.0+cpu、timm 1.0.15、ONNX 1.17.0、ORT 1.20.1。準備コードの変更は変換記録の追加だけで、出力設定や検証閾値は維持した。
- Node.js 24.22.3 で `npm run typecheck`、`npm run build`、`npm test`（130件）、`.venv/bin/python -m unittest discover -s tests -p '*_test.py'`（113件）が成功。[専用テスト](../../tests/classifier-provenance.test.ts)は一致、実測版だけの相違、manifest 不整合、欠損、配信中の切替、保存ビルド、グラフ・値・メタデータの分離、終了コードを確認した。照合前後の入力9件のハッシュも同一だった。作業中に進んだ main `3f474b7` の別コピーでも、スクリプトとテストの差分を適用してビルド・JS 130件・起動確認に成功した。
- `npm run test:browser -- tests/browser.spec.ts tests/decode.browser.spec.ts`（Chromium 156.0.8078.4、27件）と生成サンプルで出力した完全 ONNX の `scripts/predict.py --verify-report` が成功。花写真実験は再実行していない。

公開60枚を `prepare_classification_data.py` で準備し、[元の runner](../../scripts/run_classification_real.mjs) は推論・学習を行わない事前確認だけを実行した。CI の ZIP は別の作業コピーに展開して既存ビルドと分離した。

| 基盤 | `--check-app`（起動） | `--check`（実測版を要求） |
| --- | --- | --- |
| ローカル `28857aef…` | 終了0、`measurementModelMatches=false`、metadata 404 | 終了1、`Prepared model differs from fixed measurement artifact` |
| CI `eb823aa2…` | CI で成功、`measurementModelMatches=true` | 手元で終了0、`preflight-passed`、metadata 200 |

この確認で #7 の科学的比較 PASS と、比較保存後の任意 `build-info.json` GET による元 controller ERROR は変わらない。plan・画像・閾値を維持する。

将来の配布キットには、元 checkpoint の revision・SHA-256、基盤 ONNX の SHA-256 と変換記録、学習後の完全 ONNX の SHA-256 を別欄で記録することを提案する。
