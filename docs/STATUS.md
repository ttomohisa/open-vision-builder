# 現在の状態

更新日 2026-12-31 UTC。製品要件と検証方針は [#1](https://github.com/ttomohisa/open-vision-builder/pull/1)・[#2](https://github.com/ttomohisa/open-vision-builder/pull/2)、各段階の完了条件は [ROADMAP](ROADMAP.md) と [VERIFICATION](VERIFICATION.md) を参照してください。

## 次の作業

**先に [開いている PR](https://github.com/ttomohisa/open-vision-builder/pulls) を確認してください。** Draft も含めて進行中の 1 件を優先します。[引き継ぎ手順](../AGENTS.md#1-件を選んで再開する) に沿い、対象 PR がないときだけ main のこの欄から着手します。

<!-- 同じ PR で、マージ後に選ぶ 1 件または判断待ちの理由に置き換える。未完了なら同じ ID のまま残件を絞る。 -->
### [DET-09　最終 FFN と LayerNorm を学習対象に加える検証計画](ROADMAP.md#det-09)

**所有者の判断待ち**　[#40](https://github.com/ttomohisa/open-vision-builder/pull/40) の [計画案](verification/2026-12-31-det09-plan.md)を採用するか。位置と分類の 8 本に最終 decoder の `fc1`、`fc2`、`final_layer_norm` の重みとバイアス 6 本を加え、同じ生成画像で誤検出と見逃しを比較します。**承認済みは計画作成まで**。実装・変換・事前登録・予約・試行は未着手、実施予算の消費はありません。

**交代時**　[引き継ぎ文](verification/2026-12-31-det09-plan.md#別アカウントへの引き継ぎ)と PR 冒頭の保存済み HEAD を照合します。計画をマージした場合も [Pages の配信確認](DEPLOYMENT.md)と所有者の明示的な実施許可がそろうまで停止します。許可後の実施は最新 main から別の Draft PR 1 件です。

[#39 の取り込みと配信](#pr-39-の配信確認)後、[ADR 0012](decisions/0012-det08-detector-comparison.md) に沿って D-FINE Nano への追加投資を終了し、[DET-08](verification/2026-12-31-det08.md) で YOLOX-Nano を資料だけで比較しました。重みと派生物の[商用再配布条件](verification/2026-12-31-det08.md#商用利用と再配布)は未確認です。その後の所有者の指示で、移行と照会を保留し、[ADR 0013](decisions/0013-dfine-final-ffn.md) の範囲で新しい計画だけを作成しました。

[DET-07 の結果](verification/2026-12-31-det07.md)は **総合 FAIL** です。学習画像の正解 32 個を維持し、FP は [DET-06](verification/2026-12-31-det06.md) の 80 件から 56 件に減りました。上限 8 件を超え、対象なし・片側が正解の場面でも類似図形を除外できませんでした。第 2 段階で終了し、未使用画像での性能は不明です。

- DET-07 は PyTorch 1/1、Chromium 0/1、再試行 0 回。**未実施の経路も再開禁止**。交代後は `python3 -m unittest discover -s tests -p 'det07_record_test.py'` で保存記録だけを確認します。
- DET-06 は PyTorch 1/1、Chromium 0/1、再試行 0 回で終了しました。アカウント交代後も未実施の経路を起動せず、`python3 -m unittest discover -s tests -p 'det06_record_test.py'` で保存記録だけを確認します。
- **DET-05 は終了済み**　[総合未達の記録](verification/2026-12-31-det05.md) を保持します。各経路 1/1、再試行 0 回。交代後も再実行せず、`python3 -m unittest discover -s tests -p 'det05_record_test.py'` で保存された集計を照合します。

## 使える機能と関連 PR

**[公開版](https://ttomohisa.github.io/open-vision-builder/)で試せるのは画像分類です。** 画像の取り込みから学習・評価、完全な ONNX の書き出しまでブラウザ内で完結します。物体検出は開発用の検証段階です。P1 全体と製品の初期版は未完了です。

[main の履歴](https://github.com/ttomohisa/open-vision-builder/commits/main/) · [配信履歴](https://github.com/ttomohisa/open-vision-builder/actions/workflows/pages.yml) · [配信中のコミット](https://ttomohisa.github.io/open-vision-builder/build-info.json) · [保留中の課題](#保留中の課題)

| 領域 | 現在の状態 | 関連 PR |
| --- | --- | --- |
| 分類と持ち出し | 2〜8 クラスで計 64 枚まで。クラスごとに学習・評価画像を並べ、最後に拡大した画像に目印。ブラウザで分類ヘッドを学習。モデル ZIP の参照入力で Python の出力を照合可能 | [#3](https://github.com/ttomohisa/open-vision-builder/pull/3)・[#25](https://github.com/ttomohisa/open-vision-builder/pull/25)・[#27](https://github.com/ttomohisa/open-vision-builder/pull/27)・[#33](https://github.com/ttomohisa/open-vision-builder/pull/33) |
| 保存と復旧 | 同じブラウザ・配信元で作業を自動保存。他の端末へはプロジェクト ZIP で移動。学習済みモデルは別にダウンロード。学習途中からの再開は未対応 | [#9](https://github.com/ttomohisa/open-vision-builder/pull/9)・[#10](https://github.com/ttomohisa/open-vision-builder/pull/10)・[#14](https://github.com/ttomohisa/open-vision-builder/pull/14) |
| 評価と訂正 | 1 枚判定、混同行列とラベル訂正。訂正後は再学習し、同じタブで評価条件が一致する場合だけ前回と比較 | [#11](https://github.com/ttomohisa/open-vision-builder/pull/11)・[#17](https://github.com/ttomohisa/open-vision-builder/pull/17)・[#20](https://github.com/ttomohisa/open-vision-builder/pull/20)・[#24](https://github.com/ttomohisa/open-vision-builder/pull/24)・[#26](https://github.com/ttomohisa/open-vision-builder/pull/26) |
| 分類の品質と再現性 | 花写真 5 クラスの限定比較は終了。実測時と異なる基盤 ONNX が生成される場合があり、精度への影響は未確認 | [#7](https://github.com/ttomohisa/open-vision-builder/pull/7)・[#12](https://github.com/ttomohisa/open-vision-builder/pull/12)・[#19](https://github.com/ttomohisa/open-vision-builder/pull/19) |
| 資源と速度 | Cloud Chromium で 12・32・64 枚を測定。固定特徴の再利用は 2 方式とも採用を見送り、毎回全件を計算 | [#13](https://github.com/ttomohisa/open-vision-builder/pull/13)・[#15](https://github.com/ttomohisa/open-vision-builder/pull/15)・[#18](https://github.com/ttomohisa/open-vision-builder/pull/18) |
| 物体検出の検証 | 既存 80 クラスの最終ヘッド更新と ONNX 生成を部分検証。中間特徴の一致（G1）、実画像での改善、実画像の Python 出力一致（G6）が未達 | [#4](https://github.com/ttomohisa/open-vision-builder/pull/4)・[#5](https://github.com/ttomohisa/open-vision-builder/pull/5)・[#6](https://github.com/ttomohisa/open-vision-builder/pull/6)・[#16](https://github.com/ttomohisa/open-vision-builder/pull/16)・[#21](https://github.com/ttomohisa/open-vision-builder/pull/21) |
| 独自の対象を囲む | [開発画面](../tests/fixtures/annotation-editor.tsx) で枠を描き、注釈 JSON と元画像から再開できる。訂正・再確認した枠が [学習用の正解](../tests/fixtures/annotation-targets.tsx) に反映されることを模擬出力で確認済み。自動保存なし。実モデルの学習・公開画面には未接続 | [#28](https://github.com/ttomohisa/open-vision-builder/pull/28)・[#29](https://github.com/ttomohisa/open-vision-builder/pull/29)・[#31](https://github.com/ttomohisa/open-vision-builder/pull/31)・[#32](https://github.com/ttomohisa/open-vision-builder/pull/32)・[#33](https://github.com/ttomohisa/open-vision-builder/pull/33)・[#34](https://github.com/ttomohisa/open-vision-builder/pull/34) |
| 独自の対象を学習する実験 | [DET-05](verification/2026-12-31-det05.md) で位置と分類の更新・単一 ONNX の生成を確認。検出条件と数値一致は未達。[DET-06](verification/2026-12-31-det06.md) は学習画像で TP 32、FP 80、FN 0 で終了。[DET-07](verification/2026-12-31-det07.md) は同じ正解 32 個に対し FP 56 で終了。既存 80 クラスの判定は維持 | [#35](https://github.com/ttomohisa/open-vision-builder/pull/35)・[#37](https://github.com/ttomohisa/open-vision-builder/pull/37)・[#38](https://github.com/ttomohisa/open-vision-builder/pull/38)・[#39](https://github.com/ttomohisa/open-vision-builder/pull/39) |
| 検出の別方式 | [DET-08](verification/2026-12-31-det08.md) で YOLOX-Nano の公式資料を確認。候補の重み取得、実装、変換、試行、採用はなし | [#40](https://github.com/ttomohisa/open-vision-builder/pull/40) |
| 検出の学習範囲 | [DET-09](verification/2026-12-31-det09-plan.md) で D-FINE Nano の最終 FFN・LayerNorm を加える案を記録。実験結果はまだありません | [#40](https://github.com/ttomohisa/open-vision-builder/pull/40) |
| 静的配信 | GitHub Pages で分類を配信。Python のキャッシュを除外。Cloudflare への実配信は未実施 | [#22](https://github.com/ttomohisa/open-vision-builder/pull/22) |

検出の中間特徴量の不一致（G1）は既知の未達です。[CI](DEPLOYMENT.md#ci-と配布物) は失敗内容を検査して他のテストを続けるため、CI に成功しても検出の合格を意味しません。

保存の旧案 [#8](https://github.com/ttomohisa/open-vision-builder/pull/8) はマージせず終了しました。分類の保存処理は [IndexedDB](../src/local-draft.ts) と [プロジェクト ZIP v1](../src/project-backup.ts) です。OPFS は使っていません。

公開範囲は [配信手順](DEPLOYMENT.md) に沿って `build-info.json` の `commit` と実際の動作で確認します。以下の調査記録にある SHA、担当名、作業順は当時のものです。

## PR 39 の配信確認

- 所有者の承認を受け、[#39](https://github.com/ttomohisa/open-vision-builder/pull/39) を 2026-12-31 06:58:30 UTC に squash merge した。保存済み HEAD `199bd48c5637adbcf571a50930fca5ac40025628` と [main `293c3b4`](https://github.com/ttomohisa/open-vision-builder/commit/293c3b427157b1bb886fa2f216d95502c2bbd2c9) の Git tree は同一。DET-05〜07 の保存記録テストは 23 件成功した。
- [Pages 実行 52919773686](https://github.com/ttomohisa/open-vision-builder/actions/runs/52919773686) で build・deploy と通常の試験（単体 234 件、Python 188 件、ブラウザ 89 件）が成功した。07:05:27 UTC に配信が完了し、[実サイトの配信情報](https://ttomohisa.github.io/open-vision-builder/build-info.json) で `293c3b427157b1bb886fa2f216d95502c2bbd2c9`、同じ run、`pullRequest=null`、`/open-vision-builder/` を照合した。公開は分類のみ。
- Chromium 156 / WASM の新しい環境で内蔵サンプル 12 枚を使用。学習 8 枚、評価 4/4 正解。出力した単一 ONNX はブラウザで参照入力と評価画像の計 5/5 が一致した。キットの参照入力 1 件を Python ORT 1.20.1 CPU で照合し、2 出力とも許容内。プロジェクト ZIP を別の環境に復元し、12 枚と設定の一致を確認した。観測範囲では同一配信元への GET のみで、検出モデルの要求はなかった。
- `node scripts/check_classifier_provenance.ts --target pages` は `different`（終了 1）。配信中の分類基盤は `28857aef…` で、[#7 実測時の `eb823aa2…`](verification/2026-12-29-classifier-model-provenance.md) との相違は継続。内蔵サンプルの動作確認で #7 の判定や検出 G1・G6 を変えない。

## DET-07　計画の取り込みと単回検証の終了（2026-12-31 UTC）

[#38](https://github.com/ttomohisa/open-vision-builder/pull/38) は main [`30cfcd53`](https://github.com/ttomohisa/open-vision-builder/commit/30cfcd53700a5dcda4110fdcaf331770b98ab8d3) に取り込まれ、保存済み HEAD `5017d75c` と全ファイルが一致した。[Pages の build・deploy](https://github.com/ttomohisa/open-vision-builder/actions/runs/52898904434) と実サイトの SHA・run・公開パスを照合した。分類の出典検査 `node scripts/check_classifier_provenance.ts --target pages` は `different`（終了 1）。出典・manifest・変換記録は整合し、配信中の基盤 ONNX は #37 と同じ `28857aef…`。[#7 の実測版 `eb823aa2…`](verification/2026-12-29-classifier-model-provenance.md) との差は未解決。#7 は再実行していない。

[#39](https://github.com/ttomohisa/open-vision-builder/pull/39) では、[計画](verification/2026-12-31-det07-plan.md)と [ADR 0010](decisions/0010-hard-negative-weighting.md) の作成後に所有者が実施を明示承認した。[事前登録](verification/2026-12-31-det07-registration.json)後、PyTorch で 128 更新し、学習 32 枚の判定で停止した。実行 21.588 秒。ブラウザ学習・6 対照・未使用評価・AP50・学習済み完全 ONNX とキットは未実施。[集計](verification/evidence/2026-12-31-det07.json)と[更新表](verification/evidence/2026-12-31-det07-steps.csv)を保存した。検出の製品接続・配信は行っていない。G1 FAIL、実画像 G6 未達、DET-05 CPU 1/8、DET-06 の未使用性能不明、`detectorQualification=FAIL`、`releaseReady=false` を維持する。

## DET-06　実験記録の取り込みと配信確認（2026-12-31 UTC）

[#37](https://github.com/ttomohisa/open-vision-builder/pull/37) を [`c61558da`](https://github.com/ttomohisa/open-vision-builder/commit/c61558da0864e7b4d50a5f2c8ad9780e0e0bb6a0) で取り込み、保存済み HEAD `6b1a47ff` と全ファイルが一致した。両方で保存記録の検査 8 件が成功。[Pages の build・deploy](https://github.com/ttomohisa/open-vision-builder/actions/runs/52893517058) と[実サイトの build-info.json](https://ttomohisa.github.io/open-vision-builder/build-info.json) の SHA・run・公開パスを照合した。

- Chromium 156（WASM）で公開分類サンプル 12 枚の学習・評価、モデル ZIP、完全 ONNX の照合 5/5 枚を確認。書き出した ONNX は外部重みなし、`full_check=True` と同梱 `python -I predict.py --model model.onnx --verify-report report.json`（ORT 1.20.1 CPU）が成功。新規 Chromium コンテキストでプロジェクト ZIP の 12 枚を復元し、再保存時の manifest・画像ハッシュと再読込後の枚数も確認した。
- `node scripts/check_classifier_provenance.ts --target pages` は `different`（終了 1）。分類基盤は `28857aef081dbba9e038c04cd8f2dabce28f654c66ffa47af1444179194f21d7`。出典・manifest・変換記録は整合したが、[#7 実測版 `eb823aa2…`](verification/2026-12-29-classifier-model-provenance.md) との違いは残る。#7 は再実行せず、その精度をこの版に適用しない。検出の G1 FAIL、実画像 G6 未達、`detectorQualification=FAIL`、`releaseReady=false` を維持する。

## DET-06　学習画像での誤検出と計画の配信確認（2026-12-31 UTC）

[#36](https://github.com/ttomohisa/open-vision-builder/pull/36) を [`bc65095`](https://github.com/ttomohisa/open-vision-builder/commit/bc65095023d13b874be41db071dd979d7a142ac9) で取り込み、[Pages の build・deploy](https://github.com/ttomohisa/open-vision-builder/actions/runs/52885187811) と配信中の `build-info.json` を照合した。Chromium 156 で分類サンプルの学習・評価・完全 ONNX 出力、同梱 Python での照合、プロジェクト復元が成功。分類の基盤は [#7 の実測版と異なる既知の `28857aef…`](verification/2026-12-29-classifier-model-provenance.md) で、出典・manifest・変換記録は整合した。`node scripts/check_classifier_provenance.ts --target pages` は `different`（終了 1）。#7 の精度をこの版に適用しない。

[実施 PR #37](https://github.com/ttomohisa/open-vision-builder/pull/37) では、02:26:25 UTC に着手し、[承認済みの計画](verification/2026-12-31-det06-plan.md)に沿って[事前登録](verification/2026-12-31-det06-registration.json)を済ませた。測定は 37.217 秒。[128 更新](verification/evidence/2026-12-31-det06-steps.csv)で位置と分類が変化し、学習損失は 72.81% 改善。正解が 2 個の全 8 枚で両方に対応したが、対象なし 8 枚のうち 6 枚にも反応した。[集計](verification/evidence/2026-12-31-det06.json)の `nativeTrain=false` で終了し、既存の G1・実画像 G6 は未達のまま。検出の製品画面、配信、モデル採用に変更はない。

## DET-05　独自 1 種類の総合未達と配信確認（2026-12-31 UTC）

[#35](https://github.com/ttomohisa/open-vision-builder/pull/35) を [`7a0ea3a`](https://github.com/ttomohisa/open-vision-builder/commit/7a0ea3a039b2ec7572bdc0b5084f09fb2dc715e3) で取り込み、保存済み HEAD `60f5d6d` と全ファイルの一致を確認した。[事前登録](verification/2026-12-31-det05-registration.json)・[集計](verification/evidence/2026-12-31-det05.json)・[全更新の記録](verification/evidence/2026-12-31-det05-steps.csv) の照合は 5 件成功。実験は計 22.234 秒で終了し、学習損失は約 43% 改善したが未使用画像の正解 4 個をすべて見逃した。完全 ONNX の生出力は別 Chromium で 8/8 枚、Python CPU で 1/8 枚が許容差内だった。

[Pages の build・deploy](https://github.com/ttomohisa/open-vision-builder/actions/runs/52881955733) が成功し、実サイトの `build-info.json` が同じコミットと run を示した。`node scripts/check_classifier_provenance.ts --target pages` は終了 0。分類基盤は [#7 の実測版](verification/2026-12-29-classifier-model-provenance.md) と同じ `eb823aa2…` だった。公開サイトで Chromium 156（`crossOriginIsolated=false`）から分類サンプルの学習・評価・ONNX 出力、同梱 Python の参照照合、プロジェクト ZIP の復元を確認した。検出モデルは公開していない。

## DET-04　編集・復元から学習入力まで（2026-12-31 UTC）

[#34](https://github.com/ttomohisa/open-vision-builder/pull/34) の比較元は #33 反映後の `9f2e63e`。[開発画面の手順](../README.md#開発用の矩形編集と受け渡し試験) で「学習入力を確認」を開くと、[受け渡し処理](../src/annotations/detection-job.ts) を通った画像と、[損失計算用の正解](../src/ml/detection/loss-targets.ts) のクラス・座標を確認できる。対応は 1〜2 クラス。3 クラス以上でも注釈の編集・保存は可能。

[結合試験](../tests/annotations.browser.spec.ts) では同名の生成画像 3 枚に枠と確認状態を設定し、注釈 JSON を手動保存した。別のブラウザ環境で改名した元画像を逆順に選び、復元した。再保存した JSON は同一。画像 ID とファイル名、向き補正後の画像を基準にした正規化座標とクラスを照合した。

| 操作 | 1 枚目（EXIF 6） | 2 枚目 | 3 枚目 |
| --- | --- | --- | --- |
| 復元直後 | 同種 2 枠 | 対象なし、0 枠 | 1 枠あるが未確認のため除外 |
| 1 枠を削除 | 未確認のため除外 | 0 枠 | 除外 |
| 再確認 | 残した 1 枠 | 0 枠 | 除外 |
| 残った枠のクラスと位置を変更 | 未確認のため除外 | 0 枠 | 除外 |
| 再確認 | 変更後のクラス・位置の 1 枠 | 0 枠 | 除外 |

- 開発画面の初期 HTML・JS・CSS 取得後は通信なし。同じオリジンで先に保存した分類サンプル 12 枚は、操作後も IndexedDB の版、クラス名、設定、画像の SHA-256 が一致し、分類画面で再読込できた。
- Playwright Chromium 156 で枠編集 21 件と分類画面 9 件、Firefox 157 で同じ 2 ファイルのマウスとキー操作を中心に 22 件が成功した。Firefox は DET-03 と同じ除外条件。Chromium で幅 1440・390・320 px のいずれも、復元した生成サンプルの 2 枠と 0 枠が確認画面に収まった。スマートフォン実機は未確認。
- 模擬出力を使った確認に限る。独自対象の検出精度や重み更新、完全 ONNX の成功を示すものではない。検出 G1 と実画像 G6 の未達は変わらない。

## DET-03　分類と枠編集の画像操作（2026-12-30 UTC）

[#33](https://github.com/ttomohisa/open-vision-builder/pull/33) で [ヘッダーと画像移動](../src/workspace/Workspace.tsx) を共通化した。分類では最後に拡大した画像に虫眼鏡、枠編集では現在の画像に太線、選択したクラスと枠にチェックを付ける。確認しても画像は切り替わらず、残り枚数と「次の未確認へ」の移動先を見てから進める。

[確認手順](../README.md#開発用の矩形編集と受け渡し試験) の生成サンプルで、#32 反映後の `2b9711a` と比較した。表は Chromium 156 で最初の画像（800×480）に 2 枠を描いた時点。初期倍率の画像の表示寸法を CSS px で丸めた。「画面内」はページ先頭で「対象ありで確認」ボタン全体が見えている状態。

| 画面の幅×高さ | 変更前 | 変更後 | 確認ボタンが画面内 |
| --- | --- | --- | --- |
| 1440×900 | 798×479 | 882×529 | 前後とも |
| 390×844 | 330×198 | 350×210 | 変更後 |
| 320×780 | 260×156 | 280×168 | 変更後 |

- [枠編集](../tests/annotations.browser.spec.ts) 20 件と [分類画面](../tests/workspace.browser.spec.ts) 9 件が Chromium で成功。3 幅ともページに横はみ出しがなく、分類のサンプル 12 枚も最初の画面に収まった。
- 同じ位置に同種 2 枠を描き、番号で片方を選んでクラスを訂正、取り消し、再確認。次の未確認画像へ移動して戻り、保存した JSON の確認状態、枠 ID とクラス ID を照合した。EXIF 6 の JPEG は 320 px 幅で 150% に拡大して描き、全体表示、横画面への変更、保存後とも各辺の誤差は向き補正後の元画像で 2 画素以内だった。
- Playwright Firefox 157 でもマウスとキー操作を中心に 21 件が成功。上記 2 ファイルの実行に `--browser=firefox --grep-invert 'touch|review at (390|320)px|cancelled replacements|narrow dock'` を指定した。
- スマホ操作は Chromium のタッチ入力による確認。実機は未確認。分類の保存形式と注釈 JSON は変更していない。独自対象の学習・検出は未実施。G1 と実画像 G6 の未達は変わらない。

## DET-02　注釈の手動保存と復元（2026-12-30 UTC）

[#32](https://github.com/ttomohisa/open-vision-builder/pull/32) で、開発画面に「注釈を保存」「注釈を復元」を追加した。[注釈 JSON v1](ARCHITECTURE.md#注釈-json-の手動保存と復元) には画像が入らない。手元の元ファイルを別途保管する。

- [ブラウザ試験](../tests/annotations.browser.spec.ts) で、同名の生成 PNG 2 枚と EXIF 6 の JPEG 1 枚を使った。別の Chromium コンテキストで改名・逆順に選び、同種 2 枠の確認済み、対象なし、未確認の枠、クラス順、各 ID と座標を復元した。そのまま保存した JSON はバイト単位で一致し、枠を直して再確認・再保存できた。
- 同名の別画像、欠落、重複、破損、未知の版では置換に進まず、キャンセル後にも元の編集と取り消し履歴が残った。照合中に閉じると次の画像には進まなかった。保存時の読み取り失敗後は同じ内容で再試行できた。起動後の通信はなく、IndexedDB・ローカルストレージ・セッションストレージは空だった。
- Node.js 24 の[関連試験](../README.md#開発用の矩形編集と受け渡し試験) 42 件を含む単体 224 件、型検査・ビルド、Python 3.12 の 133 件、Chromium の枠編集 14 件と分類 65 件が成功。Playwright の Firefox でも下記の保存関連 6 件が成功した。

```bash
# ビルドと Playwright Firefox の準備後
npm run test:browser -- tests/annotations.browser.spec.ts --browser=firefox --grep 'annotation JSON|annotation restore|closing during|generated samples|invalid batch|annotation save'
```

追加の操作確認は Linux の Chromium 156 と Firefox 157 で行った。生成した 400 × 240 の JPEG（EXIF 6）・PNG・WebP を手元のファイルとして選び、Chromium → Firefox（幅 390 px）→ Chromium（幅 320 px）の順に復元・保存した。元画像のファイル名と選択順を変えても JSON は一致した。組み込みサンプルの再生成結果はブラウザによって異なる可能性がある。

容量の確認には色を変えた 32 × 16 の PNG 64 枚と v1 形式の JSON を使用した。80 文字の名前 1,000 件、各画像に 300 枠、各 ID は 64 文字。Chromium で画像を逆順に選び、19,200 枠を復元し全 5,071,560 バイトを同じ内容で再保存できた。8 MiB を 1 バイト超える JSON は拒否した。実機や大きな写真での速度・メモリは未確認。

これらは注釈ファイルの検証範囲。[DET-04](ROADMAP.md#det-04) の学習入力との接続は未実施。独自クラスの実モデルの検証は始めておらず、G1・実画像 G6 の未達も変わらない。

## DET-01　確認済みの枠の受け渡し（2026-12-30 UTC）

[#31](https://github.com/ttomohisa/open-vision-builder/pull/31) で [ADR 0007](decisions/0007-custom-detector-onnx.md) の受信検査を実装した。[編集からの試験](../tests/detection-handoff.test.ts) と [受信側の試験](../tests/custom-detector-contract.test.ts) は、生成した 4×2 画素と模擬出力を使う。

- 確認済みの 1 枠・同種 2 枠・対象なしを画像 ID で対応付け、未確認は除外。改名後も 2 クラスの出力列を維持し、枠の編集・画像置換・中断前の応答を破棄した。300 枠は全件を割り当て、301 枠や不正な ID・数値・出力形状は拒否した。
- Node.js 24 で関連 32 件を含む単体試験 214 件、型検査とビルド、Python 3.12 で 133 件、Chromium で[既存の枠編集試験](../tests/annotations.browser.spec.ts) 9 件が成功した。公開用の JS・CSS・WASM は比較元 `f4dc4da` と同一だった。
- この確認は損失用の正解作成まで。開発画面と受信処理の接続は [DET-04](ROADMAP.md#det-04)、実モデルの検証は開始判断を伴う [DET-05](ROADMAP.md#det-05) に残る。既存 80 クラスの G1・実画像 G6 は未達のまま。

## PR #4 後の作業と復元範囲

追加6入力で元実装と各 runtime 自身の特徴を使う学習を比較した際、候補契約は全件不合格でした。矩形入力では最終出力も不一致、ブラウザでは近い score の query 順序の入替を観測しました。学習の損失・勾配・更新値に部分一致の記録がありますが、検出器の合格にはしていません。

**追加の未 push コード・生レポート・ローカルコミットは、作業環境の自動整理で失われました。GitHub 上の PR #4 までの履歴は維持されています。** 当時の追加成果物は、会話の実行記録から復元した[調査メモ](verification/2026-10-24-dfine-prefix-investigation.md)と[再開方針](decisions/0004-dfine-investigation-checkpoint.md)です。追加の検証コードや、当時記録したテスト成功を、このブランチで実行・保存済みのものとして数えません。

PR #5 の初回コミットは文書のみでした。その後、[矩形1画像の最小再現](verification/2026-10-25-rectangle-reproduction.md)を再構築し、診断コードと小さい測定 JSON を保存しました。その測定では最終出力は許容差内、中間3出力は不一致でした。過去メモの最終出力不一致を完全に再現したものではありません。PR #6 で追加した実画像比較は後述します。

続く [decoder の切り分け](verification/2026-10-25-decoder-localization.md)では、最初の corner MLP が小さな入力差を増幅することを確認しました。同一 ONNX 入力を元 module に渡すと3 MLP は完全一致、3 decoder layer も許容差内でした。各 runtime 自身の入力では中間特徴の不一致が残り、G1 は FAIL のままです。

ユーザーの指示に基づく[方針点検](decisions/0005-bound-numerical-investigation.md)で、数値調査の自動延長を止めました。PR #5 は再現・局所診断で区切り、予定していた decoder 全体 replay は保留しました。続く PR #6 で検出の学習・出力への影響を、PR #7 で分類の実データ品質を調べました。

## 画像中心の分類画面（2026-12-30 UTC）

[PR #27](https://github.com/ttomohisa/open-vision-builder/pull/27) ではクラスごとに学習用と評価用を分け、複数画像のドロップとキー操作での拡大表示を追加した。学習後は評価結果とモデルZIPを先頭に表示する。プロジェクトZIPは自動保存の欄から扱う。学習・比較の計算と保存形式に変更はない。

- Chromium で ブランチ作成時の `1095858`、[PR #28](https://github.com/ttomohisa/open-vision-builder/pull/28) 反映後の `c163a5e` と比較した。各クラス学習4枚・評価2枚の生成画像2クラスを使い、画像全体が先頭で見える枚数は 1440×900 と 390×844 ともに 0枚から12枚に変わった。どちらも学習操作が同時に見える。幅320pxでもページの横はみ出しはなく、下部の操作欄から設定・エラー・保存競合の復旧手順へ移動できた。
- `c163a5e` にこの変更を重ねた一時環境で、分類画面8件と矩形エディター9件のブラウザ試験に合格した。配信用の27ファイルは分類画面の変更だけを適用したビルドとバイト単位で一致した。
- [分類画面の試験](../tests/workspace.browser.spec.ts)で、画像入りクラスの削除やサンプル置換をキャンセルした場合と、不正画像を含む一括追加が失敗した場合に、元の画像・クラス名・設定・保存済みの版と両ZIPの内容が変わらないことを確認した。
- 拡大中にボタンで先頭・末尾へ移った後も、逆方向の矢印キーで画像を切り替えられるようにした。幅320・390・740・1440pxで両端からの移動と、Escで拡大元にフォーカスが戻ることを確認した。
- クラス追加直後に別の名前欄へ移ると、追加した欄にフォーカスが戻る問題を[ラベル訂正の試験](../tests/evaluation-label.browser.spec.ts)から特定した。新しい行が表示される時点で名前を選択し、その後は入力先を変えない。上記の4つの画面幅で計12回、選んだ欄に入力できることを確認した。
- 同じ基盤ONNX（SHA-256 先頭 `28857aef`）、同じ画像と設定（40エポック、学習率0.01）で、変更前後の各エポックの損失、評価4枚の予測、完全なONNXのバイト列（SHA-256 先頭 `78b7e3d6`）が一致した。キットの Python CPU 照合は最大絶対誤差 `1.0133e-6`、許容差超過0件。観測した通信は同一配信元の静的ファイルの GET のみ。スマホ幅はブラウザでの確認で、実機の操作性と実写真の精度は未評価。

## 分類画像を追加できないときの作業保護（2026-12-29）

[PR #14](https://github.com/ttomohisa/open-vision-builder/pull/14) で #10 の容量案内と画像追加の失敗時の処理を修正した。#11 を含む main `ef23147` では、サンプル学習後に 4001×4000 の PNG を拒否すると、画像12枚と保存済み revision が残ってもモデルをダウンロードできなくなった。

- Chromium で形式・破損・画素数・容量・枚数による拒否を確認した。複数枚の途中で失敗しても全件を取り消し、画像・クラス名・設定・判定結果・保存済み revision とモデル ZIP の全バイトを維持した。正常な追加では古い結果を無効化し、13枚の保存と再読込を確認した。
- 画像の合計上限は ZIP v1 の出力と同じ 512 MiB − 80 KiB。1バイト手前・一致・1バイト超過をサイズ値で検査した。旧版の下書きは 512 MiB 相当でも復元・再保存できる。サイズ値を模擬した試験であり、実機の空き容量やメモリの限界は未検証。
- #9（`1d90927`）と生成画像13枚のプロジェクト ZIP を双方向に復元・再出力し、目録と画像バイト列が一致した。保存方式と ZIP 形式は維持した。

## 評価画像の正解ラベルの訂正（2026-12-29）

[PR #20](https://github.com/ttomohisa/open-vision-builder/pull/20) で、利用者が選んだ評価画像1枚の正解ラベルを訂正できるようにした。候補は自動選択しない。混同行列にクラス番号がある場合は訂正先にも同じ番号を表示する。キャンセル時はセル選択を維持する。確定時に古い結果を破棄し、評価画像がなくなったクラスがあれば追加まで再学習を止める。

[#14](https://github.com/ttomohisa/open-vision-builder/pull/14) 取り込み後の [Chromium テスト](../tests/evaluation-label.browser.spec.ts) で、キャンセル時のモデル ZIP・1枚判定の維持、同名ファイルの識別、確定後の自動保存と ZIP からの復元、再学習を確認した。生成画像13枚のうち訂正した1枚のラベル以外は ZIP 目録が一致し、学習8枚・評価5枚の分割を維持した。

上限の64枚でクラス最後の評価画像を移すと、次の画像を追加するには1枚分の空きが必要になる。確定前にその条件を表示する。画像を自動削除する処理や上限の変更はない。

## PR #10　IndexedDBによる分類作業の自動保存（マージ済み `3f474b7`）

[PR #10](https://github.com/ttomohisa/open-vision-builder/pull/10) は、PR #9のZIPとは別に、元画像・クラス・train/test分割・学習設定の**ブラウザ内自動保存**を追加しました。IndexedDBの単一レコードをstrict durability hint付きreadwrite transactionで丸ごと置換し、commit前の失敗では最後の成功版を維持します。保存前の入力は数値やクラス名の編集途中でも記録でき、復元前にSHA-256と画像デコード/画素数を再確認します。別タブの古い版が新しい版を上書きしないようrevisionで競合検出します。

**2026-12-29 保存・復旧の追試**　マージ済みの #9 を含む main `1d90927` と照合した。#10 の `47f7b8f` で3件を再現し、`84a7b19` で修正した。

- 書き込み中にクラス名を A → B → A と戻したとき、B の確定後に最後の A を保存する。再読込だけでは revision は増えない。
- 古いタブでは、保存保護の要求結果にかかわらず自動保存の停止理由と復旧手順が残り、新しいタブの保存を維持する。
- 作業中の「サンプルで試す」は置き換え前に確認する。キャンセル後も画像・ラベル・設定・保存内容が変わらず、学習済みモデルもダウンロードできた。空の初期画面は確認不要。

Chromium で IndexedDB の確定値と再読込を確認した。#9 と #10 の間で、生成画像13枚のプロジェクト ZIP を復元・再出力し、manifest と画像バイト列の一致を双方向で確認した。[実装計画と検証記録](superpowers/plans/2026-11-03-local-autosave.md)と [#10 の最新 CI](https://github.com/ttomohisa/open-vision-builder/pull/10/checks) を参照。保存済み表示前の強制終了、サイトデータの消去、実機のメモリ・容量限界は保証しない。D-FINE G1 FAIL と分類実画像の元 controller ERROR は維持する。

## PR #9: 分類プロジェクトZIPの手動バックアップと復元

2026-11-03、PR #7 のマージを確認後、[PR #9](https://github.com/ttomohisa/open-vision-builder/pull/9) の設計だけだったDraftに、分類の元画像・クラス・分割・学習設定を含むプロジェクトZIP export/importを実装しました。ZIPスキーマv1、SHA-256、展開前の中央目録検査と512MiB上限、画像の実デコード・16MP検査、確認ダイアログと失敗時の非破壊性を対象とします。分類の学習済みONNX出力とプロジェクトZIPは独立しており、プロジェクトZIPは学習済み重み・optimizer・途中チェックポイントを保存しません。

単体テストと実ブラウザでの保存・復元・破損 ZIP 拒否の E2E を含めて main にマージ済みです（`1d90927`）。PR #10 でもこの ZIP v1 形式を維持しています。OPFS連携、タブ終了をまたぐ学習途中の再開、メモリ/ストレージの実機測定、検出の保存は未実装です。既存のD-FINE G1 FAILおよび実画像比較のcontroller ERRORを変更しません。

## 分類の混同行列と評価画像の絞り込み（2026-12-29）

[PR #17](https://github.com/ttomohisa/open-vision-builder/pull/17) で、正解を行、予測を列とした混同行列を評価欄に追加した。セルを選ぶと一致・誤分類のどちらも組み合わせごとに確認できる。絞り込みは評価画像の一覧だけに適用する。

連続する空白を詰めると同じ名前になるクラスは、表示と読み上げで区別できるようクラス番号を添える。空白が1つと2つのクラス名を使い、セルの選択とモデル ZIP 内の `labels.json` に元の名前が残ることを確認した。

[Chromium テスト](../tests/confusion-matrix.browser.spec.ts) では生成サンプルに同名の評価画像を加え、暖色3枚中2枚、寒色2枚中2枚が正解となった。暖色を寒色と判定した1枚を画像 ID で区別し、切り替え前後でクラス別集計、評価指標、モデル ZIP と自動保存済み下書きの内容に変化がないことを確認した。8クラスの生成画像でも幅390pxで選択を確認した。実写真の品質評価は行っていない。

### 同じ評価画像で前回と今回を比較する（2026-12-29 UTC）

[PR #24](https://github.com/ttomohisa/open-vision-builder/pull/24) で、同じタブの直前の成功結果と比較し、予測クラスが変わった画像を絞り込めるようにした。クラス名と順序、評価画像のID・元画像の同一性・前処理後の入力のSHA-256・正解、Workerが検証した基盤ONNXのSHA-256を照合する。条件が異なる場合や確認できない場合は比較値を出さず理由を示す。比較のために画像やモデルを保持せず、ZIPや自動保存にも履歴を加えない。

[単体テスト](../tests/run-comparison.test.ts)で並べ替え、同名別画像、基盤の版違いと識別値欠落などを確認した。[Chromiumテスト](../tests/run-comparison.browser.spec.ts)では生成画像の学習用だけを変更し、前後とも3/4枚正解で正誤が入れ替わった2枚を確認した。評価ラベルの訂正で4/5枚から5/5枚になった場合は比較を抑止した。失敗・中断・キャンセルでは基準を維持し、サンプル置換・ZIP復元・再読み込みでは破棄した。実写真での品質は評価していない。

## 実装・検証の状態

### 分類の基盤 ONNX の再現性（2026-12-29 JST）

`node scripts/check_classifier_provenance.ts --target pages` で [#7 の実測版と配信中の基盤を照合](verification/2026-12-29-classifier-model-provenance.md) できます。確認時の Pages（`1d90927`、更新後の `3f474b7`）とローカルビルドは `28857aef…`、[CI の再生成物](https://github.com/ttomohisa/open-vision-builder/actions/runs/52500776767)（`0cf59dc`）は #7 の固定値と同じ `eb823aa2…` でした。[CI と Pages の判定 JSON](verification/evidence/2026-12-29-classifier-model-provenance.json) は **different（終了1）**。元重みの revision・SHA-256 は同じで、両方の基盤が自身の manifest と整合します。

2版のグラフ構成と ONNX メタデータは一致し、94 個の initializer のうち 91 個で畳み込みの重みまたはバイアスの値が異なりました。変換時の原因と精度への影響は未確定です。固定値・許容差は維持し、2版の基盤と変換記録を Git 外で保全しました。花写真実験は再実行せず、下記の科学的比較 PASS と元 controller ERROR を維持しています。

#7 の固定値に一致する基盤を変換時のコード・依存一覧とともに別途保全し、[ZIP からの復元と照合](verification/2026-12-29-classifier-model-provenance.md#保全した基盤を使う) で `match`（終了0）を確認しました。#11 反映後の Pages（`ef23147`）は引き続き `28857aef…` で `different`（終了1）でした。

2026-12-29 16:52 UTC に Pages（`ef23147`）と一致した `28857aef…` も別の ZIP に保全しました。[復元した基盤](verification/2026-12-29-classifier-model-provenance.md#性能計測版の照合) は #13・#15 の性能計測記録のサイズと SHA-256 に一致し、#7 の固定値との照合では `different`（終了1）です。

### PR #7: 分類の科学的比較は PASS、元 controller の ERROR を保持

[設計と固定条件](superpowers/specs/2026-10-25-classification-real-images-design.md)・[実装計画](superpowers/plans/2026-10-25-classification-real-images.md)・[データと出典](verification/2026-10-25-classification-data.md)を [PR #7](https://github.com/ttomohisa/open-vision-builder/pull/7)、commit `261fcc70c4d795963349bb1f15d1fd816e4fe1f7` で公開してから、一回の科学的比較を行いました。画像・分割・40 SGD updates・learning rate 0.01・判定条件は変更していません。選択60枚のうち train 30枚と evaluation 20枚を使い、tuning reserved 10枚は未使用です。

[結果](verification/2026-10-25-classification-real-images.md)・[比較証拠](verification/evidence/2026-10-25-classification-real-images.json)では、ブラウザと独立 PyTorch はともに **train 30/30、evaluation 15/20（75%）、evaluation macro F1 0.7504761905** でした。train CE は1.6094379124から browser 0.2744511962 / native 0.2744513284へ低下し、改善率はそれぞれ82.9473884% / 82.9473802%です。入力50件は同一で、数値比較323/323件、完全 ONNX の fresh browser / Python 比較は各50/50画像で事前条件内でした。

**科学的比較の `comparison.json` は `completed` / `passed=true` / `numericPassed=true` / `qualityPassed=true` ですが、元 controller の `status.json` は `error` / `passed=false` です。** 比較保存後の通信検査が、アプリの任意メタデータ取得 `GET /open-vision-builder/build-info.json` を未許可と判定しました。unexpected request はこの同一 origin の一件で、page error はありません。このファイルは CI が生成し、通常のローカル build には含まれません。元の ERROR と通信記録を保持し、controller 全体の正常終了とは扱いません。

この一回で実験を終了しました。任意メタデータの扱いは strict harness と推論しない事前確認で修正し、実際のローカル404応答を通す RED→GREEN を確認しています。モデル学習・推論は再実行していません。事前の JavaScript108/108件・Python112/112件・typecheck・build は成功しました。修正後は JavaScript109/109件・typecheck・厳密な `--check` と `--check-app` が成功し、独立した結果・修正レビューも完了しました。これらは元 controller の ERROR を取り消す証拠ではありません。

[初回 CI 40151378784](https://github.com/ttomohisa/open-vision-builder/actions/runs/40151378784) は、再生成 ONNX が過去記録と同じ `28857aef081dbba9e038c04cd8f2dabce28f654c66ffa47af1444179194f21d7`（15,069,036 bytes）となり、実測当時に配信されていた `eb823aa24c3d3308ae8e3d65074634aa96800831bb238114207315a79d540e8a` に固定した分類 `--check` で失敗しました。データ60枚の再現と既存の生成 fixture でのモデル一致は成功しましたが、bytes が異なる原因は未確定です。plan/hash/許容差を変えず、通常実行と `--check` の strict 条件を保持します。CI は別の非測定モード `--check-app` を使い、artifact 自身の manifest/hash・同じ checkpoint/revision・dist 整合と App/helper 起動だけを確認します。実測 artifact と異なる場合は `measurementModelMatches=false` を出し、科学的比較の再現とは扱いません。最新コミットの CI 判定とマージ状況は [PR #7](https://github.com/ttomohisa/open-vision-builder/pull/7) を参照してください。

canonical PNG・花5クラス・Small の固定 backbone とヘッド学習・当該 Linux/Chromium WASM に限る部分結果です。一般の JPEG decode、WebGPU、検出、G4 全体・P1 全体・製品リリースを認定しません。その後の保存・復元と資源量の確認は PR #9・#10・#13 を参照してください。

### 独自クラスの矩形入力（開発用、2026-12-30 UTC）

[PR #28](https://github.com/ttomohisa/open-vision-builder/pull/28) で[独立した編集部品](../src/annotations/RectangleEditor.tsx)を追加しました。同じ種類の対象を複数囲む、対象がないと明示する、2 種類の対象を区別する操作ができます。[座標と確認状態の規則](ARCHITECTURE.md#独自クラスの矩形入力)に従い、確認済みの画像だけを `DetectionTargets` に変換できます。公開画面には接続していません。

1. Node.js 24 で `npm ci --ignore-scripts`、`npm run prepare:deps`、`node tests/annotations-preview.ts` の順に実行し、表示されたローカル URL を開きます。開発画面の起動にモデルは不要です。
2. 「生成サンプルを試す」か「手元の画像を選ぶ」で開始します。クラス名を追加し、ドラッグまたは対角の 2 点で囲みます。重なる枠は一覧から選び、移動・四隅の調整・ラベル変更・削除ができます。画像ごとに枠の操作を取り消し・やり直しできます。
3. すべて囲んだら「対象ありで確認」、対象がない画像は「対象なしで確認」を押します。編集後は再確認が必要です。#28 当時は保存に未対応でした。現在は再読み込みの前に[注釈を手動で保存](../README.md#開発用の矩形編集と受け渡し試験)できます。

[単体試験](../tests/annotations.test.ts)と[履歴・確認状態の試験](../tests/annotation-editor.test.ts)は `npm test -- tests/annotations.test.ts tests/annotation-editor.test.ts` で実行できます。[ブラウザ試験](../tests/annotations.browser.spec.ts)は [README](../README.md) の通常ビルドと Chromium の準備後に `npm run test:browser -- tests/annotations.browser.spec.ts` で実行します。

Linux の Playwright Chromium 156.0.8078.4 で、生成した 400 × 240 の PNG の矩形（左上 50, 30、右下 300, 180）を逆向きにドラッグしました。同じ図形を EXIF 6 で 240 × 400 に回転した JPEG は対角 2 点（60, 50 と 210, 300）で囲みました。表示枠を元画像へ戻した値と画面の座標表示の両方で各辺 2 px 以内を判定基準としました。

| 入力 | 横長 PNG の最大誤差 | 縦長 JPEG の最大誤差 |
| --- | ---: | ---: |
| マウス、1366 × 900 | 0.006 px | 0.000 px |
| タッチエミュレーション、390 × 844、DPR 2 | 0.000 px | 0.034 px |

数値は元画像上の誤差を小数第 3 位に丸めたものです。14 × 12 CSS px の小さい枠でも中央の移動と四隅の操作を区別できました。破損画像の混入と同名画像への置換キャンセルでは以前の作業を維持しました。開発画面が取得したのはローカルの HTML・JS・CSS だけで、操作中の通信はありませんでした。

レビューで 200% 表示の描画中にホイールで縦に 95 CSS px スクロールすると、ドラッグ開始時の表示位置が使われ、枠の下辺が元画像上で約 50.5 px ずれました。ポインター移動時と確定時に現在の画像位置を使うよう修正し、同じ操作のずれは 0.008 px 未満になりました。描画・移動・四隅の調整中にスクロールする回帰試験でも各辺 2 px 以内を確認しました。

実機のタッチ操作と他ブラウザは未確認です。検出の学習・推論・ONNX 出力はこの画面から行わず、G1・G6 の不合格は変わりません。

### D-FINE Nano の最終ヘッドでの AdamW 比較（2026-12-29 UTC）

[#21 の事前計画](verification/2026-12-29-dfine-head-adamw-plan.md)で、#6 の公開画像・学習率・12 更新・学習範囲を固定して更新方法だけを変更しました。[PyTorch の平均学習損失](verification/2026-12-29-dfine-head-adamw.md)は 0.905443 から 0.898562 に下がり、位置・クラスとも更新されました。**改善率 0.759912% は 1% 未満**のため、1 回で計画どおり停止しました。実画像のブラウザ学習・対照、評価 AP50、完全 ONNX の出力と比較はこの計画では未実施です。導入は見送り、G1 と #6 の G6 の不合格を維持します。

### PR #6: 公開実画像での限定比較を完了、条件未達を保存

[事前登録した計画](superpowers/plans/2026-10-25-dfine-own-prefix-impact.md)で、[公開実画像](verification/2026-10-25-impact-data.md)の4 train / 2 tuning / 4 evaluation、全58注釈、同一の12 SGD step を比較しました。[実測と次の判断](verification/2026-10-25-own-prefix-impact.md)・[比較 JSON](verification/evidence/2026-10-25-own-prefix-impact.json)を保存しています。整数 timeout の初回実行不具合は資料を残して修正し、データ・計画を変えず一回の完全実行を行いました。

0/6/12 step の同一特徴対照、全12 step の matching・最終 logits/boxes・損失・全勾配・更新値の部品比較は通りました。中間 `corners` は9/12 stepで不一致です。平均学習損失の改善は browser **0.004070%** / PyTorch **0.003928%** で、事前条件の1%に届きません。評価4画像の AP50 は両実装・更新前後で0.8463458012でしたが、有効な追加学習や実用品質を認定する結果ではありません。

完全 ONNX は fresh browser context で10/10画像が一致し、固定 initializer 576個と graph が不変、更新8テンソルの格納も一致しました。**Python CPU では6012/12667の2画像が元の最終出力条件外**です。6012は box の最大絶対差が0.3136631250あり、小さな丸め差と断定しません。学習効果・export の両方を条件未達として、追加測定をここで止めました。

**2026-12-29 UTC、[6012 の出力順の診断](verification/2026-12-29-dfine-export-6012.md)は判定不能で終了しました。** 最終ブラウザと Python CPU の生出力がそろわず、実画像の再測定は 0 回です。合成テストでは、行交換だけの場合と、交換後に矩形やクラスの予測値にも差が残る場合で、元の比較集計が同じになりました。件数だけで順序の問題とは断定できないため修正を保留し、G1 と実画像の G6 の FAIL を維持します。

評価画像は今回の追加学習に未使用という意味で、元 COCO checkpoint のモデル選定との独立は保証しません。画像単位の小規模比較であり、G4 全体や実用精度を認定しません。CI はデータ再現・単体テスト・ブラウザ起動の事前確認を行い、毎回の追加学習実験は自動実行しません。

| 項目 | 確認できた範囲 / 残課題 |
| --- | --- |
| 分類 UI | クラス定義、画像取込、明示的な学習/評価分割、実行、中断、1枚判定、混同行列、評価ラベルの訂正、自動保存と ZIP 復元。矩形注釈は未実装 |
| 分類モデル | MobileNetV4 Conv Small の正確な safetensors revision・ハッシュを固定。完全な公開モデルを準備・元 PyTorch と照合 |
| ブラウザ学習 | jax-js で新しい分類ヘッドを実更新。花写真30枚・40 updatesで train 30/30、独立 PyTorch と同条件比較。特徴抽出部分は固定、WASM |
| 完全 ONNX | 固定重みと更新したヘッドを内包する単一 FP32 ONNX。花写真50枚で fresh browser と Python が条件内。元 controller の通信検査 ERROR は別に保持 |
| Python 利用 | ブラウザ生成モデルを ONNX Runtime CPU で実行。花写真50枚の logits を追加変換なしで比較し条件内。[分類モデル ZIP の `--verify-report`](../public/kit/README.txt) は同梱の合成入力で動作を確認。生成画像で学習した 3 組（2・8 クラス）を同一 Linux マシンの別の仮想環境でオフライン照合し、開発用の比較結果と一致。1 枚判定も確認済み |
| GridSample | 固定した ESM/CJS の4行を hash 検証付きで修正。6手計算・12独立 PyTorch fixture の値・特徴/座標勾配を Node / browser WASM で比較 |
| 検出の限定学習 | D-FINE Nano の最終 pretrained bbox / class、計60,372パラメータ。元の2 step の部品検証に加え、実画像の各 runtime 自身の特徴で12 step を比較。両実装の損失改善は約0.004%で、1%基準に未達 |
| 検出の完全 ONNX | 更新した8テンソルを元の全グラフへ反映。従来の合成 fixture は照合済み。新しい実画像では fresh browser 10/10一致、Python CPU 8/10一致・2/10不一致。完全モデル生成と runtime 一致の未達を区別 |
| 検出の未解決 | **G1: 中間特徴量の一致は FAIL**。全3入力の元 PyTorch / ORT 比較を保存。最初の Conv の FP32 差と後段での増幅を確認したが、全演算の同等性を証明したものではない。検出 UI・独自クラス・完全 fine-tuning・精度は未実装/未検証 |
| 実データ品質 | 分類の花5クラスは browser/native とも評価15/20、macro F1 0.7504761905で限定条件内。controller ERROR は保持し、G4全体・一般化品質を認定しない。検出は事前の学習改善条件未達。Mediumは未検証 |
| 環境 | Linux x86_64 / Headless Chrome 156.0.8078.4 / WASM、非隔離サブパス。一般 PC、Edge、WebGPU、edge 端末は未認定 |
| 資源と継続性 | 分類 Small の Cloud Chromium で時間・応答とメモリの観測最大値を記録。一般 PC は未確認。中断・古い結果の無効化は検証済み。分類 ZIP バックアップは #9 でマージ済み。IndexedDB の作業自動保存は #10 で確認。optimizerの再開・OPFS連携は未実装 |
| データ非送信 | 既存の公開生成データ試験に加え、花写真試験でも記録した要求は同一 origin の GET。strict controller は任意 build-info GET 一件で ERROR を保持。運営 API / DB なし |
| GitHub Pages | PR #3 の実サイトで分類学習・ZIP・Python 一致を検証済み。[静的ビルド](DEPLOYMENT.md#ci-と配布物) はキットの Python ソースと説明書を残し、キャッシュを除外。新しい公開は commit と Actions を再確認。検出の未認定モデルは Pages に含めない |
| Cloudflare | 静的 dist と base 指定手順を用意。Cloudflare への実デプロイは未実施 |
| 利用条件 | 分類 Small と検証用 D-FINE Nano COCO の正確な重み・変換元・Apache 表示を固定し、成果物に同梱。Objects365 重みは使わない。アプリ本体のライセンスは未選定 |

### 独自クラスの学習と完全 ONNX の設計（2026-12-30 UTC）

[ADR 0007](decisions/0007-custom-detector-onnx.md) では、D-FINE Nano の既存80クラスによる候補選択を固定し、新しい分類層と学習済みの最終位置 MLP を更新する案を選んだ。まず1種類の複数物体と明示した空画像を扱い、その後に2種類を検討する。

[モデル不要の試験](../tests/custom-detector-contract.test.ts) 5件で、模擬出力から割当・損失用の教師を作る処理と、クラス順・確認状態・枠数・出力形状の拒否条件を確認した。[次回の計画](verification/2026-12-30-custom-detector-plan.md) は未実施。独自クラスの実学習、別画像での検出、完全 ONNX の持ち出しは未確認。検出 G1 と #6 の実画像 G6 は不合格のまま。

### 分類の再学習で固定特徴を再利用する試験（2026-12-29 UTC）

[PR #15](https://github.com/ttomohisa/open-vision-builder/pull/15) で main `ef23147` の計測用ビルドを比較した。[12・32・64枚の結果と手順](verification/2026-12-29-classification-feature-reuse.md) と [集計](verification/evidence/2026-12-29-classification-feature-reuse.json) を参照。64枚は4組中3組で再実行が短縮したが、組ごとの短縮率の中央値13.6%は目標の20%に届かず、再利用時の中央値も13.26秒だった。32枚・64枚で初回の時間比も条件を外れた。

同じ入力で完全 ONNX と各評価予測は一致した。差し替えた1枚だけを再計算し、中断後のやり直しと再読込後の全件再計算も確認した。[ADR 0006](decisions/0006-classification-feature-reuse.md) に従い、製品への採用は保留する。製品は各回全件を計算する。64枚上限・IndexedDB 保存は維持し、途中の重みからの再開は未対応。

### 分類の1枚判定と誤分類の確認（2026-12-29）

[PR #11](https://github.com/ttomohisa/open-vision-builder/pull/11) で、学習結果の完全な ONNX に新しい画像を1枚ずつ入力する画面と、誤分類の絞り込み・画像の拡大・クラス別集計を追加した。試した画像は結果欄だけで扱い、学習・評価・保存に含めない。画像の取り込み、学習 Worker、モデル ZIP とプロジェクト ZIP の仕様は変更していない。

生成サンプルで学習した Chromium で、未使用の PNG に対する予測と、再取得した同じモデルを読み直した Python CPU の結果を照合した。予測クラスが一致し、logits とスコアは全要素が既存の許容差内。判定前後のモデル ZIP は同一で、同名画像・偏った評価枚数・誤分類ゼロも確認した。[検証記録](verification/2026-12-29-classifier-try-image.md) に再現手順と範囲を記載する。#7 の再測定や実写真の品質評価は行っていない。

#10 を含む main `3f474b7` と組み合わせた再確認で、WASM の取得が止まるとデータ編集後も推論 Worker が残る問題を修正した。処理中は「判定を中止」でも停止できる。試した画像が自動保存に入らず、再読込後に元のデータだけが復元されることをブラウザテストで確認した。

### 分類の再学習とタブ内の固定特徴（2026-12-29 UTC）

[PR #18](https://github.com/ttomohisa/open-vision-builder/pull/18) で #12・#14 を含む `91d9e19` と、成功した現行ジョブから新規分だけを受け取る候補を比較した。[事前計画](verification/2026-12-29-classification-job-cache-plan.md)・[結果と手順](verification/2026-12-29-classification-job-cache.md)・[集計](verification/evidence/2026-12-29-classification-job-cache.json)。生成 PNG 64枚の再実行は中央値17.71秒から12.95秒、組ごとの短縮率の中央値は28.5%。全件の基盤推論を省いても10秒を超え、32枚の別 context への ZIP 復元も増加上限を4.1 ms超えた。Cloud Chromium での実測であり、復元の差の原因は未確定。

**通常配信への適用は見送り。** 画像変更・別の基盤 SHA・失敗・中断・再読込時の再計算と、完全 ONNX・評価予測の一致は確認した。試験案は専用スクリプト内に隔離した。通常版は毎回全件を計算する。上限64枚、IndexedDB と手動 ZIP、学習は最初からやり直す仕様を維持する。

## 証拠

- [ブラウザ分類・Python 一致の記録](verification/2026-10-24-browser-classification.md): 実行コマンド、環境、測定結果、制約。
- [正解ラベル訂正後の復元と再学習](verification/2026-12-29-classification-roundtrip.md) では、別のブラウザ領域に移して正解数が 4/5 から 5/5 に変わっても、完全 ONNX と評価画像 5 枚の予測が同じことを確認した。
- [分類の実画像比較結果](verification/2026-10-25-classification-real-images.md)・[比較証拠](verification/evidence/2026-10-25-classification-real-images.json): 一回の科学的比較 PASS、誤分類5枚、独立 export の各50件一致と、元 controller の ERROR。
- [分類の固定実画像と出典](verification/2026-10-25-classification-data.md)・[実画像比較の実装計画](superpowers/plans/2026-10-25-classification-real-images.md): 事前登録したデータ・条件と、結果を変更しない打切り記録。
- [公開モデル準備](verification/2026-10-24-model-preparation.md): revision、SHA-256、完全 ONNX、PyTorch と ORT の比較。
- [D-FINE に関係する演算 probe](verification/2026-10-24-dfine-probe.md): 固定した実装、再現値、失敗条件。
- [GridSample の修正](verification/2026-10-24-grid-sample-correction.md): 元の失敗と、固定 hash の修正後の独立比較。
- [D-FINE 基礎検証](verification/2026-10-24-dfine-foundation.md): 最終ヘッド・完全 ONNX の部分成功と、変更していない中間特徴ゲートの失敗。
- [D-FINE 実画像の学習・出力影響](verification/2026-10-25-own-prefix-impact.md): 同一特徴対照の成功、実経路の比較、学習効果と Python export の条件未達、打切り判断。
- [ADR 0002](decisions/0002-classification-spike.md): 分類の部分実装を先に確認し、検出ゲートを継続する理由。
- [分類の実装計画](superpowers/plans/2026-10-24-classification-spike.md): PR #3 の作業範囲。
- [ADR 0003](decisions/0003-dfine-foundation.md) と [検出の実装計画](superpowers/plans/2026-10-24-dfine-foundation.md): 部分検証と未解決条件を分けて進める判断。

学習対象がヘッドだけであること、評価データの種類と固定分割、資源量・一般的な実用精度が未確認であることを UI とレポートにも表示します。上流の公開精度を本実装の達成精度として使いません。

## 分類の資源量と中断後の復元（2026-12-29 UTC）

[PR #13](https://github.com/ttomohisa/open-vision-builder/pull/13) は上表の「資源と継続性」の更新です。[先行2版](verification/2026-12-29-classification-browser.md)と [#11 マージ後の main `ef23147` の実測・再実行手順](verification/2026-12-29-classification-browser-ef23147.md)を分けて記録しました。着手時の main `1d90927` は #9 の手動 ZIP から、#10 `196e1e9`（マージ直後の main `3f474b7` と同じツリー）と `ef23147` は同じブラウザの確定した IndexedDB 下書きからも復元できました。中断後は古いダウンロードが消え、入力を戻して最初から学習できます。途中の重みや optimizer からの再開は未対応です。

Cloud Linux / Headless Chromium 156 / WASM で 640×480 の生成 PNG を使った3版の試験では、待ち時間・応答・メモリの事前の目安に収まったのはそれぞれ **12枚と32枚** でした。`ef23147` の64枚は初回13.12秒、同じページでの再実行16.36秒、下書き再読込2.52秒でした。64枚の観測最大はブラウザの RSS 合計1,120.4 MiB、ページの JS ヒープ13.7 MiB です。上限は64枚を維持し、OPFS 導入は保留します。再実行でも特徴抽出が最長（10.53秒）だったため、その後 [#15](verification/2026-12-29-classification-feature-reuse.md) と [#18](verification/2026-12-29-classification-job-cache.md) で固定特徴の再利用を検証し、どちらも採用を見送りました。一般 PC や高解像度画像での性能、WebGPU は未確認で、G8・G9 全体の合格にはしていません。

## 保留中の課題

1. 分類の対象 PC で、画像を取り込んでから学習・評価・ONNX 出力までの時間、メモリ、操作応答と保存後の復旧を確認する。[Cloud Chromium の計測](verification/2026-12-29-classification-browser-ef23147.md)と対象 PC の結果は分ける。実行前に条件と予算を決め、[固定特徴の再利用](decisions/0006-classification-feature-reuse.md)の試験は自動で繰り返さない。
2. 分類の再現性を確認するときは、[基盤 ONNX の照合手順](verification/2026-12-29-classifier-model-provenance.md)で実測版・ビルド・配信版を識別する。PR #7 の比較結果と元 controller の ERROR は記録済み。実験は終了しており、通常の動作確認で再実行しない。

既存 80 クラスの数値調査は保留です。SGD から AdamW への変更だけでは学習改善条件に届きませんでした。再開時には学習対象と想定ラベル・データの適合性を先に見直します。#6 の 6012/12667 の Python export 不一致は未解決です。元 G1 FAIL、検出 UI 非公開を維持し、新たな測定には [ADR 0005](decisions/0005-bound-numerical-investigation.md) の問い・修正仮説・結果別判断・予算を必要とします。分類の次作業として detector replay や許容差調整を自動追加しません。

ONNX 必須、ブラウザ学習、商用利用可能な重み、実際の検出器学習という要件は変更していません。
