# 分類モデルで新しい画像を試す・誤分類を確認する

分岐時の比較元は `main` の `1d9092719a4f1000019fdd8c313631eda98fa20f`。ブランチは `feat/classifier-try-image`。#10 取り込み後の `3f474b7` との再確認は末尾に記載する。

## 実装範囲と事前の合格条件

- `src/results/` に1枚の判定、専用 Worker、評価画像の表示とスタイルを追加する。`src/App.tsx` は import と結果パネルだけを最後のコミットで接続する。学習 Worker、入力データ、保存処理、ZIP 仕様は変更しない。
- [P1a](2026-10-24-browser-classification.md) の生成サンプル（学習8枚・評価4枚、40 epochs、学習率0.01）を実際の Chromium で学習する。対象は MobileNetV4 Conv Small の固定特徴と分類ヘッド、単一スレッド WASM。学習結果の完全な `result.model` を再利用する。
- 学習・評価のどちらにも入っていない既知の生成 PNG を選ぶ。`decodeImage` と `preprocessRgba` で白背景合成・half-pixel bilinear・ImageNet 正規化を適用し、FP32 NCHW `[1,3,224,224]` → `logits [1,C]` → softmax の順に計算する。
- 同じ ZIP の `model.onnx` と `labels.json` を独立した Python ORT CPU で読み直す。同じ PNG から計算した logits・全クラスのスコアを丸め前に要素ごとに照合する。既存条件 `abs(actual - expected) <= 2e-4 + 1e-4 * abs(expected)` を使い、非有限値、形状・ラベル順・予測クラスの不一致は失敗とする。
- 不正画像、連続選択、再学習、データ変更で古い結果を出さない。再取得したモデル ZIP、学習・評価枚数、正解率、プロジェクト ZIP の内容が試した画像で変わらないことを確認する。試した画像はプロジェクト状態に含めない。同一 origin の静的 GET 以外の HTTP 通信を認めない。
- 評価画像は ID で対応させる。同名ファイル、クラスごとの枚数差、誤分類あり・なしを確認し、絞り込みでクラス別集計が変わらないことを確かめる。デスクトップと狭い幅で表示を確認する。

## 実行と結果（2026-12-29）

Linux x86_64、Node.js 24.22.3、Playwright 1.64.1 の Chromium 156.0.8078.4、ORT Web 1.30.0、Python 3.12.14 / ORT 1.20.1 CPU で確認した。[README](../../README.md) の依存関係・モデル・Chromium の準備後に次を実行した。

```sh
npm run build
npm test
.venv/bin/python -m unittest discover -s tests -p '*_test.py'
npm run test:browser -- tests/browser.spec.ts tests/decode.browser.spec.ts tests/project-backup.browser.spec.ts tests/try-image.browser.spec.ts
.venv/bin/python scripts/predict.py --model artifacts/browser/model.onnx --verify-report artifacts/browser/report.json
```

ビルド成功。単体テストは JavaScript 118 件・Python 112 件、分類のブラウザテストは 33 件すべて成功。既存の評価レポートと Python の照合も不一致 0 件だった。

### 1枚の判定とダウンロード

生成サンプルの評価は 4 / 4 枚が正解。[ブラウザテスト](../../tests/try-image.browser.spec.ts) が別途、透明な背景に色 `#ed632e` の輪を描いた 180×144 の PNG を生成する。判定前後に取得したモデル ZIP はバイト単位で一致し、画面の元のバッファと ZIP の完全な ONNX の SHA-256 も一致した。

| 対象 | この実行の SHA-256 |
| --- | --- |
| 準備した MobileNetV4 Conv Small の ONNX | `28857aef081dbba9e038c04cd8f2dabce28f654c66ffa47af1444179194f21d7` |
| `orange-ring.png` | `95928567d04476dcd84b3121c93d1b873e1018fac6f90e12e9603e67e8729106` |
| 書き出した `model.onnx`（9,955,293 バイト） | `78b7e3d6a5c6c186587cd66c80e7c971c10a4d11c45088d2f857ac921db30412` |

ブラウザの表示は暖色 62.7%、寒色 37.3%。再取得した ZIP 内のモデルとラベルを、同梱版とバイト一致を確認した `public/kit/predict.py` で読み直した。予測は両方とも暖色。Worker 応答の logits と画面の丸め前のスコアで、それぞれの最大絶対誤差は `8.94e-7` と `4.11e-7`。全要素が事前の許容差内だった。これらのスコアは1枚に対する出力で、実写真の正解率を示さない。

### 状態と評価画面

- 学習・評価枚数、評価指標、プロジェクト ZIP を展開した全ファイルが判定前後で一致。通常の操作中に同一オリジンの静的配信物への GET 以外の HTTP 通信、WebSocket 接続、ページエラーはなかった。
- 不正 PNG、同じファイルの再選択、連続選択を確認。実際の応答を保留して次の判定後・再学習後に届けても古い結果を表示しなかった。判定クリア・学習画像削除で Worker の終了とプレビュー URL の無効化を確認した。別のテストで WASM 初期化用モジュールの取得を1回遮断し、同じ画像の再選択で回復した。
- 誤分類ゼロの表示を確認。別の学習で暖色の評価用に同名の橙色・青色の輪を追加した。全6枚のうち誤分類は青色の輪1枚（正解は暖色、予測は寒色、スコア 87.2%）。絞り込み・拡大の前後で集計は暖色 3 / 4、寒色 2 / 2 のまま。
- 1280px と 390px で結果欄を撮影した。`artifacts/browser/` の `try-before*.png` と `try-after*.png` が判定前後、`evaluation-*.png` が絞り込み・全件表示・拡大の記録。画像やモデルは Git に含めない。
- 追加のローカル確認では、8クラスと長い名前を使い、320〜1440px の17通りで結果欄に横方向のはみ出しがないことを確認した。PNG、WebP、EXIF の向き情報を含む JPEG はいずれも独立した Python 推論と許容差内で一致した。
- 自動保存との相互確認は #10 の `196e1e95c2a68c94e315b8278b9ed45ebe6eea76` にこの画面を重ねた別のローカル環境で実施した。自動保存完了後、学習、2枚の判定、不正画像の選択、評価の絞り込み、再読み込みを行い、保存待ち時間を過ぎても IndexedDB のレコードは最初と同じだった（revision 1、12枚の画像の SHA-256 を含む）。この確認は本 PR の CI とは別に行った。

## #10 が入った main との再確認（2026-12-29）

初回の提出時点は #11 の `db5ffde`。その後 #10 が入った `main` の `3f474b75622f86dad0d97779ec2987b57ecc93ab` は、#10 の `196e1e9` とファイルツリーが一致した。ブランチの履歴を変更せず、`git merge-tree --write-tree` で作った組み合わせを別ディレクトリに展開して確認した。

初回のテストは WASM の取得が失敗した場合と、保留した応答を後から届けた場合を扱っていた。取得が完了しない場合には、データ編集で画面を破棄しても Worker が初期化の完了を待ち続けた。回帰テストではランタイムの取得を保留したままクラス名を変更し、3秒以内に Worker がなくなることを確認する。修正前は1つ残り、修正後は0になった。判定中止後の遅延応答も画面に出なかった。

試す前と自動保存の待ち時間経過後、再読込後に IndexedDB を含む保存状態を照合するテストを追加した。別途、復元したサンプルで再学習し、次を確認した。

- サンプルへの切り替え・プロジェクト ZIP 復元の確認を取り消すと、判定とモデル ZIP は変わらない。承認すると以前の判定が消え、プレビュー URL と Worker が解放される。
- 別のタブが更新した後、古いタブで2枚の判定を行っても新しい下書きの revision と12枚の画像ハッシュは変わらない。実際に古いタブでクラス名を編集すると競合の案内が出て、再読込で新しい方の下書きが復元される。
- 推論 Worker のスクリプトと WASM 初期化用モジュールの取得をそれぞれ保留した。どちらも「判定を中止」後、最初の取得を保留したまま別の画像を判定できた。判定前・保留中・再判定後のモデル ZIP はバイト単位で一致した。

修正後は上記と同じ環境でビルド、JavaScript 118件、Python 112件、分類のブラウザテスト44件が成功。既存レポートの Python 照合も不一致0件で、1枚判定の logits・スコアの最大絶対誤差は初回と同じだった。組み合わせたツリーでのブラウザテストは次のコマンドで実行した。

```sh
npm run test:browser -- tests/browser.spec.ts tests/decode.browser.spec.ts tests/project-backup.browser.spec.ts tests/local-draft.browser.spec.ts tests/draft-review.browser.spec.ts tests/try-image.browser.spec.ts
```

## 検証の境界

対象は生成画像による機能回帰。実写真の品質、実機性能、リリース可否の判定は含めない。#7 の花写真実験は再実行しない。検出の判定条件・結果は変更しない。
