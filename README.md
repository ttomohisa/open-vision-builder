# Open Vision Builder

A browser-based vision model builder for image classification and object detection, with local training and ONNX export.

**「Custom Vision が好きだった人向けの、もっとオープンな Vision Model Builder」**

画像の取り込み、アノテーション、追加学習、評価、モデルの持ち出しをブラウザで行うアプリを開発しています。学習にはユーザーの計算資源を使い、生成したモデルは Python、ユーザーの API サーバー、検証したエッジ端末へ持ち出す構成です。Browser Kitty とは独立したプロジェクトです。

[ブラウザで分類を試す](https://ttomohisa.github.io/open-vision-builder/) · [進捗と次の作業](docs/STATUS.md) · [ロードマップ](docs/ROADMAP.md) · [開発を引き継ぐ](#開発時に参照する文書)

## 現在できること

**P1a の分類画面を公開しています。P1b の検出は製品未採用です。** [D-FINE Nano の学習範囲を広げる検証計画](docs/verification/2026-12-31-det09-plan.md)を検討中です。製品の初期版と P1 全体は未完成です。

- 2〜8クラスの画像を取り込み、学習用と評価用に分ける。
- 事前学習済み **MobileNetV4 Conv Small** の特徴抽出部分を固定し、新しい分類ヘッドをブラウザで学習する。
- 学習に使わない画像で結果を確認し、完全な FP32 ONNX をブラウザで生成する。
- 学習直後に手元の画像を1枚ずつ試す。評価画像はクラス別の正解数を確認し、誤分類だけを表示できる。
- 評価画像に付けた正解ラベルを1枚ずつ訂正する。訂正後も画像は評価用に残る。
- 評価条件が同じなら、同じタブで前回の学習と比較し、予測が変わった画像を確認する。
- モデル、ラベル、入出力仕様、検証レポート、Python 推論例、モデルのライセンスを ZIP で持ち出し、同梱の参照入力で出力を確認する。
- 分類の元画像・ラベル・学習/評価の分割・学習設定を、別の **プロジェクトZIP** に手動バックアップし、復元する（PR #9）。復元前にファイルのSHA-256と画像を検証する。

画像・ラベル・学習後の重みをサーバーへ送る経路はありません。アプリ、公開モデル、WASM の取得は同じサイトの静的ファイルへの GET です。アプリの操作で Python や変換サーバーを呼びません。

公開画面の学習は現在 **WASM / CPU、分類ヘッドのみ**です。開発用の検出試験では、COCO 学習済み D-FINE Nano の最終 bbox / class ヘッドを実更新し、完全 ONNX をブラウザと Python で照合しています。ただし、元実装と frozen prefix の中間特徴量の一致ゲートは **FAIL** です。検出モデルを画面から選択したり、Pages のモデルとして公開したりする段階にはしていません。

自分で描いた枠は[開発用の矩形編集画面](#開発用の矩形編集と受け渡し試験)で保存・復元できます。「学習入力を確認」で、どの画像のどの枠が学習用の正解になるかを確認できます。独自の対象を学習して別の画像から探す機能は未実装です。

その後の[公開実画像10枚・12 stepの比較](docs/verification/2026-10-25-own-prefix-impact.md)でも、両実装の損失改善は事前条件に届きませんでした。完全 ONNX の fresh browser 一致は10/10画像、Python CPU 一致は8/10画像で、2画像の不一致を保持しています。検出器の製品採用を認定する結果ではありません。

分類の[公開写真での一回の比較](docs/verification/2026-10-25-classification-real-images.md)では、ブラウザ・独立 PyTorch とも学習30/30、評価15/20（75%）、評価 macro F1 0.7504761905でした。完全 ONNX の fresh browser / Python 比較は各50/50画像で条件内です。**科学的比較は PASS ですが、元 controller は比較完了後に任意メタデータ GET を未許可と判定して ERROR 終了しており、その失敗を保存しています。**

独自クラスの検出、WebGPU、バックボーンの Fine-tuning、幅広い実データでの品質、ピークメモリ、学習途中の再開、OPFSによる大容量保存は未対応または未検証です。花5クラスの限定結果や生成サンプルの正解率を製品全体の品質保証には使いません。PR #10では分類の編集内容をIndexedDBへ自動保存し、次のアクセス時に復元する処理を追加しました。画面に保存済みと表示される前にタブを閉じた変更、ブラウザデータの消去・退避/移行時の復元は保証しません。元画像を守るために**プロジェクトZIPの別途バックアップ**をおすすめします。学習済みのONNX・途中の重み・Optimizer状態は自動保存にもプロジェクトZIPにも含まれず、モデルZIPを別途保存してください。**途中からの学習再開は未対応**です。

[分類の実測](docs/verification/2026-10-24-browser-classification.md)・[検出の部分結果と未解決ゲート](docs/verification/2026-10-24-dfine-foundation.md)・[現在の状態](docs/STATUS.md)に、確認した範囲と残課題を記録しています。

PR #4 後の追加調査では、一部入力で検出の最終出力にも不一致を観測しました。未 push の調査コードと生ログは作業環境の自動整理で失われたため、[調査メモ](docs/verification/2026-10-24-dfine-prefix-investigation.md)は会話記録からの復元であり、現時点の再現可能な合格証拠には使いません。その後、[矩形1画像の診断コードと新しい測定結果](docs/verification/2026-10-25-rectangle-reproduction.md)を保存しました。今回も中間特徴は不一致で、検出の採用は保留しています。

## 分類プロジェクトのバックアップ（PR #9）

「プロジェクトをバックアップ」で、元画像・クラス名・学習/評価の割当・エポック数・学習率を`open-vision-project.zip`に保存します。復元は「バックアップを復元」でZIPを選び、確認ダイアログで承認してから現在の作業を置き換えます。

プロジェクト ZIP はスキーマ版1で、画像ごとの SHA-256、パス、サイズを検査します。復元時に欠損・破損・容量超過・非対応版を検出すると、現在の作業を残します。

**画像を追加するとき**　PNG・JPEG・WebP を1枚20 MiB、1600万画素、合計64枚まで使えます。ZIP の上限は512 MiBです。目録とヘッダー用の80 KiBを確保し、既存画像と追加分の合計が残りの容量に収まるかを確認します。超えたら追加する枚数を減らすか、画像を小さくしてください。以前の下書きも復元できます。ZIP に収まらない場合は、画像を減らすとバックアップできます。

複数枚を選んで1枚でも読み込めないと、その回は1枚も追加しません。画像・設定・学習結果・試した画像の判定が残り、同じモデル ZIP をダウンロードできます。追加に成功するとデータが変わるため、前の学習結果と判定は消えます。必要なモデルは追加前にダウンロードしてください。

### ブラウザ内の自動保存（PR #10）

分類の元画像・クラス名・学習用と評価用の割り当て・学習設定を、同じブラウザの同じ配信元（origin）の IndexedDB に保存します。最後の編集から約0.7秒後に保存を開始します。前の書き込みが続いている場合は、完了を待って最後の編集を反映します。**「保存済み」と表示されてからタブを閉じてください。** 書き込みが中断した場合や容量が足りない場合、次に開くと最後に保存できた状態に戻ります。

- **サンプルを試すとき**　初期画面ではすぐに試せます。すでに編集している場合は置き換えの確認が出ます。キャンセルすると画像・クラス名・設定・学習結果はそのままです。置き換えを承認すると、自動保存が有効な場合はブラウザの下書きもサンプルに変わります。
- **別のタブが先に保存したとき**　古いタブの自動保存が止まります。そのタブの編集を残したい場合は、先に「プロジェクトをバックアップ」で ZIP を保存し、ページを再読み込みして新しい側の保存内容を開いてください。
- **保存保護をリクエストしたとき**　ブラウザに保存領域の保護を求め、許可結果を表示します。競合による自動保存の停止は解除されません。サイトデータを削除すると下書きは失われるため、手動 ZIP も保管してください。

学習済み ONNX は「モデル一式をダウンロード」で別途保存してください。OPFS・学習途中のチェックポイント・学習の再開は未実装です。

## ローカルで試す

開発用には Node.js 24、Python 3.12 と公開重みを準備する環境を使います。**Python は開発者による公開モデルの準備と検証に使うものです。配信済みのアプリを使うユーザーには不要です。**

```bash
npm ci --ignore-scripts
npm run prepare:deps
python3.12 -m venv .venv
.venv/bin/python -m pip install -r scripts/requirements-models.txt
.venv/bin/python scripts/prepare_model.py
npm run build
npm run preview
```

表示されたローカル URL の `/open-vision-builder/` を開きます。画像は PNG / JPEG / WebP、1枚20 MiB・1600万画素以下です。

1. 動作を試すには「サンプルで試す」を押します。自分の画像で始める場合はクラス名を直接編集し、各クラスの「学習用」と「評価用」に異なる画像を1枚以上ずつ追加します。「画像を追加」で複数選ぶか、目的の欄にまとめてドロップできます。2〜8クラス、合計64枚までです。
2. 画像を押すと全体を拡大できます。左右のボタンか ← / → キーで前後の画像へ移動します。閉じるボタンか Esc で元の画像にフォーカスが戻り、最後に見た画像に枠と虫眼鏡の印が残ります。画像入りのクラスを削除するときと作業中にサンプルに置き換えるときは、確認画面でキャンセルできます。
3. 右側の「学習」で枚数と設定を確認し、「学習してONNXを作成」を押します。スマホでは画面下部から学習を開始できます。「設定」で学習条件へ、「エラー」が出たときは押して原因の表示へ移動できます。
4. 学習後は先頭に評価結果とモデルZIPが表示されます。「新しい画像で試す」の「画像を1枚選ぶ」を押すと、プレビュー、予測クラス、クラスごとのスコアが表示されます。「別の画像を選ぶ」で何度でも試せます。処理中は「判定を中止」、表示後は「判定をクリア」で、学習結果を残したまま1枚の判定を取り消せます。
5. **モデルZIP** は「モデル一式をダウンロード」で保存します。学習済みの完全な ONNX を含みます。**プロジェクトZIP** は「保存・復元」から画像・ラベル・設定を持ち出すためのものです。試した1枚は学習・評価・保存に加わらず、正解率もどちらのZIPも変わりません。
6. 評価画像のラベルに付け間違いがあれば、「正解ラベルを訂正」で画像と現在の正解を確認し、新しいクラスを選んで「訂正を確定」を押します。混同行列にクラス番号がある場合は、訂正先にも同じ番号が表示されます。予測と正解が違うだけでラベルを変える必要はありません。

確定すると以前の学習結果と1枚判定が消えるので、必要なモデルは先にダウンロードしてください。キャンセルすると結果は残ります。訂正は自動保存と次に作るプロジェクトZIPに反映されます。評価画像が0枚になったクラスには、再学習する前に評価画像を追加してください。すでに上限の64枚がある場合は、追加に1枚分の空きが必要です。

「評価画像を確認」では、正解クラスごとの正解数 / 評価枚数を表示します。「誤分類のみ」と「すべて」を切り替え、画像・正解・予測・予測スコアを確認できます。画像を押すと拡大・縮小できます。スコアは各画像に対する softmax の出力で、正解率や実用時の品質を保証する値ではありません。再学習やデータの編集で以前の結果は消えます。

**混同行列**は行が正解、列が予測です。たとえば「暖色」の行と「寒色」の列が交わる枚数を押すと、暖色を寒色と判定した画像だけが表示されます。対角線上の枚数を押すと正解した画像を確認できます。0枚のセルは選択できません。クラス名が長い場合や、連続する空白を詰めると同じ名前になる場合は、表の軸・クラス別集計・評価画像に共通の番号を表示します。書き出すクラス名は変わりません。

同じセルをもう一度押すか「選択を解除」で全件に戻ります。「誤分類のみ」でもセル選択を取り消せます。絞り込みは一覧だけに反映され、正解率や表の枚数は変わりません。

**前回の学習と比較**　同じタブで学習用画像や学習の設定だけを変えて、もう一度学習します。直前に成功した学習と今回の正解数、誤りから正解になった枚数、正解から誤りになった枚数を表示します。「予測が変化」を押すと、予測クラスが変わった画像と前回の予測を確認できます。正解数が同じでも、正解した画像が入れ替わることがあります。

クラス名と順序、評価画像とその正解、基盤ONNXの版が同じと確認できる場合だけ比較します。正解ラベルを訂正した後は比較しない理由を示し、再学習した結果を次の基準にします。学習の失敗や中断、操作のキャンセルでは基準は変わりません。比較用の情報は保存されず、サンプルへの置き換え、プロジェクトZIPの復元、再読み込みで消えます。

公開モデルのソース revision と SHA-256 は固定しています。取得・一致検証が失敗した場合、準備処理は停止します。生成した重みやバイナリは git に含めません。

「モデル一式をダウンロード」で保存した ZIP を展開し、そのフォルダーで次を実行します。初回に推論用の依存パッケージを用意すれば、画像や開発リポジトリがない別の PC でもオフラインで確認できます。PyTorch やモデル変換は不要です。

```bash
python -m pip install onnxruntime numpy Pillow
python predict.py --model model.onnx --verify-report report.json
```

同じ ZIP のモデル、ラベル、manifest、レポートを照合し、同梱の合成入力で参照出力を再現できるか確認します。成功時は JSON の `passed` が `true` になり、`comparison` に比較件数と最大絶対誤差が出ます。失敗時は `error` を確認してください。実写真での精度やファイルの作成者は保証しません。

手元の画像を 1 枚判定するには、`image.png` を画像のパスに置き換えます。

```bash
python predict.py --model model.onnx --image image.png --labels labels.json
```

## 検証と配信

```bash
npm test
.venv/bin/python -m unittest discover -s tests -p '*_test.py'
npx playwright install --with-deps chromium
npm run test:browser -- tests/browser.spec.ts tests/decode.browser.spec.ts tests/grid-sample.browser.spec.ts \
  tests/local-draft.browser.spec.ts tests/draft-review.browser.spec.ts tests/project-backup.browser.spec.ts \
  tests/try-image.browser.spec.ts tests/rejected-image.browser.spec.ts tests/evaluation-label.browser.spec.ts
.venv/bin/python scripts/predict.py --model artifacts/browser/model.onnx --verify-report artifacts/browser/report.json
npm run test:browser -- tests/confusion-matrix.browser.spec.ts
```

上記は分類のブラウザテストです。`npm run build` と公開モデル準備後に、実際の事前学習済み重みで学習・ダウンロードを行い、その出力を Python CPU でも確認します。[1枚判定のテスト](docs/verification/2026-12-29-classifier-try-image.md)では、ダウンロードした ONNX で同じ生成 PNG を推論します。開発用の `.venv/bin/python` がない環境では `python` を使います。引数なしの `npm run test:browser` は検出試験も含むため、下記の D-FINE 調査用成果物も先に準備します。サブパスを変える場合はビルドとブラウザテストの両方に同じ `OVB_BASE` を指定します。

分類画面だけを確認するには、ビルドと Chromium の準備後に次を実行します。生成画像で表示枚数、拡大とキー操作、一括追加、誤操作時の保護、狭い画面での設定・エラー・保存競合の案内を確認します。比較と別環境への復元も個別に実行できます。

```bash
npm run test:browser -- tests/workspace.browser.spec.ts
npm run test:browser -- tests/run-comparison.browser.spec.ts tests/classification-roundtrip.browser.spec.ts
```

`npm run prepare:deps` は、固定した `@jax-js/onnx` 配布物の全ファイル hash と MIT 表示を確認し、GridSample の隣接 index 計算を修正します。インストール時の自動スクリプトにはしていません。`npm run check:deps` は読み取り専用で適用結果を確認し、不明な版や変更済みの配布物は拒否します。`npm ci --ignore-scripts` のたびに準備をやり直します。

`npm run probe:detector` は修正済み GridSample の値・両勾配を検証し、現在は成功します。[元実装の失敗](docs/verification/2026-10-24-dfine-probe.md)と[修正の独立検証](docs/verification/2026-10-24-grid-sample-correction.md)を分けて記録しています。この演算の成功だけで検出器全体のゲートは合格にしません。

### 独自の対象 1 種類の検証記録

[DET-05 の単回実験](docs/verification/2026-12-31-det05.md) では、生成画像を使ってブラウザで位置・分類を更新し、完全な ONNX を書き出しました。未使用画像の対象 4 個をすべて見逃し、Python CPU との数値一致も未達です。検出は公開版に接続していません。

[DET-06](docs/verification/2026-12-31-det06.md) では、同じ場面に正例と負例を入れ替えて配置しました。PyTorch で学習画像の正解 32 個をすべて拾いましたが、誤検出は 80 件（上限 8 件）でした。ここで停止し、ブラウザ学習、未使用画像の評価、学習済み ONNX の書き出しには進んでいません。

[DET-07](docs/verification/2026-12-31-det07.md) では、正解と重なりの少ない高得点の未割当候補を学習時に重くしました。学習画像で正解 32 個をすべて拾い、誤検出は 56 件に減りましたが、上限 8 件を超えました。似た図形だけの 6 枚すべてで誤検出が残り、ブラウザ学習や未使用画像の評価に進まず終了しました。

[DET-08 の資料比較](docs/verification/2026-12-31-det08.md)では YOLOX-Nano 1 件を調べました。公式重みと追加学習後のモデルの商用再配布条件は未確認です。移行と権利者への照会は保留しています。

[DET-09](docs/verification/2026-12-31-det09-plan.md) は、D-FINE Nano の位置推定と分類に加え、両方が使う特徴を変換する最終 FFN と直後の LayerNorm を学習させる案です。似た図形の誤検出を減らせるかを調べる計画で、実装・実験は行っていません。

DET-05〜07 の実験はすべて終了しています。別環境では Python 3.12 の標準ライブラリだけで、事前登録・集計・判定の対応を確認できます。推論や学習は実行しません。

```bash
python3 -m unittest discover -s tests -p 'det05_record_test.py'
python3 -m unittest discover -s tests -p 'det06_record_test.py'
python3 -m unittest discover -s tests -p 'det07_record_test.py'
```

### 開発用の矩形編集と受け渡し試験

Node.js 24 で `npm ci --ignore-scripts` と `npm run prepare:deps` を済ませた後、次を実行します。モデルの準備は不要です。

```bash
npm test -- tests/annotations.test.ts tests/annotation-editor.test.ts tests/custom-detector-contract.test.ts tests/detection-handoff.test.ts tests/annotation-backup.test.ts
node tests/annotations-preview.ts
```

最初のコマンドは [DET-01 の受け渡し](tests/detection-handoff.test.ts) を含む単体試験です。生成した 4×2 画素の画像と模擬出力を使い、確認済みの枠が学習用の正解になること、「対象なし」と「未確認」が区別されること、編集や中断の前の応答が破棄されることを確かめます。この開発画面から実モデルの学習・検出はできません。

次のコマンドで表示されたローカル URL を開きます。**この開発画面に自動保存はありません。** タブを閉じたり再読み込みしたりする前に、注釈 JSON と元画像を手元に残してください。

1. 「生成サンプルを試す」を押し、「クラスを作成」から「みかん」を追加します。「囲むクラス」を確認し、最初の画像の 2 個を 1 個ずつドラッグか対角 2 点のタップで囲みます。
2. 「この画像の枠」で番号を選ぶと、重なった枠も個別に直せます。四隅を動かして大きさを調整し、「対象ありで確認」を押します。確認後に枠やクラスの割り当てを直すと、その画像は未確認に戻ります。「元に戻す」で枠を戻した場合も、もう一度確認してください。
3. 画像上部の前後ボタンや画像一覧にフォーカスがあれば、← / → キーで移動できます。ここでは 2 枚目を未確認のまま残し、3 枚目で「対象なしで確認」を押します。「未確認 1枚」と、次の未確認画像が 2 枚目であることを確認します。
4. 画面上部の「注釈を保存」（狭い画面では「保存」）で `open-vision-annotations.json` をダウンロードします。クラス名と順序、各 ID、枠、確認状態、画像の照合情報が入ります。画像本体・ファイル名・操作履歴・重みは入りません。
5. 別のブラウザ環境で同じ画面を開き、「注釈を復元」（狭い画面では「復元」）で JSON を選びます。手元の画像を使った場合は元ファイルも選び直します。名前や選択順は変わっても構いません。生成サンプルは再生成したファイルが完全に一致したときだけ自動で照合されます。
6. 枚数と枠数を確認し、「置き換えて復元」を押します。復元後は履歴が空になります。確認前にキャンセルした場合や照合に失敗した場合は今の作業が残ります。
7. 画面上部の「学習入力を確認」を押します。**1 枚目が 2 枠、3 枚目が 0 枠（対象なし）** と表示されます。未確認の 2 枚目は一覧に出ません。枠の中心と大きさは画像の幅・高さに対する割合です。
8. 「閉じる」を押し、1 枚目の枠を「選択・移動」で動かします。「学習入力を確認」を開き直すと、3 枚目だけが残ります。1 枚目で再び「対象ありで確認」を押すと、新しい位置の枠が学習入力に反映されます。訂正を残すには注釈をもう一度保存してください。

「学習入力を確認」は 1〜2 クラスに対応し、[模擬出力を使って正解を作る処理](tests/fixtures/annotation-targets.tsx)を通します。学習や検出は行いません。3 クラス以上でも編集と手動保存は続けられます。再圧縮した画像や同じ内容の重複は使えません。[形式と上限](docs/ARCHITECTURE.md#注釈-json-の手動保存と復元) を参照してください。分類用の自動保存とプロジェクト ZIP には接続していません。

ビルドと Chromium の準備後に `npm run test:browser -- tests/annotations.browser.spec.ts` を実行すると、[編集・保存・復元から学習入力までの結合試験](tests/annotations.browser.spec.ts) も走ります。分類の公開モデルを準備して再ビルドした環境では、次のコマンドで両画面の操作と保存をまとめて確認できます。

```bash
npm run test:browser -- tests/annotations.browser.spec.ts tests/workspace.browser.spec.ts
```

### 開発用 D-FINE 検証

検出の追加依存は分類と別の環境に入れます。準備処理は公開重みだけを扱い、各 revision・hash・形状・ライセンスを検査します。

```bash
python3.12 -m venv artifacts/p1b/.venv-detector
artifacts/p1b/.venv-detector/bin/python -m pip install -r scripts/requirements-detector.txt
artifacts/p1b/.venv-detector/bin/python scripts/prepare_detector.py
```

最後のコマンドは現在、**中間特徴量の不一致で終了コード1**になります。許容差は変更していません。全3入力・6出力の失敗レポートと調査用成果物を `artifacts/p1b/detector-assets/unqualified/` に残し、合格したモデルの出力先には公開しません。ダウンロード・hash・構造の失敗を、この既知の数値差として扱わないようにしています。

この失敗と独立に、同一特徴量を与えた最終ヘッドの forward・損失・全パラメータ勾配・SGD と、ブラウザで生成した完全モデルを検証できます。

```bash
artifacts/p1b/.venv-detector/bin/python scripts/generate_detector_training_reference.py --pretrained --cache-dir artifacts/p1b/detector-assets/source --output artifacts/p1b/training/pretrained-reference.json
node scripts/verify_detector_training.mjs --reference artifacts/p1b/training/pretrained-reference.json --report artifacts/p1b/training/pretrained-js-verification.json
npm run build
npm run test:browser
.venv/bin/python scripts/verify_detector.py --model artifacts/p1b/browser/model.onnx --report artifacts/p1b/browser/report.json --output artifacts/p1b/browser/python-verification.json
```

ブラウザ試験は調査用モデルをテスト専用のローカル URL で読むため、`public/` や `dist/` に D-FINE をコピーする必要はありません。部品検証の成功、検出の `detectorQualification: FAIL`、製品全体の未完了をレポートと ZIP に残します。80 COCO クラスを維持した最終段だけの学習で、独自クラス・元レシピ全体・実用精度の成立を意味しません。

`dist/` は静的配信できます。GitHub Pages 用 CI・公開 workflow と Cloudflare 用の設定は [DEPLOYMENT](docs/DEPLOYMENT.md) を参照してください。Pages の初回設定と実際の公開確認は別工程です。公開確認前の URL はプレビューとして案内しません。

### 分類の基盤 ONNX は実測版と同じか（開発者用）

Node.js 24 と `npm ci --ignore-scripts` があれば、[PR #7](https://github.com/ttomohisa/open-vision-builder/pull/7) の固定値と GitHub Pages の実ファイルを照合できます。写真・Python・ブラウザは不要です。

```bash
node scripts/check_classifier_provenance.ts --target pages
```

上記のモデル準備・ビルド後は `--target both` で `public/`、`dist/`、Pages を同時に確認できます。引数なしはローカルだけを読みます。保存した CI ビルドも `--build-dir <展開先>` で指定できます。

JSON の `status` と終了コードは、一致 `match`（0）、実測版と相違 `different`（1）、整合性エラー `inconsistent` または証拠不足 `unavailable`（2）です。2026-12-29 の Pages は **different** でした。[実ファイルのハッシュ、2版の比較と再確認手順](docs/verification/2026-12-29-classifier-model-provenance.md) を参照してください。

### 分類の実画像品質・同条件 PyTorch 比較（開発者用）

[固定した設計](docs/superpowers/specs/2026-10-25-classification-real-images-design.md)と[実行計画](docs/superpowers/plans/2026-10-25-classification-real-images.md)を [PR #7](https://github.com/ttomohisa/open-vision-builder/pull/7)、commit `261fcc70c4d795963349bb1f15d1fd816e4fe1f7` で公開後、一回の科学的比較を完了しました。[結果と元 controller の失敗](docs/verification/2026-10-25-classification-real-images.md)を分けて記録しています。[出典・利用条件・選択規則](docs/verification/2026-10-25-classification-data.md)を固定した5クラス60枚から、30枚を学習、20枚を評価に使い、調整用の10枚は使用していません。最新コミットの CI 判定は PR に記録します。

**`comparison.json` は数値・品質条件とも PASS、元 `status.json` は ERROR です。** 比較保存後の通信検査で、アプリが任意に読む同一 origin の `GET /open-vision-builder/build-info.json` 一件を未許可と判定しました。このメタデータは CI が追加する一方、通常のローカル build にはありません。harness の扱いを修正し、実際のローカル404応答を通す推論しない事前確認で RED→GREEN を確認しました。controller 全体が正常終了したとは表記せず、元エラーを保持しています。修正のために学習・モデル推論は再実行していません。

上記の依存関係・公開モデル・Chromium を準備した開発環境で、データ再現と推論しない事前確認を実行します。

```bash
.venv/bin/python scripts/prepare_classification_data.py
npm run build
node scripts/run_classification_real.mjs --check
```

`--check` は実測に使った固定 artifact・入力 bytes・bundle・App/helper の起動を確認し、画像のモデル推論や学習は行いません。通常実行と同じ ONNX hash に厳密に一致する必要があります。

[初回 CI](https://github.com/ttomohisa/open-vision-builder/actions/runs/40151378784) では、再生成 ONNX が過去記録の `28857aef…` となり、実測当時に配信されていた `eb823aa2…` に固定した strict `--check` が失敗しました。データ60枚の再現とモデルの既存生成 fixture 比較は成功していますが、異なる bytes の原因は未確定です。実験の plan/hash/許容差は変更しません。

CI は別の非測定モード `--check-app` を使います。CI が生成した artifact 自身の manifest/hash、同じ checkpoint/revision、dist との一致を検査し、実際の App/helper を起動するだけで、画像のモデル推論・学習を行いません。

```bash
node scripts/run_classification_real.mjs --check-app
```

出力には実際の `sourceModelSha256`、固定した `measurementModelSha256` と一致判定 `measurementModelMatches` を含みます。実測 artifact と異なる場合は `measurementModelMatches=false` を表示します。この起動確認は元の科学的比較の再現や数値合格を示しません。最新コミットの CI 判定は PR を参照してください。実験を検証する strict `--check` の代わりとして扱いません。

次は既に一回実行した比較のコマンドです。通常の確認や controller 修正の検証では再実行しません。

```bash
node scripts/run_classification_real.mjs
```

既定の40 full-batch SGD updates、learning rate 0.01 をブラウザと独立 PyTorch で比較し、完全 ONNX を別 browser context と Python で読み直しました。10分の上限内で測定を終え、既存の `artifacts/p1e/run/` と controller の失敗を保持しています。画像・設定・判定条件の変更や自動再試行はしません。対象は canonical PNG、Small の固定 backbone と分類ヘッド、WASM の限定比較です。一般の JPEG decode、WebGPU、検出、製品リリースの認定は含めません。次は分類のローカル保存・復元、資源量、中断・再開を進めます。

### 検出の公開実画像での限定した学習影響比較（開発者用）

[公開 COCO 画像・注釈・分割](docs/verification/2026-10-25-impact-data.md)を固定し、[SGD の比較](docs/verification/2026-10-25-own-prefix-impact.md)と [AdamW の限定比較](docs/verification/2026-12-29-dfine-head-adamw.md)を各1回実施しました。検出用モデルを準備した後、以下で入力と Chromium 内のモジュール読込を確認できます。どちらの `--check` も推論・学習を行いません。

```bash
artifacts/p1b/.venv-detector/bin/python scripts/prepare_detector_impact_data.py
node scripts/run_detector_impact.mjs --check
node scripts/run_detector_impact.mjs --adamw --check
```

両計画とも上限の1回を使用済みで、AdamW の測定は PyTorch の学習改善条件で停止しました。引数なしは [#6 の計画](docs/superpowers/plans/2026-10-25-dfine-own-prefix-impact.md)（`artifacts/p1d/run/`）、`--adamw --run` は [PyTorch の改善を先に判定する計画](docs/verification/2026-12-29-dfine-head-adamw-plan.md)（`artifacts/p1f/head-adamw/`）の本測定を開始するので、通常の検証では使いません。各15分以内で、既存の結果は上書きしません。構造・ハッシュ・実行エラーは非0終了します。数値条件の未達は各出力先の `status.json` の `passed` と `decision` に残ります。調査用ファイルは Pages に含めず、G1 の不合格を維持します。

## 製品として守る方針

- Cloudflare の静的ホスティング、運営側の API・DB・学習サーバーなし。
- 画像分類と、位置推定まで事前学習済みの物体検出モデルの追加学習。
- **初期版から、固定した重みと学習した重みを含む完全な ONNX 出力。**
- 商用利用・再配布条件を確認した正確なモデル配布物を使用する。
- モデルと利用開始用キットを提供し、生成モデルのホスティングはユーザーが行う。

分類の品質優先候補は MobileNetV4 Conv Medium、検出は D-FINE COCO Small、軽量検証候補は Conv Small / D-FINE Nano です。現在の分類ヘッド学習の成立を、D-FINE の学習成立として扱いません。

## 開発時に参照する文書

開発は 1 件ずつ進めます。交代したら [AGENTS.md](AGENTS.md) を読み、[開いている PR](https://github.com/ttomohisa/open-vision-builder/pulls) を確認します。進行中の作業は PR 冒頭から再開します。該当する PR がなければ main の [次の作業](docs/STATUS.md#次の作業) を選びます。

**交代する前に、今の会話で伝えること**

> ここで作業を区切り、AGENTS.md に従って引き継ぎを残してください。保存した PR の URL、リモート HEAD、残件、再開時の最初の操作を教えてください。

**新しい会話に渡す指示文**

> https://github.com/ttomohisa/open-vision-builder の開発を引き継いでください。最新の main の AGENTS.md に従い、引き継ぎ可能な PR があればその続き、進行中の PR がなければ docs/STATUS.md 冒頭の 1 件だけを docs/ROADMAP.md の合格条件まで進めてください。検証・記録・PR 提出まで行い、残件と再開手順を PR に残してください。判断待ちの作業は理由を報告し、マージと公開は行いません。

| 文書 | 役割 |
| --- | --- |
| [PRODUCT](docs/PRODUCT.md) | 合意済みの必須要件 |
| [ARCHITECTURE](docs/ARCHITECTURE.md) | データ、学習、保存、ONNX、配信の境界 |
| [MODELS](docs/MODELS.md) | 固定したモデルと採用候補、出典、利用条件 |
| [VERIFICATION](docs/VERIFICATION.md) | 全体の合格条件と現在の部分結果 |
| [ROADMAP](docs/ROADMAP.md) | 作業順序・合格条件・次に進む前の判断 |
| [STATUS](docs/STATUS.md) | main に入った機能・残る課題・次の 1 件 |
| [設計判断](docs/decisions/README.md) | 選択の理由と変更履歴 |

専用ブランチから PR を提出し、マージはリポジトリ所有者が行います。

## ライセンス

アプリ本体のライセンスは未選定です。公開リポジトリであることを、特定の利用許諾が付与済みであるという意味には扱いません。今回固定した MobileNetV4 Small のモデルカードと実装は Apache-2.0 で、配信モデルと生成キットに LICENSE・NOTICE・モデルカードを同梱します。アプリ依存物の表示は静的配布物の `runtime/THIRD_PARTY_LICENSES.txt` に集約し、画面下部から参照できます。[依存物の出典と更新方法](third_party/README.md)も記録しています。詳細な出典と変更履歴は [MODELS](docs/MODELS.md) と [モデル準備の記録](docs/verification/2026-10-24-model-preparation.md)を参照してください。
