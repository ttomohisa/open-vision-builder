# アーキテクチャ

更新日: 2026-10-24 JST

状態: 製品全体の設計方針と、P1a 分類・P1b 検出の限定ヘッド検証の境界を記載する。検出の中間特徴量ゲートは FAIL で、製品画面へは接続していない。[STATUS](STATUS.md) と [検出の部分結果](verification/2026-10-24-dfine-foundation.md)を参照する。

## 1. 責務とデータの境界

Cloudflare の静的ホスティングからアプリを配信し、運営者の API・データベースを設けない。ユーザーの画像、ラベル、学習用分割、optimizer 状態、学習済み重みはブラウザー内で扱う。学習と ONNX 書き出しはユーザーのブラウザーで完結させる。

| 実行場所 | 責務 |
| --- | --- |
| Cloudflare の静的配信 | HTML、JavaScript、WASM、公開モデルパッケージの配信 |
| ユーザーのブラウザー | 画像取り込み、注釈、前処理、学習、評価、保存、ONNX 生成・検証 |
| 開発者の Python / CI | 公開チェックポイントの事前準備、参照出力の生成、ブラウザー出力の回帰検証 |
| ユーザー自身の配備先 | 書き出した ONNX を利用する Python、API、CPU edge、個別に認定するアクセラレーター |

API 配備用のキットを提供する場合、そのサーバー、認証、計算資源はユーザーが管理する。運営者側への画像・ラベル・学習結果のアップロード機能は設けない。

## 2. フロントエンドと実行基盤の候補

- フロントエンドは Vite + React + TypeScript を導入済み。正確な依存は package-lock.json に固定する。
- 初期の学習対象環境はデスクトップの Chrome / Edge と WebGPU を候補とする。対応バージョン、GPU、メモリー要件は技術検証で決める。
- メインスレッドは操作と描画を担当し、画像処理・学習・推論・ONNX 生成は専用 Worker で行う。job ID と Worker の破棄で中断後の応答を無効化し、入力変更で古い出力を破棄する。
- 学習エンジンは未選定。最初の技術検証候補は jax-js。TensorFlow.js を採用する場合は、対応する detector の学習可能な演算、損失、optimizer、重み変換を明示的に実装・検証する。
- P1a の分類は ONNX Runtime Web の単一スレッド WASM で固定特徴を抽出し、jax-js の自動微分と SGD で新しい分類ヘッドを更新する。完全 ONNX の独立推論にも ORT Web を使う。WebGPU は未認定で、成功実績を WASM から推定しない。

P1a の画像入口は PNG / WebP に ImageDecoder の native pixel copy、opaque JPEG と不透明なYUV画像に createImageBitmap + Canvas を使用し、ICC変換なし・EXIF適用を揃える。固定画像のブラウザ/Python回帰を持つが、未検証codecの全pixel一致を保証しない。

P1a は全画像を224×224へ half-pixel bilinear で伸縮し、ImageNet mean/std、FP32 NCHW を使う。元モデルの bicubic / center crop と異なる recipe で、上流ベンチマークを引き継ぐとはしない。1280次元の特徴を固定し、学習する W `[1280,C]` と b `[C]` を元の分類ヘッドと置換する。[ADR 0002](decisions/0002-classification-spike.md)

分類の1枚判定では、最初の選択時に学習結果の完全な `result.model` を構造化複製して専用 Worker に渡す。元のバッファとモデル ZIP は画面側に残す。Worker は学習時と同じ `decodeImage` / `preprocessRgba` と単一スレッドの ORT Web を使い、同じモデルへの推論を直列に実行する。結果欄では正規化済みラベル順で logits に softmax を適用し、同点なら先頭のクラスを選ぶ。

試した画像とスコアは結果欄のみで保持し、プロジェクトの画像、分割、評価指標、保存データに加えない。選択 ID で古い応答を無視し、画像を差し替えるとプレビュー URL を解放する。判定の中止・クリアや学習結果の破棄時に、待機中の Worker はセッションを解放して終了する。処理中の Worker は WASM の取得や推論の完了を待たずに画面側から終了させる。評価欄は `summary.predictions` の画像 ID で既存の評価用プレビューを参照する。集計の分母は絞り込み前の正解クラス別評価枚数とする。

混同行列はラベル順に全評価画像を `[actual][predicted]` へ1枚ずつ集計する。同じ行の対角要素を正解数、行の合計を評価枚数として使う。全件・誤分類・セルのいずれかを選ぶと、元の順序と画像 ID を保ったまま表示対象だけを変える。選択と拡大状態は学習結果ごとに初期化し、保存やモデル出力には含めない。

P1b の開発用検証は D-FINE Nano の640×640、RGB/255、既存80クラスを使う。ORT Web の固定 prefix から最終 hidden/bbox 入力・前段 corner residual・reference boxes を得て、jax-js で最終 pretrained bbox MLP / class projection を更新する。前段と LQE は固定、損失は最終段 VFL + 5 L1 + 2 GIoU、Hungarian matching と IoU/VFL の教師重みは微分しない。元レシピの補助損失・denoising・FGL/DDF・全層 matching 統合を含む完全 fine-tuning とは別の範囲である。

検出 exporter は、checksummed source ONNX と実テンソルで検証した対応表から8テンソルだけを置換し、全固定グラフと重みを単一 FP32 ONNX に残す。新しい ORT Web session と Python CPU が同じ公開入力を計算する。中間特徴の元実装比較が失敗するため、準備コマンドは非0終了と診断用成果物を残す。調査用モデルを `public/` / `dist/` に配置せず、テスト専用 route だけでブラウザへ渡す。G1 FAIL は部品検証・生成 kit のレポートへ引き継ぐ。[ADR 0003](decisions/0003-dfine-foundation.md)

WebGPU は安全なコンテキストを必要とし、Worker 内でも adapter / device の取得を確認する。API の存在だけで対応済みとは判定しない。[WorkerNavigator.gpu](https://developer.mozilla.org/en-US/docs/Web/API/WorkerNavigator/gpu)

通常の Worker、WebGPU、WASM のマルチスレッドは別々に判定する。ONNX Runtime Web の WASM マルチスレッドは cross-origin isolation を必要とする。WebGPU 用 Worker は WASM proxy worker と分けて設計する。[ONNX Runtime の設定](https://onnxruntime.ai/docs/tutorials/web/env-flags-and-session-options.html)

### 分類と枠編集の画像操作

[共通のヘッダーと画像移動](../src/workspace/Workspace.tsx) は表示、現在の番号、前後の移動とキー操作を担当する。[分類の拡大表示](../src/workspace/ImageRows.tsx) は閉じたときに拡大元へフォーカスを戻し、最後に見た画像の ID を一覧の目印に使う。この ID は画面内だけで保持する。分類は引き続き自動保存とプロジェクト ZIP を使い、開発用の枠編集は注釈 JSON の手動保存を使う。

枠編集で左右キーが画像を切り替えるのは、前後ボタンと画像一覧の操作中に限る。テキスト編集、クラス選択、拡大中のスクロールを妨げない。画像の確認と移動は別の操作とする。「次の未確認へ」は現在の画像より後を探し、なければ先頭に戻る。未確認がなくなるとボタンを隠す。移動しても選んだ描画クラスは保ち、画像固有の枠選択と表示倍率をリセットする。

### 独自クラスの矩形入力

[RectangleEditor](../src/annotations/RectangleEditor.tsx) は、親から受け取った `Project` を編集し、変更後の値を `onChange` に渡す。画像・クラス・枠にはそれぞれ ID を発行する。同名でも内容が異なる画像は別々に扱う。同じ内容の画像は復元時に区別できないので追加・置換時から重複を拒否する。画像は追加分をすべて検証してから反映し、置換は検証と確認の後でその 1 枚に新しい ID を発行する。開発画面の作業はタブのメモリに置き、利用者が保存を選んだときだけ注釈 JSON を書き出す。外部送信は行わず、分類の自動保存、ZIP v1、製品画面、学習器には接続しない。

[画像ごとの編集状態](../src/annotations/editor.ts) は次の規則で管理する。

- `unreviewed` は未確認。枠の追加・移動・変形・割り当て変更・削除・取り消し・やり直しでその画像を未確認に戻す。最後の枠を削除しても負例にはならない。
- `complete` は 1 枠以上で「対象ありで確認」を押した画像、`empty` は 0 枠で「対象なしで確認」を押した画像。履歴は枠の集合だけを持ち、過去の確認を復活させない。
- クラス名は前後の空白を除き NFC で正規化してから重複を調べる。改名ではクラス ID と順序を維持する。対象クラスの追加は負例を含む確認済み画像をすべて再確認の対象にする。
- クラス削除では該当する枠を取り除き、枠が減った画像を未確認に戻す。削除したクラスが取り消しややり直しで復活しないよう、関連する画像の枠履歴も消す。最後のクラスを消すと確認済みの負例も未確認に戻す。変更前に影響を表示し、キャンセル時は適用しない。

[描画面](../src/annotations/ImageStage.tsx) は向き補正後の画像全体を基準とする。枠は `{ id, classId, x0, y0, x1, y1 }`。左上を原点として右下までを各軸 0〜1 で表し、幅と高さは正とする。操作位置から余白を除くため、倍率とスクロールを反映した画像の表示矩形を使う。余白からは描き始めず、画像外までドラッグしたときは端に収める。

検出側には [createTargetEncoder](../src/annotations/rectangles.ts) で [DetectionTargets](../src/ml/detection/matching.ts) を渡せる。クラス構成を確定した時点で ID 順のコピーを固定し、同じ変換器を各画像に使う。

```ts
const encoder = createTargetEncoder(project.classes.map(c => c.id), queries);
const targets = encoder.toDetectionTargets(image);
```

`labels` は固定順の 0 始まりの `Int32Array`。`boxes` は枠ごとに `(x0+x1)/2, (y0+y1)/2, x1-x0, y1-y0` を並べた正規化済み `Float32Array`。未確認、確認と枠数の矛盾、未知クラス、ID 重複、不正な座標や面積、クエリ数超過は例外とし、枠を間引かない。クエリ数は 1〜300（省略時 300）。両配列が空になるのは明示した `empty` だけ。画像全体を伸縮する前提で、切り抜きや余白を含む前処理には別途変換が必要になる。

### 独自クラスの学習入力（DET-01）

[`createDetectionHandoff`](../src/annotations/detection-job.ts) は編集画面から独立して 1 回分の入力と応答を管理する。開発用の試験ではモデル出力を模擬する。画像の復号や学習の実行、保存は行わない。

1. `start(project)` は前回分を無効にし、1〜2 クラスの `{ id, name }` をプロジェクト順に写す。画像 ID の重複や空白を拒否し、`unreviewed` は枠の有無にかかわらず取り除く。確認済み画像が 0 枚のときや変換に失敗したときは開始しない。
2. 返すのは `jobId`、`classes` と各画像の `{ imageId, file }`。同じ時点の枠、確認状態、変換時の ID 順、正解配列は内部に保持する。応答順やファイル名は照合に使わない。
3. `receive(current, reply)` には応答時点の最新の `Project` と、`jobId`・`imageId`・出力列順の `classIds`・生の `outputs` を渡す。エディターは枠や画像、確認状態の変更時に必ず `images` 配列を作り直す。この参照を版として使い、取り消して同じ枠を確認し直した場合も以前の応答を捨てる。対象画像のファイル、確認状態、枠の値、クラス ID 順も照合する。改名だけなら列順を保ち、受信時の名前を返す。
4. 中断時は `cancel()` を呼ぶ。古いジョブへの応答は `null` になり、新しいジョブに影響しない。現在のジョブの未知の画像 ID や不正な入力は例外になる。成功した応答は画像ごとに 1 回だけ採用し、全件の受信後にジョブを解放する。

[`receiveCustomTargets`](../src/ml/detection/custom-targets.ts) は ID 順と確認状態を再検査し、301 枠以上を割当前に拒否する。出力は FP32 の `logits [1,300,K]` と `boxes [1,300,4]` の 2 つに限る。[損失用の正解作成](../src/ml/detection/loss-targets.ts) と [割当](../src/ml/detection/matching.ts) で配列長、有限値、ラベル範囲、枠の寸法を確認する。`empty` でも全候補に負例の重みが付く。既存の 80 クラス用の経路は別に保つ。

### 復元した枠の学習入力を確認する（DET-04）

[開発画面](../tests/fixtures/annotation-targets.tsx) は「学習入力を確認」を開くたび、編集や復元の結果である現在の `Project` を `start` に渡す。返った画像ごとに `receive` まで通し、損失計算用の `matchedBoxes` と `targetScores` から枠の座標とクラスを表示する。照合には全候補の枠を画像全体、logits を 0 とした模擬出力を使う。すべての正解枠と重なるため、割り当てた候補で正の値を持つ列からクラスが分かる。

結果は閉じると破棄する。未確認に戻った画像は次の照合から外れる。正解作成は[自動微分を使う損失計算](../src/ml/detection/loss.ts) から分離しており、この操作で重みを読み込んだり更新したりしない。開発画面を製品ビルドや分類の保存先には接続しない。

### 1 種類の検出器を照合した経路（DET-05）

[単回実験](verification/2026-12-31-det05.md) は生成入力専用で、枠編集画面・製品ビルド・保存先から独立している。[準備処理](../scripts/det05_assets.py) は同じ COCO 重みから、最終分類だけを 1 列にした完全モデルと更新対象を含まない固定前段を作った。レシピ `dfine-nano-custom-k1-v1` は既存 80 列用と区別する。

[ブラウザ側](../tests/fixtures/det05-browser.ts) では ORT Web が前段を計算し、既存の割当・損失・jax-js の勾配を使って分類と位置に別々の学習率を適用した。[書き出し](../src/ml/detection/export.ts) は 8 本の名前・形状と別名、クラス ID 順を検査し、全重みを 1 ファイルに収める。[照合処理](../scripts/det05_compare.py) はブラウザを終了してから別 Chromium と Python CPU で同じモデルを読む。いずれも開発用で、製品に Python 呼び出しや学習用の API は追加しない。

### 学習画像から順に判定する経路（DET-06）

[実行管理](../scripts/run_det06.py)は生成画像の学習用 32 枚と未使用評価用 16 枚を分け、[段階ごとの判定](../scripts/det06_trial.py)で次に使えるデータと処理を制限する。正解枠と誤検出集計専用の負例領域を別に管理する。[ブラウザ用の静的配信](../scripts/det06_browser.mjs)は開発環境の loopback に限定し、両経路の学習条件を満たすまで評価画像を配信しない。

[実際の検証](verification/2026-12-31-det06.md)は PyTorch の学習画像で停止した。ブラウザは事前のモジュール読み込み・教師の形式検査まで。未使用画像の推論、ブラウザでの学習・書き出しは行っていない。製品画面・配信用ビルドからは呼び出さない。

### 未割当候補の分類重みを変える検証経路（DET-07）

[ブラウザの検証コード](../tests/fixtures/det07-browser.ts) から [最終ヘッド](../src/ml/detection/head.ts) に DET-07 を明示した場合だけ、割当後・自動微分前に[重みを補正する](../src/ml/detection/det07.ts)。[PyTorch](../scripts/det07_loss.py) も独立に割り当て、微分の外で補正する。各自の出力、正解枠と確認状態を使い、類似図形の領域注釈や他の画像の割当は参照しない。既定の教師・損失・推論グラフは維持する。

[実行管理](../scripts/run_det07.py) は登録表と Draft の予約・消費記録を照合し、[段階判定](../scripts/det07_trial.py)と専用ディレクトリで再開を防ぐ。[実際の検証](verification/2026-12-31-det07.md) は PyTorch の学習画像で終了した。ブラウザの本試行、未使用画像の推論、持ち出し・キット照合は未実施。製品画面や配信用の経路には接続していない。

### 既存の検出経路と DET-08 の境界

[YOLOX-Nano の資料比較](verification/2026-12-31-det08.md#ブラウザでの学習)では、枠の編集・確認状態・クラス ID 順は共用候補とした。300 候補を前提にした受信・割当・損失・書き出しはそのまま使えない。別方式への移行と照会は保留し、上記の実装、保存形式、製品の通信や配信に変更はない。

### 最終 FFN の手前で分ける案（DET-09、未実装）

[計画上の境界](verification/2026-12-31-det09-plan.md#固定前段と学習部分の境界)は最終 decoder の gateway 出力。ORT Web の固定前段からその値、直前段の hidden、前 2 段の辺の分布の累積値、初期参照枠の 4 本を受け取る。ブラウザ内の jax-js で FFN・残差加算・clamp・LayerNorm を再計算し、結果を分類と位置の両方に渡す。従来の `classInput` と `bboxInput` は更新ごとに変わるため固定できない。

位置・分類と FFN・LayerNorm の 14 本に勾配を通し、固定 LQE の補正を含める。書き出しは [14 本の対応表](verification/2026-12-31-det09-plan.md#数値一致と完全-onnx)を使って、ブラウザ内で画像入力から推論できる単一の完全 ONNX を生成する案。既存の 8 本用の経路や通信・配信に変更はない。

## 3. ローカル保存・バックアップ・再開

### 注釈 JSON の手動保存と復元

[開発画面](../tests/fixtures/annotation-files.tsx) の「注釈を保存」は、押した時点の編集内容から[許可した項目だけ](../src/annotations/backup.ts)を `open-vision-annotations.json` に書き出す。画像本体、ファイル名、端末のパス、重み、取り消し・やり直しの履歴は含めない。クラス名や画像の照合情報は含むので、元画像とともに手元で管理する。

| 項目 | v1 の規則 |
| --- | --- |
| `kind`、`schemaVersion` | `open-vision-rectangle-annotations`、数値 `1`。未対応の版、項目の不足・追加を拒否する |
| `classes` | 順序付きの `{ id, name }` を最大 1,000 件。名前は前後空白を除いた NFC、1〜80 UTF-16 コード単位。制御文字と同名の重複を拒否する。学習入力の検証範囲は別途 DET-01 に従う |
| `images` | 表示順に `{ id, review, boxes, width, height, sha256 }` を最大 64 件。各画像の元ファイル全体の SHA-256 と向き補正後の幅・高さを記録する。画像だけ、クラスだけの途中作業も保存できる。両方空は不可 |
| `review`、`boxes` | [矩形入力の規則](#独自クラスの矩形入力) に従い、画像ごとに最大 300 枠。`{ id, classId, x0, y0, x1, y1 }` の順序と正規化座標を保持する。未確認の枠もクラス参照と座標を検査し、確認済みなら `createTargetEncoder` で確認状態との整合も調べる |
| `contentSha256` | この項目を除いたオブジェクトをキー順を保って `JSON.stringify` し、UTF-8 で表したバイト列の SHA-256。ハッシュはすべて小文字の 16 進 64 桁。破損を検知するための値で、作成者の真正性は保証しない |

ID は英数字（ASCII）・`_`・`-` の 1〜64 文字で、クラス・画像・枠の種類ごとにファイル全体で一意とする。注釈 JSON は UTF-8 で最大 8 MiB。元画像には[共通の検査](../src/project-images.ts)を使い、PNG・JPEG・WebP、各 20 MiB・1,600 万画素以下、合計 512 MiB から 80 KiB を引いた値以下とする。全件の容量を復号前に検査する。

復元時は JSON を検査し、ファイル名や選択順に依存せずハッシュで元画像を 1 対 1 に対応付ける。再生成したサンプルも同じ検査を通す。欠落、余分な画像、重複、内容や向き補正後の寸法の不一致があれば候補を破棄する。全件が一致し「置き換えて復元」が押されたときに一括で入れ替え、履歴・選択・倍率・入力途中の改名をリセットする。失敗・キャンセル時は現在の編集状態と履歴を保つ。

### 分類プロジェクトの保存と復元

分類の手動バックアップ（PR #9）は、元画像・ラベル・train/test 割当・学習設定を含むプロジェクト ZIP v1 を使う。復元前に中央目録のサイズ、manifest、各画像の SHA-256 とデコードを検証し、利用者の確認後に現在の作業を置き換える。サンプルの適用も、作業中は確認を受けてからクラス・画像を置き換え、学習結果を無効化する。

画像の追加と ZIP v1 の出力は `src/project-images.ts` で同じ容量判定を使う。既存画像と追加候補の合計が 512 MiB から目録 64 KiB と ZIP ヘッダー用 16 KiB を引いた値以下であることを、画像本体の読み込み前に確認する。全件のヘッダー、デコード、プレビューの準備が済んでから学習結果を無効化し、一括で反映する。失敗時は準備中のプレビューだけを解放する。従来の下書きの読み書きは画像合計 512 MiB まで、ZIP の読み込みは従来のアーカイブと展開後の上限を維持する。

評価画像のラベル訂正は、利用者が確定するまで結果欄の中でだけ扱う。確定時は画像 ID と評価用の区分を確認してその1枚の `label` だけを置き換え、古い学習結果を無効にする。画像の Blob、プレビュー URL、並び順、分割は維持する。自動保存とプロジェクト ZIP は既存の編集処理を使う。

分類の自動保存（PR #10）は、元画像 Blob を含む作業用レコードを IndexedDB の単一の `readwrite` トランザクションで更新する。復元時には画像の整合性とデコード結果を検証する。

- 同じタブでの書き込みは直列化する。先行する書き込みの確定または中断を待ってから、確定版と最新の編集内容を比較する。差がある場合だけ、最後の編集から 700 ms 以上経過した時点で保存する。A → B → A と戻した場合、B が確定すれば A を書き戻し、B が中断して A が残っていれば書き込まない。読み込みだけでも revision は増えない。
- 同じトランザクション内で revision を照合する。別タブで更新済みなら、待機中の編集を含めてこのタブの自動保存を止める。保存保護の `persist()` は明示操作でのみ要求し、結果と競合時の復旧手順を別々に表示する。
- 保存済みの表示はトランザクションの完了を示す。完了前の強制終了やサイトデータ消去からの復旧は保証しない。学習済み ONNX はモデル ZIP で持ち出す。プロジェクト ZIP と自動保存に学習済み重みや optimizer は含めない。

以下は将来の設計案を含む。OPFS、Cache API、学習途中のチェックポイントは未実装。

| 保存先 | 内容 |
| --- | --- |
| IndexedDB | PR #10では分類の元画像Blob・クラス名・train/test分割・学習設定（作業用1レコード）のみ。学習履歴・モデル manifestは未実装 |
| OPFS | 画像本体、サムネイル、重み、optimizer を含む checkpoint、大きな一時ファイル |
| Cache API | バージョンを固定したアプリ、ランタイム、ダウンロード済み公開モデル |
| プロジェクト書き出し | PR #9 の分類 ZIP v1 は画像・クラス対応・分割・設定を保存。注釈・checkpoint の保存は将来案 |

OPFS もブラウザーの容量制限を受け、サイトデータの消去で削除される。`estimate()` による容量表示、`persist()` の要求と結果表示、書き込み時の `QuotaExceededError` 処理を設計に含める。永続化要求の許可は保証されない。[OPFS](https://developer.mozilla.org/en-US/docs/Web/API/File_System_API/Origin_private_file_system)、[ストレージ方針](https://webkit.org/blog/14403/updates-to-storage-policy/)

checkpoint は一時ファイルの保存後に manifest を確定する方式を検証する。再開には重みだけでなく optimizer、step、乱数状態、分割・設定の識別情報が必要になる。再開時の再現性と中断耐性は検証対象であり、現時点では保証しない。

バックアップには schema version とファイルの checksum を持たせ、別ブラウザー・別端末への import を検証する。保存領域は origin に結び付くため、ドメイン移行にも export / import を用いる。[Storage Standard](https://storage.spec.whatwg.org/)

PWA / offline 対応を追加する場合は、アプリと必要モデルのキャッシュ完了を表示する。Service Worker に継続的な学習を委ねず、ページ終了・プロセス停止からの復旧を checkpoint で扱う。[offline と background 処理](https://developer.mozilla.org/en-US/docs/Web/Progressive_web_apps/Guides/Offline_and_background_operation)

## 4. ONNX を必須にするモデルパッケージ

v1 の必須出力は、完全な単一ファイルの FP32 ONNX 推論モデルとする。更新した重みと凍結した事前学習重みの両方を含め、元のチェックポイントやブラウザーキャッシュへの依存を残さない。optimizer を含む再学習用 checkpoint は推論 artifact と分ける。

### 開発者による事前準備

公開チェックポイントについて、モデル系列・バージョン・hash を固定する。Python / CI で参照モデル、参照入力・出力、ブラウザー学習実装、ONNX グラフ生成 recipe、全 parameter の変換表を整える。開発者による準備は、ユーザーごとの学習・変換を受け付けるサービスではない。

### ユーザーごとのブラウザー処理

1. 公開モデルと recipe を読み込み、ユーザーのクラス構成で学習モデルを構築する。
2. 分類モデルまたは detector 自体をブラウザーで追加学習し、最終状態を確定する。
3. recipe と最終状態から推論グラフ・initializer を生成し、ONNX をローカルで直列化する。
4. 出力したバイト列を新しい ONNX Runtime Web session で読み、学習モデルの推論結果と比較する。
5. 検証結果と deployment manifest を添えてダウンロードする。

これは対応モデルごとの exporter であり、任意のモデルを変換する汎用 converter は前提にしない。ONNX の protobuf schema と tensor の little-endian 表現に従う。[ONNX schema](https://github.com/onnx/onnx/blob/main/onnx/onnx.proto)

## 5. グラフと重みの変換規則

| 対象 | 必須規則 |
| --- | --- |
| parameter 対応 | 元の名前・shape・dtype、宛先 initializer、変換を記録。未対応、形状不一致、非有限値を検出して書き出しを停止する。 |
| convolution | 学習側が HWIO の標準畳み込みなら ONNX の OIHW へ変換する。NHWC / NCHW の activation 変換とは分け、grouped / depthwise も個別に検証する。 |
| BatchNorm | train / eval の状態と統計更新方針を明示する。最終の scale・bias・running mean・running variance・epsilon を推論へ反映する。 |
| fusion | Conv + BN を融合するなら fine-tune 後の値で再計算する。事前に融合した重みへ一部だけを上書きしない。 |
| クラス数変更 | head の initializer、内部 channel、reshape / split / slice 定数、型・shape、出力定義を recipe から再生成する。出力 shape の変更だけで済ませない。 |
| graph 最適化 | 対応表が追跡できる決定的な処理に限定し、変換前後の出力を比較する。 |

ONNX Conv の重みは `[out_channels, in_channels/group, kernel_height, kernel_width]`。D-FINE のクラス射影や denoising 用埋め込みなど、クラス数に依存する箇所はモデル固有の構築規則で追跡する。[ONNX Conv](https://onnx.ai/onnx/operators/onnx__Conv.html)、[D-FINE decoder](https://github.com/Peterande/D-FINE/blob/master/src/zoo/dfine/dfine_decoder.py)

BN 融合は eval 状態で `s = gamma / sqrt(variance + epsilon)`、`W' = s * W`、`b' = s * (b - mean) + beta` とする。明示的な BN node を保つ FP32 export も候補とする。[PyTorch の融合処理](https://docs.pytorch.org/tutorials/intermediate/torch_compile_conv_bn_fuser.html)

## 6. deployment manifest と互換性

| 項目 | 記録する契約 |
| --- | --- |
| 入力 | tensor 名、shape、dtype、batch、画像方向、RGB / BGR、channel layout |
| 前処理 | resize の補間、letterbox の丸め・padding 値、正規化、元画像座標への逆変換 |
| 出力 | tensor 名・layout、box 形式と座標系、class ID の順序、score の意味 |
| 後処理 | decode、confidence threshold、NMS の有無・場所・方式・IoU threshold、最大検出数 |
| 来歴 | 公開重み hash、recipe / 学習 engine の版、クラス定義、分割識別子、設定、評価結果 |
| 実行条件 | ONNX IR / opset、必要 operator / dtype、ランタイム版、検証済み環境、全ファイルの hash |

NMS の有無を含め、選んだモデルの生出力と後処理の契約を固定する。検出器すべてに同じ後処理を付け足さない。[D-FINE の公式 ONNX exporter](https://github.com/Peterande/D-FINE/blob/master/tools/deployment/export_onnx.py)

初期の互換性目標は ONNX Runtime Python の CPU 実行と、名前・構成を特定した CPU edge profile とする。IR / opset、shape、operator、dtype を対象 runtime で認定する。opset 番号だけを書き換えて互換化しない。[ONNX Runtime 互換性](https://onnxruntime.ai/docs/reference/compatibility.html)

NPU は個別 profile とし、static shape、operator 対応、コンパイル・calibration の条件を確認する。INT8 / FP16 は FP32 基準に対する精度・速度・メモリーの実測後に追加する。INT8 の高速化は保証しない。[QNN の条件](https://onnxruntime.ai/docs/execution-providers/QNN-ExecutionProvider.html)、[量子化の注意点](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)

## 7. 静的ホスティングと preview

Cloudflare Pages は 1 asset あたり 25 MiB を上限とする。公開モデルだけでなく WASM も確認する。ブラウザーが生成してユーザーへ直接ダウンロードする ONNX には、この配信 asset 制限を適用しない。[Pages の制限](https://developers.cloudflare.com/pages/platform/limits/)

静的 deployment kit の任意の派生成果物として、ONNX external data の `location` / `offset` / `length` で重みを別ファイルにする構成を検証する。必須の単一 FP32 ONNX をこの形式で置き換えない。各 tensor の全 byte 範囲を 1 shard に収め、全 shard を同梱する。1 tensor 自体が上限を超える場合、単純なファイル分割では解決しない。検証済みの graph 分割、別 precision / model、配信先変更を別途判断する。[ONNX external data](https://onnx.ai/onnx/repo-docs/ExternalData.html)

Cloudflare の `_headers` で COOP / COEP を設定する案を検証する。同一 origin の runtime / model 配信を基本とし、cross-origin resource の読み込み条件も確認する。[Pages headers](https://developers.cloudflare.com/pages/configuration/headers/)、[cross-origin isolation](https://developer.mozilla.org/en-US/docs/Web/API/Window/crossOriginIsolated)

GitHub Pages の基本 base path は `/open-vision-builder/`。asset、Worker、WASM、モデル URL と Service Worker scope をこの subpath に対応させる。PR ごとの subpath を使う場合は build 時の base も追加調整する。

信頼済みの同一リポジトリ PR を対象に、明示的な workflow で preview 用 subpath に公開する案を検証する。GitHub Pages の標準機能による自動 PR preview は前提にしない。workflow は実装済みで、初回の Pages 設定と公開の確認手順は [DEPLOYMENT](DEPLOYMENT.md) に記録する。公開の成否は Actions と対象コミットの build-info.json で確認する。[公式 deploy action](https://github.com/actions/deploy-pages)、[subpath preview の実装例](https://github.com/rossjrw/pr-preview-action)

GitHub Pages では custom header に依存せず、非隔離環境での実行経路を検証する。production と preview は origin を分け、preview はサンプルデータで確認する。パス名や IndexedDB 名の区別はセキュリティ境界にはならない。

## 8. 実装を進めるための検証境界

最初に「ブラウザー fine-tune → 完全な ONNX のローカル生成 → 新しい browser session → Python CPU」の一致を確認する。developer CI はブラウザー生成 fixture に `onnx.checker.check_model(..., full_check=True)` と実推論を実行する。ユーザーごとの export に Python や運営者の変換 endpoint を要求しない。[ONNX checker](https://onnx.ai/onnx/api/checker.html)

構造検証に加え、クラス数の境界、空の検出、各種画像比率、前後処理、学習後の parameter 反映、移動後の artifact 読み込みを確認する。判定基準と実施記録は [VERIFICATION.md](VERIFICATION.md) に集約する。分類の部分結果は [実測記録](verification/2026-10-24-browser-classification.md)、検出の部品成功と G1 FAIL は [基礎検証](verification/2026-10-24-dfine-foundation.md) にある。未実施・失敗を合格としない。
