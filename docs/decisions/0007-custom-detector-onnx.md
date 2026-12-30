# ADR 0007　独自クラスの検出に D-FINE Nano の位置推定を引き継ぐ

2026-12-30 UTC。比較元は [main `1095858`](https://github.com/ttomohisa/open-vision-builder/tree/1095858c50e6742538fd98a5252c2b37cf9e4aff)。**次の検証に使う設計案。製品採用は保留。** [ADR 0003](0003-dfine-foundation.md) の既存80クラスと独自クラスを別の経路として扱う。[ADR 0005](0005-bound-numerical-investigation.md) と [G1・G6 の不合格](../VERIFICATION.md)を維持する。

## 選ぶ経路

利用者が囲んだ対象を、別の画像から探し、個々の位置と種類を返す。まず1種類の複数物体と明示的な負例を扱い、その後に2種類を検証する。**候補を選ぶ80クラスの encoder は固定し、最後の decoder の分類層だけを K 出力に作り替える。** 新しい分類層と元の最終位置 MLP を一緒に更新する。K は 1 または 2 で、背景の列は加えない。

```text
images [1,3,640,640]
  → 固定の特徴抽出・encoder → 2,000 位置から 300 候補を選ぶ
  → 固定の decoder 0・1 と decoder 2 の特徴計算
  ├─ 最終位置 MLP（学習済みから更新）＋ 前段の分布 → boxes [1,300,4]
  │                                       └→ 固定 LQE の補正 [1,300,1]
  └─ 最終分類層（新設して更新）＋ 同じ候補の補正 → logits [1,300,K]
```

- この経路なら、画像から候補を作る位置と順位を、新しく初期化した分類層が学習開始時に変えてしまうことを避けられる。一方、COCO でスコアの低い独自対象には候補が届かない恐れがある。[検証計画](../verification/2026-12-30-custom-detector-plan.md)で、候補の重なりとスコア適用後の見逃しを別々に調べる。
- 80個の名前の置換や列の抜き出しでは、COCO にない意味と正解の対応を学習できない。全体の `num_labels` を一括変更すると、候補選択や共有先、学習専用 embedding にも影響する。候補選択から学習する案は、固定候補では不足すると分かった時に別途検討する。

## 何が確認済みか

| 取り込み済みの証拠 | 使える知見と限界 |
| --- | --- |
| [#4 最終ヘッド](../verification/2026-10-24-dfine-foundation.md) | 既存80クラスで同一特徴の対照と SGD 2 更新。位置・分類の8テンソルが変わり、生成入力 phase 0 の完全 ONNX を別セッションと Python CPU で照合。3入力の比較では `bboxInput`・`classInput`・`residualCorners` に不一致が残り、ブラウザでも phase 0 の `residualCorners` が条件外。G1 は FAIL |
| [#6 各実装の特徴で学習](../verification/2026-10-25-own-prefix-impact.md) | 公開10枚、12更新。損失改善はブラウザ 0.004070%、PyTorch 0.003928% で双方 1% 未達。学習前後の両経路の比較では 6012・6818 が条件外。完全 ONNX は別ブラウザ 10/10、Python CPU 8/10。後者は 6012・12667 が条件外で実画像 G6 は FAIL |
| [#16 画像 6012](../verification/2026-12-29-dfine-export-6012.md) | 当時の両方の生出力が揃わない。合成配列では並べ替えだけの場合と値も違う場合に同じ集計があり得た。元の原因は判定不能。query の並べ替えで合格にしない |
| [#21 AdamW](../verification/2026-12-29-dfine-head-adamw.md) | 既存80クラスの PyTorch で 0.759912% 改善、1% 未達で終了。ブラウザ学習・持ち出しの再照合は行っていない。実験の枠は使い切っている |

どれも独自クラスの実測ではない。以下はコード・設定の静的な照合と、次に実装する範囲を分けて記す。

## B から受け取る正解

1. プロジェクトの順序付き `[{id, name}]` をジョブ開始時に写す。ID は空白だけの値と重複を拒否する。例として `[z, a]` なら `z → 0`、`a → 1`。表示名の変更で列を移動しない。ID の追加・削除・置換・順序変更では古い教師、学習結果と書き出しを無効にして作り直す。名前だけ変えた場合も同じ ID 順で配布用の表示情報を再生成する。
2. [B #28](https://github.com/ttomohisa/open-vision-builder/pull/28) 側で、向き補正後の画像上の安定した枠 ID・`classId`・正規化 `x0,y0,x1,y1` を検査し、同じ ID 順で [`DetectionTargets`](../../src/ml/detection/matching.ts) に変換する。未知 ID や過剰な枠を捨てない。枠 ID は編集・追跡用で、ラベル番号にしない。
3. C 側は画像ごとに `labels: Int32Array[N]`（0〜K−1）と `boxes: Float32Array[4N]` を受ける。枠ごとに `[(x0+x1)/2, (y0+y1)/2, x1−x0, y1−y0]`。有限、正の幅・高さ、画像内、配列長を `validateDetectionTargets` で確認する。`complete` は 1〜300 枠、`empty` のみ両配列が空。`unreviewed` は渡さず、紛れたら拒否する。301 枠以上は割当前に拒否する。矩形の Hungarian 割当は最大でも300組しか返せない。
4. 配列から元の ID や確認状態を復元できない。呼出側が変換に使った `encoder.classIds` と画像の `review` を保持し、ID 列を学習ジョブのものと要素ごとに照合する。各画像の確認状態、入力、枠を同じ版から写し、編集後の古いジョブ応答を使わない。型自体を拡張せず、B の未マージコードに依存しない。

## 80 固定の箇所と可変の箇所

現行の [`prepare_detector.py`](../../scripts/prepare_detector.py) が固定する [Nano 設定](https://huggingface.co/ustc-community/dfine-nano-coco/blob/066438d3d8f0da137a37b38fdf3368fd4afceced/config.json) と [Transformers 実装](https://github.com/huggingface/transformers/blob/e7d351cebad5f6dcdd169b0c034fdee0a000e6a9/src/transformers/models/d_fine/modeling_d_fine.py) を参照した。設定・`modeling_d_fine.py`・`configuration_d_fine.py` の SHA-256 は `DOCUMENTS` と一致。今回、検出重みの取得・変換・実行はしていない。

| 現行の入口 | そのまま使えるものと、独自経路で分けるもの |
| --- | --- |
| `prepare_detector.py` の `load_source_model` | 3層、幅128、300候補、80ラベルの元モデルを厳密に読み込む。644テンソル、24別名の同一実体、元の K/V 射影の検査を維持する。置換はこの後 |
| 同 `export_wrapper`・`_build_assets`・`map_parameters` | 6出力の `OUTPUT_SHAPES`、`head.classes`、`labels`、`exportRecipe` は COCO 用。4特徴を取り出すフックは共通。K 別に `logits`、分類2テンソル、由来・出力宣言とレシピを生成する。元の重みと同じ値を要求する対応表に新設層を紛れ込ませない |
| [`generate_detector_training_reference.py`](../../scripts/generate_detector_training_reference.py) | `synthetic` は小型の2クラス、`pretrained` は `classes=80` で元の分類重みを複製。`generate` の複数枠は `[0,min(c−1,15)]` の固定例。`forward`・`loss_and_match` は `[300,K]` と教師で計算できる。独自の初期値と ID 順、別の生成画像を使う参照が必要 |
| [`head.ts`](../../src/ml/detection/head.ts) | `snapshot` は `classes=1..1000`、`queries=1..300` を許す。`forward` は分類幅可変、位置幅は `4×bins`。`computeDFineHeadGradients` を使い、画像順に重みを引き継ぐ。`trainDFineHead` の1呼出しは同じ1画像を反復する |
| [`matching.ts`](../../src/ml/detection/matching.ts)・[`loss.ts`](../../src/ml/detection/loss.ts) | `hungarianMatch`、`buildDFineLossTargets` の分類添字は `q*K+label`。`targetScores`・`vflWeights` は各 `300*K`。`validateMatchPrediction` の平坦な長さの検査より先に、出力名・軸順・型を照合する |
| [`export.ts`](../../src/ml/detection/export.ts) | `exportDFineOnnx` はレシピと同形の FP32 initializer を置換する。`DFineExportRecipe` の ID は `dfine-nano-coco-final-head-v1` 限定。`[80,128]` に `[K,128]` を書く機能はない |
| [`detection-browser.ts`](../../tests/fixtures/detection-browser.ts)・[`detection-impact-browser.ts`](../../tests/fixtures/detection-impact-browser.ts) | `validateDetectorManifest`・`qualifyDetector` は80ラベルと `[1,300,80]`。`predictionShapes`・`verifyExport` はバッチを外した `[300,80]`。K 別の検証入口が必要 |
| [`verify_detector.py`](../../scripts/verify_detector.py)・[`verify_detector_impact_export.py`](../../scripts/verify_detector_impact_export.py) | `verify` は phase 0 と固定 `OUTPUT_SHAPES`、`expectedLogits` 24,000値。`read_model` も同定数を取り込み、`verify_weights` は旧レシピ限定。K 別検証では `300*K` と `expectedBoxes` 1,200値を全入力で検査する |
| [`public/kit/detect.py`](../../public/kit/detect.py)・[`detector_impact_reference.py`](../../scripts/detector_impact_reference.py) | `validate_labels`・`postprocess_predictions`・`detect` は `CLASSES=80`。`checked_targets`・`load_assets`・`select_detections`・`detection_metrics` にも80固定の範囲、除算・剰余や集計がある。既存 [`validateImpactPlan`](../../scripts/detector-impact-state.mjs) は変更せず、独自の検証器とキットを分ける |

## どの重みを使うか

以下の `D` は `model.decoder`。重みは `[出力,入力]`、同じ行のバイアスは `[出力]`。バッチは1。形状は上記の固定版と [encoder 境界の検査](../../scripts/diagnose_detector_decoder.py)から読んだ設計値である。

| 部分 | 元のパラメーター・中間値 | 独自クラスでの扱い |
| --- | --- | --- |
| backbone、encoder、候補の順位 | `DFineModel.forward` の `output_memory [1,2000,128]`。`model.enc_score_head` は `[80,128]` と `[80]`、`enc_outputs_class [1,2000,80]` | BN も含め固定。位置ごとに80列の最大 logit を取り、上位300位置 `topk_ind [1,300]` で特徴と位置を同じ順に gather。内部の `enc_topk_logits [1,300,80]` は独自ラベルの予測に使わない |
| 初期位置と埋め込み | `model.enc_bbox_head.layers.{0,1,2}` は 128→128→128→4。anchor 加算後 `[1,2000,4]`。`D.query_pos_head` は 4→256→128、`D.pre_bbox_head` は 128→128→128→4 | すべて固定。`learn_initial_query=false` で `weight_embedding` は使わず、選んだ特徴 `[1,300,128]` を使う。`model.denoising_class_embed.weight [81,128]`（padding 80）は元のまま。eval で labels を渡さず、ノイズ用の追加 query はない |
| decoder 0・1 | 各 `D.bbox_embed.{0,1}` は 128→128→128→132。各 `D.class_embed.{0,1}` は `[80,128]` と `[80]` | attention・位置補正・各層の重みは固定。前2段の分類・LQE は eval 時には呼ばれない。位置分布だけは次段の参照座標と累積値に効く |
| decoder 2 の入力 | `bboxInput [1,300,128]` は最終 hidden と直前の detached hidden の和。`classInput [1,300,128]` は最終 hidden。`residualCorners [1,300,132]` は前2段の MLP 出力の和。`references [1,300,4]` は第0段の pre-bbox 補正後の初期参照枠 | この4本を固定前段から渡す。`references` と各段で更新される次の attention 用座標を区別する。前段に逆伝播しない |
| **更新する位置** | `D.bbox_embed.2.layers.{0,1,2}.{weight,bias}`。順に `[128,128]` と `[128]` が2組、`[132,128]` と `[132]` が1組 | 6テンソル、50,052値を学習済みのまま開始。出力に `residualCorners` を足し、4辺×33 bin の softmax と元の射影 `[33]`、`reg_scale=4`、`up=0.5`、`references` から枠を得る |
| **更新する分類** | `D.class_embed.2.{weight,bias}` の `[80,128]` と `[80]` | 新しい `[K,128]` と `[K]` に置換。位置6本と合わせて8テンソル。K=1 で50,181値、K=2 で50,310値。COCO 版の60,372値とは区別する |
| 位置の品質補正（LQE） | `D.lqe_layers.2.reg_conf.layers.{0,1}` は `[64,20]` と `[64]`、`[1,64]` と `[1]` | 4テンソルを固定。各辺の上位4確率とその平均から20値を作り、補正 `[1,300,1]` を K 列に加える。`topK=4` はクラス数と独立。重みを固定しても分類損失から分布への勾配は切らない |

**置換の順序が重要。** [`DFineForObjectDetection`](https://github.com/huggingface/transformers/blob/e7d351cebad5f6dcdd169b0c034fdee0a000e6a9/src/transformers/models/d_fine/modeling_d_fine.py#L1537-L1565) は最上位の `class_embed`・`bbox_embed` と decoder で同じ ModuleList を参照する。元の strict load 後に共有リストの `class_embed[2]` を1回だけ交換する。最上位・decoder の参照と各パラメーターの共有を再検査し、別名を二重更新しない。全体の `post_init` は位置の最終層も初期化し得るため呼ばない。

元モデルの `config.num_labels=80` を保ち、独自の `head.classes=K` と順序付き ID 列を正とする。COCO の `id2label` は持ち出しモデルの列名に使わない。新しい行の初期値は、開発時に PyTorch 2.6 CPU の専用 Generator を K ごとに seed `20261230` から開始し、FP32 の重みに `xavier_uniform_`（gain 1）、bias に `log(1/80)` を使う。候補300件の大半は背景なので、元設定の小さい事前確率 `1/81` を維持する。初期値の実バイトと SHA-256 を固定し、ブラウザと独立参照に同じものを渡す。

[`DFineDecoder.forward`](https://github.com/huggingface/transformers/blob/e7d351cebad5f6dcdd169b0c034fdee0a000e6a9/src/transformers/models/d_fine/modeling_d_fine.py#L730-L794) は `eval_idx=-1` を第2段に解決する。eval 時に stack する分類出力はこの1段だけ。`train()` にすると80列と K 列が混在するため禁止する。PyTorch も固定前段を eval で実行し、別に取り出した8テンソルだけで微分する。全層や補助・denoising・FGL・DDF 損失を導入する場合は、前2段の分類や埋め込みの設計から見直す。

各画像で Hungarian 割当（focal 2、L1 5、負の GIoU 2）を計算し直し、最終段の `VFL + 5 L1 + 2 GIoU` を `max(N,1)` で正規化する。割当・IoU 教師・VFL の重みは微分外。明示した負例は全候補を分類負例にし、L1 と GIoU はゼロとする。LQE 経由の寄与があるので、負例で位置パラメーターの全勾配がゼロとは仮定しない。

## 完全 ONNX と持ち出し

1. **開発時**に K ごとに別の固定グラフを作る。元の [重み・ライセンス](../MODELS.md)を確認し、6出力から `images → logits,boxes` の完全グラフと、学習用4特徴だけを返す固定前段を抽出する。クラス依存の Reshape・Expand・定数・属性・出力形状を実グラフで追い、内部の80と出力 K を区別する。`80` の一括置換は禁止。標準 ONNX opset 17、FP32、静的形状。構造・実行時の名前、型、各軸の両方を調べる。
2. **K 別のレシピ**に独立の ID（案 `dfine-nano-custom-k1-v1`、`dfine-nano-custom-k2-v1`）、K、前処理版、元重み・コード・グラフ・前段・初期値のハッシュを固定する。元の位置6本と新設した分類2本は由来を分け、各キー、共有別名、形状、型、初期値ハッシュ、実在する全 initializer 名を記録する。転置・融合・重複排除で対応が不明なものは拒否。固定前段に更新対象を含めない。
3. **ブラウザ内**でレシピと実ファイルのハッシュ、K、学習時の ID 順、正確な8キーを検査する。`model.onnx` のメタデータにもレシピ ID と順序付きクラス ID を記録し、キットのラベル表と照合する。同形の全対応先に最終 FP32 値を書き、再解析して更新値のバイト一致、ノード・opset・全固定値の不変を照合する。余分な入出力、外部重み、補助グラフ、学習状態、欠落・競合・非有限値を拒否する。1ファイルの `model.onnx` に固定前段から LQE までを含める。学習時の特徴や別のバックボーンを必要としない。
4. **画像と出力**は [現行キット](../../public/kit/detect.py) の座標系に従う。EXIF 補正後、ICC 変換なし、RGBA を浮動小数で白に合成。全画像を half-pixel bilinear で 640×640 に伸縮し、RGB/255、追加正規化なしの FP32 NCHW `images [1,3,640,640]`。正規化した教師座標はそのまま使える。切り抜きや余白には別の変換と逆変換が必要。
5. **後処理はグラフ外**。`logits [1,300,K]` に独立 sigmoid を適用する。K=1 の300値でも K=2 の600値でも softmax は使わない。全組を降順、同点は `q*K+c` 昇順。既定は上位100件で score ≥ 0.3。`divmod(index,K)` から候補とクラスを得る。`boxes [1,300,4]` の正規化 cxcywh を xyxy に戻し、向き補正後の幅・高さで画素にする。NMS・clip は行わない。
6. **独立照合**では学習環境を閉じ、空の別ブラウザ環境と Python ORT CPU が同じ ONNX バイト列を読む。元の候補順の全生値を比較してからラベル・枠を照合する。配布用には ID と列順・表示名、前後処理、モデルのハッシュ、検証結果、推論例、出典と変更点、ライセンス・NOTICE・モデルカードを同梱する。学習画像・教師・勾配・中間値は含めない。追加取得、Python 変換、サーバーへの送信は不要にする。

## 小さな PR に分ける順序

1. B との境界を受信側に実装し、[今回のモデル不要試験](../../tests/custom-detector-contract.test.ts)の仕様を実装に対する回帰へ移す。K=1 の複数物体・明示した負例から始める。
2. K=1 のみの準備処理、独立 PyTorch 参照、候補と重みの対応表を実装する。旧80クラス用の準備・検証条件は保持する。
3. 固定前段を読むブラウザ学習、各画像の更新と同一特徴での対照を実装する。
4. K=1 の完全 ONNX、別環境の再読込とオフラインのキット検査を実装する。2〜4で実験を分割実行せず、[次回の計画](../verification/2026-12-30-custom-detector-plan.md)に従い、実装も含む予算を超えれば打ち切る。
5. K=1 の結果を判定してから、K=2 の別レシピ、同一画像内の異種・同種の複数枠、クラス別の取り違えと列順を別計画で検証する。80超のクラスや実用品質は別途検証する。

調査用の manifest と report は `detectorQualification=FAIL`、`releaseReady=false` を維持する。独自検出の実験は開発者のローカル環境に限定し、`public/`・`dist/`・製品画面には接続しない。静的配信・データ非送信の要件を保つ。
