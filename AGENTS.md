# Open Vision Builder: 作業ガイド

**アカウントが替わっても、進める作業はチーム全体で 1 件です。** [開いている PR](https://github.com/ttomohisa/open-vision-builder/pulls) → main の [次の作業](docs/STATUS.md#次の作業) → [ロードマップ](docs/ROADMAP.md) の順に確認します。以前の会話やローカルファイルは不要です。

## 作業開始時に読むもの

毎回、変更前に次を読みます。

1. [README.md](README.md): プロジェクトの目的と現在の段階。
2. [docs/PRODUCT.md](docs/PRODUCT.md): 確定した要件。
3. [docs/STATUS.md](docs/STATUS.md): 実装・検証の状態と次の作業。
4. [docs/ROADMAP.md](docs/ROADMAP.md): 今回の作業が属する段階。
5. 対象に関連する [ARCHITECTURE](docs/ARCHITECTURE.md)、[MODELS](docs/MODELS.md)、[VERIFICATION](docs/VERIFICATION.md)、[設計判断](docs/decisions/README.md)。

その後、実際のコード、変更差分、対象 PR のレビューを確認します。文書に「実装済み」とあっても、必要な動作確認は省略しません。新しいユーザー指示によって方針が変わった場合は、その指示を反映して関連文書を更新します。

## 1 件を選んで再開する

`git status --short --branch` と `git worktree list` で既存作業を確認します。別の作業や未コミット変更がある場合は新しい作業場所を使います。`git fetch origin` 後に `git show origin/main:docs/STATUS.md` で冒頭を読み、GitHub と照合します。開始時に対象の PR または作業 ID、比較元 SHA、変更範囲、合格条件を短く報告します。

| GitHub で確認した状況 | 今回の動き |
| --- | --- |
| 進行中の PR がある（Draft を含む） | その PR を先に扱う。本文の引き継ぎ、比較先、最新 HEAD、変更ファイル、レビューと CI を確認する。PR ブランチに書かれた「次の作業」はマージ後の予定 |
| 「引き継ぎ可」またはユーザーから交代の指定がある | リモートの作業ブランチを取得し、PR の HEAD と一致する地点から同じ PR を継続。書き込み権限を確認し、着手時に「作業中」に戻す |
| 他者が作業中、候補が複数、または権限が不足 | 差分の確認・独立した検証まで進める。作業先が確定するまで他者のブランチを更新せず、同じ仕事の PR を増やさない |
| レビュー待ち・判断待ち | その PR の指摘・失敗・未確認事項を扱い、判断が必要なら理由を報告する。次の実装には移らない |
| 対象 PR がない | main の [次の作業](docs/STATUS.md#次の作業) 1 件だけ。関連ブランチと直近のマージ・未マージ終了も調べ、重複がなければ最新 `origin/main` から専用ブランチを切る |

本文の記録と HEAD が違う場合は、最新のコミット本文とその間の差分・テストを確認してから再開します。経過時間だけで引き継ぎを判断しません。調査の試行回数・時間上限はアカウントを替えても通算します。

## 守る製品要件

- Browser Kitty とは別のアプリ・リポジトリとして扱う。
- アプリは静的ホスティングで動作させ、運営側のアカウントサービス・API・DB・学習サーバーを設けない。
- ユーザーの画像・ラベル・勾配・学習済み重みを運営側へ送信しない。
- 画像分類と物体検出の一連のワークフローを対象にする。
- 学習後の重みを含む完全な ONNX 推論モデルを、初期版からブラウザで生成する。
- ユーザーに Python の変換環境を要求せず、ダウンロードした ONNX を Python 側でそのまま推論に使えるようにする。
- 事前学習済みのモデルを追加学習する。検出では学習済みの位置推定部分を引き継ぐ。
- 商用利用と必要な再配布条件を、コードだけでなく正確な重みの配布物について確認する。
- 生成モデルの配布用キットを用意し、そのホスティングはユーザーが行う。

開発用に公開重みを準備・変換したり、公開テストデータで参照値を作ったりする Python/CI 処理は、ユーザー向けの学習サーバーとは別です。

## 実装・検証の原則

- モデル名、採用候補、ライセンスの宣言、実機で確認した機能を混同しない。
- ONNX の推論成功を、モデルの重みが更新できる証拠にしない。
- 学習時と推論時の計算、前後処理、クラス数、正規化、重みの対応を明示する。
- 出力した ONNX を読み直し、ブラウザ内の最終モデルと Python の ONNX Runtime で結果を比較する。
- 精度・速度・メモリについて未測定の数値を書かない。上流のベンチマークには評価条件と出典を付ける。
- 合格条件を実行前に決め、失敗後に結果へ合わせて変更しない。条件の見直しには理由を記録する。
- 数値調査の追加は [ADR 0005](docs/decisions/0005-bound-numerical-investigation.md) に従い、問い・結果別の実装判断・実行予算・打切り条件を先に記録する。「さらに分解する」を自動的な次の作業にしない。
- 対応モデルの検証が失敗しても、ONNX 必須やブラウザ学習などの製品要件を黙って緩めない。[VERIFICATION](docs/VERIFICATION.md) に沿って原因と次の選択肢を記録する。
- ユーザーのデータ、認証情報、巨大なモデルのバイナリをリポジトリへ混入させない。参照用データは出典・利用条件を確認する。
- 実際に存在するビルドコマンドと、実行した確認を記載する。アプリ未実装の段階では文書の確認を行い、存在しないコマンドや成功していないテストを README・PR に記載しない。

## 現在の実行コマンドと検証範囲

準備・起動は [README](README.md)、配信は [DEPLOYMENT](docs/DEPLOYMENT.md) を参照します。

- `npm ci --ignore-scripts` の後に `npm run prepare:deps`。固定した jax-js ONNX の ESM/CJS/ライセンス hash を検証して4行の GridSample 修正を適用し、`check:deps` が未準備・未知の差分を拒否する。
- Python 3.12 の分類 venv に `scripts/requirements-models.txt`、別の `artifacts/p1b/.venv-detector` に `scripts/requirements-detector.txt` を導入する。依存版が異なるので同じ環境へ上書きしない。
- `python scripts/prepare_model.py`: 固定した公開重みを検証・変換し、ignored の `public/models/` に準備。ユーザーデータを使わない。
- `npm run build`: runtime / license の配置、TypeScript、Vite。
- `npm test` と `python -m unittest discover -s tests -p '*_test.py'`: 数値・export・Python 処理の検証。
- `npm run test:browser`: 準備済みモデルと build と Playwright Chromium が必要。実際のブラウザ生成物を `artifacts/browser/` に保存。
- `python scripts/predict.py --model artifacts/browser/model.onnx --verify-report artifacts/browser/report.json`: 完全モデルの Python CPU 一致確認。
- `npm run probe:detector`: 修正済み GridSample の独立値・勾配確認。現在は成功。修正前の失敗は元の記録に保持する。
- `python scripts/prepare_detector.py`: 検出の source / graph / 全3入力6出力を検証。中間特徴量の不一致では終了コード1、調査用ファイルを `artifacts/p1b/detector-assets/unqualified/` に保持する。許容差の変更や `|| true` での無条件通過は禁止。CI は失敗レポートの完全性と最終出力を検査してから部品検証を続け、G1 FAIL を明示する。
- `generate_detector_training_reference.py` / `verify_detector_training.mjs`: 同一元特徴に対する全ヘッド勾配・2 SGD step を比較。実行引数は README に記載。
- `python scripts/verify_detector.py --model artifacts/p1b/browser/model.onnx --report artifacts/p1b/browser/report.json`: 検出の完全 ONNX を独立 Python CPU で比較する。

P1a は分類の固定バックボーン + ヘッド更新です。P1b の既存80クラスの試験では最終 pretrained bbox/class ヘッドを更新し、前段・LQE は固定です。中間特徴の G1 FAIL、全体 fine-tuning・実用精度・WebGPU・メモリ・保存再開は [STATUS](docs/STATUS.md) の残課題を引き継ぎます。検出の調査用モデルは `public/` / `dist/` に入れず、製品画面へ接続しません。モデルバイナリ・ユーザーデータ・生成 fixture の大きな tensor を git に含めません。

[DET-05](docs/verification/2026-12-31-det05.md) は独自 1 種類の生成画像で 1 回実施済みです。更新と ONNX 生成を確認し、検出と CPU 一致は未達でした。アカウント交代時も再実行せず、`python3 -m unittest discover -s tests -p 'det05_record_test.py'` で保存された集計を確認します。

[DET-06](docs/verification/2026-12-31-det06.md) は PyTorch の学習画像で誤検出の条件を満たさず終了しました。PyTorch 1/1、Chromium 0/1、再試行 0 回。計画・ADR 0009 は事前登録時の内容を保持しています。交代後も未実施の経路を含め再開せず、`python3 -m unittest discover -s tests -p 'det06_record_test.py'` で保存記録を確認します。

[DET-07](docs/verification/2026-12-31-det07.md) は PyTorch の学習画像で FP 56（上限 8）のため第 2 段階で終了しました。PyTorch 1/1、Chromium 0/1、再試行 0 回。未実施の経路を含め再開せず、`python3 -m unittest discover -s tests -p 'det07_record_test.py'` で保存記録を確認します。計画・ADR 0010 は事前登録時のままです。

[DET-08](docs/verification/2026-12-31-det08.md) の資料比較を終え、YOLOX-Nano への移行・権利者への照会を保留しています。所有者の新しい指示は [DET-09](docs/verification/2026-12-31-det09-plan.md) の計画作成までです。[#40](https://github.com/ttomohisa/open-vision-builder/pull/40) 冒頭と [STATUS](docs/STATUS.md#次の作業)、[ADR 0013](docs/decisions/0013-dfine-final-ffn.md) を確認します。計画の採用と実施の許可は別です。実施の明示承認前にモデル準備、実装、登録、試行を始めず、過去の試行も再開しません。

追加の `scripts/reproduce_detector_rectangle.py` は、既知の矩形1画像の CPU 診断です。終了0は測定完了であり、sourceParityPassed / 各出力の不一致と qualifiesDetector=false を保持します。新しい実行結果は [2026-10-25 の記録](docs/verification/2026-10-25-rectangle-reproduction.md)を参照し、失われた追加調査全体が復元済みとは扱いません。

同じ診断は [decoder の各段と同一入力 replay](docs/verification/2026-10-25-decoder-localization.md)も記録します。`references` は固定 anchor、各 layer の `reference_points` は更新後の消費座標です。局所 replay の成功で元の G1 を合格に変更しません。

2026-10-25 の方針点検で、予定していた decoder 全体の同一入口 replay は保留しました。PR #5 は保存済み診断の範囲で区切り、各実行系自身の特徴を使う学習・出力への影響を優先しました。詳細は [ADR 0005](docs/decisions/0005-bound-numerical-investigation.md)。

その後、[PR #6 の実画像比較](docs/verification/2026-10-25-own-prefix-impact.md)を一回完了しました。同一特徴対照は通りましたが、両実装の学習改善が1%基準に届かず、Python export は2画像で不一致でした。条件未達を保持してこの実験は終了です。検出の追加試験や数値調査を自動的に継続せず、STATUS の次作業と ADR 0005 に従ってください。

`prepare_detector_impact_data.py` は固定公開画像の再現、`node scripts/run_detector_impact.mjs --check` は推論しない事前確認です。引数なしは既に完了した12 step実験を実行するため、単体テストの代わりに毎回起動しません。画像・大きな raw tensor・モデルは ignored artifacts、比較集計と評価検出結果は上記記録に保存します。

[PR #7 の分類実画像比較](docs/verification/2026-10-25-classification-real-images.md)も、事前登録 commit `261fcc70c4d795963349bb1f15d1fd816e4fe1f7` の条件で一回の科学的比較を完了しました。ブラウザと独立 PyTorch はともに train 30/30、evaluation 15/20、macro F1 0.7504761905。完全 ONNX は fresh browser と Python の各50画像で比較条件内です。**ただし元 controller は比較保存後、同一 origin の任意メタデータ GET `/open-vision-builder/build-info.json` を未許可と判定して ERROR 終了しました。科学的比較の PASS と controller の ERROR を併記し、元の失敗記録を消しません。**

`python scripts/prepare_classification_data.py` と `node scripts/run_classification_real.mjs --check` はデータ準備・推論しない事前確認です。引数なしの分類実験は既に一回実行済みで、controller 修正の確認や通常のテストのためにモデル学習・推論を再実行しません。計画・画像・レシピ・判定条件は変更しません。分類の保存・復元の実装と、対象環境の資源量・中断後の復旧に残る課題は [STATUS](docs/STATUS.md) を参照してください。花5クラス・固定 backbone とヘッド学習・canonical PNG・WASM の部分結果として扱い、G4 全体やリリースを認定しません。

PR #7 の初回 CI は分類の strict `--check` で停止しました。CI が再生成した ONNX は過去記録と同じ `28857aef…`、実測当時に配信していた artifact は `eb823aa2…` でした。[基盤 ONNX の照合手順と2026-12-29時点の判定](docs/verification/2026-12-29-classifier-model-provenance.md)を参照してください。同じ checkpoint/revision の生成 fixture 比較とデータ60枚の再現は成功しましたが、異なる bytes の原因は未確定です。実験の固定 hash を変えて CI を通しません。CI が使う `--check-app` は、CI artifact 自身の manifest/hash・checkpoint/revision・dist 整合と App/helper の起動だけを確認する別の非測定モードです。`measurementModelMatches=false` を明示する場合があり、元実験の再現・数値合格を意味しません。通常実行と `--check` は元の固定 artifact に対して strict のままです。最新コミットの CI 判定とマージ状況は [PR #7](https://github.com/ttomohisa/open-vision-builder/pull/7) を参照してください。

## 分類プロジェクト保存の境界（PR #9/#10）

PR #9の`src/project-backup.ts`によるZIPは他のブラウザ/端末へ運ぶ手動バックアップです。PR #10の`src/local-draft.ts`によるIndexedDBは同一originでの一時的な作業自動保存で、単一レコード・SHA-256検証・revision競合検知を実装しています。保存成功前の強制終了、サイトデータ消去・eviction時の復旧は保証しません。元の画像/設定は保存しますが、学習済みONNX・optimizer・途中checkpointを保存したとは扱いません。OPFSは未実装であり、実機の容量/メモリ計測と必要性の評価を先に進めます。既存の検出G1 FAILや分類のcontroller ERRORを保存機能の成功で上書きしません。実測範囲は[PR #10](https://github.com/ttomohisa/open-vision-builder/pull/10)と[計画](docs/superpowers/plans/2026-11-03-local-autosave.md)に従ってください。

## PR とマージ

1. **着手**　レビューできる単位で専用ブランチにコミットし、最初の差分を push したら早めに [PR テンプレート](.github/pull_request_template.md) で Draft を作ります。作業 ID と目的をタイトルで識別できるようにします。main への直接 push・強制 push はしません。
2. **中断・交代**　節目にリモート HEAD の変化を確認してから通常の push を行い、`git rev-parse HEAD` と GitHub の PR の HEAD を照合します。本文冒頭に保存済み SHA、確認したこと、残件、次の具体的な操作を残し、作業を離れる時点で「引き継ぎ可」か「判断待ち」にします。本文を編集できない場合は権限のある作業ブランチの最新コミット本文に同じ引き継ぎを残します。push できない場合は差分と再開手順をユーザーに渡し、GitHub に未保存の範囲を明記します。[過去に失われた作業の記録](docs/verification/2026-10-24-dfine-prefix-investigation.md)も参照してください。
3. **レビュー依頼**　対象の確認結果と未検証範囲を分けます。同じ PR で STATUS 冒頭をマージ後の状態に更新し、次の 1 件か判断待ちの理由を示します。最新 HEAD の CI と未解決レビューを確認し、提出できる状態なら「レビュー待ち」にします。マージ・自動マージはユーザーが行います。
4. **マージ後**　main を取得し直して変更の取り込みを確認します。配信は [Pages の手順](docs/DEPLOYMENT.md) に従い、対象の build・deploy と実サイトの `build-info.json`、該当する動作まで照合して報告します。未公開の URL は案内しません。

引き継ぎに認証情報、利用者の画像・ラベル・重み、大きなログを含めません。検証手順には生成データの作り方と必要な環境を記載します。

## 記録の更新

- 製品要件: `docs/PRODUCT.md`。
- 構成やデータの扱い: `docs/ARCHITECTURE.md`。
- モデル・重み・ライセンス: `docs/MODELS.md`。
- 合格条件・測定方法: `docs/VERIFICATION.md`。
- 実装済み、実測済み、未解決、次の作業: `docs/STATUS.md`。
- 導入順序の変更: `docs/ROADMAP.md`。
- 方針を選択・変更した理由: `docs/decisions/` に連番の記録。

該当する内容が変わる PR の中で更新します。文書だけの変更で ML 機能を実装済みにしたり、予定を実測結果として書いたりしないでください。
