# 設計判断の記録

重要な方針を、結論だけでなく理由とともに残します。新しい作業では [PRODUCT](../PRODUCT.md)、[STATUS](../STATUS.md) と関連する記録を確認してください。

| 番号 | 状態 | 内容 |
| --- | --- | --- |
| [0001](0001-onnx-first.md) | 方針は採用。モデル・エンジンは検証待ち | ブラウザ学習と初期版 ONNX 出力、事前学習済み検出器を中心にする |
| [0002](0002-classification-spike.md) | P1a の範囲で採用。全体の選定は継続 | 分類の固定特徴 + ヘッド学習と完全 ONNX を先に検証し、検出の失敗ゲートを継続する |
| [0003](0003-dfine-foundation.md) | P1b の基礎実装に採用。検出 G1 は FAIL のまま保留 | 既存80クラスの最終 pretrained bbox/class ヘッドと完全 ONNX を検証し、前段の失敗を独立して残す |
| [0004](0004-dfine-investigation-checkpoint.md) | 調査メモと復旧方針を保存。検出採用は保留 | 未 push 作業の消失を明示し、残った記録から矩形1画像の最小再現へ戻る |
| [0005](0005-bound-numerical-investigation.md) | 調査の区切りと優先順位を採用。G1 と数値条件は維持 | 数値診断の自動延長を止め、学習・出力への影響と分類の実データ品質を優先する |
| [0006](0006-classification-feature-reuse.md) | 製品化は保留 | 分類の固定特徴を再利用したときの時間短縮と初回の負担、中断後の復元を検証した |
| [0007](0007-custom-detector-onnx.md) | [K=1 は実施済み・総合未達](../verification/2026-12-31-det05.md)。K=2 は未実施 | 既存の候補選択を固定し、独自クラスの分類層と学習済み位置ヘッドを更新して完全 ONNX にする。後続は [0009](0009-bounded-k1-detection.md) |
| [0008](0008-serial-development.md) | 開発の進め方に採用 | 1 件ずつ進め、アカウントを替えても同じ PR とリポジトリから再開する |
| [0009](0009-bounded-k1-detection.md) | [計画](../verification/2026-12-31-det06-plan.md)を承認・実施。[学習画像の誤検出で終了](../verification/2026-12-31-det06.md) | 同じ場面で独自の対象と負例を入れ替え、学習画像での検出を先に判定する。後続案は [0010](0010-hard-negative-weighting.md) |
| [0010](0010-hard-negative-weighting.md) | [DET-07 の計画](../verification/2026-12-31-det07-plan.md)を承認・実施。[第 2 段階で終了](../verification/2026-12-31-det07.md) | 正解に割り当てられず、正解との重なりが小さい高得点候補に限って分類の負例を重くする。停止後の判断は [0011](0011-det07-exit.md) |
| [0011](0011-det07-exit.md) | 所有者が推奨方針を承認。後続は [0012](0012-det08-detector-comparison.md) | 学習 FP 56（上限 8）。D-FINE Nano への追加投資を終了 |
| [0012](0012-det08-detector-comparison.md) | [DET-08 の資料比較](../verification/2026-12-31-det08.md)を終了。後続は [0013](0013-dfine-final-ffn.md) | YOLOX-Nano の位置推定の継承と課題を整理。重みと派生物の商用再配布は未確認。採用保留 |
| [0013](0013-dfine-final-ffn.md) | [DET-09](../verification/2026-12-31-det09-plan.md) の計画作成まで承認。実施未承認 | YOLOX-Nano への移行・照会を保留。D-FINE Nano の最終 FFN と LayerNorm を学習対象に加える案 |

## 記録する内容

- 判断日と状態: 提案、採用、置き換え済みなど。
- 背景となる要件。
- 検討した選択肢と、それぞれの利点・負担。
- 選んだ方針と理由。
- まだ確認できていない点。
- 実装や検証への影響、関連する PR・証拠。

後の判断で変更するときは新しい連番を追加し、以前の記録から後継へリンクします。過去の判断を、最初から違う内容だったように書き換えません。軽微な誤記やリンク修正は既存文書を修正します。
