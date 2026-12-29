# 分類の基盤 ONNX と実測版の照合

比較元は main `1d9092719a4f1000019fdd8c313631eda98fa20f`。対象は [#7 の実測記録](2026-10-25-classification-real-images.md)と [固定した plan](../../tests/fixtures/classification-real-plan.json) にある MobileNetV4 Conv Small の **学習前** の `backbone.onnx`。科学的比較 PASS と元 controller の通信検査 ERROR を保持する。

## 実行前に決めた範囲

- 同じ公開 checkpoint から作った基盤 ONNX が実測版とバイト単位で一致するか。実ファイルの SHA-256 を plan と照合する。manifest と実ファイルのサイズ・SHA-256、元重みの revision・SHA-256 は別々に確認する。照合不能を一致としない。
- 変換時の CPU 演算経路で生成物が変わる可能性を一つの仮説とする。固定依存・同じ公開重み・同じ `prepare_model.py` で、この x86_64 環境の既定と `ATEN_CPU_CAPABILITY=avx2` の各1回を上限に比較する。出力先を分け、既存の合成入力検証と許容差を維持する。
- 実測版の SHA-256 に一致するファイルを確保できれば、配信版とのグラフ構成、initializer の値、メタデータを静的に比較する。構造や値に差があれば変換条件を次の保存対象に含める。メタデータだけでも strict 判定は変えない。取得不能なら未比較とし、次回の採取手順を残す。
- [ADR 0005](../decisions/0005-bound-numerical-investigation.md) に従い、この切り分けは1テーマ、実作業90分以内。比較完了または判定不能で打ち切り、条件探索や花写真の再学習・再推論は行わない。ファイルの差だけでは過去の変換原因や精度差を判断しない。
