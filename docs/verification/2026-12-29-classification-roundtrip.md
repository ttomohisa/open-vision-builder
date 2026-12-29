# C　評価画像の正解を訂正し、別のブラウザ環境で再学習する

2026-12-29 UTC。比較元は [main `fb19cdc`](https://github.com/ttomohisa/open-vision-builder/commit/fb19cdca5dad844881572eef508b2f746ea3c34d)。**正解ラベルの訂正で、正解数が 4/5 から 5/5 に変わった。** 同じ版で比較した完全 ONNX の SHA-256、評価 5 枚の予測クラスと全 10 スコアは一致した。実画像での精度向上を示す結果ではない。

## 再現手順と判定

[README の準備](../../README.md#ローカルで試す)とビルドを済ませ、次を実行する。[独立テスト](../../tests/classification-roundtrip.browser.spec.ts)は main の機能だけで動く。

```sh
npx playwright install --with-deps chromium
npm run test:browser -- tests/classification-roundtrip.browser.spec.ts
```

1. サンプル 12 枚に、元の評価画像と同名の `warm-5.png` を暖色の評価用として追加。112×112 の透明な Canvas に `#2764c7` の正方形を (16,16) から 80×80 で描く。学習 8 枚、評価 5 枚、40 エポック、学習率 0.01。ファイルの SHA-256 で追加分を特定し、以後は画像 ID で追う。
2. 学習後に混同行列の「正解 暖色、予測 寒色、1枚」を選び、正解を寒色にして一度キャンセル。自動保存の待ち時間を過ぎても選択とプレビュー、モデル ZIP 全体の SHA-256、IndexedDB の確定値と revision は維持された。
3. 訂正を確定。古い結果・ダウンロードは消え、対象の正解だけが変わり、revision は 1 増えた。同じタブで再読込し、プロジェクト ZIP を保存。別の空の Chromium BrowserContext で復元し、保存内容と再出力した目録、全 13 枚の画像ハッシュ、分割、設定を照合した。
4. 復元先に学習済みモデルはない。最初から再学習し、両方のモデル ZIP の `model.onnx` と、独立した ONNX 再読込検証を経た Worker の丸め前の予測を比較した。レポートの正解率は変わるため、再学習前後の ZIP 全体には一致を要求しない。

初回の B・1280px 試験で復元先の revision を 1 に固定して失敗した。main でも同じ ZIP を直ちに復元すると 1、空の初期状態を自動保存してから復元すると 2 で、両方とも目録は一致した。C の試験を修正し、新しいプロファイルで空の初回保存を確認してから、復元で 1 回だけ進むことを検査する。

## 確認した版

Cloud Debian 13 x86_64、Node.js 24.22.3、Playwright 1.64.1、Chromium 156.0.8078.4 headless、単一スレッド WASM、`crossOriginIsolated=false`。1280×900 と 390×844 はビューポート指定。スマホ実機、一般 PC の性能、実写真は未検証。

| ビルド | 基盤 ONNX の SHA-256 | 訂正前後に共通の出力 ONNX の SHA-256 |
| --- | --- | --- |
| [Pages](https://github.com/ttomohisa/open-vision-builder/actions/runs/52622515618) の `build-info.json` で `fb19cdc` を確認 | `eb823aa24c3d3308ae8e3d65074634aa96800831bb238114207315a79d540e8a` | `2f755d05005a7502c1926809a9e445711b9e7d8d04ac4efebc1d283fe73d1138` |
| ローカル main と各 PR の分離ビルド | `28857aef081dbba9e038c04cd8f2dabce28f654c66ffa47af1444179194f21d7` | `78b7e3d6a5c6c186587cd66c80e7c971c10a4d11c45088d2f857ac921db30412` |

`node scripts/check_classifier_provenance.ts --target both` は `different`（終了コード 1）。ローカルの public と dist は同一で、Pages とローカルはそれぞれ自身の manifest と一致した。公開版と手元の再生成物を同じ基盤として比較していない。

## 並行 PR の追加確認

[A #24](https://github.com/ttomohisa/open-vision-builder/pull/24) [`a33a29c`](https://github.com/ttomohisa/open-vision-builder/commit/a33a29c37583c9b032d04c8abbc992fb4bb81573)、[B #25](https://github.com/ttomohisa/open-vision-builder/pull/25) [`4d7ad1f`](https://github.com/ttomohisa/open-vision-builder/commit/4d7ad1f081ca1c8cc0895c4124b143fadc5c9239) とその併用版は別々のローカルビルド。併用版は A の作業用コピーに main からの B の差分を適用した。全版で両幅の手順が通り、ブラウザからの通信は各配信元の静的 GET のみ。以下は C の通常テストとは別に確認した。全版で青い PNG の 1 枚判定はキャンセル後に維持され、訂正確定で消えた。

- **A 単独・A+B**　同じタブで訂正直後に再学習しても、正解変更の案内が出て前回との差は表示されない。復元後の学習を基準に、学習用の `warm-1.png` だけを削除すると比較できた（前回・今回とも 5/5、正誤の変化 0 枚）。評価用の `cool-6.png` を同名の別画像（手順 1 の描画を `#315eb9`、(8,8) から 96×96 に変更）に替えると、枚数が同じでも比較がリセットされた。基盤の相違は A の `npm test -- tests/run-comparison.test.ts` の合成ケースで確認した。
- **B 単独・A+B**　訂正前後にダウンロードしたモデル ZIP 計 8 個を個別に展開。Python 3.12.14、ONNX Runtime CPU 1.20.1、NumPy 2.2.3、Pillow 11.1.0 の推論用環境で下記を実行した。`warm-5.png` には手順 1 の青い評価画像を使う。Linux の `strace -f -e trace=network -e inject=socket:error=ENETDOWN` でソケット作成を遮断し、通信呼び出しは 0 件。参照出力 2 値の最大絶対誤差は約 `1.0133e-6` で開発用 `scripts/predict.py` の照合と一致。青い PNG の予測はブラウザと同じ寒色で、logits とスコアは全要素が既存の許容差 `2e-4 + 1e-4 × |参照値|` 以内だった。

```sh
python predict.py --model model.onnx --verify-report report.json
python predict.py --model model.onnx --image warm-5.png --labels labels.json
```

main `fb19cdc` のキットには上の自己検証コマンドは未搭載。B 単独・A+B でラベル順を逆にすると検証は失敗した。一方、今回のように ONNX と参照出力が同じ場合、訂正前の `report.json` でも検証は通る。評価履歴を区別するには、訂正前後の ZIP を別々に保管する。

5 版 × 2 幅 × 訂正前後の計 20 個のモデル ZIP について、開発用の Python CPU 照合とキットの 1 枚判定も通った。各版・幅で ZIP 内の 9 ファイルを展開して比較すると、変わったのは `report.json` だけだった。

さらに、転送元を閉じ、配信元と Chromium のユーザーデータディレクトリを変えて main → A+B（1280px）、A+B → main（390px）でもプロジェクトを復元した。初回は Worker の予測レコード全体を比べ、A だけにある `inputSha256` で不一致になった。画像 ID・正解・予測クラス・全スコアを個別に照合し直すと両方向で期待どおりだった。プロジェクト ZIP の目録も転送前後で一致した。
