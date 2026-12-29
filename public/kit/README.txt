Open Vision Builder — local Python classification example

画像なしで動作を確認する
信頼できるモデル ZIP を展開し、そのフォルダーで実行します。
初回は次の依存パッケージを用意してください。

  python -m pip install onnxruntime numpy Pillow

準備後は次の 1 行だけで確認できます。通信、手元の画像、開発リポジトリは不要です。

  python predict.py --model model.onnx --verify-report report.json

同じ ZIP の manifest.json と labels.json を report.json と同じ場所に置いてください。
モデルの SHA-256、ラベル順、入出力を確認し、同梱の合成入力でブラウザの参照出力と
比較します。成功時は JSON の passed が true になり、comparison.values に比較した
クラス数、comparison.maxAbsoluteError に最大絶対誤差が出ます。
失敗時は終了コードが 0 以外になります。error のファイル名と理由を確認してください。
この確認は実写真での精度やファイルの作成者を保証しません。

Run the two commands above in the extracted folder to install the dependencies
and check the model offline. Keep the files from one ZIP together. The check
compares each class logit with the bundled reference using
abs(actual - expected) <= 0.0002 + 0.0001 * abs(expected).
It checks consistency and reproducibility. It cannot establish real-world
accuracy or authenticate the publisher.

手元の画像を 1 枚判定するときは image.png を画像のパスに置き換えます。
To classify an image, replace image.png with its path.

  python predict.py --model model.onnx --image image.png --labels labels.json

The command prints JSON with the predicted class, logits, probabilities, and
the top five class probabilities. labels.json is a JSON array of class names
in model-output order. No PyTorch, timm, or conversion step is required.

Input recipe: apply EXIF orientation; decode RGBA; composite on white using
floating-point alpha; stretch the entire image to 224 x 224 with half-pixel
bilinear interpolation; divide RGB by 255; normalize with ImageNet mean
[0.485, 0.456, 0.406] and std [0.229, 0.224, 0.225]; use FP32 NCHW.
There is no intermediate 8-bit rounding during compositing or resizing.
ICC color-profile conversion is intentionally not applied. The browser and this
example use different image codecs; fixed PNG, lossless WebP, and JPEG fixtures
are regression-tested, but pixel equality for every image/codec is not promised.
Model-runtime parity is tested separately on the exact same FP32 input tensor.

This application's stretch recipe differs from the original timm model's
bicubic resize and center crop. The original model's benchmark accuracy does
not establish this exported model's accuracy. Evaluate your own held-out data.

Keep LICENSE.txt, NOTICE.txt, MODEL_CARD.md, and the exported manifest/report
with the model when distributing it. Inference reads local files only.
