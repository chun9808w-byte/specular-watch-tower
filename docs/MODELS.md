# Model contracts

Model weights are deliberately kept outside the repository. Obtain weights from their authors, check the competition's model/data rules and the weights' terms, and place compatible ONNX files in `models/` (see the example configuration).

Optional person detection and appearance models have separate contracts and provenance. See [face/body tracking](BODY_TRACKING.md) and `models/body_manifest.json` for the prepared YOLO11n and OSNet exports. They do not replace the SCRFD/ArcFace face models or the enrolled face gallery.

## SCRFD

Use a **SCRFD-10GF model with five keypoints**, for example a compatible `det_10g.onnx` export. The detector adapter accepts one float32 NCHW image input and the standard **9 raw outputs**: scores for strides 8/16/32, box distances for those strides, then five-keypoint offsets for those strides, with two anchors per cell. Each output is `[N,C]` or `[1,N,C]`; `C` is 1, 4, or 10. The 15-output, five-stride/one-anchor variant is also supported with dimensions divisible by 128. Bbox-only models, reordered output graphs, quantized input, logits, NHWC exports, and embedded NMS require a separate adapter.

The input uses RGB channels and `(pixel - 127.5) / 128`. Frames are resized to fit and zero-padded on the bottom/right; boxes and keypoints are mapped back to the original frame with the actual x/y resize factors. The low score threshold preserves detections needed for ByteTrack's second association stage. It is independent of the stricter recognition quality threshold.

References: [official SCRFD model README](https://github.com/deepinsight/insightface/tree/master/detection/scrfd), [official ONNX inference contracts](https://github.com/deepinsight/insightface/blob/master/python-package/insightface/model_zoo/scrfd.py). The decoding adapter here is independently implemented.

## ArcFace and AdaFace

Both adapters align the five landmarks (image-left eye, image-right eye, nose, image-left mouth corner, image-right mouth corner) to the published InsightFace 112x112 template. A least-squares similarity transform handles translation, rotation and uniform scale. The recognizer requires one float32 NCHW input `[1,3,112,112]`, with dynamic batch/spatial axes also accepted at this fixed runtime size. Its first output must be a finite nonzero embedding `[1,D]`, which is L2 normalized before use. ArcFace accepts one output; AdaFace also accepts an optional second norm output.

* `family: arcface`: RGB input, `(pixel - 127.5) / 127.5`. This contract fits common InsightFace raw-input-normalized ONNX exports. Older MXNet exports or graphs with built-in preprocessing are **not interchangeable**: their preprocessing must be adapted explicitly.
* `family: adaface`: BGR input, `(pixel - 127.5) / 127.5`, equivalent to the official `(pixel / 255 - 0.5) / 0.5`. Use an ONNX export of the backbone in evaluation mode, with the embedding output first and no embedded input normalization. The original AdaFace `.ckpt` files cannot be loaded directly by this adapter. This repository does not export/train AdaFace or promise compatibility with arbitrary third-party ONNX files.

Check an exported model against its original framework on the same aligned images before presenting accuracy results. All enrolment and query embeddings must use the same weights, preprocessing and alignment. A fingerprint includes model SHA-256, family and preprocessing version to reject incompatible galleries.

References: [official ArcFace preprocessing](https://github.com/deepinsight/insightface/blob/master/python-package/insightface/model_zoo/arcface_onnx.py), [official alignment template](https://github.com/deepinsight/insightface/blob/master/python-package/insightface/utils/face_align.py), [official AdaFace inference](https://github.com/mk-minchul/AdaFace/blob/master/inference.py). InsightFace's code and pretrained weights have separate terms; see [the official licensing statement](https://www.insightface.ai/). AdaFace's code license does not by itself establish terms for every dataset/checkpoint.

## Lightweight face models

The optional lightweight exports use the same input/output contracts described above:

| File | Original official member | Use |
|---|---|---|
| `scrfd_2.5g_bnkps.onnx` | `buffalo_m/det_2.5g.onnx` | SCRFD 2.5GF detector with five keypoints and nine raw heads |
| `w600k_mbf.onnx` | `buffalo_sc/w600k_mbf.onnx` | MobileFaceNet with ArcFace RGB preprocessing and 512-D features |

The SCRFD filename is a local alias; its bytes are unchanged from the official model. Archive and selected model hashes match the pinned official InsightFace checksum catalog. Provenance and CPU execution checks are recorded in `models/edge_manifest.json`. `scripts/prepare_edge_models.py` reproduces acquisition without installing a training framework or changing live settings.

Changing only the face detector preserves the recognizer's gallery compatibility. **Changing R50 to MobileFaceNet requires a separate gallery and fresh enrollment.** Both output 512 values, but their feature spaces are different. Existing R50 files and enrollment embeddings must be retained rather than relabeled or converted. Compare accuracy on representative held-out footage before selecting the lightweight recognizer; lower model size alone does not establish a particular speedup or camera FPS.

## Native detector batches

`BatchSCRFD` accepts one to four preprocessed images per ONNX invocation and decodes each image separately. It uses `det_10g_batch.onnx` or `scrfd_2.5g_batch.onnx`, whose derivation and checksums are recorded in `models/batch_manifest.json`. The original convolution weights are unchanged.

The original SCRFD heads transpose features to **H,W,B,C** before flattening to `[-1,C]`. Changing only the model's input batch dimension would interleave images and is unsupported. `scripts/prepare_batch_models.py` changes all nine head transposes to **B,H,W,C**, reshapes to `[0,-1,C]`, and preserves dynamic batch metadata. Height and width use distinct dimension symbols; the original shared `?` symbol incorrectly implies equal spatial dimensions to TensorRT. The script verifies raw head outputs and decoded boxes/keypoints/scores against the original graphs for batches 1–4, repeated and distinct image variants, at 640×640, 320×320, and 512×288.

`BatchPersonDetector` uses the already dynamic YOLO11n graph. Each frame has independent letterboxing, inverse coordinate mapping, person-class filtering, and NMS. No detection can be shared between batch slots. Its CPU decoded-output parity was checked against independent calls on distinct public image variants. These are numerical execution checks, not live GPU throughput or recognition-accuracy measurements. Batch graph preparation needs the development-only `onnx` package; the camera runtime uses ONNX Runtime alone.

Both native batch adapters expose CPU `prepare(frame)`, inference-only `infer_prepared_batch(prepared)`, and CPU `finish(payload)` stages. Camera callers can prepare and decode independently while the model worker combines ready tensors into one native invocation. Payloads retain only their own raw output views and immutable image geometry, keeping camera coordinates separate without retaining source frames after inference.

## Execution providers

The default application setting is `device: auto`: it prefers CUDA when advertised by ONNX Runtime and otherwise selects CPU. If CUDA session initialization fails, auto mode warns and retries model initialization on CPU. Explicit `device: cuda` fails when CUDA is unavailable or cannot initialize. The model adapters themselves enforce requested provider activation; the application logs the active providers. An inference failure after initialization produces an actionable error rather than changing devices midstream.

Install a compatible GPU runtime only after verifying the target machine's driver/CUDA requirements. `device: cpu` is useful for diagnosing runtime setup. A compatible graph still needs a real-video accuracy and speed evaluation; architecture tests do not establish model accuracy or a latency target.
