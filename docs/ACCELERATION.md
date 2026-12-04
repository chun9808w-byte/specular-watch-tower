# Reducing inference load

The CPU profile targets a smooth 18-20 FPS preview while sampling heavier inference every third frame. Actual preview throughput must be measured on the target camera and computer; the 15+ FPS goal is not yet verified live.

## CPU controls

Run.cmd and fresh dashboard settings use CPU, one active camera, 20 FPS frame pacing and preview, stride 3, 416 x 416 detector inputs, SCRFD 2.5G and MobileFaceNet. CPU ONNX sessions use four intra-operation threads, one inter-operation thread, full graph optimization and disabled thread spinning. Motion gating and multi-camera batching are off in this profile.

Open Performance to adjust the capture rate, preview rate, inference stride and detector dimensions. The CPU preset stages these settings until Apply changes. Preview publication is separate from inference. Watch Preview FPS and AI FPS independently, plus stride skips and queue drops. The optional older 4 FPS preset uses stride 1 and motion gating; balanced and accuracy presets also use stride 1.

## Motion gating on the CPU

Under **Advanced → Motion gating**, the default algorithm is **MOG2** adaptive background subtraction with shadow detection disabled. **absdiff** is also available. Both use a blurred grayscale image reduced to at most 320 pixels wide and 180 pixels high with the default settings.

The gate compares the current image with its previous image and with the last inference image. Keeping the latter reference catches gradual changes that a previous-frame comparison alone could miss. Default settings require 1% changed pixels, run three initial warmup frames, hold inference for one second after movement, and force a scan at least once per second while otherwise idle.

An idle decision means only that this image can skip model inference. It never proves that a room is empty. A visible face/body track bypasses gating, including a person who stands still or still needs face verification. Armed Mode also forces fresh scans. A motion skip does not add recognition evidence, refresh a person's last-seen timestamp, or create identity events. Reconnects and source-size changes reset the gate.

Check motion-skipped frame counts together with actual inference FPS. Savings depend on how much of the scene is genuinely idle; a busy room will continue to run the detectors.

## Lighter face models

The **Model profile** selector offers three prepared choices:

| Profile | Detector / recognizer | Enrollment effect |
|---|---|---|
| Standard | SCRFD-10G / ArcFace R50 | Keeps a compatible R50 gallery |
| Faster detection | SCRFD-2.5G / current recognizer | Changes only the detector; existing face embeddings remain compatible |
| Edge | SCRFD-2.5G / MobileFaceNet | Uses a separate `gallery_mbf.npz`; requires fresh enrollment |

The models are actual verified ONNX weights, with provenance in `models/edge_manifest.json`. MobileFaceNet and R50 both produce 512-D vectors, but their feature spaces are different. Existing R50 embeddings must not be reused as MobileFaceNet enrollment or overwritten. The detector-only profile is useful for testing reduced detection cost while preserving the existing recognition gallery.

Smaller models can change small-face detection and matching accuracy. Evaluate representative walking clips, lighting, camera distances, and held-out identities. Model size or FLOP ratios are not measured GPU latency or end-to-end camera FPS. See [model contracts](MODELS.md).

## Native batches from several cameras

Under **Advanced → GPU batching**, enable native detector batching, with a maximum size of **4** and default wait of **5 ms**. Ready camera workers can share one detector invocation. A partial batch is flushed after the short wait, so one offline or slow camera does not hold the other cameras until a full batch is available. The queue is bounded; timeout and shutdown paths release waiting camera callers.

Each camera retains its own ByteTrack IDs, quality/EMA state, appearance cache, and source-coordinate decoding. Grouping detector inputs never merges identities or applies one camera's boxes to another camera. Recognition and policy decisions still run against the correct camera state and current gallery.

CPU image preparation and per-image coordinate/NMS decoding run on the camera callers. The shared batch worker handles the prepared tensors in one model invocation, rather than serializing every camera's CPU preparation behind that worker. Face and body requests are submitted before waiting for either result. Tracking, session changes, and recognition decisions remain protected by the current pipeline generation and gallery; stopped or replaced camera work cannot publish stale results.

Short batch deadlines use `time.perf_counter()` so a Windows clock with an approximately 15.6 ms `monotonic()` tick does not quantize the 5 ms wait. This corrects deadline precision; it is not a speed guarantee.

The prepared SCRFD batch graphs preserve image slots through every output head. The original heads use H,W,B,C before flattening; changing only the input batch dimension would mix images. The derived graphs use B,H,W,C and `[0,-1,C]`, with unchanged learned weights. Their raw outputs and decoded faces passed CPU parity checks against the original graphs for batches 1–4, repeated and distinct images, at square and rectangular input sizes. YOLO11n already has a native dynamic batch axis. See `models/batch_manifest.json` and [the model contract details](MODELS.md#native-detector-batches).

Batch size 4 does not mean 4× speed or 24 FPS on each of four cameras. A batch's aggregate frames divided by its latency is aggregate detector capacity. End-to-end per-camera FPS also includes waiting, body detection, recognition, decoding, preview work, and frame pacing. Compare the same model, input size, active camera count, and scene after warmup.

## Optional CUDA

Run-CUDA.cmd explicitly prepares CUDA when a compatible NVIDIA GPU and driver are available. TensorRT setup and dashboard choices are retired. Saved TensorRT device settings migrate to CPU, and new portable releases omit TensorRT libraries. Existing installations and compiled caches are preserved. Historical GPU benchmark records are not evidence of current CPU throughput.

## What to measure

Record incoming, processing, and preview FPS separately, along with p95 face/body inference, recognition, model wait, JPEG time, local frame age, motion skips, and observed batch sizes. Use the same footage for comparisons and distinguish cached still-image tests from live streams. See Sessions for current durable attendance behavior. See [the performance record](PERFORMANCE.md) and [evaluation plan](EVALUATION.md) before reporting competition results.
