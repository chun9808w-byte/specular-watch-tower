# Face and body tracking

Body tracking is optional. It adds a person detector before the existing SCRFD and ArcFace steps:

```text
Frame → YOLO person boxes → ByteTrack body IDs
      → SCRFD faces → one-to-one face/body association → quality gate → ArcFace
```

A face must match an unambiguous body's upper region. A face's overlap relative to its own area is useful here; ordinary face/body IoU is small even for a correct pair. Crowded or uncertain pairings are rejected.

## Enable it

1. Start the updated backend with your usual launcher. An older server already running in memory needs a normal manual restart when you are ready; refreshing the browser updates its frontend only. The existing server has been left running.
2. Open **Performance → Advanced → Body tracking**. Enable **Track person bodies**, use `models/yolo11n.onnx`, and start with width/height `640 × 640`.
3. Apply changes. Applying pipeline settings restarts active camera workers and clears their track history. Check each camera's status afterward.
4. To try appearance hints, open **Appearance re-link**, enable **Enable appearance candidates**, and use `models/osnet_x0_25.onnx`. Body tracking must also be enabled.

The CPU / Auto / NVIDIA CUDA selector applies to the face, person, and appearance models. Camera inference uses ONNX Runtime; PyTorch is used for export tooling, not required by the dashboard runtime.

## What the labels mean

| Label | Behavior |
|---|---|
| **Face needed** · yellow | A body is tracked, but there is no usable face yet. Facing away alone does not create an unknown-person alert. |
| **Verifying** · yellow | A fresh face is collecting accepted recognition evidence. The existing quality gate, EMA, gallery matching, and live-session matching still apply. |
| **Verified · body tracking** · green | A face verified this visible body. Turning away retains the identity on the current body track and skips further ArcFace calls when identity locking is enabled. |
| **Appearance match · face needed** · yellow | Clothing features suggest a previous person. The hint does not display a name or authorize the new body. A clean face must confirm it. |
| **Unrecognized · review** / **Access denied** · red | The normal confirmed-unknown or permission policy applies. Default unknown confirmation still requires five accepted face crops; body detections do not count as face evidence. |

The large box follows the body. A dashed small box marks an associated face from the same frame. Dashboard drawing remains a browser overlay over the raw preview image.

## Occlusion and appearance hints

An identity lock lasts only while the tracked body remains visible and unambiguous. If a pillar fully hides the person, the identity lock is cleared. ByteTrack may later reuse an ID or allocate a new one; neither establishes that person's identity. Heavy body overlap also clears locks to reduce identity swaps during crossings.

Optional OSNet hints use a bounded, camera-local RAM cache seeded only by face-verified bodies. Defaults are a **30-second TTL**, **256 entries**, sampling every **10 processed frames**, cosine threshold **0.85**, and best/second-best margin **0.10**. Similar clothes, changing light, and pose can produce misleading matches. An identity already visible on another body is excluded. Reconnecting or restarting clears the appearance cache. Hints never create sessions, attendance, or identity alerts by themselves.

The existing **15-minute identity-session cache** is separate: it stores face identity embeddings and can re-link a new body after a clean face match. Its SQL summary timing is unchanged.

## ROI, security, and performance

YOLO tracks bodies across the full frame. The recognition ROI and frame-edge margin still filter eligible SCRFD faces, so a verified body can continue being tracked after its face leaves the recognition area. They do not crop YOLO's input. Registration still uses face images and ArcFace embeddings.

Armed Mode and restricted zones reuse the current YOLO body boxes, avoiding a second HOG detector pass. Security sampling rate and incident cooldowns still apply. Zone checks use body foot points; a denied body can remain subject to zone checks while facing away. Appearance hints remain unidentified.

Body mode adds YOLO inference for every processed frame. Optional appearance sampling adds OSNet calls. Verify-once saves repeated ArcFace work, but SCRFD and YOLO continue running. Inspect **Stage timings & skipped frames → Body detect / Body Re-ID** and measure all intended cameras before the demo. This change does not establish 24 FPS per camera or a live recognition-accuracy result.

## Models and provenance

The prepared models are YOLO11n (COCO person class) and OSNet x0.25 trained for Re-ID on MSMT17. Exact source revisions, export settings, checksums, and model terms are recorded in [the body model manifest](../models/body_manifest.json).

YOLO uses a float32 RGB input with centered letterboxing and `/255`, producing raw class probabilities and boxes; embedded-NMS, segmentation, and pose exports are unsupported. OSNet uses RGB body crops resized to `128 × 256` (width × height), ImageNet normalization, and L2-normalized feature outputs.

References: [official YOLO11 documentation](https://docs.ultralytics.com/models/yolo11/), [Ultralytics export documentation](https://docs.ultralytics.com/modes/export/), and [the OSNet author's Torchreid repository](https://github.com/KaiyangZhou/deep-person-reid). Model and dataset terms remain separate from this project's application code.
