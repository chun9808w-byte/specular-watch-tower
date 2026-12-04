# Performance measurements

## Final-source four-worker TensorRT test — 2026-11-03

The final source uses `time.perf_counter()` for short batch deadlines and elapsed request times. On this Windows Python build, `time.monotonic()` has an approximately 15.6 ms tick, which is too coarse for the intended 5 ms batch wait. This change makes batch timing precise; it does not guarantee a throughput increase.

With that correction, four cached camera workers averaged **24.51–24.56 actual AI FPS**, but their lowest five-second windows were **22.73 FPS**. Continuing synthetic R50 extraction reduced throughput to **19.19 FPS**, with lowest windows of **18.80–18.94 FPS**. **The requested minimum of 24 FPS has not been established, even in these cached tests.** Live camera throughput also remains unverified.

| Final-source case | Actual AI FPS per worker | Lowest five-second FPS across workers | Synthetic R50 calls |
|---|---:|---:|---:|
| Detection/body tracking, no accepted recognition crops | 24.51–24.56 | 22.73 | 0 |
| Continuing R50 work every three cycles per worker | 19.19 | 18.80 | 512 |

Both cases used SCRFD 2.5GF at 512 × 288, YOLO11n at 640 × 384, TensorRT FP32, batch sizes up to four, and 30-FPS processing/preview limits. They used five seconds of warmup and approximately 20 seconds of measurement on the same RAM-only repeated 1080p snapshot. Motion gating and body appearance Re-ID were disabled. All model queues observed batches of four and zero batch failures. The steady run processed 1,968 image slots per detector; the recognition-load run processed 1,536 slots per detector. Reports: [final-source steady](../runs/performance/camera-manager-precise-trt-steady.json) and [final-source recognition load](../runs/performance/camera-manager-precise-trt-recognition-load.json).

The recognition workload executes the actual R50 graph on synthetic landmarks, without real accepted face crops, enrollment matching, or identity observations. CPU test activity may have overlapped the recognition-load measurement; the difference from earlier measurements cannot be attributed solely to the clock correction. No additional controlled comparison was performed. These figures measure cached compute capacity, not live transport/decode, recognition accuracy, or an occupancy guarantee.

## Earlier four-worker TensorRT tests — before clock correction

Before the clock correction, the updated four-worker scheduler reached **25.70–25.80 actual AI FPS per worker** with SCRFD 2.5GF at **512 × 288**, YOLO11n body tracking at **640 × 384**, TensorRT FP32, and native detector batches up to four. Its lowest measured five-second windows were **25.40–25.60 FPS**. Adding continuing ResNet-50 recognition compute reduced the rate to **23.15–23.30 FPS**, below the requested 24-FPS minimum. These historical figures describe the preceding source version, not the final source or a current FPS guarantee. Use the final-source measurements above when assessing the current build.

Each case used four actual camera-manager workers fed a RAM-only repeated 1920 × 1080 snapshot, five seconds of warmup, and approximately 20 seconds of measurement. Native face and body sessions used ONNX Runtime GPU 1.23.2, TensorRT 10.9, FP32, a 512 MiB builder workspace, batch sizes 1–4, and a 5 ms batch wait. Motion gating and body appearance Re-ID were disabled for this comparison. The hardware is the GTX 1660 Ti / Ryzen 5 5600G described below. Preview throughput approximately equaled processing throughput.

| Face input / body input | Processing / preview limit | Actual AI FPS per worker | Lowest five-second FPS across workers | Additional R50 work |
|---|---:|---:|---:|---|
| 640 × 640 / 640 × 640 | 24 / 24 | 14.65–15.00 | 14.00 | None |
| 640 × 384 / 640 × 384 | 24 / 24 | 21.73–21.78 | 20.60 | None |
| 512 × 288 / 640 × 384 | 30 / 30 | **25.70–25.80** | **25.40** | None |
| 512 × 288 / 640 × 384 | 30 / 30 | **23.15–23.30** | **22.53** | One synthetic aligned embedding every three processing cycles per worker |

Reports: [square inputs](../runs/performance/camera-manager-prepared-trt-4x640.json), [wide 640 inputs](../runs/performance/camera-manager-prepared-trt-4x640x384.json), [512 face / 640 body inputs](../runs/performance/camera-manager-prepared-trt-face512-body640wide.json), and [continuing recognition load](../runs/performance/camera-manager-prepared-trt-recognition-load.json). These local reports are excluded from portable releases.

The last case ran the real R50 graph 621 times during the measured interval, using synthetic landmarks on the cached image. It created no identity observations. All four cases had empty temporary galleries and no real quality-approved face crops, so the no-extra-recognition rows do not demonstrate face verification or measure identity locking. The steady detector cost is relevant after verification has stopped embedding extraction; a crowded scene or many new, unverified faces can cost more. Smaller face inputs can miss distant or small faces; evaluate representative walking footage before choosing them for deployment.

The scheduler performs CPU preprocessing and coordinate/NMS decoding on the camera callers, with only tensor inference on the shared batch workers. It submits face and body jobs before waiting for either, allowing those requests to overlap without serializing all camera preparation behind a single queue. Each camera retains independent tracking and recognition state. In the fastest case, face inference processed 2,060 image slots in 604 calls and body inference processed 2,060 slots in 579 calls; both observed batches of four and zero batch failures. A batch of four is therefore real, but not every call is a full batch.

Rectangular TensorRT inputs use distinct height/width graph dimensions and explicit profiles spanning batch 1 through 4 at the configured spatial dimensions. Engine cache directories include the exact graph-byte hash and effective provider-options hash. An earlier cold-build rectangular trial rebuilt profiles during measurement and stalled; its report is explicitly marked invalid and is excluded from this table.

The operating goal stays at **at least 24 processed FPS per camera**. A 30-FPS upper limit gives the faster configuration scheduling headroom; it is not a 30-FPS claim. The optional 4-FPS preset remains separate. These tests exclude live camera transport and decoding, changing illumination/pose, populated-gallery matching, Telegram delivery, and browser-render latency. They establish cached compute capacity only.

## Earlier baseline — 2026-10-31

The earlier four-camera 1080p live baseline at a 640 × 640 detector averaged **13.72–13.77 processed FPS per camera** over 20 seconds. A separate four-worker cached test at 512 × 288 averaged **20.90–20.95 FPS per worker** with tracking, quality checks, previews, and synthetic ArcFace load. The four-camera 24-FPS-per-camera target had not been achieved in that configuration. Live testing of the smaller size was prevented when all four original camera addresses became unreachable; the user chose to finish with cached results. The original 640 × 640 detector setting was restored at that time. The newer TensorRT results above supersede the cached throughput baseline, without establishing a live 24-FPS result.

The earlier two-worker cached dashboard test sustained **27.53 processed FPS per worker**, with the lowest measured rolling five-second windows at **27.20 FPS**, retaining the 640 × 640 detector and producing approximately 27.5 preview frames per second. It included additional real ArcFace computations at the configured cadence, using synthetic landmarks on a cached frame with no detected faces. That result applies to two workers, not four; see the two-worker comparison below.

In the earlier single-frame stage benchmark, processing capacity increased from **9.79 FPS on CPU to 51.52 FPS on the GTX 1660 Ti**, a **5.26×** increase. That measurement excluded capture, previews, and frame pacing. The original live CPU dashboard delivered **9.52 FPS at its configured 10-FPS limit** and about **12 FPS** after raising that limit. Formal live GPU throughput remains unverified because the phones stopped responding and the user chose cached-frame testing.

## Machine and scope

| Component | Measured configuration |
| --- | --- |
| CPU | AMD Ryzen 5 5600G, 6 physical cores / 12 logical processors |
| GPU | NVIDIA GeForce GTX 1660 Ti, 6144 MiB VRAM, compute capability 7.5 |
| NVIDIA driver | 610.88 |
| Python / OS | Python 3.11.0, Windows x64 build 10.0.26200 |
| System memory | 15.87 GiB reported usable RAM |
| Original CPU environment | `.venv`, ONNX Runtime 1.31.1, CPU execution provider |
| Isolated GPU environment | `runs/performance/gpu-env`, ONNX Runtime GPU 1.23.2 |
| GPU libraries verified | CUDA runtime 12.9.79, cuBLAS 12.9.2.10, cuDNN 9.10.2.21 |
| Detector / recognizer | SCRFD-10GF at 640 × 640 / ArcFace `w600k_r50.onnx` |

The original baseline and device measurements used one 1920 × 1080 camera scene with at most one observed face and **zero enrolled identities**. The newer two-worker comparison repeats a different, zero-face cached frame and adds explicitly synthetic recognition compute. These tests measure processing performance, not identification accuracy, crowded-scene behavior, or the load of ten active cameras. An empty gallery also omits the cost and decisions of searching a populated enrollment gallery. No raw frames, face crops, or embedding values were saved by the benchmarks.

The complete GPU package versions, model hashes, driver information, and successful kernel-placement profiles are referenced by [gpu-setup.json](../runs/performance/gpu-setup.json). The reproducible package freeze is [gpu-setuprequirements.txt](../runs/performance/gpu-setuprequirements.txt). Reports live under ignored `runs/performance/`; they are local measurement artifacts rather than bundled source files.

## Original live-camera baseline

The capture-only check decoded **144 frames in 6.016 seconds: 23.94 FPS**, without model inference. This is a short sequential MJPEG decode measurement; decoder buffering can affect the observed rate. Source: [capture-benchmark.json](../runs/performance/capture-benchmark.json).

Each dashboard case used a 3-second warmup followed by approximately 12 seconds of observation. Throughput comes from the camera's processed-frame counter. The pipeline column averages the latest reported pipeline timings sampled once per second; it is not a distribution of every processed frame or camera-to-screen latency.

| CPU dashboard case | Processing limit | Preview limit | Observed processed FPS | Mean sampled pipeline time |
| --- | ---: | ---: | ---: | ---: |
| Original configuration | 10 FPS | 5 FPS | **9.52** | 80.13 ms |
| Raised processing limit | 30 FPS | 5 FPS | **11.87** | 81.96 ms |
| Raised processing and preview limits | 30 FPS | 10 FPS | **12.00** | 75.89 ms |

The 30-FPS limit is above the measured CPU capacity in these runs; it does not establish a 30-FPS result. The small difference between the last two cases does not establish that increasing preview frequency improves performance. These short, sequential live-scene runs contain normal variation.

The original saved settings and active-camera state were restored after the baseline comparison. Configuration/provider evidence is in [baseline.json](../runs/performance/baseline.json); observations and restoration status are in [dashboard-benchmark.json](../runs/performance/dashboard-benchmark.json).

## CPU thread and detector-size comparison

The CPU matrix used ONNX Runtime 1.31.1 and OpenCV 4.14.0 on one cached 1920 × 1080 camera frame. Each variant had 5 warmup runs and 30 measured runs. OpenCV used one thread; ONNX Runtime used sequential execution, one inter-op thread, full graph optimization, and its normal worker spinning behavior.

At a 640 × 640 detector input:

| ONNX intra-op threads | Detector p50 / p95 | Aligned recognizer p50 / p95 |
| --- | ---: | ---: |
| 1 | 253.66 / 269.35 ms | 110.41 / 112.63 ms |
| 2 | 199.23 / 212.37 ms | 90.41 / 93.99 ms |
| 4 | 115.43 / 123.08 ms | 52.60 / 54.54 ms |
| 6 | **85.08 / 88.57 ms** | **39.99 / 42.98 ms** |
| Automatic (`0`) | 85.57 / 88.67 ms | 40.38 / 64.46 ms |

Six threads and automatic selection had similar detector throughput in this run. Reducing the thread count slowed this model on this CPU; it did not provide a performance improvement.

The detector export has dynamic spatial dimensions, and all three tested sizes executed successfully. With six intra-op threads:

| Detector input | Mean detector time | Detector p50 / p95 | Detector-only capacity |
| --- | ---: | ---: | ---: |
| 640 × 640 | 85.40 ms | 85.08 / 88.57 ms | 11.71 FPS |
| 480 × 480 | 49.84 ms | 49.50 / 52.65 ms | 20.07 FPS |
| 320 × 320 | 23.93 ms | 23.85 / 26.55 ms | 41.78 FPS |

All variants detected one quality-approved face in this particular frame. That does not establish equal small-face recall, landmark precision, or recognition quality. The lower-resolution figures are stage capacity, not live dashboard FPS. Full matrix, runtime settings, input shape, and hardware metadata: [inference-benchmark.json](../runs/performance/inference-benchmark.json).

## CUDA readiness

One synthetic input was executed through each real model with strict CUDA activation and ONNX Runtime profiling. This was a readiness check rather than an FPS measurement.

| Model | CUDA convolution kernels | CPU convolution kernels | Other CPU execution |
| --- | ---: | ---: | --- |
| SCRFD-10GF | **58** | **0** | 12 shape/slicing nodes: Slice, Gather, Unsqueeze, Concat |
| ArcFace R50 | **53** | **0** | None; its final Gemm also executed on CUDA |

This proves that convolution work reached the GPU rather than silently running on CPU. Initial session-provider enumeration alone would not prove that. Automatic CPU retry after a CUDA execution failure is disabled.

CUDA accelerates the detection and embedding networks. Capture, tracking, quality checks, OpenCV face alignment, EMA, gallery matching, and preview preparation still use CPU resources.

The first cuDNN 9.27 installation failed an ArcFace convolution heuristic on this GPU. Pinning the isolated environment to **cuDNN 9.10.2.21** resolved it. The application's CUDA helper registers NVIDIA wheel DLL directories for the current process and preloads the runtime; no driver, system PATH, or administrator-level toolkit installation was changed. The original CPU environment remains separate.

## Controlled CPU/GPU comparison

CPU and CUDA were measured sequentially inside the same isolated ONNX Runtime 1.23.2 interpreter using the same cached camera frame and model hashes. Each stage had 5 warmup runs and 30 measured runs. The detector remained at 640 × 640; the recognizer used its standard aligned 112 × 112 input. OpenCV used one thread, ONNX intra-op threads were automatic, and runtime spinning remained enabled.

| Stage | CPU p50 / p95 | CUDA p50 / p95 |
| --- | ---: | ---: |
| SCRFD detection and decoding | 85.54 / 89.06 ms | **14.19 / 16.33 ms** |
| Face alignment and ArcFace embedding | 40.95 / 44.84 ms | **6.85 / 7.81 ms** |
| Full processing pipeline | 89.07 / 134.45 ms | **17.49 / 25.41 ms** |

The full pipeline averaged **102.10 ms on CPU versus 19.41 ms on CUDA**, equivalent to **9.79 versus 51.52 frames/second of processing capacity**. It included detection, tracking, quality checks, configured embedding cadence, EMA, and empty-gallery matching. Both variants tracked one quality-approved face on every measured iteration and made 10 embedding calls during the 30 measured pipeline iterations.

These figures exclude camera capture, preview generation, frame pacing, and browser display. They are not a claim that the live camera produces 51.52 FPS. The repeated, quality-approved cached face also differs from the varying face visibility and quality in the earlier live CPU cases, so those rates need not match. Full settings, provider checks, model hashes, and stage results: [device-benchmark.json](../runs/performance/device-benchmark.json).

## Live GPU dashboard

**No live GPU throughput result was obtained.** The phone camera source stopped responding before the first case could reach its running state. Independent connection/read checks also failed outside GPU processing, so this was a source-availability failure rather than evidence that CUDA inference failed. The user chose to continue with the completed cached-frame results.

The attempted benchmark contains an empty `cases` list and confirms restoration of the original settings: [gpu-dashboard-benchmark.json](../runs/performance/gpu-dashboard-benchmark.json). No live GPU FPS, end-to-end latency, or preview smoothness result can be inferred from that attempt. The earlier 23.94-FPS capture check is a previous successful observation, not proof that the camera remained available later.

## Changes prepared for the next live check

The selected next-live configuration is automatic device selection, a **30-FPS processing budget**, and a **30-FPS preview budget**, retaining the 640 × 640 detector. These are configured limits awaiting validation with the camera online. In the verified GPU environment, automatic selection can use CUDA; the original CPU-only environment remains a separate fallback.

The browser preview refresh loop was changed from 100 ms to 33 ms, removing its previous roughly 10-refresh-per-second ceiling. Server-side preview settings now allow up to 30 FPS. These changes permit a faster preview; they do not establish that the camera, network, model, and browser sustain 30 FPS together.

The dashboard API now exposes actual processed and preview FPS, dropped decoded-frame sequences, embedding-call counts, and rolling mean/p95 stage timings over up to 120 recorded samples per stage. The Performance view can separate detection, recognition, model-queue wait, preview encoding, and local decode-to-publish delay when the stream returns. Local decode-to-publish timing starts after OpenCV returns a frame; it excludes earlier camera/network buffering and browser display delay.

On this machine, double-click `Start-GPU-Dashboard.cmd` to use the prepared GPU-capable environment. The original `Start-Dashboard.ps1` and `.venv` still use the separate CPU environment. `requirements-gpu.lock.txt` records the GPU environment for reproducible installation.

Restart the GPU-capable dashboard with its isolated interpreter when needed:

```powershell
.\runs\performance\gpu-env\Scripts\python.exe -m chokepoint dashboard --config config.example.yaml --host 127.0.0.1 --port 8765
```

Only one dashboard process can bind that address and port. The camera can remain stopped until the phone's streaming service is available again. Validate the new budgets, preview refresh, and rolling latency metrics in a fresh live run before reporting an improved live frame rate.

## Two-worker cached dashboard comparison: 24-FPS target

Both phone streams were already in error when the new live measurement began. The user chose cached testing again; [live-24fps-before.json](../runs/performance/live-24fps-before.json) is explicitly marked invalid and must not be presented as a live throughput baseline.

The controlled comparison runs the actual `CameraManager` and two independent pipelines with one shared CUDA model pair. Each case has five seconds of warmup and 30 seconds of measurement. A single 1920 × 1080 cached snapshot remains in RAM and is repeatedly supplied on a scheduled 30-FPS source. Both cases retain a 640 × 640 detector, 30-FPS processing/preview budgets, JPEG quality 80, 960-pixel preview width, and an isolated empty gallery. The before case loads a saved copy of the pre-change runtime; the after case uses the current application. Both model sessions are checked for CUDA before and after inference.

| Runtime / worker | Mean processing FPS | Lowest rolling ≥5-second FPS | Generated preview FPS |
| --- | ---: | ---: | ---: |
| Before, worker 1 | 21.57 | 21.14 | 19.30 |
| Before, worker 2 | 21.57 | 21.14 | 17.90 |
| After, worker 1 | **27.53** | **27.20** | **27.53** |
| After, worker 2 | **27.53** | **27.20** | **27.50** |

The lowest individual approximately one-second windows after the change were 26.57 and 27.00 FPS. Both workers exceeded 24 FPS in every measured window. Aggregate mean processing increased from 43.13 to 55.07 FPS in this comparison. Full counters, windows, provider checks, timing snapshots, runtime module hashes, and limitations are in [cached-runtime-ab.json](../runs/performance/cached-runtime-ab.json).

The snapshot contains **zero detected faces**. To avoid reporting only empty-scene detector throughput, each worker additionally calls the real ArcFace model on synthetic landmarks once every three processed frames. The after case completed 276 and 275 such embedding calls during the measurement. These synthetic calls bypass face quality gating, tracking, EMA, and gallery decisions; they do not establish throughput with actual walking faces or a populated gallery. They add graph/alignment work to the normal zero-face pipeline without fabricating face observations or identities.

Three changes account for the resulting runtime:

- Snapshot copies, preview annotation, resize, and JPEG encoding run outside the shared inference lock. Identity/event publication stays within the gallery transaction, and preview publication checks the current gallery and stop state.
- Frame pacing uses absolute deadlines and short sleeps with cancellation checks. A local timing check found that a requested 20-ms `Event.wait()` averaged approximately 32 ms, while `time.sleep()` averaged approximately 20.5 ms. Python 3.11 uses a [high-resolution Windows timer for sleep](https://docs.python.org/3.11/library/time.html#time.sleep). No busy waiting, process affinity restriction, or global timer-resolution change was introduced.
- Preview scheduling uses paced iteration starts. Inference-completion jitter previously caused unnecessary preview skips even when processing and preview budgets matched.

Intermediate experiments are retained as [preview-only results](../runs/performance/cached-runtime-preview-only-ab.json) and [processing-pacing results](../runs/performance/cached-runtime-processing-pacing-ab.json). Removing the preview lock alone did not meet the target; the pacing correction was necessary. The original OpenCV and ONNX thread choices were retained because isolated thread-count/spinning trials did not demonstrate a gain.

Incoming decoded FPS is now measured independently of processing and displayed in Performance. A live source must supply at least 24 distinct frames per second to allow 24 distinct processed frames per second; use stable 30-FPS feeds for headroom. The cached result does not establish live network/decode throughput, ten-camera capacity, browser display FPS, or recognition accuracy.

To repeat the current two-worker cached compute test while dashboard cameras are idle and a cached snapshot remains available:

```powershell
.\runs\performance\gpu-env\Scripts\python.exe scripts/benchmark_cached_runtime.py --duration 30 --warmup 5 --synthetic-recognition-faces 1 --output runs/performance/cached-runtime-current.json
```

For a live check with both cameras running, without changing their settings:

```powershell
.\.venv\Scripts\python.exe scripts/measure_live_fps.py --duration 30 --interval 1 --cpu --output runs/performance/live-24fps-check.json
```

Camera errors, stops, stream resets, missing cameras, or API failures invalidate the live sustained result. A successful measurement must also be assessed against the required FPS; validity alone does not mean it met 24 FPS.

## Four-camera scaling and detector-size tests

The screenshot's approximately 11.2 FPS on each of four cameras represents about 45 aggregate processed frames per second. Four cameras at 24 FPS require 96 aggregate frames per second. Detection p95 values and GPU utilization alone do not establish the hardware's maximum throughput: CPU preprocessing, quality checks, capture/decode, serialization, and preview work also contribute. A GPU utilization observation near 70% is not proof that more throughput is impossible, nor evidence that the application can meet 96 FPS.

A valid read-only 20-second live baseline measured four running cameras with the original 640 × 640 detector. Mean processing was 13.72–13.77 FPS per camera, with the lowest rolling windows approximately 12.56 FPS. All four configured source addresses were distinct. Camera 1 decoded about 23 FPS during the earlier short observation, while the others decoded about 30 FPS. That first source itself requires improvement to sustain at least 24 distinct processed frames per second. Report: [live-four-640-before.json](../runs/performance/live-four-640-before.json).

The size comparison held the four cached snapshots in RAM, round-robin processed them on one shared strict-CUDA detector/recognizer pair, and used 5 warmup calls plus 40 timed calls per shape. It ran the real pipeline and topped up a compute-only ArcFace embedding on cadence frames when needed. These measurements exclude capture, preview production, and four-worker scheduling. They use the seed configuration and are stage capacity figures, not observed live-camera FPS.

| Detector input | Detection p50 / p95 | Mean controlled pipeline | Pipeline capacity, aggregate |
| --- | ---: | ---: | ---: |
| 640 × 640 | 14.20 / 16.19 ms | 19.80 ms | 50.52 FPS |
| 640 × 384 | 9.28 / 10.03 ms | 13.04 ms | 76.68 FPS |
| 512 × 288 | 6.42 / 6.89 ms | 10.04 ms | 99.62 FPS |
| 480 × 480 | 8.59 / 9.47 ms | 12.30 ms | 81.30 FPS |
| 416 × 256 | 5.41 / 6.17 ms | 9.46 ms | 105.67 FPS |
| 320 × 320 | 5.42 / 6.66 ms | 10.61 ms | 94.24 FPS |

The 320-square case made more real embedding calls, so pipeline timings include different scene-dependent recognition work. All real and synthetic call counts, geometry, per-frame observations, and provider checks are retained in [detector-size-benchmark.json](../runs/performance/detector-size-benchmark.json). Do not treat these figures as equal-accuracy comparisons or divide stage capacity by four to claim live per-camera FPS.

The subsequent actual four-worker cached dashboard test used 512 × 288, the current saved quality/cadence configuration, an empty gallery, 30-FPS source/processing/preview budgets, 960-pixel JPEG previews, 5 seconds of warmup, and 20 seconds of measurement. Each worker repeatedly received the same cached frame, which produced one tracked face rejected by the quality gate. Real recognition calls were zero; one synthetic ArcFace computation was added every three frames. Mean FPS was 20.90–20.95, the lowest rolling ≥5-second windows were 20.40–20.60, and generated preview FPS matched processing. This is approximately 84 FPS aggregate, below the required 96. Report: [cached-4cam-512x288.json](../runs/performance/cached-4cam-512x288.json).

An initial rectangular-input test flooded native logging because the ONNX export retains static 640-square output-anchor metadata despite dynamic spatial inputs. Its [report is explicitly excluded as optimized-size evidence](../runs/performance/cached-4cam-512x288-log-warnings.json). Non-default SCRFD sessions now log errors rather than these repeated warnings; actual input/output shape checks, strict CUDA activation, and failure handling remain enforced. The original weights are unchanged. Default 640-square detector and recognizer logging remain unchanged.

The attempted [live 512 × 288 measurement](../runs/performance/live-four-512x288.json) is invalid: no camera produced a frame, and independent TCP checks timed out for all four original addresses. No improved live FPS can be inferred from that attempt. The user chose cached results, so the original detector settings were restored and offline workers stopped. The user subsequently requested support for the fifth camera; the saved active-camera cap was raised from four to ten, new installations now default to ten, and limit-only updates preserve running workers/models/tracks. This removes a software count limit without asserting ten-camera throughput.

Repeat a four-worker cached test while cameras are idle and a cached snapshot is still available:

```powershell
.\runs\performance\gpu-env\Scripts\python.exe scripts/benchmark_cached_runtime.py --workers 4 --detector-size 512 288 --duration 30 --warmup 5 --synthetic-recognition-faces 1 --output runs/performance/cached-4cam-check.json
```

The parameterized benchmark accepts 1–10 workers and validated rectangular detector inputs. A full four-worker 416 × 256 test and live smaller-input/accuracy tests remain outstanding; the stage-only result does not establish that either meets 24 FPS on all four streams.

## Reproducing the earlier measurements

Run benchmarks sequentially while other inference workloads are idle. Replace `CAMERA_ID` with a registered dashboard camera's ID, never its stream URL. For the in-memory tests, first obtain a cached camera frame and stop camera processing; the scripts retain the input only in memory. `--no-sample-fallback` prevents a missing cached frame from silently changing the test to the public sample image.

```powershell
# Live dashboard: temporarily changes rate limits and restarts workers, then restores settings.
.\.venv\Scripts\python.exe scripts/benchmark_dashboard.py --camera CAMERA_ID --duration 12 --warmup 3

# CPU stage/thread matrix: uses a cached frame with other camera processing stopped.
.\.venv\Scripts\python.exe scripts/benchmark_inference.py --config config.example.yaml --camera-id CAMERA_ID --no-sample-fallback --iterations 30 --warmup 5 --threads 1 2 4 6 0 --sizes 640 480 320

# Fair device comparison: CPU and CUDA use the same isolated ORT 1.23.2 interpreter.
.\runs\performance\gpu-env\Scripts\python.exe scripts/benchmark_devices.py --config config.example.yaml --camera-id CAMERA_ID --no-sample-fallback --iterations 30 --warmup 5
```

The last two scripts report inverse mean stage latency as processing capacity. That value excludes camera capture, preview rendering, frame pacing, and browser display, so it must not be labeled live-camera FPS. Repeated inference on one cached scene also does not measure walking-person accuracy, false acceptance/rejection, or camera-to-screen delay. Use [the evaluation plan](EVALUATION.md) for those experiments.
