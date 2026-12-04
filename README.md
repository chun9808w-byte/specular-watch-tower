# Specula · Vision Console

A local Python foundation for a competition demo:

**Using Specula-Windows.zip?** Follow [START_HERE.md](START_HERE.md): **Extract All**, then **Run.cmd**. First launch downloads Python and CPU dependencies locally; internet is required once, and no global Python installation is needed. Keep that console open and wait for setup to finish. **Run-CUDA.cmd** explicitly prepares optional CUDA support. TensorRT setup is retired. NVIDIA execution still needs a compatible GPU and driver. **Transfer.cmd** creates another lightweight ZIP with your settings and records; `Transfer.cmd -Offline` explicitly creates a larger archive with a prepared runtime.

**Session optimization:** [in-memory sessions, expiry-only SQL, cache-first re-linking, and browser overlays](docs/SESSION_PIPELINE.md).

**Lab modules:** [student/staff profiles, class permissions, recent presence, equipment zones, Armed Mode, and Telegram incidents](docs/LAB_MODULES.md). The existing dashboard design is retained.

The [local control dashboard](docs/DASHBOARD.md) adds management for up to 10 cameras, browser face enrollment, CPU/CUDA switching, performance controls, and activity export. [Track verification and supervisor reviews](docs/SUPERVISION.md) add daily attendance, recognition locking, unknown-person cooldowns, cropped review images, and optional background webhook delivery. For manual development setup, install and start it from PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[cpu,web,dev]"
.\.venv\Scripts\python.exe -m chokepoint dashboard --config config.example.yaml --port 8765
```

Then open [http://127.0.0.1:8765](http://127.0.0.1:8765). The recommended setup ZIP uses `Run.cmd` or the optional `Run-CUDA.cmd` instead; those launchers prepare their own local Python. Model weights are needed to start recognition; camera registration and dashboard settings work before weights are installed.

```text
Webcam / video / RTSP
  -> person detector -> ByteTrack body IDs (120-frame buffer)
  -> SCRFD on upper-body crops of unlocked bodies only
  -> five-point alignment -> MobileFaceNet embedding -> tracklet EMA
  -> gallery match -> lock the name to the body ID
  -> red unrecognized body or green recognized body in the preview
```

CPU and NVIDIA CUDA execution can be selected at startup. ByteTrack runs on CPU. When every visible body is locked, the face detector and recognizer are skipped. A locked body keeps its name while its track remains active even when its face is hidden. Body IDs can switch between people, and a first-match lock can be incorrect; calibrate and test with consenting participants before relying on the result. Green indicates identity recognition, not an access-permission decision.

### Tapo PTZ cameras

Add the camera using its RTSP address and local camera account. Open its PTZ controls, enable PTZ, and use **Check connection** to inspect available ONVIF presets. Set the home preset ID to an existing doorway preset created in the camera app. Manual arrows and the home button work independently of automatic tracking. Enable auto-tracking only when ready for the camera to move; manual input pauses automatic movement briefly. The motor's exact travel depends on the camera's ONVIF calibration. Recognition pauses during movement and its settling period.

Auto-tracking uses the model's face and body track IDs. When a face is hidden, it follows the upper body using the last known face offset when available. If a target leaves view near an edge while moving outward, it searches in that direction for at most three seconds and three small steps. It cannot locate a person who was never seen or infer a position beyond the camera's field of view. The PTZ dialog shows whether it is following a face, following a body, or searching. Recognition locks stop that person being an automatic target.

The C200 can advertise degree-valued relative movement ranges even under ONVIF's generic space name. Automatic unit selection handles that model's degree ranges directly; other cameras retain normalized calibration. `relative_move_units` can override automatic selection if a camera requires manual calibration.

The portable setup downloads the camera-control libraries on first run. Credentials stored in camera addresses and enrolled records are included in a transfer ZIP when records are selected, so keep that ZIP private.

This is an uncalibrated competition baseline. Real model accuracy, GPU inference, and RTSP camera behavior still need validation on the target machine. The dashboard records attendance from confirmed matches and creates unrecognized-person reviews; it does not operate access controls or implement liveness detection. No tracking latency target, including `<0.5 ms`, has been established.

## Windows quickstart

Use PowerShell with Python 3.11. Run commands from this repository. Explicit virtual-environment executables avoid PowerShell activation-policy changes.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[cpu,dev]"
Copy-Item config.example.yaml config.local.yaml
.\.venv\Scripts\chokepoint.exe doctor --config config.local.yaml --device cpu
```

The initial doctor report will identify missing models until the next step is complete. ONNX Runtime on Windows requires the Microsoft Visual C++ runtime; see the [official installation instructions](https://onnxruntime.ai/docs/install/).

For a source checkout without weights, install the cataloged SCRFD 2.5G, MobileFaceNet, and YOLO body-detector models under `models/`, matching `config.local.yaml`. Portable release ZIPs include the cataloged weights. InsightFace publishes separate terms for code and pretrained weights; check the [official licensing statement](https://www.insightface.ai/) and your competition rules. See [model contracts](docs/MODELS.md) before substituting another export or AdaFace checkpoint.

Enroll volunteers using several clear, single-face images per identity, preferably captured in a separate session from the evaluation clips:

```text
data/enrollment/
  student_001/
    front.jpg
    slight_turn.png
  student_002/
    front.jpg
```

```powershell
.\.venv\Scripts\chokepoint.exe enroll --config config.local.yaml --input data/enrollment
.\.venv\Scripts\chokepoint.exe run --config config.local.yaml --device cpu --source 0
```

Enrollment requires exactly one confident detected face and skips unreadable images and faces failing the quality gate. `--append` adds accepted samples to an existing compatible gallery. Keep an enrollment copy if rebuilding the gallery after changing recognition weights or preprocessing. Its fingerprint prevents mixing incompatible embedding spaces.

Run a repeatable recorded-video check without opening a preview window:

```powershell
.\.venv\Scripts\chokepoint.exe run --config config.local.yaml --source demo.mp4 --no-display --max-frames 300
```

## Switching CPU and GPU

`--device cpu` forces CPU inference. `--device cuda` requests NVIDIA CUDA and fails if the provider cannot be used. `--device auto` selects CUDA when available, otherwise CPU; if CUDA initialization fails, it warns and retries model initialization on CPU. Inference errors during a running stream stop the run. Inspect `doctor` and startup provider logs; a listed provider alone does not establish successful GPU execution.

The `cpu` extra installs the CPU runtime. To replace it with the `gpu` extra:

```powershell
.\.venv\Scripts\python.exe -m pip uninstall -y onnxruntime onnxruntime-gpu
.\.venv\Scripts\python.exe -m pip install -e ".[gpu,dev]"
.\.venv\Scripts\chokepoint.exe doctor --config config.local.yaml --device cuda
.\.venv\Scripts\chokepoint.exe run --config config.local.yaml --device cuda --source 0
```

The GPU extra installs [ONNX Runtime GPU 1.23.2](https://pypi.org/project/onnxruntime-gpu/1.23.2/) with its NVIDIA CUDA dependencies and pins cuDNN **9.10.2.21**, which was verified on the GTX 1660 Ti. Newer cuDNN 9.27 failed an ArcFace convolution on this machine. The application loads the installed NVIDIA libraries using ONNX Runtime’s [official preload API](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#preload-dlls) and process-local DLL search paths. A compatible NVIDIA driver is still required; system PATH and driver settings are not changed. The extra downloads substantial NVIDIA libraries. Do not install both CPU and GPU extras together: the two runtime distributions expose the same Python module.

The GPU package also provides CPU execution. Automatic setup uses `.runtime-env/auto-gpu` and `.runtime-env/auto-cpu`; optional offline bundles use `runtime/gpu` or `runtime/cpu`. Use `Run.cmd` for CPU mode or `Run-CUDA.cmd` for explicit NVIDIA CUDA execution. Saved TensorRT settings migrate to CPU. Earlier development benchmarks used a separate environment under `runs/performance/gpu-env`; see [measured performance](docs/PERFORMANCE.md) for historical results and reproduction steps. To restore a CPU-only development environment:

```powershell
.\.venv\Scripts\python.exe -m pip uninstall -y onnxruntime onnxruntime-gpu
.\.venv\Scripts\python.exe -m pip install -e ".[cpu,dev]"
```

## Camera, ROI, and output

Put the RTSP URL into an environment variable to keep credentials out of the YAML and command arguments:

```powershell
$env:CHOKEPOINT_SOURCE = 'rtsp://USERNAME:PASSWORD@CAMERA_HOST:554/STREAM_PATH'
.\.venv\Scripts\chokepoint.exe run --config config.local.yaml --device auto
Remove-Item Env:CHOKEPOINT_SOURCE
```

Live capture keeps a bounded latest-frame slot, discarding queued frames rather than processing an ever-growing backlog. A reconnect resets tracking and embedding history. Files are processed sequentially. Timeouts and reconnect limits are configurable; verify support with your camera/backend.

`roi` is a normalized polygon in `[0,1]` coordinates. A face's **box center** must be inside it. Detection still runs over the full frame; this filter does not crop the model input or provide an ROI inference speedup. Quality thresholds and recognition thresholds in the example are starting points. Five-landmark yaw and pitch ratios are geometric proxies, while roll is an eye-line angle.

The configured CLI JSONL output contains one observation record per processed frame, including session UUID, stream epoch, face tracks, current quality results, and stage timings. Combine session, epoch, track ID, and visible-continuity generation when grouping observations. Similarity is cosine similarity, not a probability; a confirmed label is a provisional result of repeated matches under the configured thresholds. Empty galleries remain `PENDING`, and rejected or ambiguous embedding matches withhold identity. A continuous authorized track can retain its result while recognition is locked; inspect `status`, `quality`, `recognition_locked`, and `embedded`. CLI JSONL excludes internal EMA vectors. Dashboard attendance/review records are stored separately in SQLite.

Use volunteer enrollment and limit access to face images, embeddings, and identity logs. Data stays local unless a supervisor webhook is configured; that receiver gets review metadata and a bounded vertical person-context JPEG, never embeddings.

## Development and evaluation

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check .
```

Tests exercise decoding contracts, metadata preservation, quality rejection, gallery compatibility, and tracklet decisions using synthetic inputs. Passing these tests does not measure real-world recognition accuracy. Follow the [evaluation plan](docs/EVALUATION.md) before reporting competition results.

`requirements-cpu.lock.txt` records the validated Python 3.11 Windows CPU development environment. For an exact reinstall, install that file, then install this project with `pip install -e . --no-deps`. Use the GPU extra instructions above when switching runtime distributions.

| Path | Purpose |
| --- | --- |
| `src/chokepoint/models.py` | SCRFD decoding, alignment, ONNX recognition |
| `src/chokepoint/tracking.py` | ByteTrack adapter preserving current landmarks |
| `src/chokepoint/quality.py` | Quality checks and pose proxies |
| `src/chokepoint/identity.py` | Gallery storage/matching and tracklet EMA |
| `src/chokepoint/config.py` | Validated YAML configuration |
| `src/chokepoint/device.py` | ONNX provider selection |
| `src/chokepoint/capture.py` | Capture, latest-frame buffering, reconnects |
| `src/chokepoint/pipeline.py` | Detection-to-observation processing |
| `src/chokepoint/cli.py` | Doctor, enrollment, and run commands |
| `tests/` | Model-free regression checks |

Model, gallery, log, and local video paths in YAML resolve relative to the configuration file's directory. Video paths passed with `--source` or the environment variable resolve against the working directory. CLI source settings take precedence over the environment variable, which takes precedence over YAML.
