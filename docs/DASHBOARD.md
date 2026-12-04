# Local dashboard

The dashboard runs the existing recognition pipeline from a browser on the same computer. It manages up to **10 registered camera sources**, previews frames, shows recognition observations, enrolls identities, and exposes the main pipeline settings. Ten registered cameras does not mean the hardware can process ten streams in real time; measure throughput, capture age, and recognition quality on the intended machine.

## Start on Windows

From PowerShell in the repository, use the existing Python 3.11 virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[cpu,web,dev]"
.\.venv\Scripts\chokepoint.exe dashboard --config config.local.yaml --host 127.0.0.1 --port 8765
```

If `config.local.yaml` does not exist, copy `config.example.yaml` first. Open [http://127.0.0.1:8765](http://127.0.0.1:8765) in a browser. The bundled HTML, JavaScript, and CSS are served locally and require no external frontend CDN. The default state file is `data/dashboard.json`; use `--state` to select another local file.

Model weights must be present before a camera can perform recognition. Follow [the main README](../README.md) and [model contracts](MODELS.md). The web interface can be inspected without weights; real-model accuracy, GPU execution, and RTSP performance still require validation.

For NVIDIA CUDA, stop the server, uninstall both shared runtime distributions, then install the GPU extra:

```powershell
.\.venv\Scripts\python.exe -m pip uninstall -y onnxruntime onnxruntime-gpu
.\.venv\Scripts\python.exe -m pip install -e ".[gpu,web,dev]"
```

The GPU extra installs CUDA libraries and the tested cuDNN pin; the application resolves them for its own process. The settings' CPU, CUDA, and automatic choices select the inference provider; the tracker and quality gate run on CPU. The separately prepared GPU test environment can be launched with `Start-GPU-Dashboard.cmd`; keep `runs/performance/gpu-env` when cleaning benchmark logs.

## Working with cameras

Add a camera name and its source: a webcam index such as `0`, a video path, or an RTSP URL. Start a registered camera to initialize its models and pipeline, and stop it before changing its source or removing it. Check its status and preview before interpreting the observation feed. Recorded videos provide a useful fallback for a competition venue without reliable networking.

For a recording, choose **Add camera → Upload video / local file → Upload a video**, pick a video (up to 2 GiB), and save it. Click **Start** on its card to run the existing body and face tracking models locally on the CPU. Each frame is processed sequentially, so analysis may run slower than playback. The final processed frame stays visible; **Replay** starts the recording again. Editing a saved video keeps it unless you choose a replacement. **Use a local file path** remains available for files already on this computer. Recognition of names requires enrolled reference faces.

For a network camera, select **IP stream (RTSP / HTTP)** in Add camera, then paste its RTSP, RTSPS, HTTP, or HTTPS/MJPEG stream URL. A camera's web settings/login page is different from its video stream URL. Existing saved RTSP sources continue to work.

For phone apps such as IP Webcam, you can paste the base HTTP/HTTPS address, for example `http://PHONE_IP:8080`. On **Start**, the dashboard first checks whether that address supplies video. If it cannot decode a frame, it tries the same address with `/video` once. It saves the corrected address only after receiving a decoded frame and shows a confirmation; later starts use the saved stream address. A working stream at the root stays unchanged. Explicit vendor paths, query strings, and RTSP URLs are not rewritten, and HTTPS is not downgraded. An offline phone or unsupported endpoint still reports a connection/decoding error; enter the camera's full stream URL if automatic detection does not find one.

Use the camera's enabled checkbox to exclude a saved source from Start all. Both registration and the default simultaneous-camera limit are ten. Performance → Maximum active cameras can deliberately set a smaller limit. Existing dashboard state takes precedence over defaults; an older saved four-camera limit remains until changed. The current local installation has been updated to allow ten active cameras.

Each camera has independent tracking and embedding history, while inference shares the face models and any enabled body models. Allowing ten active cameras is a software capacity setting, not a ten-camera throughput guarantee; tune per-camera target FPS after measuring the hardware. Similarity is cosine similarity rather than a probability. A track ID follows a face by default, or a person body in optional body mode; IDs can change after occlusion or switch during association. Confirmed sightings update the live identity-session cache; expiry-only mode writes a summary after its TTL. Optional daily attendance and confirmed-unknown supervisor reviews remain available. This baseline does not operate physical access controls. See [verification, attendance, and webhook setup](SUPERVISION.md).

Performance opens with six common controls and a short live FPS table. Open **Advanced** sections for tuning; the small **?** buttons reveal individual help text. Optional **Body tracking** follows a face-verified person even when their face turns away. **Appearance re-link** provides tentative clothing-based hints that still need face confirmation. These controls require the updated backend and compatible ONNX files; they stay hidden when the frontend is connected to an older running server. See [body tracking setup and behavior](BODY_TRACKING.md).

Applying model, processing, or quality settings to running cameras stops their workers, applies the new values, and restarts them. This resets their tracks and EMA history. Changing only Maximum active cameras can be saved without stopping workers or resetting models/tracks, provided the new limit is not below the currently active count. Confirm camera status before continuing a demonstration, especially after changing models, device, source, or quality thresholds. A recognition model/preprocessing change requires a compatible enrollment gallery.

The detector-size selector includes 640 × 640, 640 × 384, 512 × 288, 480 × 480, 416 × 256, 320 × 320, and Custom. Width and height remain independently editable, and saved custom rectangles round-trip unchanged. These are inference input sizes; changing them does not change the camera's stream resolution. A 640 × 384 input preserves the same 640 × 360 resized content as 640 square for a 1080p widescreen source while removing padding. Smaller widths reduce face pixel detail and require small-face/landmark evaluation.

The ROI uses normalized face-box-center coordinates. It filters face detections after full-frame inference, so reducing it does not reduce the detector's input area or guarantee a speedup. In body mode, person tracking covers the full frame; ROI and edge-margin rules still apply to face acquisition. The example yaw/pitch settings are five-landmark geometric proxies, not measured head angles. Quality and matching defaults need calibration with separate enrollment and evaluation sessions.

## Camera viewing and movement

Each camera card in Overview and Cameras has a **Fullscreen** button. The enlarged view keeps the existing live image and detection overlays. Use **Exit fullscreen** or **Esc** to return to the grid. If browser fullscreen is unavailable, the camera fills the dashboard window instead.

The **Camera tracking** tab provides the automatic tracking toggle, movement controls, **Maximum follow time** (5 seconds by default), and **Pause at starting view** (5 seconds by default). Aim the camera at the chokepoint before its first start in a dashboard run; that position becomes its home. Automatic tracking follows only unrecognized people, then starts returning home when the follow limit expires, even if the target stays visible or a new target appears. Return travel takes additional time. After arrival is confirmed and the image settles, it watches the starting view for the configured pause before another follow. A failed return is retried while automatic following remains paused.

The motor worker enforces this limit independently of incoming video frames. Manual controls temporarily override automation; switching auto-tracking off cancels automatic commands. Adjust movement settings while at home, or switch auto-tracking off and wait for movement to finish. Stream restarts and movement-setting changes retain the original home position; a dashboard relaunch captures a new one. Keep the camera app's own motion tracking off.

## Enrollment and local data

Use a unique student/staff ID for each new person. A new enrollment rejects an ID that is already registered. Use **Add references** on an existing person's card to append face photos, and **Edit details** to change their profile. Successful enrollment closes and resets the form before another person is added.

Reference-photo enrollment uses a blur cutoff of 10, or the configured sharpness threshold if it is lower. This accepts softer laptop webcam photos more readily. Live recognition keeps its configured quality thresholds.

Enroll only volunteers. Upload clear images containing one confident face and provide an identity label. A request accepts up to 20 images, each under 8 MB, totaling under 32 MB, with dimensions from 32 to 4096 pixels per side. Enrollment rejects invalid images and crops that fail detection or the quality gate. Uploaded image bytes are used for enrollment; the persisted gallery stores embeddings rather than the uploaded image. Existing enrollment folders and gallery behavior are described in the README.

Dashboard state is stored locally under `data/` and is ignored by Git. Camera sources may contain credentials, so treat the state file, enrollment gallery, and identity logs as sensitive team data. Exported settings redact camera sources. The dashboard keeps a bounded recent activity list in memory; export its CSV before closing the server if needed. Do not copy a state file into public demo materials. Stop the server before manually editing its state.

The server is intended for loopback use on `127.0.0.1`. It has no user authentication, and same-origin write checks are not a substitute for authentication. Do not expose it on a public interface or share it through a tunnel. Other users and programs on the same computer can still access a loopback service.

## Verification

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_dashboard_api.py
.\.venv\Scripts\python.exe -m ruff check .
```

Dashboard API tests use a fake manager so they can check camera limits, request validation, local browser protections, uploads, settings orchestration, and static assets without loading face models or opening a camera. A full demo test still needs the real models, intended camera, and target CPU/GPU. Use [the evaluation plan](EVALUATION.md) before reporting accuracy or latency results.

`requirements-dashboard-cpu.lock.txt` freezes the validated Windows/Python 3.11 CPU dashboard environment. Install that file, followed by `pip install -e . --no-deps`, for an exact reinstall. The smaller `requirements-cpu.lock.txt` covers the CLI foundation without the web extra.

The Performance page separates incoming decoded FPS, processing FPS, and preview FPS. Incoming FPS uses up to 60 recent decode timestamps and advances independently of processing; a source must deliver at least 24 FPS to permit 24 distinct processed frames per second. The API also exposes the independent `source_decoded_frames` counter for sustained measurements.

Open **Stage timings & skipped frames** for rolling p95 face detection, body detection, recognition, body Re-ID, model queue, preview JPEG encoding, and local decode-to-publish age over up to 120 samples. Optional body stages add work and should be measured separately. Local decode age excludes camera encoding and network delay. Skipped decoded frames accumulate since Start as the latest-frame buffer replaces older frames. Preview rendering and JPEG encoding run outside the shared inference lock; gallery and stop checks prevent old previews from publishing after an enrollment change or stop. See [measured performance](PERFORMANCE.md).

Measure a live session without changing settings or restarting cameras:

```powershell
.\.venv\Scripts\python.exe scripts/measure_live_fps.py --duration 30 --interval 1 --cpu --output runs/performance/live-check.json
```

The report includes sustained mean processing FPS and the lowest measured rolling window of at least five seconds. Camera errors, resets, missing cameras, or API failures invalidate the sustained result rather than counting a stopped camera as a valid benchmark.
