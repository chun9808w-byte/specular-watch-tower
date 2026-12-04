# Portable Windows release validation

The camera startup fix was checked on 2026-11-03 with **809 Python tests passed,
4 skipped**, and **76 frontend tests passed**. Ruff and JavaScript syntax checks
passed. Tests cover responsive state/settings/static endpoints during a blocked
engine preparation, cancellation of queued cameras, Stop all before startup,
preparation timeout/retry, and bounded browser requests and preview decoding.
Actual Windows process tests verify that cancelling preparation terminates its
worker and descendants using an owned Job Object, including the virtual
environment interpreter case. No unrelated processes are selected for cleanup.

Actual TensorRT FP32 preparation executed SCRFD 2.5GF and YOLO11n at batch sizes
one and four, plus R50 at batch one, using blank inputs and existing engines.
Cancelling a real preparation took approximately 2.01 seconds. A separate
three-model startup lifecycle check on the local dashboard completed 150 state
requests without a timeout (maximum response 2.374 seconds during cached model
loading). Models became ready after approximately 14.6 seconds. The offline
camera then exhausted its bounded connection retries and reported a connection
error. No live-camera playback or new FPS result is claimed. Camera registrations
and the R50 gallery checksum were preserved; FP32 was restored for operation.

The acceleration update was checked on 2026-11-03 with **778 Python tests passed,
4 skipped**, and **67 frontend tests passed**. Ruff and JavaScript syntax checks
passed. Three Python skips require optional ONNX graph-editing tooling; the
remaining skip requires native Windows symlink privileges. Prepared batch graphs
were separately checked with the export environment and real model execution.

The release now contains eight catalog-verified ONNX models: the original SCRFD
10GF and R50, optional YOLO11n and OSNet, SCRFD 2.5GF and MobileFaceNet, and two
derived SCRFD batch graphs. CPU parity checks covered batch sizes 1–4 and square
and rectangular inputs. Isolated CUDA/TensorRT FP32 runs exercised real detector
batches and normalized R50 embeddings; four aligned crops had provider cosine
agreement of at least 0.9999. This is numerical execution validation, not an
identification-accuracy result. MobileFaceNet uses a separate enrollment gallery.

Tests cover bounded batch queues, partial batches, cancellation and native-call
shutdown, generation/gallery changes during inference, per-camera geometry,
stationary-person motion bypass, MOG2 warmup and heartbeat scans, strict TensorRT
activation, model/provider cache isolation, and high-resolution batch deadlines.
The ZIP excludes SDK libraries, compiled engines, local settings and private data.
Portable CPU/CUDA setup requirements remain unchanged; TensorRT is optional and
requires the matching SDK described in [TENSORRT.md](TENSORRT.md).

The final-source four-worker cached test averaged 24.51–24.56 actual AI FPS, with
lowest five-second windows of 22.73 FPS. Continuing synthetic R50 work averaged
19.19 FPS; CPU test activity may have overlapped that stress measurement. These
results do not establish a 24-FPS minimum, live transport/decode performance, or
recognition accuracy. See [PERFORMANCE.md](PERFORMANCE.md) for scope and reports.
No real Telegram messages were sent and the existing R50 gallery was preserved.

Installer and clean-launch validation on 2026-10-31 using Windows x64 and Python 3.11. Lab modules and frontend rechecked on 2026-11-02.

- Built a clean ZIP from an explicit file allowlist and checked every member against its SHA-256 manifest.
- Verified that `data/` and `runs/` contain only `.gitkeep` in the archive. Camera URLs, enrolled embeddings, attendance, alerts, environment secrets, logs, and existing Python environments are excluded.
- Extracted into a new folder whose path contains spaces.
- Ran the actual CPU setup using Windows PowerShell 5.1. It created a new isolated environment, installed the pinned CPU dashboard requirements, installed the project, and passed `pip check`.
- Executed both bundled ONNX models with the new CPU environment using `doctor`; both passed the execution check.
- Launched through the portable run script on a separate test port without opening a browser. Dashboard, frontend assets, Attendance API, and Alerts API responded; cameras, enrollment, attendance, and alerts started empty.
- Checked that the runtime/application code matched the clean-install-tested code before the frontend update below. Setup and runtime scripts were unchanged by that frontend update.
- Python suite: **314 passed, 1 skipped**. The skip requires native Windows symlink privileges; synthetic reparse-point checks passed. JavaScript suite: **31 passed**. Ruff checks and PowerShell parsing passed.

The GPU installer uses the same versions already validated on the development machine: ONNX Runtime GPU 1.23.2, CUDA 12.9 package libraries, and cuDNN 9.10.2.21. Its runtime-distribution check passed against that environment. A second fresh GPU installation was not performed during this packaging check. A recipient's compatible NVIDIA driver and Visual C++ runtime remain prerequisites, and setup performs strict execution checks before selecting GPU mode.

On 2026-11-02, the previous styled dashboard was retained and extended with registration metadata/private SQL master embeddings, individual/class permissions, recent-presence estimates, polygon equipment zones, optional CPU HOG human security monitoring, Telegram delivery, and three-image searchable incident history. The full Python suite passed **386 tests, 1 skipped**; the frontend suites passed **42 tests**. Ruff passed. Integration tests use synthetic models/images and isolated temporary storage, including migration, permission revocation on locked tracks, enrollment rollback, named image endpoints, and incident search. Telegram HTTP transport was mocked; no real notifications were sent.

Browser checks used a separate dashboard with clearly labeled synthetic camera images and demo profiles. Registration forms, class controls, Armed Mode, drawing and persisting a polygon, and incident image links were inspected. These checks did not modify the original camera registrations or attendance/gallery data. The ZIP was rebuilt and its member checksums and private-data exclusions verified. Setup scripts and dependency requirements did not change; the earlier fresh CPU installation was not repeated for this feature update.

These checks establish packaging, installation, model execution, and clean-start behavior. They do not establish recognition accuracy, liveness detection, camera connectivity, or a particular multi-camera FPS on a recipient's hardware.

The Windows entry points also detect missing companion project files and explain **Extract All → Setup.cmd → Run.cmd**, covering launches made directly from Explorer's ZIP view. Six real Windows CMD checks passed for orphan launchers, complete stub packages in paths with spaces, argument forwarding, and exit-code propagation. The portable-runtime and packaging checks passed **33 tests, 1 skipped** after this change. These launcher checks do not install dependencies or start camera inference.

The session/preview update was checked with **458 Python tests passed, 1 skipped**, and **51 frontend tests passed**. Coverage includes no session SQL before TTL, one durable summary after expiry, camera stop/reconnect retention, strict session-first matching that avoids full-gallery calls on a hit, permission invalidation, bounded retry/admission recovery, graceful-shutdown retry, border rejection before tracking, raw preview pixels, atomic metadata headers, Unicode labels, stale-frame rejection, and history filters. The background writer and network-delivery threads are separate. CLI debug annotation remains supported; dashboard previews now use browser SVG overlays.

Browser checks used synthetic footage on a separate local test server to verify source-coordinate SVG alignment, session panel/history, and frame/header lifecycle. No live-camera FPS or matching-accuracy result is claimed for this update. Active sessions remain RAM-only and are not turned into early exit records at shutdown. Setup scripts and dependency versions are unchanged.

The compact dashboard update was checked with **51 frontend tests** and **30 dashboard API tests**, all passing. Performance now opens with six common controls, a short camera FPS table, and collapsed advanced settings, per-field help, and stage diagnostics. Session and recent-presence tables on Overview are collapsed by default. Browser checks on the existing server covered custom detector dimensions, discarded form edits, and invalid controls inside collapsed sections; no settings were saved or cameras started/stopped. The current server was kept running. This frontend update does not change inference behavior, setup scripts, or dependencies.

The optional face/body update passed **560 Python tests, 1 skipped**, and **56 frontend tests**. Ruff passed. Tests cover body-only ByteTrack inputs, current-frame one-to-one face association, identity retention without a visible face or additional ArcFace calls, lost-body and crossing invalidation, tentative appearance recovery, unchanged clean-face unknown evidence, policy enforcement, reuse of YOLO for security sampling, separate face/body incident crops, and optional-model packaging integrity.

YOLO11n and MSMT17-trained OSNet x0.25 were exported from their authors' checkpoints with isolated CPU tooling. Exact provenance, hashes, export contracts, and terms are in `models/body_manifest.json`. The actual adapters detected people in the publisher's public sample image and produced normalized 512-D appearance features. `doctor` executed SCRFD, ArcFace, YOLO, and OSNet successfully using CPU and explicit CUDA on this computer. These are execution checks, not identity accuracy or live-camera FPS measurements. No runtime requirements or setup scripts changed.

Browser checks used a separate temporary server with labeled synthetic footage to inspect green body tracking while the face is absent, yellow appearance/face-needed states, and the compact optional controls. The user's dashboard on port 8765 was kept running and its saved settings were not changed. Body tracking and Re-ID default to disabled; starting the updated backend and enabling the controls is a separate manual step. Appearance hints alone never authorize a person, create attendance, or restore a trusted identity after a lost body track.
