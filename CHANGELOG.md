# v1.4 — 2026-10-08

Built from the supplied v1.3 source. No model files were replaced or retrained.

- Added five-sample enrollment and the `face_samples` table; existing single-sample users remain compatible.
- Removed enrollment mirroring, added quality/liveness checks, and saved the face crop rather than the whole enrollment frame.
- Consolidated detection, embedding and liveness into `FaceEngine`; removed global model loading on module import.
- Added vectorised cosine gallery matching and an identity-level runner-up gap.
- Replaced lifetime vote totals with a bounded, recent-majority tracker. Expire tracks before association; include appearance in association when available.
- Added temporary visitor labels, conservative unknown deduplication and a configurable unknown dwell observation.
- Changed zoom to native-source previews; low-quality/distant faces cannot authenticate.
- Added event evidence, tracks, duration and details with backward-compatible database migration and a pre-upgrade backup.
- Added event review, status filters, CSV export and dashboard counts.
- Shared the camera/AI pipeline with attendance, fixed ignored RTSP settings, and reset attendance dwell on missing/uncertain/spoof/stale evidence.
- Added exclusive camera ownership, stream timeouts/reconnects, atomic frame timestamps and user-visible failure messages.
- Made model/database/config paths independent of working directory; made config writes atomic and launchers change into the project folder.
- Added regression tests, actual model-inference smoke check and a held-out photo evaluator.

Validation performed here: automated regression checks; all three supplied models
load and execute; existing database migration preserves source records; GUI
imports and compilation (visual layout not verified). No live-camera accuracy
improvement or anti-spoof accuracy is claimed.
