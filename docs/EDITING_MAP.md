# Feature editing map

Paths below are relative to the app root. Choose one row, query its seed, then read only the relevant source and tests. Graph locations reflect the restored snapshot and can drift.

| Feature | Source entry points | Graph seed | Initial checks |
|---|---|---|---|
| CPU, frame pacing, previews | `src/chokepoint/dashboard_runtime.py`, `frame_stride.py`, `capture.py`, `models.py`, `dashboard_schema.py` | `src_chokepoint_dashboard_runtime_cameramanager` | `tests/test_dashboard_runtime.py`, `test_capture_telemetry.py`, `test_models.py` |
| Body identity and face gates | `src/chokepoint/body_master.py`, `pipeline.py`, `quality.py`, `identity.py` | `src_chokepoint_body_master_bodymasterpipeline` | `tests/test_body_master.py`, `test_body_pipeline.py`, `test_body_runtime.py` |
| Session deduplication | `src/chokepoint/sessions.py`, `session_storage.py`, `dashboard_runtime.py`, `decisions.py` | `src_chokepoint_sessions_sessioncache` | `tests/test_sessions.py`, `test_session_runtime.py`, `test_session_records.py` |
| Camera source/name/setup | `src/chokepoint/capture.py`, `camera_devices.py`, `dashboard_schema.py`, `dashboard.py`, `web/app.js` | `src_chokepoint_capture_framesource` | `tests/test_auto_camera_registration.py`, `test_dashboard_api.py` |
| PTZ target selection | `src/chokepoint/tracker_ptz_logic.py` | `src_chokepoint_tracker_ptz_logic_ptztracker` | `tests/test_tracker_ptz_logic.py`, `test_ptz_body_integration.py` |
| PTZ motor, return home | `src/chokepoint/ptz_controller.py` | `src_chokepoint_ptz_controller_tapoptzworker` | `tests/test_ptz_controller.py` |
| UI, overlays, fullscreen | `src/chokepoint/web/app.js`, `index.html`, `overlays.js`, `styles.css` | `src_chokepoint_web_app` | `tests/frontend_overlays.test.cjs`, `frontend_fullscreen.test.cjs`, `frontend_ptz.test.cjs` |
| Install/transfer/GPU | `scripts/bootstrap_windows.ps1`, `portable_runtime.py`, `package_release.py`, `src/chokepoint/device.py` | `src_chokepoint_config_appconfig` | `tests/test_windows_bootstrap.py`, `test_portable_runtime.py`, `test_package_release.py` |

Saved-image enlargement: `src/chokepoint/evidence_image.py`, the alert image route in `dashboard.py`, and Reviews in `web/app.js`. Checks: `tests/test_evidence_image.py`, `tests/test_supervision_integration.py`, `tests/frontend_reviews.test.cjs`.

## Small graph query

Run in the app root using PowerShell. Substitute the relevant label and seed from the table:

```powershell
$graphPython = (Get-Content -LiteralPath 'graphify-out/.graphify_python' -Raw).Trim()
& $graphPython -X utf8 -m graphify query 'BodyMasterPipeline' --seed src_chokepoint_body_master_bodymasterpipeline --depth 1 --budget 800
```

If that interpreter is missing, resolve Graphify's installed environment through its skill. Do not use the app environment blindly. Avoid generic terms such as `setup` or `snapshot`: they match many unrelated tests. Prefer `graphify path` for a relationship question.

Backend tests use the prepared app interpreter with `-m pytest -q tests/<relevant_file>.py`. Frontend tests use `node --test tests/<relevant_file>.test.cjs` when Node is installed. Test prerequisites must be checked; no runtime was prepared during recovery.
