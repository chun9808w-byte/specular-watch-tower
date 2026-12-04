"""Loopback-only control API and offline dashboard assets."""

from __future__ import annotations

import base64
import csv
import io
import json
import logging
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .camera_devices import get_camera_devices
from .config import AppConfig
from .dashboard_schema import CameraInput, DashboardSettings, PTZCommand, PTZSettingsUpdate
from .facility import CameraZone, FacilitySettings
from .registry import PersonInput, PersonUpdate
from .video_uploads import VideoUploadTooLarge, delete_managed_video, save_uploaded_video

logger = logging.getLogger(__name__)
WEB_DIRECTORY = Path(__file__).parent / "web"


def _safe_error(exc: Exception) -> str:
    return re.sub(r"(?i)\b(?:rtsps?|https?)://[^\s]+", "[camera source]", str(exc))


def create_app(
    config: AppConfig | None = None, state_path: Path | None = None, manager=None,
    *, device_override: str | None = None,
) -> FastAPI:
    if manager is None:
        from .dashboard_runtime import CameraManager

        manager = CameraManager(
            config or AppConfig(), state_path or Path("data/dashboard.json"),
            device_override=device_override,
        )

    @asynccontextmanager
    async def lifespan(app):
        yield
        manager.close()

    app = FastAPI(title="Specula Control", version="0.2.0", lifespan=lifespan)
    app.state.manager = manager
    uploads_root = Path(
        state_path or getattr(manager, "_state_path", Path("data/dashboard.json"))
    ).resolve().parent / "uploads" / "videos"
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "[::1]", "testserver"]
    )

    @app.middleware("http")
    async def local_boundary(request: Request, call_next):
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            origin = request.headers.get("origin")
            if request.headers.get("sec-fetch-site") == "cross-site" or (
                origin
                and (
                    urlsplit(origin).netloc != request.url.netloc
                    or urlsplit(origin).scheme != request.url.scheme
                )
            ):
                return JSONResponse(
                    {"detail": "Control requests must come from this dashboard."}, 403
                )
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data: blob:; media-src 'self' blob:; connect-src 'self'; "
            "frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
        )
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_input(request, exc):
        # Validation responses should not echo camera credentials or image payloads.
        errors = [{"loc": e["loc"], "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
        return JSONResponse({"detail": errors}, status_code=422)

    @app.exception_handler(KeyError)
    async def not_found(request, exc):
        return JSONResponse({"detail": "The camera or identity was not found."}, status_code=404)

    @app.exception_handler(ValueError)
    async def invalid_value(request, exc):
        return JSONResponse({"detail": _safe_error(exc)}, status_code=400)

    @app.exception_handler(RuntimeError)
    async def unavailable(request, exc):
        return JSONResponse({"detail": _safe_error(exc)}, status_code=409)

    @app.exception_handler(Exception)
    async def failed(request, exc):
        logger.error("Dashboard operation failed (%s)", type(exc).__name__)
        return JSONResponse(
            {"detail": "The operation failed. Check model setup and camera availability."},
            status_code=500,
        )

    @app.get("/")
    def index():
        return FileResponse(WEB_DIRECTORY / "index.html")

    @app.get("/api/state")
    def state():
        return manager.snapshot()

    @app.get("/api/settings")
    def settings():
        return manager.get_settings()

    @app.get("/api/model-profiles")
    def model_profiles():
        return manager.model_profiles()

    @app.put("/api/settings")
    def update_settings(
        settings: DashboardSettings, restart: bool = False,
        device: Literal["auto", "cpu", "cuda", "tensorrt"] | None = None,
    ):
        if device is not None:
            manager.validate_runtime_device(device)
        if device is None and manager.is_capacity_only_change(settings):
            return {"settings": manager.save_settings(settings), "restarted": [], "errors": []}
        active = [
            c["id"]
            for c in manager.snapshot()["cameras"]
            if c["status"] in {"starting", "running", "stopping"}
        ]
        if active and not restart:
            raise RuntimeError("Stop active cameras or apply settings with restart enabled.")
        if active:
            manager.stop_all()
        saved = (
            manager.save_settings(settings) if device is None
            else manager.save_settings(settings, device=device)
        )
        restarted, errors = [], []
        for camera_id in active:
            try:
                manager.start_camera(camera_id)
                restarted.append(camera_id)
            except (ValueError, RuntimeError):
                errors.append({"camera_id": camera_id, "message": "Could not restart this camera."})
        return {"settings": saved, "restarted": restarted, "errors": errors}

    @app.get("/api/camera-devices")
    def camera_devices(refresh: bool = False):
        return {"devices": get_camera_devices(refresh=refresh)}

    @app.post("/api/cameras", status_code=201)
    def add_camera(camera: CameraInput):
        return manager.add_camera(camera)

    @app.post("/api/cameras/upload-video", status_code=201)
    def upload_video(
        file: UploadFile = File(...),
        name: str = Form(...),
        location: str = Form(""),
        enabled: bool = Form(True),
        roi: str = Form("[]"),
        restricted_zones: str = Form("[]"),
        camera_id: str | None = Form(None),
    ):
        try:
            polygon = json.loads(roi)
            zones = json.loads(restricted_zones)
        except (TypeError, json.JSONDecodeError):
            raise HTTPException(400, "Camera regions must contain valid JSON.") from None
        # Reject invalid metadata before writing the recording to managed storage.
        camera = CameraInput(
            name=name, location=location, enabled=enabled, roi=polygon,
            restricted_zones=zones, source_type="video",
        )
        path = None
        try:
            path = save_uploaded_video(file.file, file.filename, uploads_root)
            camera.source = str(path)
            if camera_id:
                return manager.update_camera(camera_id, camera)
            return manager.add_camera(camera)
        except VideoUploadTooLarge as exc:
            raise HTTPException(413, str(exc)) from None
        except BaseException:
            if path is not None:
                delete_managed_video(path, uploads_root)
            raise
        finally:
            file.file.close()

    @app.put("/api/cameras/{camera_id}")
    def edit_camera(camera_id: str, camera: CameraInput):
        return manager.update_camera(camera_id, camera)

    @app.get("/api/cameras/{camera_id}/ptz")
    def get_ptz(camera_id: str):
        return manager.get_ptz(camera_id)

    @app.put("/api/cameras/{camera_id}/ptz")
    def update_ptz(camera_id: str, settings: PTZSettingsUpdate):
        return manager.update_ptz(camera_id, settings.model_dump(exclude_none=True))

    @app.post("/api/cameras/{camera_id}/ptz/command")
    def command_ptz(camera_id: str, command: PTZCommand):
        return manager.command_ptz(camera_id, command.command)

    @app.delete("/api/cameras/{camera_id}")
    def delete_camera(camera_id: str):
        manager.delete_camera(camera_id)
        return {"ok": True}

    @app.post("/api/cameras/start-all")
    def start_all():
        return manager.start_all()

    @app.post("/api/cameras/stop-all")
    def stop_all():
        result = manager.stop_all()
        return result if isinstance(result, dict) else {"ok": True}

    @app.post("/api/cameras/{camera_id}/start")
    def start_camera(camera_id: str):
        return manager.start_camera(camera_id)

    @app.post("/api/cameras/{camera_id}/stop")
    def stop_camera(camera_id: str):
        manager.stop_camera(camera_id)
        return {"ok": True}

    @app.get("/api/cameras/{camera_id}/frame.jpg")
    def frame(camera_id: str):
        image, metadata = (
            manager.preview_frame(camera_id)
            if hasattr(manager, "preview_frame")
            else (manager.frame(camera_id), None)
        )
        if image is None:
            raise HTTPException(404, "No processed frame is available yet.")
        headers = {"Cache-Control": "no-store"}
        if metadata is not None:
            payload = json.dumps(
                metadata, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            ).encode("utf-8")
            if len(payload) <= 32768:
                headers["X-Frame-Metadata"] = base64.b64encode(payload).decode("ascii")
                headers["X-Frame-Token"] = metadata["token"]
        return Response(image, media_type="image/jpeg", headers=headers)

    @app.get("/api/cameras/{camera_id}/snapshot.jpg")
    def snapshot(camera_id: str):
        image = manager.raw_frame(camera_id)
        if image is None:
            raise HTTPException(404, "Start this camera and wait for a frame before capturing.")
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            raise RuntimeError("Cannot encode this camera frame.")
        return Response(encoded.tobytes(), media_type="image/jpeg")

    @app.get("/api/people")
    def people():
        return {"people": manager.people()}

    @app.post("/api/people", status_code=201)
    def create_person(profile: PersonInput):
        return manager.create_person(profile)

    @app.put("/api/people/{identity:path}")
    def update_person(identity: str, profile: PersonUpdate):
        return manager.update_person(identity, profile)

    @app.get("/api/classes")
    def classes():
        return {"classes": manager.classes()}

    @app.put("/api/classes/{lab_session:path}")
    def class_access(lab_session: str, enabled: bool):
        return {"classes": manager.set_class_access(lab_session, enabled)}

    @app.get("/api/registration-audit")
    def registration_audit(limit: int = Query(200, ge=1, le=1000)):
        return {"audit": manager.registration_audit(limit)}

    @app.put("/api/facility")
    def facility(options: FacilitySettings):
        return manager.update_facility(options)

    @app.put("/api/cameras/{camera_id}/zones")
    def camera_zones(camera_id: str, zones: list[CameraZone]):
        return manager.update_zones(camera_id, zones)

    @app.post("/api/people/enroll")
    async def enroll(
        identity: str = Form(...),
        files: list[UploadFile] = File(...),
        profile: str | None = Form(None),
        update_existing: bool = Form(False),
    ):
        identity = identity.strip()
        if not identity or len(identity) > 80 or any(ord(char) < 32 for char in identity):
            raise HTTPException(400, "Enter a name or student ID of 1–80 characters.")
        if len(files) > 20:
            raise HTTPException(400, "Enroll at most 20 images in one request.")
        person = None
        if profile is not None:
            try:
                person = PersonInput.model_validate_json(profile)
            except ValueError:
                raise HTTPException(
                    400, "Enter a valid ID, name, role, lab session and access permission."
                ) from None
            if not 3 <= len(files) <= 5:
                raise HTTPException(400, "Use 3 to 5 reference images for multi-pose registration.")
        images, total = [], 0
        try:
            for upload in files:
                data = await upload.read(8 * 1024 * 1024 + 1)
                total += len(data)
                if len(data) > 8 * 1024 * 1024 or total > 32 * 1024 * 1024:
                    raise HTTPException(413, "Use images under 8 MB and a total under 32 MB.")
                # Inspect dimensions before OpenCV allocates the decoded image.
                from PIL import Image, UnidentifiedImageError

                try:
                    with Image.open(io.BytesIO(data)) as header:
                        if max(header.size) > 4096 or min(header.size) < 32:
                            raise HTTPException(400, "Images must be 32–4096 pixels per side.")
                except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
                    raise HTTPException(
                        400, "One of the uploads is not a supported image."
                    ) from exc
                image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise HTTPException(400, "One of the images could not be decoded.")
                images.append(image)
        finally:
            for upload in files:
                await upload.close()
        # Enrollment runs in a thread, keeping state and preview requests responsive.
        from starlette.concurrency import run_in_threadpool

        if person is not None:
            return await run_in_threadpool(
                manager.enroll, identity, images, person, update_existing=update_existing
            )
        return await run_in_threadpool(manager.enroll, identity, images)

    @app.delete("/api/people/{identity:path}")
    def delete_person(identity: str):
        manager.delete_person(identity)
        return {"ok": True}

    @app.get("/api/attendance")
    def attendance(limit: int = Query(200, ge=1, le=1000)):
        return {"attendance": manager.attendance(limit=limit)}

    @app.get("/api/sessions")
    def sessions(
        limit: int = Query(200, ge=1, le=1000),
        q: str = Query("", max_length=160),
        day: str = Query("", max_length=10),
    ):
        return manager.sessions(limit=limit, query=q, day=day)

    @app.get("/api/sessions.csv")
    def export_sessions():
        stream = io.StringIO(newline="")
        fields = [
            "session_id",
            "identity",
            "student_id",
            "name",
            "role",
            "lab_session",
            "first_seen",
            "last_seen",
            "expired_at",
            "end_reason",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for record in manager.sessions(limit=10000)["sessions"]:
            row = {**record, **(record.get("profile") or {})}
            writer.writerow(
                {
                    key: "'" + value
                    if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r"))
                    else value
                    for key, value in row.items()
                }
            )
        return Response(
            stream.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="specula-sessions.csv"'},
        )

    @app.get("/api/attendance.csv")
    def export_attendance():
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "day",
                "time",
                "identity",
                "camera_name",
                "track_id",
                "similarity",
                "student_id",
                "name",
                "role",
                "lab_session",
            ],
            extrasaction="ignore",
        )
        writer.writeheader()
        for record in manager.attendance(limit=10000):
            record = {
                **record,
                **{
                    key: (record.get("profile") or {}).get(key, "")
                    for key in ("student_id", "name", "role", "lab_session")
                },
            }
            safe = {
                key: "'" + value
                if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r"))
                else value
                for key, value in record.items()
            }
            writer.writerow(safe)
        return Response(
            stream.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="specula-attendance.csv"'},
        )

    @app.get("/api/alerts")
    def alerts(
        limit: int = Query(200, ge=1, le=1000),
        q: str = Query("", max_length=160),
        day: str = Query("", max_length=10),
        event_type: str = Query("", max_length=40),
    ):
        if q or day or event_type:
            return manager.alerts(limit=limit, query=q, day=day, event_type=event_type)
        return manager.alerts(limit=limit)

    @app.get("/api/alerts/{alert_id}/image.jpg")
    def alert_image(
        alert_id: str, kind: str | None = Query(None, pattern="^(face|frame|person_context)$"),
        scale: int = Query(1, ge=1, le=2),
    ):
        if not re.fullmatch(r"[a-f0-9]{32}", alert_id):
            raise HTTPException(404, "Alert image not found.")
        image = (
            manager.alert_image(alert_id, kind)
            if kind is not None
            else manager.alert_image(alert_id)
        )
        if image is None:
            raise HTTPException(404, "Alert image not found or retention period expired.")
        headers = {"Cache-Control": "no-store"}
        if scale == 2:
            from .evidence_image import enlarge_evidence

            try:
                image = enlarge_evidence(image)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            headers["Content-Disposition"] = (
                f'inline; filename="specula-{alert_id}-{kind or "view"}-enlarged.jpg"'
            )
            headers["X-Specula-Image-Transform"] = "cubic-2x-bounded-1280"
        return Response(image, media_type="image/jpeg", headers=headers)

    @app.post("/api/alerts/{alert_id}/acknowledge")
    def acknowledge_alert(alert_id: str):
        if not re.fullmatch(r"[a-f0-9]{32}", alert_id) or not manager.acknowledge_alert(alert_id):
            raise HTTPException(404, "Alert not found.")
        return {"ok": True}

    @app.get("/api/events.csv")
    def export_events():
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "time",
                "type",
                "camera_name",
                "identity",
                "track_id",
                "similarity",
                "message",
            ],
            extrasaction="ignore",
        )
        writer.writeheader()
        for event in manager.snapshot()["events"]:
            # Prevent user-entered identities/camera names becoming spreadsheet formulas.
            safe = {
                key: "'" + value
                if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r"))
                else value
                for key, value in event.items()
            }
            writer.writerow(safe)
        return Response(
            stream.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="specula-activity.csv"'},
        )

    @app.get("/api/config/export")
    def export_config():
        return JSONResponse(
            {
                "settings": manager.get_settings(),
                "cameras": manager.snapshot()["cameras"],
                "note": "Sources are redacted. Full camera configuration is stored locally.",
            },
            headers={"Content-Disposition": 'attachment; filename="specula-settings.json"'},
        )

    # The frontend ships with the wheel; it works offline without a Node build or CDN.
    app.mount("/assets", StaticFiles(directory=WEB_DIRECTORY, check_dir=False), name="assets")
    return app


def serve(
    config: AppConfig, state_path: Path, host: str = "127.0.0.1", port: int = 8765,
    *, device_override: str | None = None,
):
    if host not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("The dashboard binds to loopback only; use 127.0.0.1 or localhost.")
    import uvicorn

    print(f"Specula dashboard: http://{host}:{port}")
    uvicorn.run(
        create_app(config, state_path, device_override=device_override),
        host=host, port=port, log_level="info",
    )
