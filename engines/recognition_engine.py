"""Latest-frame capture, bounded AI rate, and independent display rendering."""

import threading
import time
import traceback
from datetime import datetime

import cv2 as cv
import numpy as np

import config as app_config
import database
from engines.attendance_engine import AttendanceGate
from engines.face_engine import FaceEngine
from engines.matching import Gallery
from engines.pipeline import Pipeline, drawing_items
from face_tracker import FaceTracker

WINDOW_NAME = "Specular Watch Tower"
WINDOW_WIDTH, WINDOW_HEIGHT = 1280, 720
LEFT_PANEL_WIDTH = 1024
RIGHT_PANEL_WIDTH = WINDOW_WIDTH - LEFT_PANEL_WIDTH
MAX_ZOOM_THUMBNAILS = 3
KEEP_ASPECT_RATIO = True
RESULT_MAX_AGE = 0.75


class FrameGrabber(threading.Thread):
    def __init__(self, cfg, stop_event):
        super().__init__(daemon=True)
        self.cfg, self.stop_event = cfg, stop_event
        self.ready = threading.Event()
        self.failed = False
        self.fps = 0.0
        self._cond = threading.Condition()
        self._frame, self._frame_id, self.stamp = None, 0, 0.0
        self.connection_id = 0
        self.error = ""

    def run(self):
        camera = None
        try:
            camera = app_config.open_camera(self.cfg)
            if camera is None or not camera.isOpened():
                self.failed = True
                self.error = "Could not open camera. Check Settings."
                return
            self.ready.set()
            failures, count, t0 = 0, 0, time.monotonic()
            while not self.stop_event.is_set():
                ok, frame = camera.read()
                if ok and frame is not None:
                    failures = 0
                    with self._cond:
                        self._frame = frame
                        self._frame_id += 1
                        self.stamp = time.monotonic()
                        self._cond.notify_all()
                    count += 1
                    now = time.monotonic()
                    if now - t0 >= 1:
                        self.fps = count / (now - t0)
                        count, t0 = 0, now
                else:
                    failures += 1
                    # Immediately invalidate old frames; they must not extend attendance dwell.
                    with self._cond:
                        self._frame = None
                        self.stamp = 0
                        self.fps = 0
                    if self.stop_event.wait(0.05):
                        break
                    if failures < 20:
                        continue
                    camera.release()
                    with self._cond:
                        self.connection_id += 1
                    while not self.stop_event.is_set():
                        if self.stop_event.wait(1):
                            break
                        camera = app_config.open_camera(self.cfg)
                        if camera is not None and camera.isOpened():
                            break
                        if camera is not None:
                            camera.release()
                    failures = 0
                    count, t0 = 0, time.monotonic()
        except Exception:
            self.failed = True
            self.error = "Camera failed. Check Settings and camera connection."
            traceback.print_exc()
        finally:
            self.ready.set()
            if camera is not None:
                camera.release()
            with self._cond:
                self._frame = None
                self._cond.notify_all()

    def latest(self):
        with self._cond:
            return self._frame_id, self._frame, self.stamp

    def wait_for_new(self, last_id, timeout=0.2):
        with self._cond:
            if self._frame_id == last_id:
                self._cond.wait(timeout)
            return self._frame_id, self._frame, self.stamp


class SharedResults:
    def __init__(self):
        self._lock = threading.Lock()
        self._data = {
            "version": 0,
            "stamp": 0.0,
            "frame_size": (1, 1),
            "items": [],
            "zoom": [],
            "ai_fps": 0.0,
            "alerts": 0,
            "checked_in": 0,
        }

    def publish(self, frame_size, items, zoom, ai_fps, stamp=None, **extra):
        with self._lock:
            self._data = {
                "version": self._data["version"] + 1,
                "stamp": time.monotonic() if stamp is None else stamp,
                "frame_size": frame_size,
                "items": items,
                "zoom": zoom,
                "ai_fps": ai_fps,
                **extra,
            }

    def snapshot(self):
        with self._lock:
            return self._data.copy()


class AIWorker(threading.Thread):
    def __init__(
        self,
        grabber,
        results,
        stop_event,
        session_id,
        cfg,
        messages=None,
        attendance=False,
    ):
        super().__init__(daemon=True)
        self.grabber, self.results, self.stop_event = grabber, results, stop_event
        self.session_id, self.cfg, self.messages = session_id, cfg, messages
        self.attendance = attendance
        self.tracker = FaceTracker(cfg=cfg)
        self.gate = AttendanceGate(cfg["attendance_dwell_seconds"])
        self.error = ""

    def run(self):
        try:
            cv.setNumThreads(2)
            engine = FaceEngine(self.cfg)
            engine._load_liveness()  # fail visibly before processing any frames
            pipeline = Pipeline(
                engine, Gallery(database.get_all_embeddings()), self.cfg
            )
            last_id, last_pass, last_reload = -1, 0.0, 0.0
            connection_id = self.grabber.connection_id
            count, t0, ai_fps, alerts = 0, time.monotonic(), 0.0, 0
            while not self.stop_event.is_set():
                frame_id, frame, stamp = self.grabber.wait_for_new(last_id)
                if frame is None or frame_id == last_id:
                    if frame is None:
                        self.gate.pending.clear()
                    continue
                pause = 1 / self.cfg["ai_fps"] - (time.monotonic() - last_pass)
                if pause > 0:
                    if self.stop_event.wait(pause):
                        break
                    frame_id, frame, stamp = self.grabber.latest()
                if frame is None or frame_id == last_id:
                    continue
                now = time.monotonic()
                if now - stamp > RESULT_MAX_AGE:
                    self.gate.pending.clear()
                    continue
                if connection_id != self.grabber.connection_id:
                    self.tracker.reset()
                    self.gate.pending.clear()
                    connection_id = self.grabber.connection_id
                if now - last_reload >= 2:
                    refreshed = Gallery(database.get_all_embeddings())
                    if refreshed.fingerprint != pipeline.gallery.fingerprint:
                        self.tracker.reset()
                        self.gate.pending.clear()
                    pipeline.gallery = refreshed
                    last_reload = now
                last_id, last_pass = frame_id, now
                detections, zoom = pipeline.analyze(frame, self.attendance)
                # Votes must come from a current connected frame, not a completed stale inference.
                if (
                    self.stop_event.is_set()
                    or time.monotonic() - stamp > RESULT_MAX_AGE
                    or self.grabber.stamp == 0
                ):
                    self.gate.pending.clear()
                    continue
                events = self.tracker.update(detections, stamp)
                for event in events:
                    evidence = None
                    if (
                        self.cfg["save_evidence"]
                        and event.crop is not None
                        and event.crop.size
                    ):
                        ok, data = cv.imencode(
                            ".jpg", event.crop, [cv.IMWRITE_JPEG_QUALITY, 85]
                        )
                        if ok:
                            evidence = data.tobytes()
                    database.log_event(
                        event.name,
                        event.status,
                        event.similarity,
                        event.liveness,
                        self.session_id,
                        event.track_id,
                        event.duration,
                        evidence,
                        event.details,
                        self.cfg["evidence_limit"],
                    )
                    if event.status in ("spoof", "unknown_dwell"):
                        alerts += 1
                if self.attendance:
                    for name in self.gate.update(detections, stamp):
                        database.mark_attendance(name, self.session_id)
                count += 1
                now = time.monotonic()
                if now - t0 >= 1:
                    ai_fps = count / (now - t0)
                    count, t0 = 0, now
                h, w = frame.shape[:2]
                self.results.publish(
                    (w, h),
                    drawing_items(detections),
                    zoom,
                    ai_fps,
                    stamp,
                    alerts=alerts,
                    checked_in=len(self.gate.marked),
                )
        except Exception as exc:
            self.error = (
                f"Processing stopped ({type(exc).__name__}). See terminal for details."
            )
            if self.messages is not None:
                self.messages.put(self.error)
            traceback.print_exc()
            self.stop_event.set()


def build_zoom_panel(
    zoom_previews, panel_width, panel_height, max_thumbnails=MAX_ZOOM_THUMBNAILS
):
    """Stacks up to `max_thumbnails` zoom crops into a fixed-size side panel."""
    panel = np.zeros((panel_height, panel_width, 3), dtype=np.uint8)
    cv.putText(
        panel,
        "Face previews",
        (10, 24),
        cv.FONT_HERSHEY_SIMPLEX,
        0.6,
        (200, 200, 200),
        1,
    )
    if not zoom_previews:
        return panel

    shown = zoom_previews[:max_thumbnails]
    thumb_height = (panel_height - 30) // len(shown)
    y = 30
    for preview in shown:
        ph, pw = preview.shape[:2]
        scale = min(panel_width / pw, thumb_height / ph)  # fit inside, keep proportions
        tw, th = max(1, int(pw * scale)), max(1, int(ph * scale))
        ox = (panel_width - tw) // 2
        oy = y + (thumb_height - th) // 2
        panel[oy : oy + th, ox : ox + tw] = cv.resize(preview, (tw, th))
        y += thumb_height
    return panel


def compute_layout(frame_w, frame_h):
    """Where the camera picture goes inside the left panel: (w, h, x_offset, y_offset)."""
    if not KEEP_ASPECT_RATIO:
        return LEFT_PANEL_WIDTH, WINDOW_HEIGHT, 0, 0
    scale = min(LEFT_PANEL_WIDTH / frame_w, WINDOW_HEIGHT / frame_h)
    new_w, new_h = int(frame_w * scale), int(frame_h * scale)
    return new_w, new_h, (LEFT_PANEL_WIDTH - new_w) // 2, (WINDOW_HEIGHT - new_h) // 2


def run_recognition(stop_event, messages=None, attendance_session=None):
    if not app_config.CAMERA_LOCK.acquire(blocking=False):
        if messages is not None:
            messages.put("Camera is busy. Close the other camera window first.")
        return
    grabber = worker = None
    opened = False
    try:
        database.init_db()
        cfg = app_config.load_config()
        session_id = (
            attendance_session or f"recognition_{datetime.now():%Y%m%d_%H%M%S_%f}"
        )
        grabber = FrameGrabber(cfg, stop_event)
        grabber.start()
        if not grabber.ready.wait(7) or grabber.failed:
            if messages is not None:
                messages.put(grabber.error or "Camera open timed out. Check Settings.")
            return
        results = SharedResults()
        worker = AIWorker(
            grabber,
            results,
            stop_event,
            session_id,
            cfg,
            messages,
            bool(attendance_session),
        )
        worker.start()
        cv.namedWindow(WINDOW_NAME, cv.WINDOW_AUTOSIZE)
        opened = True
        canvas = np.zeros((WINDOW_HEIGHT, WINDOW_WIDTH, 3), dtype=np.uint8)
        last_id, shown, fps, fps_start = -1, 0, 0.0, time.monotonic()
        while not stop_event.is_set():
            frame_id, frame, frame_stamp = grabber.wait_for_new(last_id, 0.05)
            if grabber.failed:
                if messages is not None:
                    messages.put(grabber.error)
                break
            canvas[:] = 0
            data = results.snapshot()
            fresh = time.monotonic() - data["stamp"] <= RESULT_MAX_AGE
            if frame is None or time.monotonic() - frame_stamp > RESULT_MAX_AGE:
                cv.putText(
                    canvas,
                    "Camera disconnected - reconnecting...",
                    (30, 100),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 170, 255),
                    2,
                )
            else:
                frame_h, frame_w = frame.shape[:2]
                new_w, new_h, off_x, off_y = compute_layout(frame_w, frame_h)
                canvas[off_y : off_y + new_h, off_x : off_x + new_w] = cv.resize(
                    frame, (new_w, new_h)
                )
                if fresh:
                    rw, rh = data["frame_size"]
                    sx, sy = new_w / rw, new_h / rh
                    for x, y, bw, bh, label, color in data["items"]:
                        p1 = (off_x + int(x * sx), off_y + int(y * sy))
                        p2 = (off_x + int((x + bw) * sx), off_y + int((y + bh) * sy))
                        cv.rectangle(canvas, p1, p2, color, 2)
                        cv.putText(
                            canvas,
                            label,
                            (p1[0], max(p1[1] - 8, 75)),
                            cv.FONT_HERSHEY_SIMPLEX,
                            0.48,
                            color,
                            1,
                        )
                if frame_id != last_id:
                    shown += 1
                last_id = frame_id
            canvas[:, LEFT_PANEL_WIDTH:] = build_zoom_panel(
                data["zoom"] if fresh else [], RIGHT_PANEL_WIDTH, WINDOW_HEIGHT
            )
            now = time.monotonic()
            if now - fps_start >= 1:
                fps, shown, fps_start = shown / (now - fps_start), 0, now
            cv.putText(
                canvas,
                f"Camera {grabber.fps:.0f} fps | Display {fps:.0f} | AI {data['ai_fps']:.1f}/s",
                (20, 30),
                cv.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            cv.putText(
                canvas,
                f"Review alerts: {data.get('alerts', 0)}  Checked in: {data.get('checked_in', 0)}",
                (20, 55),
                cv.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
            )
            cv.imshow(WINDOW_NAME, canvas)
            if (
                cv.waitKey(1) & 0xFF == ord("q")
                or cv.getWindowProperty(WINDOW_NAME, cv.WND_PROP_VISIBLE) < 1
            ):
                break
    except Exception as exc:
        if messages is not None:
            messages.put(f"Camera window stopped ({type(exc).__name__}). See terminal.")
        traceback.print_exc()
    finally:
        stop_event.set()
        if worker is not None:
            worker.join(timeout=5)
        if grabber is not None:
            grabber.join(timeout=7)
        if opened:
            try:
                cv.destroyWindow(WINDOW_NAME)
                cv.waitKey(1)
            except cv.error:
                pass
        # A blocked backend retains ownership until its capture thread really ends.
        if grabber is not None and grabber.is_alive():

            def release_when_closed():
                grabber.join()
                app_config.CAMERA_LOCK.release()

            threading.Thread(target=release_when_closed, daemon=True).start()
        else:
            app_config.CAMERA_LOCK.release()
