"""
Real-time recognition (detection + liveness + adaptive zoom) for the GUI.
Opens its own OpenCV window, fixed size: 80% camera feed / 20% zoom panel.

Three threads keep the picture smooth:
  1. FrameGrabber - reads the camera as fast as it delivers frames and keeps
                    only the newest one (no buffer build-up, no lag).
  2. AIWorker     - runs detection / liveness / recognition on the newest
                    frame at its own pace and writes the Event Log.
  3. run_recognition() itself - draws the newest frame plus the latest AI
                    results at full camera speed. It never waits for the AI.
"""
import os
import threading
import time
import traceback
from datetime import datetime

import numpy as np
import cv2 as cv
import onnxruntime as ort

import database
import config as app_config
from face_tracker import Detection, FaceTracker

#BASE DIR DONT CHANGE !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#BASE DIR DONT CHANGE ELSE MODEL CAN'T ACCESS !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

DETECTOR_MODEL = os.path.join(BASE_DIR, "models", "face_detection_yunet_2023mar.onnx")
RECOGNIZER_MODEL = os.path.join(BASE_DIR, "models", "face_recognition_sface_2021dec.onnx")
ANTISPOOF_MODEL = os.path.join(BASE_DIR, "models", "MiniFASNetV2.onnx")

MATCH_THRESHOLD = 0.363
MIN_FACE_SIZE_FOR_AUTH = 100
ENABLE_ADAPTIVE_ZOOM = True
ZOOM_FACTOR = 3.0
ZOOM_CONTEXT = 2.5
MIN_FACE_SIZE_FOR_ZOOM = 35
DETECTION_WIDTH = 640
ANTISPOOF_SCALE = 2.7

AI_MAX_RATE = 8            # AI passes per second (upper limit). Lower = lighter on the CPU.
RESULT_MAX_AGE = 1.0       # hide boxes if the AI hasn't produced anything for this long (s)

WINDOW_NAME = "Efficient Face Recognition"
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720
LEFT_PANEL_WIDTH = int(WINDOW_WIDTH * 0.8)           # camera feed
RIGHT_PANEL_WIDTH = WINDOW_WIDTH - LEFT_PANEL_WIDTH  # zoom thumbnails
MAX_ZOOM_THUMBNAILS = 3
KEEP_ASPECT_RATIO = True   # True = black bars instead of stretching the picture

cv.setNumThreads(2)

detector = cv.FaceDetectorYN.create(
    DETECTOR_MODEL, "", (320, 320), score_threshold=0.8, nms_threshold=0.3, top_k=5000
)
recognizer = cv.FaceRecognizerSF.create(RECOGNIZER_MODEL, "")

ort_options = ort.SessionOptions()
ort_options.intra_op_num_threads = 1
ort_options.inter_op_num_threads = 1
antispoof_session = ort.InferenceSession(
    ANTISPOOF_MODEL, sess_options=ort_options, providers=["CPUExecutionProvider"]
)
antispoof_input_name = antispoof_session.get_inputs()[0].name
antispoof_output_name = antispoof_session.get_outputs()[0].name
antispoof_input_shape = antispoof_session.get_inputs()[0].shape
ANTISPOOF_HEIGHT = int(antispoof_input_shape[2])
ANTISPOOF_WIDTH = int(antispoof_input_shape[3])


# ============================================================ model helpers
# (only ever called from the AI thread)

def detect_faces(image):
    h, w = image.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(image)
    return faces


def get_embedding(image, face):
    aligned = recognizer.alignCrop(image, face)
    return recognizer.feature(aligned).copy()


def best_match(embedding, known_database):
    best_name, best_similarity = "Unknown", -1.0
    for known_name, known_embedding in known_database:
        score = recognizer.match(known_embedding, embedding, cv.FaceRecognizerSF_FR_COSINE)
        if score > best_similarity:
            best_similarity, best_name = score, known_name
    return best_name, best_similarity


def scale_face(face, scale_x, scale_y):
    scaled = face.copy()
    scaled[0] *= scale_x
    scaled[1] *= scale_y
    scaled[2] *= scale_x
    scaled[3] *= scale_y
    for i in range(4, 14, 2):
        scaled[i] *= scale_x
        scaled[i + 1] *= scale_y
    return scaled


def create_zoomed_face_region(image, face):
    image_h, image_w = image.shape[:2]
    x, y, w, h = float(face[0]), float(face[1]), float(face[2]), float(face[3])
    if w <= 0 or h <= 0:
        return None
    center_x, center_y = x + w / 2, y + h / 2
    crop_w, crop_h = w * ZOOM_CONTEXT, h * ZOOM_CONTEXT
    x1 = int(max(0, center_x - crop_w / 2))
    y1 = int(max(0, center_y - crop_h / 2))
    x2 = int(min(image_w, center_x + crop_w / 2))
    y2 = int(min(image_h, center_y + crop_h / 2))
    if x2 <= x1 or y2 <= y1:
        return None
    roi = image[y1:y2, x1:x2]
    if roi.size == 0:
        return None
    return cv.resize(roi, None, fx=ZOOM_FACTOR, fy=ZOOM_FACTOR, interpolation=cv.INTER_CUBIC)


def crop_for_antispoof(image, face):
    image_h, image_w = image.shape[:2]
    x, y, box_w, box_h = int(face[0]), int(face[1]), int(face[2]), int(face[3])
    if box_w <= 0 or box_h <= 0:
        return None
    scale = min((image_h - 1) / box_h, (image_w - 1) / box_w, ANTISPOOF_SCALE)
    new_w, new_h = box_w * scale, box_h * scale
    center_x, center_y = x + box_w / 2, y + box_h / 2
    x1 = max(0, int(center_x - new_w / 2))
    y1 = max(0, int(center_y - new_h / 2))
    x2 = min(image_w - 1, int(center_x + new_w / 2))
    y2 = min(image_h - 1, int(center_y + new_h / 2))
    crop = image[y1:y2 + 1, x1:x2 + 1]
    if crop.size == 0:
        return None
    return cv.resize(crop, (ANTISPOOF_WIDTH, ANTISPOOF_HEIGHT))


def softmax(x):
    x = x - np.max(x, axis=1, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)


def check_liveness(image, face):
    crop = crop_for_antispoof(image, face)
    if crop is None:
        return False, 0.0
    tensor = crop.astype(np.float32)
    tensor = np.transpose(tensor, (2, 0, 1))
    tensor = np.expand_dims(tensor, axis=0)
    outputs = antispoof_session.run([antispoof_output_name], {antispoof_input_name: tensor})
    probabilities = softmax(outputs[0])[0]
    real_score = float(probabilities[1])
    is_live = int(np.argmax(probabilities)) == 1
    return is_live, real_score


# ================================================================ one AI pass

def analyze_frame(frame, known_database):
    """Detect + check liveness + recognise every face in one frame.

    Returns (items, zoom_previews, detections):
      items          [(x, y, w, h, label, color), ...] in frame pixels, for drawing
      zoom_previews  upscaled crops of far-away faces, for the side panel
      detections     Detection objects for the tracker / event log
    """
    h, w = frame.shape[:2]
    detection_height = int(h * DETECTION_WIDTH / w)
    small_frame = cv.resize(frame, (DETECTION_WIDTH, detection_height))
    faces = detect_faces(small_frame)

    items, zoom_previews, detections = [], [], []
    if faces is None:
        return items, zoom_previews, detections

    scale_x = w / DETECTION_WIDTH
    scale_y = h / detection_height

    for face in faces:
        full_face = scale_face(face, scale_x, scale_y)
        x, y, fw, fh = int(full_face[0]), int(full_face[1]), int(full_face[2]), int(full_face[3])
        box = (x, y, fw, fh)

        # ---- small / far face: try the adaptive zoom ---------------------
        if fw < MIN_FACE_SIZE_FOR_AUTH or fh < MIN_FACE_SIZE_FOR_AUTH:
            if fw < MIN_FACE_SIZE_FOR_ZOOM or fh < MIN_FACE_SIZE_FOR_ZOOM:
                items.append((x, y, fw, fh, "TOO FAR", (255, 255, 0)))
                continue
            if not ENABLE_ADAPTIVE_ZOOM:
                items.append((x, y, fw, fh, "TOO SMALL", (255, 255, 0)))
                continue

            zoomed_region = create_zoomed_face_region(frame, full_face)
            if zoomed_region is None:
                items.append((x, y, fw, fh, "TOO SMALL", (255, 255, 0)))
                continue

            zoom_faces = detect_faces(zoomed_region)
            if zoom_faces is None or len(zoom_faces) == 0:
                items.append((x, y, fw, fh, "ZOOM: NO FACE", (255, 255, 0)))
                continue

            zoom_face = max(zoom_faces, key=lambda f: f[2] * f[3])
            zx, zy, zw, zh = int(zoom_face[0]), int(zoom_face[1]), int(zoom_face[2]), int(zoom_face[3])
            person_zoom = zoomed_region.copy()
            cv.rectangle(person_zoom, (zx, zy), (zx + zw, zy + zh), (255, 0, 255), 2)

            zoom_live, zoom_live_score = check_liveness(zoomed_region, zoom_face)
            if not zoom_live:
                label, similarity, color = "ZOOM SPOOF", zoom_live_score, (0, 165, 255)
                detections.append(Detection(box, "spoof", liveness=zoom_live_score, reliable=False))
            else:
                zoom_embedding = get_embedding(zoomed_region, zoom_face)
                best_name, best_similarity = best_match(zoom_embedding, known_database)
                if best_similarity >= MATCH_THRESHOLD:
                    label = f"ZOOM {best_name}"
                    detections.append(Detection(box, "known", best_name, best_similarity,
                                                zoom_live_score, reliable=False))
                else:
                    label = "ZOOM UNKNOWN"
                    detections.append(Detection(box, "unknown", "Unknown", best_similarity,
                                                zoom_live_score, reliable=False))
                similarity, color = best_similarity, (255, 0, 255)

            cv.putText(person_zoom, f"{label} {similarity:.2f}", (zx, max(zy - 10, 20)),
                       cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
            zoom_previews.append(person_zoom)
            items.append((x, y, fw, fh, f"{label} {similarity:.2f}", color))
            continue

        # ---- close-up face ------------------------------------------------
        is_live, liveness_score = check_liveness(frame, full_face)
        if not is_live:
            items.append((x, y, fw, fh, f"SPOOF {liveness_score:.2f}", (0, 165, 255)))
            detections.append(Detection(box, "spoof", liveness=liveness_score))
            continue

        embedding = get_embedding(frame, full_face)
        best_name, best_similarity = best_match(embedding, known_database)
        if best_similarity >= MATCH_THRESHOLD:
            items.append((x, y, fw, fh,
                          f"{best_name} LIVE:{liveness_score:.2f} {best_similarity:.2f}", (0, 255, 0)))
            detections.append(Detection(box, "known", best_name, best_similarity,
                                        liveness_score, embedding))
        else:
            items.append((x, y, fw, fh,
                          f"Unknown LIVE:{liveness_score:.2f} {best_similarity:.2f}", (0, 255, 255)))
            detections.append(Detection(box, "unknown", "Unknown", best_similarity,
                                        liveness_score, embedding))

    return items, zoom_previews, detections


# ================================================================== threads

class FrameGrabber(threading.Thread):
    """Reads the camera in the background and keeps only the newest frame."""

    def __init__(self, cfg, stop_event):
        super().__init__(daemon=True)
        self.cfg = cfg
        self.stop_event = stop_event
        self.ready = threading.Event()
        self.failed = False
        self.fps = 0.0                      # how fast the CAMERA is really delivering
        self._cond = threading.Condition()
        self._frame = None
        self._frame_id = 0

    def _open(self):
        camera = app_config.open_camera(self.cfg)
        if camera is None or not camera.isOpened():
            return None
        if self.cfg.get("camera_type") == "usb":
            camera.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
            camera.set(cv.CAP_PROP_FRAME_HEIGHT, 720)
            camera.set(cv.CAP_PROP_FPS, 30)
        return camera

    def run(self):
        camera = self._open()
        if camera is None:
            self.failed = True
            self.ready.set()
            return
        self.ready.set()

        failures = 0
        count, t0 = 0, time.time()
        while not self.stop_event.is_set():
            ok, frame = camera.read()
            if ok and frame is not None:
                failures = 0
                with self._cond:
                    self._frame = frame
                    self._frame_id += 1
                    self._cond.notify_all()
                count += 1
                now = time.time()
                if now - t0 >= 1.0:
                    self.fps = count / (now - t0)
                    count, t0 = 0, now
                continue

            failures += 1
            time.sleep(0.05)
            if failures >= 20:             # ~1 s of nothing: the stream dropped, reconnect
                print("Camera stream lost - reconnecting...")
                camera.release()
                time.sleep(1.0)
                camera = self._open()
                while camera is None and not self.stop_event.is_set():
                    time.sleep(2.0)
                    camera = self._open()
                failures = 0

        if camera is not None:
            camera.release()

    def latest(self):
        with self._cond:
            return self._frame_id, self._frame

    def wait_for_new(self, last_id, timeout=0.2):
        with self._cond:
            if self._frame_id == last_id:
                self._cond.wait(timeout)
            return self._frame_id, self._frame


class SharedResults:
    """Latest AI output, handed from the AI thread to the display loop."""

    def __init__(self):
        self._lock = threading.Lock()
        self._data = {"version": 0, "stamp": 0.0, "frame_size": (1, 1),
                      "items": [], "zoom": [], "ai_fps": 0.0}

    def publish(self, frame_size, items, zoom, ai_fps):
        with self._lock:
            self._data = {"version": self._data["version"] + 1, "stamp": time.time(),
                          "frame_size": frame_size, "items": items, "zoom": zoom, "ai_fps": ai_fps}

    def snapshot(self):
        with self._lock:
            return self._data


class AIWorker(threading.Thread):
    def __init__(self, grabber, known_database, results, stop_event, session_id):
        super().__init__(daemon=True)
        self.grabber = grabber
        self.known_database = known_database
        self.results = results
        self.stop_event = stop_event
        self.session_id = session_id
        self.tracker = FaceTracker(match_threshold=MATCH_THRESHOLD)

    def run(self):
        last_id, last_pass = -1, 0.0
        count, t0, ai_fps = 0, time.time(), 0.0
        min_interval = 1.0 / AI_MAX_RATE

        while not self.stop_event.is_set():
            frame_id, frame = self.grabber.wait_for_new(last_id, timeout=0.2)
            if frame is None or frame_id == last_id:
                continue

            pause = min_interval - (time.time() - last_pass)
            if pause > 0:
                time.sleep(pause)
                frame_id, frame = self.grabber.latest()   # take the freshest frame after the pause

            last_id, last_pass = frame_id, time.time()
            try:
                items, zoom, detections = analyze_frame(frame, self.known_database)
                # Always call update(), even with no faces, so finished visits get closed.
                for event in self.tracker.update(detections, time.time()):
                    database.log_event(event.name, event.status, event.similarity,
                                       event.liveness, self.session_id)
                    print(f"[LOG] {event.status}: {event.name} ({event.similarity * 100:.0f}%)")
            except Exception:
                traceback.print_exc()
                continue

            count += 1
            now = time.time()
            if now - t0 >= 1.0:
                ai_fps = count / (now - t0)
                count, t0 = 0, now

            h, w = frame.shape[:2]
            self.results.publish((w, h), items, zoom, ai_fps)


# ================================================================== display

def build_zoom_panel(zoom_previews, panel_width, panel_height, max_thumbnails=MAX_ZOOM_THUMBNAILS):
    """Stacks up to `max_thumbnails` zoom crops into a fixed-size side panel."""
    panel = np.zeros((panel_height, panel_width, 3), dtype=np.uint8)
    cv.putText(panel, "Zoom", (10, 24), cv.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    if not zoom_previews:
        return panel

    shown = zoom_previews[:max_thumbnails]
    thumb_height = (panel_height - 30) // len(shown)
    y = 30
    for preview in shown:
        ph, pw = preview.shape[:2]
        scale = min(panel_width / pw, thumb_height / ph)       # fit inside, keep proportions
        tw, th = max(1, int(pw * scale)), max(1, int(ph * scale))
        ox = (panel_width - tw) // 2
        oy = y + (thumb_height - th) // 2
        panel[oy:oy + th, ox:ox + tw] = cv.resize(preview, (tw, th))
        y += thumb_height
    return panel


def compute_layout(frame_w, frame_h):
    """Where the camera picture goes inside the left panel: (w, h, x_offset, y_offset)."""
    if not KEEP_ASPECT_RATIO:
        return LEFT_PANEL_WIDTH, WINDOW_HEIGHT, 0, 0
    scale = min(LEFT_PANEL_WIDTH / frame_w, WINDOW_HEIGHT / frame_h)
    new_w, new_h = int(frame_w * scale), int(frame_h * scale)
    return new_w, new_h, (LEFT_PANEL_WIDTH - new_w) // 2, (WINDOW_HEIGHT - new_h) // 2


def run_recognition(stop_event):
    """Blocking - the GUI runs this in a background thread. Press 'q' in the
    window or set stop_event to end it."""

    known_database = database.get_all_embeddings()
    if not known_database:
        print("No registered faces found.")
        return

    cfg = app_config.load_config()
    grabber = FrameGrabber(cfg, stop_event)
    grabber.start()
    grabber.ready.wait(timeout=15)
    if grabber.failed or not grabber.ready.is_set():
        print("Could not open the camera. Check Settings.")
        stop_event.set()
        return

    session_id = f"recognition_{datetime.now():%Y%m%d_%H%M%S}"
    results = SharedResults()
    worker = AIWorker(grabber, known_database, results, stop_event, session_id)
    worker.start()

    cv.namedWindow(WINDOW_NAME, cv.WINDOW_AUTOSIZE)
    canvas = np.zeros((WINDOW_HEIGHT, WINDOW_WIDTH, 3), dtype=np.uint8)
    empty_panel = build_zoom_panel([], RIGHT_PANEL_WIDTH, WINDOW_HEIGHT)
    zoom_panel, zoom_key = empty_panel, None
    layouts = {}
    last_id = -1
    shown, fps, fps_start = 0, 0.0, time.time()

    while not stop_event.is_set():
        frame_id, frame = grabber.wait_for_new(last_id, timeout=0.1)
        if frame is None or frame_id == last_id:
            if cv.waitKey(1) & 0xFF == ord("q"):
                stop_event.set()
            continue
        last_id = frame_id

        frame_h, frame_w = frame.shape[:2]
        if (frame_w, frame_h) not in layouts:
            layouts[(frame_w, frame_h)] = compute_layout(frame_w, frame_h)
        new_w, new_h, off_x, off_y = layouts[(frame_w, frame_h)]

        # camera picture (resize makes a copy, so the AI thread's frame is never touched)
        if off_x or off_y:
            canvas[:, :LEFT_PANEL_WIDTH] = 0
        canvas[off_y:off_y + new_h, off_x:off_x + new_w] = cv.resize(frame, (new_w, new_h))

        # latest AI boxes
        data = results.snapshot()
        fresh = (time.time() - data["stamp"]) <= RESULT_MAX_AGE
        if fresh:
            res_w, res_h = data["frame_size"]
            sx, sy = new_w / res_w, new_h / res_h
            for (x, y, bw, bh, label, color) in data["items"]:
                p1 = (off_x + int(x * sx), off_y + int(y * sy))
                p2 = (off_x + int((x + bw) * sx), off_y + int((y + bh) * sy))
                cv.rectangle(canvas, p1, p2, color, 2)
                cv.putText(canvas, label, (p1[0], max(p1[1] - 8, 20)),
                           cv.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        # zoom panel: only rebuilt when the AI produced something new
        key = (data["version"], fresh)
        if key != zoom_key:
            zoom_key = key
            zoom_panel = build_zoom_panel(data["zoom"] if fresh else [],
                                          RIGHT_PANEL_WIDTH, WINDOW_HEIGHT)
        canvas[:, LEFT_PANEL_WIDTH:] = zoom_panel
        cv.line(canvas, (LEFT_PANEL_WIDTH, 0), (LEFT_PANEL_WIDTH, WINDOW_HEIGHT), (60, 60, 60), 2)

        # speed read-out: Camera = what the camera delivers, Display = what you see
        shown += 1
        now = time.time()
        if now - fps_start >= 1.0:
            fps, shown, fps_start = shown / (now - fps_start), 0, now
        cv.putText(canvas, f"Camera: {grabber.fps:.0f} fps   Display: {fps:.0f} fps   AI: {data['ai_fps']:.1f}/s",
                   (20, 30), cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv.imshow(WINDOW_NAME, canvas)
        if cv.waitKey(1) & 0xFF == ord("q"):
            stop_event.set()
            break

    stop_event.set()
    worker.join(timeout=2)
    grabber.join(timeout=3)
    cv.destroyAllWindows()
    cv.waitKey(1)
