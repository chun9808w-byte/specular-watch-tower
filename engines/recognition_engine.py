"""
The original real-time recognition loop — detection, liveness/anti-spoof
check, and adaptive zoom for far-away faces — wrapped so the GUI can
launch and stop it. Opens its own OpenCV window(s), same as before.
"""
import os
import time
import numpy as np
import cv2 as cv
import onnxruntime as ort

import database
import config as app_config
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DETECTOR_MODEL = os.path.join(BASE_DIR, "models", "face_detection_yunet_2023mar.onnx")
RECOGNIZER_MODEL = os.path.join(BASE_DIR, "models", "face_recognition_sface_2021dec.onnx")
ANTISPOOF_MODEL = os.path.join(BASE_DIR, "models", "MiniFASNetV2.onnx")

MATCH_THRESHOLD = 0.363
DETECTION_INTERVAL = 5
MIN_FACE_SIZE_FOR_AUTH = 100
ENABLE_ADAPTIVE_ZOOM = True
ZOOM_FACTOR = 3.0
ZOOM_CONTEXT = 2.5
MIN_FACE_SIZE_FOR_ZOOM = 35
DETECTION_WIDTH = 640
ANTISPOOF_SCALE = 2.7
LOG_COOLDOWN_SECONDS = 15  # don't re-log the same name more often than this


WINDOW_NAME = "Efficient Face Recognition"
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720
LEFT_PANEL_WIDTH = int(WINDOW_WIDTH * 0.8)    # main recognition feed
RIGHT_PANEL_WIDTH = WINDOW_WIDTH - LEFT_PANEL_WIDTH  # zoom thumbnails
MAX_ZOOM_THUMBNAILS = 3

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


def detect_faces(image):
    h, w = image.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(image)
    return faces


def get_embedding(image, face):
    aligned = recognizer.alignCrop(image, face)
    return recognizer.feature(aligned).copy()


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
        return None, 0, 0, 1.0
    center_x, center_y = x + w / 2, y + h / 2
    crop_w, crop_h = w * ZOOM_CONTEXT, h * ZOOM_CONTEXT
    x1 = int(max(0, center_x - crop_w / 2))
    y1 = int(max(0, center_y - crop_h / 2))
    x2 = int(min(image_w, center_x + crop_w / 2))
    y2 = int(min(image_h, center_y + crop_h / 2))
    if x2 <= x1 or y2 <= y1:
        return None, 0, 0, 1.0
    roi = image[y1:y2, x1:x2]
    if roi.size == 0:
        return None, 0, 0, 1.0
    zoomed = cv.resize(roi, None, fx=ZOOM_FACTOR, fy=ZOOM_FACTOR, interpolation=cv.INTER_CUBIC)
    return zoomed, x1, y1, ZOOM_FACTOR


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
        thumb = cv.resize(preview, (panel_width, thumb_height))
        panel[y:y + thumb_height, 0:panel_width] = thumb
        y += thumb_height

    return panel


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
        return False, 0.0, np.array([0.0, 0.0, 0.0])
    tensor = crop.astype(np.float32)
    tensor = np.transpose(tensor, (2, 0, 1))
    tensor = np.expand_dims(tensor, axis=0)
    outputs = antispoof_session.run([antispoof_output_name], {antispoof_input_name: tensor})
    probabilities = softmax(outputs[0])[0]
    real_score = float(probabilities[1])
    is_live = int(np.argmax(probabilities)) == 1
    return is_live, real_score, probabilities


def run_recognition(stop_event):
    """Blocking loop — run this in a background thread from the GUI.
    Opens its own OpenCV window(s); set stop_event or press 'q' to end."""

    known_database = database.get_all_embeddings()
    if not known_database:
        print("No registered faces found.")
        return

    cfg = app_config.load_config()
    camera = app_config.open_camera(cfg)
    if cfg.get("camera_type") == "usb":
        camera.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
        camera.set(cv.CAP_PROP_FRAME_HEIGHT, 720)
        camera.set(cv.CAP_PROP_FPS, 30)

    if not camera.isOpened():
        print("Could not open webcam.")
        return
    cv.namedWindow(WINDOW_NAME, cv.WINDOW_AUTOSIZE)
    frame_number = 0

    frame_number = 0
    last_results = []
    zoom_previews = []
    last_logged = {}  # name -> last time (seconds) they were logged
    session_id = f"recognition_{datetime.now():%Y%m%d_%H%M%S}"
    fps_counter, fps = 0, 0
    fps_start = time.time()

    while not stop_event.is_set():
        success, frame = camera.read()
        if not success:
            break
        frame_number += 1

        if frame_number % DETECTION_INTERVAL == 0:
            h, w = frame.shape[:2]
            ratio = DETECTION_WIDTH / w
            detection_height = int(h * ratio)
            small_frame = cv.resize(frame, (DETECTION_WIDTH, detection_height))
            faces = detect_faces(small_frame)

            last_results = []
            zoom_previews = []

            if faces is not None:
                scale_x = w / DETECTION_WIDTH
                scale_y = h / detection_height

                for face in faces:
                    full_face = scale_face(face, scale_x, scale_y)
                    x, y, fw, fh = int(full_face[0]), int(full_face[1]), int(full_face[2]), int(full_face[3])

                    if fw < MIN_FACE_SIZE_FOR_AUTH or fh < MIN_FACE_SIZE_FOR_AUTH:
                        if fw < MIN_FACE_SIZE_FOR_ZOOM or fh < MIN_FACE_SIZE_FOR_ZOOM:
                            last_results.append((x, y, fw, fh, "TOO FAR", 0.0, (255, 255, 0)))
                            continue

                        if ENABLE_ADAPTIVE_ZOOM:
                            zoomed_region, _, _, _ = create_zoomed_face_region(frame, full_face)
                            if zoomed_region is not None:
                                zoom_faces = detect_faces(zoomed_region)
                                if zoom_faces is not None and len(zoom_faces) > 0:
                                    zoom_face = max(zoom_faces, key=lambda f: f[2] * f[3])
                                    zx, zy, zw, zh = (int(zoom_face[0]), int(zoom_face[1]),
                                                       int(zoom_face[2]), int(zoom_face[3]))

                                    person_zoom = zoomed_region.copy()
                                    cv.rectangle(person_zoom, (zx, zy), (zx + zw, zy + zh), (255, 0, 255), 2)

                                    zoom_live, zoom_live_score, _ = check_liveness(zoomed_region, zoom_face)

                                    if not zoom_live:
                                        name, similarity, color = "ZOOM SPOOF", zoom_live_score, (0, 165, 255)
                                    else:
                                        zoom_embedding = get_embedding(zoomed_region, zoom_face)
                                        best_name, best_similarity = "Unknown", -1.0
                                        for known_name, known_embedding in known_database:
                                            score = recognizer.match(known_embedding, zoom_embedding,
                                                                      cv.FaceRecognizerSF_FR_COSINE)
                                            if score > best_similarity:
                                                best_similarity, best_name = score, known_name
                                        name = f"ZOOM {best_name}" if best_similarity >= MATCH_THRESHOLD else "ZOOM UNKNOWN"
                                        similarity, color = best_similarity, (255, 0, 255)

                                    cv.putText(person_zoom, f"{name} {similarity:.2f}", (zx, max(zy - 10, 20)),
                                               cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
                                    zoom_previews.append(person_zoom)
                                else:
                                    name, similarity, color = "ZOOM: NO FACE", 0.0, (255, 255, 0)
                            else:
                                name, similarity, color = "TOO SMALL", 0.0, (255, 255, 0)
                        else:
                            name, similarity, color = "TOO SMALL", 0.0, (255, 255, 0)

                        last_results.append((x, y, fw, fh, name, similarity, color))
                        continue

                    is_live, liveness_score, _ = check_liveness(frame, full_face)

                    now_t = time.time()

                    if not is_live:
                        name, similarity, color = "SPOOF", liveness_score, (0, 165, 255)

                        if now_t - last_logged.get("__SPOOF__", 0) >= LOG_COOLDOWN_SECONDS:
                            database.log_event("Unknown", "spoof", 0.0, liveness_score, session_id)
                            last_logged["__SPOOF__"] = now_t
                    else:
                        embedding = get_embedding(frame, full_face)
                        best_name, best_similarity = "Unknown", -1.0
                        for known_name, known_embedding in known_database:
                            score = recognizer.match(known_embedding, embedding, cv.FaceRecognizerSF_FR_COSINE)
                            if score > best_similarity:
                                best_similarity, best_name = score, known_name

                        if best_similarity >= MATCH_THRESHOLD:
                            log_name, status = best_name, "known"
                            name, color = f"{best_name} LIVE:{liveness_score:.2f}", (0, 255, 0)
                        else:
                            log_name, status = "Unknown", "unknown"
                            name, color = f"Unknown LIVE:{liveness_score:.2f}", (0, 255, 255)
                        similarity = best_similarity

                        if now_t - last_logged.get(log_name, 0) >= LOG_COOLDOWN_SECONDS:
                            database.log_event(log_name, status, best_similarity, liveness_score, session_id)
                            last_logged[log_name] = now_t

                    last_results.append((x, y, fw, fh, name, similarity, color))

        for (x, y, fw, fh, name, similarity, color) in last_results:
            cv.rectangle(frame, (x, y), (x + fw, y + fh), color, 2)
            cv.putText(frame, f"{name} {similarity:.2f}", (x, max(y - 10, 20)),
                       cv.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        fps_counter += 1
        if time.time() - fps_start >= 1:
            fps = fps_counter
            fps_counter = 0
            fps_start = time.time()

        cv.putText(frame, f"FPS: {fps}", (20, 30), cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv.putText(frame, f"AI rate: ~{30 / DETECTION_INTERVAL:.1f}/sec", (20, 60),
                   cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        main_panel = cv.resize(frame, (LEFT_PANEL_WIDTH, WINDOW_HEIGHT))
        zoom_panel = build_zoom_panel(zoom_previews, RIGHT_PANEL_WIDTH, WINDOW_HEIGHT)

        canvas = np.zeros((WINDOW_HEIGHT, WINDOW_WIDTH, 3), dtype=np.uint8)
        canvas[:, :LEFT_PANEL_WIDTH] = main_panel
        canvas[:, LEFT_PANEL_WIDTH:] = zoom_panel
        cv.line(canvas, (LEFT_PANEL_WIDTH, 0), (LEFT_PANEL_WIDTH, WINDOW_HEIGHT), (60, 60, 60), 2)

        cv.imshow(WINDOW_NAME, canvas)

        if cv.waitKey(1) & 0xFF == ord("q"):
            stop_event.set()
            break

    camera.release()
    cv.destroyAllWindows()