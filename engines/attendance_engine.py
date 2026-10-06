"""
Attendance mode: same detection / liveness / recognition pipeline as
recognition_engine.py, but a known person must be continuously confirmed
(live, matched, same identity) for REQUIRED_DWELL_SECONDS before they are
logged into the attendance table — once per session_id.
"""
import os
import time
import numpy as np
import cv2 as cv
import onnxruntime as ort

import database
import config as app_config

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DETECTOR_MODEL = os.path.join(BASE_DIR, "models", "face_detection_yunet_2023mar.onnx")
RECOGNIZER_MODEL = os.path.join(BASE_DIR, "models", "face_recognition_sface_2021dec.onnx")
ANTISPOOF_MODEL = os.path.join(BASE_DIR, "models", "MiniFASNetV2.onnx")

DETECTION_INTERVAL = 5
MIN_FACE_SIZE_FOR_AUTH = 100
DETECTION_WIDTH = 640
ANTISPOOF_SCALE = 2.7

# Attendance-specific tuning — separate from casual recognition so
# check-ins require a more confident, sustained match.
ATTENDANCE_MIN_SIMILARITY = 0.45   # stricter than the 0.363 casual threshold
REQUIRED_DWELL_SECONDS = 5.0       # how long someone must be confirmed before logging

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


def run_attendance(stop_event, session_id):
    """Blocking loop — run in a background thread. Marks attendance once
    per person per session_id after REQUIRED_DWELL_SECONDS of a live,
    confident match. Opens its own OpenCV window; 'q' or stop_event ends it."""

    known_database = database.get_all_embeddings()
    if not known_database:
        print("No registered faces found.")
        return

    cfg = app_config.load_config()
    camera = cv.VideoCapture(cfg["camera_index"], cv.CAP_DSHOW)
    camera.set(cv.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv.CAP_PROP_FRAME_HEIGHT, 720)
    camera.set(cv.CAP_PROP_FPS, 30)

    if not camera.isOpened():
        print("Could not open webcam.")
        return

    frame_number = 0
    last_results = []
    dwell_tracker = {}       # name -> first-confirmed-seen timestamp
    marked_this_session = set()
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
            seen_this_cycle = set()

            if faces is not None:
                scale_x = w / DETECTION_WIDTH
                scale_y = h / detection_height

                for face in faces:
                    full_face = scale_face(face, scale_x, scale_y)
                    x, y, fw, fh = int(full_face[0]), int(full_face[1]), int(full_face[2]), int(full_face[3])

                    if fw < MIN_FACE_SIZE_FOR_AUTH or fh < MIN_FACE_SIZE_FOR_AUTH:
                        last_results.append((x, y, fw, fh, "MOVE CLOSER", (255, 255, 0)))
                        continue

                    is_live, liveness_score = check_liveness(frame, full_face)

                    if not is_live:
                        last_results.append((x, y, fw, fh, f"SPOOF {liveness_score:.2f}", (0, 165, 255)))
                        continue

                    embedding = get_embedding(frame, full_face)
                    best_name, best_similarity = "Unknown", -1.0
                    for known_name, known_embedding in known_database:
                        score = recognizer.match(known_embedding, embedding, cv.FaceRecognizerSF_FR_COSINE)
                        if score > best_similarity:
                            best_similarity, best_name = score, known_name

                    if best_similarity < ATTENDANCE_MIN_SIMILARITY:
                        last_results.append(
                            (x, y, fw, fh, f"Unknown {best_similarity:.2f}", (0, 255, 255))
                        )
                        continue

                    seen_this_cycle.add(best_name)

                    if best_name in marked_this_session:
                        last_results.append((x, y, fw, fh, f"{best_name} - Checked in", (255, 200, 0)))
                        continue

                    now = time.time()
                    if best_name not in dwell_tracker:
                        dwell_tracker[best_name] = now
                    elapsed = now - dwell_tracker[best_name]

                    if elapsed >= REQUIRED_DWELL_SECONDS:
                        database.mark_attendance(best_name, session_id)
                        marked_this_session.add(best_name)
                        print(f"[ATTENDANCE] {best_name} recorded ({session_id}).")
                        last_results.append((x, y, fw, fh, f"{best_name} - PRESENT", (0, 255, 0)))
                    else:
                        remaining = REQUIRED_DWELL_SECONDS - elapsed
                        last_results.append(
                            (x, y, fw, fh, f"{best_name} confirming {remaining:.1f}s", (0, 200, 255))
                        )

            # Forget the dwell timer for anyone no longer in frame,
            # so leaving and coming back requires confirming again.
            for name_key in list(dwell_tracker.keys()):
                if name_key not in seen_this_cycle:
                    del dwell_tracker[name_key]

        for (x, y, fw, fh, label, color) in last_results:
            cv.rectangle(frame, (x, y), (x + fw, y + fh), color, 2)
            cv.putText(frame, label, (x, max(y - 10, 20)),
                       cv.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        fps_counter += 1
        if time.time() - fps_start >= 1:
            fps = fps_counter
            fps_counter = 0
            fps_start = time.time()

        cv.putText(frame, f"FPS: {fps}", (20, 30), cv.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv.putText(frame, f"Session: {session_id}", (20, 60),
                   cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv.putText(frame, f"Checked in: {len(marked_this_session)}", (20, 90),
                   cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv.imshow("Attendance", frame)

        if cv.waitKey(1) & 0xFF == ord("q"):
            stop_event.set()
            break

    camera.release()
    cv.destroyAllWindows()