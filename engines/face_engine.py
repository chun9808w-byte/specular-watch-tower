"""One consistent model wrapper for enrollment, recognition, and attendance."""

from pathlib import Path

import cv2 as cv
import numpy as np

import config
from engines.matching import Gallery

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"


def face_crop(frame, face, context=1.0):
    h, w = frame.shape[:2]
    x, y, fw, fh = map(float, face[:4])
    cx, cy = x + fw / 2, y + fh / 2
    x1, y1 = max(0, int(cx - fw * context / 2)), max(0, int(cy - fh * context / 2))
    x2, y2 = min(w, int(cx + fw * context / 2)), min(h, int(cy + fh * context / 2))
    return frame[y1:y2, x1:x2]


def face_quality(frame, face, cfg):
    crop = face_crop(frame, face)
    if crop.size == 0:
        return False, "OUT OF FRAME", 0.0
    if min(face[2:4]) < cfg["min_face_size"]:
        return False, "TOO FAR", 0.0
    if crop.shape[0] < face[3] * 0.8 or crop.shape[1] < face[2] * 0.8:
        return False, "FACE CLIPPED", 0.0
    gray = cv.cvtColor(crop, cv.COLOR_BGR2GRAY)
    # Fixed-size measurement makes blur thresholds less sensitive to camera resolution.
    gray = cv.resize(gray, (112, 112), interpolation=cv.INTER_AREA)
    blur = float(cv.Laplacian(gray, cv.CV_64F).var())
    brightness = float(gray.mean())
    if brightness < 35:
        return False, "TOO DARK", blur
    if brightness > 225:
        return False, "TOO BRIGHT", blur
    if blur < cfg["min_blur"]:
        return False, "BLURRY", blur
    return True, "", blur


class FaceEngine:
    def __init__(self, cfg=None):
        self.cfg = cfg or config.load_config()
        self.detector = cv.FaceDetectorYN.create(
            str(MODEL_DIR / "face_detection_yunet_2023mar.onnx"),
            "",
            (320, 320),
            score_threshold=float(self.cfg["detector_threshold"]),
            nms_threshold=0.3,
            top_k=5000,
        )
        self.recognizer = cv.FaceRecognizerSF.create(
            str(MODEL_DIR / "face_recognition_sface_2021dec.onnx"), ""
        )
        self._session = None

    def detect(self, frame):
        h, w = frame.shape[:2]
        self.detector.setInputSize((w, h))
        return self.detector.detect(frame)[1]

    def embed(self, frame, face_row):
        return self.recognizer.feature(
            self.recognizer.alignCrop(frame, face_row)
        ).copy()

    def compare(self, emb1, emb2):
        return self.recognizer.match(emb1, emb2, cv.FaceRecognizerSF_FR_COSINE)

    def best_match(self, embedding, known_people):
        match = Gallery(known_people).match(
            embedding, self.cfg["match_threshold"], self.cfg["match_margin"]
        )
        return match.name, match.score

    def _load_liveness(self):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(MODEL_DIR / "MiniFASNetV2.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    def liveness(self, frame, face):
        if self._session is None:
            self._load_liveness()
        ih, iw = frame.shape[:2]
        x, y, fw, fh = map(float, face[:4])
        scale = min(2.7, (iw - 1) / max(fw, 1), (ih - 1) / max(fh, 1))
        cw, ch = max(1, int(fw * scale)), max(1, int(fh * scale))
        # Shift an edge crop inward, preserving context rather than clipping it.
        x1 = max(0, min(iw - cw, int(x + fw / 2 - cw / 2)))
        y1 = max(0, min(ih - ch, int(y + fh / 2 - ch / 2)))
        crop = frame[y1 : y1 + ch, x1 : x1 + cw]
        if crop.size == 0:
            return "uncertain", 0.0
        inp = self._session.get_inputs()[0]
        height, width = int(inp.shape[2]), int(inp.shape[3])
        # Preserve supplied export's BGR, float32 0..255, NCHW contract.
        tensor = (
            cv.resize(crop, (width, height)).astype(np.float32).transpose(2, 0, 1)[None]
        )
        logits = np.asarray(
            self._session.run(None, {inp.name: tensor})[0], dtype=np.float32
        ).reshape(-1)
        if logits.size != 3 or not np.isfinite(logits).all():
            return "uncertain", 0.0
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        score = float(probs[1])
        if score >= self.cfg["live_threshold"]:
            return "live", score
        if score <= self.cfg["spoof_threshold"] and int(probs.argmax()) != 1:
            return "spoof", score
        return "uncertain", score
