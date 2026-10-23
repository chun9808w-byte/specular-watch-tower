"""Native-pixel quality and inference; digital zoom is a preview only."""

import cv2 as cv
import numpy as np

from engines.face_engine import face_crop, face_quality
from face_tracker import Detection

COLORS = {
    "known": (0, 220, 70),
    "unknown": (0, 230, 255),
    "spoof": (0, 130, 255),
    "uncertain": (200, 170, 90),
    "poor_quality": (255, 210, 40),
}


class Pipeline:
    def __init__(self, engine, gallery, cfg):
        self.engine, self.gallery, self.cfg = engine, gallery, cfg

    def analyze(self, frame, attendance=False):
        h, w = frame.shape[:2]
        width = min(w, self.cfg["detection_width"])
        height = max(1, round(h * width / w))
        small = cv.resize(frame, (width, height)) if width != w else frame
        faces = self.engine.detect(small)
        detections, previews = [], []
        if faces is None:
            return detections, previews
        for row in faces:
            face = np.asarray(row, dtype=np.float32).copy()
            face[[0, 2, 4, 6, 8, 10, 12]] *= w / width
            face[[1, 3, 5, 7, 9, 11, 13]] *= h / height
            box = tuple(map(int, face[:4]))
            good, reason, quality = face_quality(frame, face, self.cfg)
            crop = face_crop(frame, face, 1.5).copy()
            # Bound evidence memory while retaining an un-upscaled source crop.
            if crop.size and max(crop.shape[:2]) > 320:
                ratio = 320 / max(crop.shape[:2])
                crop = cv.resize(
                    crop, None, fx=ratio, fy=ratio, interpolation=cv.INTER_AREA
                )
            if not good:
                det = Detection(
                    box,
                    "poor_quality",
                    reliable=False,
                    quality=quality,
                    reason=reason,
                    crop=crop,
                )
            else:
                state, live_score = self.engine.liveness(frame, face)
                if state == "spoof":
                    det = Detection(
                        box, "spoof", liveness=live_score, quality=quality, crop=crop
                    )
                elif state != "live":
                    det = Detection(
                        box,
                        "uncertain",
                        liveness=live_score,
                        quality=quality,
                        reason="LIVENESS UNCERTAIN",
                        crop=crop,
                    )
                else:
                    emb = self.engine.embed(frame, face)
                    threshold = (
                        max(
                            self.cfg["match_threshold"],
                            self.cfg["attendance_threshold"],
                        )
                        if attendance
                        else self.cfg["match_threshold"]
                    )
                    match = self.gallery.match(emb, threshold, self.cfg["match_margin"])
                    det = Detection(
                        box,
                        match.status,
                        match.name,
                        match.score,
                        live_score,
                        emb,
                        quality=quality,
                        reason="SIMILAR IDENTITIES"
                        if match.status == "uncertain"
                        else "",
                        crop=crop,
                    )
            detections.append(det)
            if min(face[2:4]) < 140 and crop.size:
                previews.append(crop)
        return detections, previews


def drawing_items(detections):
    return [
        (
            *d.box,
            f"{d.label}  sim:{d.similarity:.2f} live:{d.liveness:.2f}"
            if d.status in ("known", "unknown")
            else d.label,
            COLORS.get(d.status, (200, 200, 200))
            if d.confirmed or d.status != "known"
            else (200, 170, 90),
        )
        for d in detections
    ]
