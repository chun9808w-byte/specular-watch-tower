"""
Thin wrapper around YuNet (detection) and SFace (recognition) so every
page in the GUI talks to the models the same way.
"""
import cv2 as cv

DETECTOR_MODEL = "models/face_detection_yunet_2023mar.onnx"
RECOGNIZER_MODEL = "models/face_recognition_sface_2021dec.onnx"

MATCH_THRESHOLD = 0.363  # SFace cosine similarity: higher = same person


class FaceEngine:
    def __init__(self):
        self.detector = cv.FaceDetectorYN.create(
            DETECTOR_MODEL, "", (320, 320),
            score_threshold=0.8, nms_threshold=0.3, top_k=5000,
        )
        self.recognizer = cv.FaceRecognizerSF.create(RECOGNIZER_MODEL, "")

    def detect(self, frame):
        h, w = frame.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(frame)
        return faces

    def embed(self, frame, face_row):
        aligned = self.recognizer.alignCrop(frame, face_row)
        return self.recognizer.feature(aligned).copy()

    def compare(self, emb1, emb2):
        return self.recognizer.match(emb1, emb2, cv.FaceRecognizerSF_FR_COSINE)

    def best_match(self, embedding, known_people):
        """known_people: [(name, embedding), ...]. Returns (name, score)."""
        best_name, best_score = "Unknown", -1.0
        for name, known_emb in known_people:
            score = self.compare(embedding, known_emb)
            if score > best_score:
                best_score, best_name = score, name
        if best_score >= MATCH_THRESHOLD:
            return best_name, best_score
        return "Unknown", best_score
