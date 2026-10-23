import unittest

import numpy as np

import config
from engines.face_engine import face_quality
from engines.matching import Gallery
from engines.pipeline import Pipeline


class FakeEngine:
    def __init__(self, faces, state="live", score=0.95):
        self.faces = faces
        self.state = state
        self.score = score
        self.emb_calls = []
        self.live_calls = []

    def detect(self, image):
        return self.faces

    def liveness(self, image, face):
        self.live_calls.append(face.copy())
        return self.state, self.score

    def embed(self, image, face):
        self.emb_calls.append(face.copy())
        return np.array([1, 0])


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {**config.DEFAULTS, "min_blur": 0, "detection_width": 640}
        self.frame = np.full((480, 640, 3), 120, np.uint8)
        self.face = np.array(
            [
                100,
                100,
                100,
                100,
                120,
                130,
                170,
                130,
                150,
                150,
                125,
                175,
                175,
                175,
                0.95,
            ],
            np.float32,
        )

    def test_far_preview_never_claims_identity(self):
        face = self.face.copy()
        face[2:4] = 40
        engine = FakeEngine(np.stack([face]))
        pipeline = Pipeline(engine, Gallery([("A", [1, 0])]), self.cfg)
        detections, previews = pipeline.analyze(self.frame)
        self.assertEqual(detections[0].status, "poor_quality")
        self.assertEqual(detections[0].reason, "TOO FAR")
        self.assertFalse(detections[0].reliable)
        self.assertEqual(engine.emb_calls, [])
        self.assertEqual(engine.live_calls, [])
        self.assertEqual(len(previews), 1)

    def test_uncertain_liveness_and_spoof_block_recognition(self):
        for state in ("uncertain", "spoof"):
            engine = FakeEngine(np.stack([self.face]), state)
            ds, _ = Pipeline(engine, Gallery([("A", [1, 0])]), self.cfg).analyze(
                self.frame
            )
            self.assertEqual(ds[0].status, state)
            self.assertEqual(engine.emb_calls, [])

    def test_original_landmarks_scaled_correctly(self):
        engine = FakeEngine(np.stack([self.face]))
        frame = np.full((960, 1280, 3), 120, np.uint8)
        Pipeline(engine, Gallery([("A", [1, 0])]), self.cfg).analyze(frame)
        np.testing.assert_allclose(engine.emb_calls[0][:14], self.face[:14] * 2)
        self.assertAlmostEqual(engine.emb_calls[0][14], self.face[14])

    def test_similar_people_are_uncertain(self):
        engine = FakeEngine(np.stack([self.face]))
        ds, _ = Pipeline(
            engine, Gallery([("A", [1, 0]), ("B", [0.99, 0.01])]), self.cfg
        ).analyze(self.frame)
        self.assertEqual(ds[0].status, "uncertain")

    def test_empty_gallery_still_monitor_unknown(self):
        engine = FakeEngine(np.stack([self.face]))
        ds, _ = Pipeline(engine, Gallery([]), self.cfg).analyze(self.frame)
        self.assertEqual(ds[0].status, "unknown")

    def test_quality_rejects_dark_bright_and_blur(self):
        for pixel, reason in ((0, "TOO DARK"), (255, "TOO BRIGHT"), (120, "BLURRY")):
            good, label, _ = face_quality(
                np.full_like(self.frame, pixel), self.face, config.DEFAULTS
            )
            self.assertFalse(good)
            self.assertEqual(label, reason)
