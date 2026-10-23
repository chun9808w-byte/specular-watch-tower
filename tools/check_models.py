"""No-camera smoke check: python tools/check_models.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2 as cv
import numpy as np

from engines.face_engine import FaceEngine


def main():
    engine = FaceEngine()
    engine._load_liveness()
    blank = np.zeros((320, 320, 3), np.uint8)
    assert engine.detect(blank) is None, "Unexpected face in blank image"
    # Exercise SFace with synthetic landmarks to verify the shipped binary's feature contract.
    face = np.array(
        [80, 80, 160, 160, 120, 135, 200, 135, 160, 165, 125, 205, 195, 205, 0.99],
        np.float32,
    )
    embedding = engine.embed(np.full_like(blank, 120), face)
    assert embedding.shape == (1, 128) and np.isfinite(embedding).all()
    state, score = engine.liveness(np.full_like(blank, 120), face)
    assert state in ("live", "spoof", "uncertain") and 0 <= score <= 1
    print(
        f"OK: OpenCV {cv.__version__}; YuNet, SFace (128-D), and MiniFASNetV2 inference completed."
    )
    print(
        "This checks model compatibility, not recognition or spoof-detection accuracy."
    )


if __name__ == "__main__":
    main()
