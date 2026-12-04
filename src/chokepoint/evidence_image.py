"""Small CPU-only enlargements for manual review, never recognition input."""

import cv2
import numpy as np

MAX_SIDE = 1280


def enlarge_evidence(jpeg: bytes) -> bytes:
    """Return a separate bounded 2x cubic JPEG; preserve the stored original."""
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Saved image could not be decoded.")
    height, width = image.shape[:2]
    scale = min(2.0, MAX_SIDE / max(height, width))
    if scale <= 1:
        return jpeg
    enlarged = cv2.resize(
        image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_CUBIC
    )
    ok, encoded = cv2.imencode(".jpg", enlarged, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("Saved image could not be enlarged.")
    return encoded.tobytes()
