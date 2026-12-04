import cv2
import numpy as np
import pytest

from chokepoint.evidence_image import enlarge_evidence


@pytest.mark.parametrize("shape,expected", [((60, 90), (120, 180)), ((720, 960), (960, 1280))])
def test_enlargement_is_bounded_preserves_aspect_and_original(shape, expected):
    source = np.full((*shape, 3), 91, np.uint8)
    ok, encoded = cv2.imencode(".jpg", source)
    assert ok
    original = encoded.tobytes()
    result = enlarge_evidence(original)
    assert cv2.imdecode(np.frombuffer(result, np.uint8), cv2.IMREAD_COLOR).shape[:2] == expected
    assert cv2.imdecode(np.frombuffer(original, np.uint8), cv2.IMREAD_COLOR).shape[:2] == shape
    assert original == encoded.tobytes()


def test_invalid_saved_image_is_rejected():
    with pytest.raises(ValueError, match="decode"):
        enlarge_evidence(b"not an image")
