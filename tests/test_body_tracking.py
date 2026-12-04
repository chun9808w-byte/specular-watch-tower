from types import SimpleNamespace

import numpy as np
import pytest

from chokepoint.body_tracking import AppearanceCache, associate_faces_to_bodies
from chokepoint.types import Detection, TrackedFace


def face(box):
    return Detection(np.asarray(box, dtype=np.float32), 0.9, np.zeros((5, 2), np.float32))


def body(track_id, box):
    return TrackedFace(track_id, SimpleNamespace(bbox=np.asarray(box, dtype=np.float32), score=0.9))


def test_pairs_small_face_to_correct_body_without_large_face_body_iou():
    faces = [face([30, 20, 60, 60]), face([220, 25, 250, 65])]
    bodies = [body(10, [10, 10, 100, 300]), body(20, [200, 10, 290, 300])]
    assert associate_faces_to_bodies(bodies, faces) == {10: faces[0], 20: faces[1]}
    assert associate_faces_to_bodies(list(reversed(bodies)), list(reversed(faces))) == {
        10: faces[0], 20: faces[1]
    }


def test_overlapping_bodies_do_not_guess_an_identity():
    candidate = face([50, 20, 80, 70])
    bodies = [body(10, [10, 10, 110, 300]), body(20, [30, 10, 130, 300])]
    assert associate_faces_to_bodies(bodies, [candidate]) == {}
    assert associate_faces_to_bodies(bodies, [candidate], ambiguity_margin=0) == {}


def test_two_faces_in_one_body_box_are_rejected_instead_of_choosing_a_name():
    faces = [face([25, 20, 55, 65]), face([70, 25, 100, 70])]
    assert associate_faces_to_bodies([body(10, [10, 10, 120, 300])], faces) == {}


def test_face_near_legs_or_outside_body_is_not_associated():
    faces = [face([30, 210, 60, 250]), face([90, 20, 130, 70])]
    assert associate_faces_to_bodies([body(10, [10, 10, 100, 300])], faces) == {}


def test_duplicate_track_ids_and_invalid_geometry_cannot_attach_identity():
    faces = [face([30, 20, 60, 70]), face([np.nan, 1, 4, 5])]
    bodies = [body(10, [10, 10, 100, 300]), body(10, [0, 0, 200, 300])]
    assert associate_faces_to_bodies(bodies, faces) == {}
    assert associate_faces_to_bodies([body(10, [1, 2, 0, 3])], faces) == {}


def test_reappearing_body_gets_tentative_candidate_without_authorization():
    cache = AppearanceCache(ttl_seconds=30)
    cache.remember("Ali", np.array([1, 0, 0]), now=0)
    result = cache.match(np.array([0.99, 0.02, 0]), now=5)
    assert result.identity == "Ali"
    assert result.similarity > 0.99
    assert result.age_seconds == 5
    assert result.requires_face_confirmation is True
    # Merely finding a candidate does not refresh its retention timer.
    assert cache.match(np.array([1, 0, 0]), now=30) is None
    assert cache.size == 0


def test_similar_clothing_candidates_require_a_clear_margin():
    cache = AppearanceCache(threshold=0.85, margin=0.1)
    cache.remember("Ali", np.array([1, 0, 0]), now=0)
    cache.remember("Bea", np.array([0.99, 0.05, 0]), now=0)
    assert cache.match(np.array([1, 0, 0]), now=2) is None


def test_visible_identity_and_revoked_identity_are_ineligible():
    cache = AppearanceCache()
    cache.remember("Ali", np.array([1, 0]), now=0)
    assert cache.match(np.array([1, 0]), active_identities={"Ali"}, now=2) is None
    assert cache.match(np.array([1, 0]), eligible=lambda identity: identity != "Ali", now=2) is None


def test_excluding_active_best_match_cannot_promote_a_weaker_identity():
    cache = AppearanceCache(threshold=0.85, margin=0.1)
    cache.remember("Ali", np.array([1, 0]), now=0)
    cache.remember("Bea", np.array([0.88, 0.475]), now=0)
    assert cache.match(np.array([1, 0]), active_identities={"Ali"}, now=2) is None
    assert cache.match(np.array([1, 0]), eligible=lambda name: name == "Bea", now=2) is None


def test_cache_is_bounded_and_reset_removes_cross_camera_evidence():
    cache = AppearanceCache(max_entries=2)
    cache.remember("Ali", np.array([1, 0, 0]), now=0)
    cache.remember("Bea", np.array([0, 1, 0]), now=1)
    cache.remember("Cal", np.array([0, 0, 1]), now=2)
    assert cache.size == 2
    assert cache.match(np.array([1, 0, 0]), now=2) is None
    assert cache.match(np.array([0, 1, 0]), now=2).identity == "Bea"
    cache.reset()
    assert cache.size == 0
    assert cache.match(np.array([0, 1, 0]), now=3) is None
    # A new adapter dimension is legal after reset/expiry.
    cache.remember("Ali", np.array([1, 0]), now=3)
    assert cache.match(np.array([1, 0]), now=4).identity == "Ali"


def test_remember_owns_its_vectors_and_rejects_incompatible_dimensions():
    cache = AppearanceCache()
    prototype = np.array([1.0, 0.0])
    cache.remember("Ali", prototype, now=0)
    prototype[:] = [0, 1]
    assert cache.match(np.array([1, 0]), now=1).identity == "Ali"
    with pytest.raises(ValueError, match="dimension"):
        cache.match(np.array([1, 0, 0]), now=1)


@pytest.mark.parametrize("vector", [[0, 0], [np.nan, 1], [np.inf, 1], [[1, 0]], [1]])
def test_invalid_appearance_vectors_fail_closed(vector):
    cache = AppearanceCache()
    with pytest.raises(ValueError):
        cache.remember("Ali", np.array(vector), now=0)
    with pytest.raises(ValueError):
        cache.match(np.array(vector), now=0)


def test_backwards_clock_cannot_reuse_future_evidence():
    cache = AppearanceCache()
    cache.remember("Ali", np.array([1, 0]), now=10)
    assert cache.match(np.array([1, 0]), now=9) is None
