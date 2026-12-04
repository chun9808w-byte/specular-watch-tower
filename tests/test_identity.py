import json

import numpy as np
import pytest

from chokepoint.identity import Gallery, TrackletStore


def test_removing_last_identity_resets_gallery_dimension(tmp_path):
    gallery = Gallery("same-model")
    gallery.add("Volunteer", np.array([1, 0], np.float32))
    gallery.add("Volunteer", np.array([1, 0], np.float32))
    assert gallery.counts() == {"Volunteer": 2}
    gallery.remove("Volunteer")
    assert gallery.counts() == {} and gallery.dimension is None
    path = tmp_path / "gallery.npz"
    gallery.save(path)
    assert Gallery.load(path, "same-model").size == 0
    with pytest.raises(KeyError):
        gallery.remove("Missing")


def test_gallery_rejects_ambiguous_and_unknown_matches():
    gallery = Gallery("test-model")
    gallery.add("Alice", np.array([1.0, 0.0]))
    gallery.add("Bob", np.array([0.0, 1.0]))
    assert gallery.match(np.array([1.0, 0.0])).identity == "Alice"
    assert gallery.match(np.array([1.0, 1.0])).identity is None
    assert gallery.match(np.array([-1.0, -1.0])).identity is None
    assert gallery.match(np.array([0.8, 0.6]), margin=0.3).identity is None
    assert Gallery("test-model").match(np.ones(2)).identity is None


def test_roundtrip_preserves_enrollment_sample_weights_and_fingerprint(tmp_path):
    gallery = Gallery("sha256:model:arcface")
    gallery.add("Alice", np.array([1.0, 0.0]))
    gallery.add("Alice", np.array([0.0, 1.0]))
    path = tmp_path / "gallery.npz"
    gallery.save(path)
    restored = Gallery.load(path, "sha256:model:arcface")
    restored.add("Alice", np.array([1.0, 0.0]))
    # Equal weight across all three samples gives centroid [2,1].
    assert restored.match(np.array([2.0, 1.0])).similarity == pytest.approx(1.0)
    assert restored.identities == ("Alice",)
    with pytest.raises(ValueError, match="fingerprint"):
        Gallery.load(path, "sha256:another-model:arcface")
    with np.load(path, allow_pickle=False) as saved:
        assert json.loads(str(saved["metadata"].item()))["format_version"] == 1
    assert not list(tmp_path.glob("*.tmp"))


def test_empty_gallery_roundtrip_and_atomic_replacement(tmp_path):
    path = tmp_path / "gallery.npz"
    gallery = Gallery("test")
    gallery.save(path)
    assert Gallery.load(path, "test").size == 0
    gallery.add("Alice", np.ones(3))
    gallery.save(path)
    assert Gallery.load(path, "test").dimension == 3


@pytest.mark.parametrize(
    "embedding", [np.zeros(2), np.array([np.nan, 0]), np.array([np.inf, 0]), np.ones((1, 2))]
)
def test_invalid_embeddings_rejected(embedding):
    with pytest.raises(ValueError):
        Gallery("test").add("Alice", embedding)


def test_dimension_and_cancelling_enrollment_rejected_without_mutation():
    gallery = Gallery("test")
    gallery.add("Alice", np.array([1.0, 0]))
    with pytest.raises(ValueError, match="dimension"):
        gallery.add("Bob", np.ones(3))
    with pytest.raises(ValueError):
        gallery.add("Alice", np.array([-1.0, 0]))
    assert gallery.match(np.array([1.0, 0])).identity == "Alice"
    with pytest.raises(ValueError, match="dimension"):
        gallery.match(np.ones(3))


def test_tracklets_require_samples_and_consecutive_agreement():
    gallery = Gallery("test")
    gallery.add("Alice", np.array([1.0, 0]))
    store = TrackletStore(min_samples=3, confirm_matches=2)
    for frame in range(2):
        result = store.update(7, np.array([1.0, 0]), frame, gallery)
        assert result.identity is None
    assert store.update(7, np.array([1.0, 0]), 2, gallery).identity == "Alice"
    assert store.get(7).samples == 3


def test_candidate_flip_requires_recent_confirmation_even_after_minimum_samples():
    gallery = Gallery("test")
    gallery.add("Alice", np.array([1.0, 0.0]))
    gallery.add("Bob", np.array([0.0, 1.0]))
    store = TrackletStore(alpha=1, min_samples=3, confirm_matches=2)
    assert store.update(1, np.array([1.0, 0.0]), 0, gallery).status == "PENDING"
    assert store.update(1, np.array([1.0, 0.0]), 1, gallery).status == "PENDING"
    flipped = store.update(1, np.array([0.0, 1.0]), 2, gallery)
    assert flipped.samples == 3 and flipped.status == "PENDING"
    confirmed = store.update(1, np.array([0.0, 1.0]), 3, gallery)
    assert confirmed.identity == "Bob" and confirmed.status == "AUTHORIZED"


def test_conflicting_and_unknown_observations_clear_exposed_identity():
    gallery = Gallery("test")
    gallery.add("Alice", np.array([1.0, 0]))
    gallery.add("Bob", np.array([0.0, 1]))
    store = TrackletStore(alpha=1, min_samples=1, confirm_matches=2)
    store.update(7, np.array([1.0, 0]), 0, gallery)
    assert store.update(7, np.array([1.0, 0]), 1, gallery).identity == "Alice"
    assert store.update(7, np.array([0.0, 1]), 2, gallery).identity is None
    assert store.update(7, np.array([0.0, 1]), 3, gallery).identity == "Bob"
    assert store.update(7, np.array([-1.0, -1]), 4, gallery).identity is None
    assert store.update(7, np.array([0.0, 1]), 5, gallery).identity is None


def test_ema_and_expiry_are_independent_per_track():
    gallery = Gallery("test")
    gallery.add("Alice", np.array([1.0, 0]))
    gallery.add("Bob", np.array([0.0, 1]))
    store = TrackletStore(alpha=0.25, min_samples=1, confirm_matches=1, max_idle_frames=2)
    store.update(1, np.array([1.0, 0]), 0, gallery)
    store.update(2, np.array([0.0, 1]), 0, gallery)
    result = store.update(1, np.array([0.0, 1]), 1, gallery)
    assert result.identity == "Alice"
    assert result.similarity == pytest.approx(3 / np.sqrt(10))
    assert store.get(2).identity == "Bob"
    store.touch(1, 3)
    store.expire(3)
    assert store.get(2) is None
    assert store.get(1) is not None
    store.reset()
    assert store.get(1) is None


def test_expired_id_starts_a_fresh_tracklet_even_before_expire_call():
    gallery = Gallery("test")
    gallery.add("Alice", np.array([1.0, 0]))
    store = TrackletStore(min_samples=2, confirm_matches=1, max_idle_frames=2)
    store.update(1, np.array([1.0, 0]), 0, gallery)
    store.update(1, np.array([1.0, 0]), 1, gallery)
    result = store.update(1, np.array([1.0, 0]), 4, gallery)
    assert result.samples == 1
    assert result.identity is None


def test_low_similarity_requires_five_good_samples_and_nonempty_gallery():
    gallery = Gallery("test")
    gallery.add("Alice", np.array([1.0, 0.0]))
    store = TrackletStore(unknown_min_samples=5)
    results = [store.update(1, np.array([0.0, 1.0]), index, gallery) for index in range(5)]
    assert [result.status for result in results] == ["PENDING"] * 4 + ["UNAUTHORIZED"]
    assert results[-1].identity is None
    assert not results[-1].locked
    empty = Gallery("test")
    pending = TrackletStore()
    for index in range(8):
        result = pending.update(1, np.array([0.0, 1.0]), index, empty)
        assert result.status == "PENDING" and not result.locked


def test_gray_band_and_high_similarity_ambiguity_remain_pending():
    gallery = Gallery("test")
    gallery.add("Alice", np.array([1.0, 0.0]))
    gray = TrackletStore(alpha=1)
    for index in range(6):
        result = gray.update(1, np.array([0.4, np.sqrt(0.84)]), index, gallery)
        assert result.status == "PENDING"
    gallery.add("Bob", np.array([1.0, 0.01]))
    ambiguous = TrackletStore()
    for index in range(6):
        result = ambiguous.update(1, np.array([1.0, 0.0]), index, gallery)
        assert result.similarity > 0.9
        assert result.status == "PENDING"


def test_unknown_threshold_is_strict_and_unlocked_unknown_can_recover():
    gallery = Gallery("test")
    gallery.add("Alice", np.array([1.0, 0.0]))
    boundary = TrackletStore(alpha=1, unknown_threshold=0.5)
    for index in range(5):
        result = boundary.update(1, np.array([0.5, np.sqrt(0.75)]), index, gallery, threshold=0.8)
    assert result.similarity == 0.5
    assert result.status == "PENDING"
    store = TrackletStore(alpha=1)
    for index in range(5):
        result = store.update(1, np.array([0.0, 1.0]), index, gallery)
    assert result.status == "UNAUTHORIZED"
    assert store.update(1, np.array([0.4, np.sqrt(0.84)]), 5, gallery).status == "PENDING"
    assert store.update(1, np.array([1.0, 0.0]), 6, gallery).status == "PENDING"
    assert store.update(1, np.array([1.0, 0.0]), 7, gallery).status == "AUTHORIZED"


def test_decision_locks_are_optional_and_missing_visibility_forgets_evidence():
    gallery = Gallery("test")
    gallery.add("Alice", np.array([1.0, 0.0]))
    store = TrackletStore(lock_authorized=True)
    for index in range(4):
        authorized = store.update(1, np.array([1.0, 0.0]), index, gallery)
    assert authorized.status == "AUTHORIZED" and authorized.locked
    assert store.update(1, np.array([0.0, 1.0]), 4, gallery) == authorized
    for index in range(5):
        unknown = store.update(2, np.array([0.0, 1.0]), index, gallery)
    assert unknown.status == "UNAUTHORIZED" and not unknown.locked
    continued = store.update(2, np.array([0.0, 1.0]), 5, gallery)
    assert continued.samples == 6 and continued.status == "UNAUTHORIZED"
    copied = store.embedding(2)
    copied[:] = 0
    assert np.linalg.norm(store.embedding(2)) == pytest.approx(1)
    assert store.retain_visible({2}) == {1}
    assert store.get(1) is None and store.embedding(1) is None
    assert store.get(2) == continued
    fresh = store.update(1, np.array([1.0, 0.0]), 6, gallery)
    assert fresh.samples == 1 and fresh.status == "PENDING" and not fresh.locked
    store.expire(100)
    assert store.get(2) is None
