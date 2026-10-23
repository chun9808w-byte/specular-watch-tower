import unittest

import numpy as np

from engines.attendance_engine import AttendanceGate
from face_tracker import Detection, FaceTracker


def det(status="known", name="A", **kwargs):
    return Detection((100, 100, 100, 100), status, name, 0.8, 0.95, **kwargs)


class TrackerTests(unittest.TestCase):
    def test_no_name_before_four_observations_and_dedupe(self):
        tracker = FaceTracker()
        events = []
        for i in range(10):
            d = det()
            events += tracker.update([d], i * 0.2)
            if i < 3:
                self.assertFalse(d.confirmed)
                self.assertNotIn(" A", d.label)
        self.assertEqual([e.status for e in events], ["known"])
        self.assertTrue(d.confirmed)

    def test_unreliable_zoom_cannot_confirm_identity(self):
        tracker = FaceTracker()
        for i in range(20):
            d = det(reliable=False)
            self.assertEqual(tracker.update([d], i * 0.2), [])
            self.assertFalse(d.confirmed)

    def test_votes_are_bounded_and_require_majority(self):
        tracker = FaceTracker()
        for i in range(3):
            tracker.update([det()], i * 0.1)
        for i in range(20):
            tracker.update([det("uncertain")], 0.3 + i * 0.1)
        d = det()
        self.assertEqual(tracker.update([d], 2.4), [])
        self.assertFalse(d.confirmed)
        self.assertLessEqual(len(tracker.tracks[0].history), 7)

    def test_expire_before_matching(self):
        tracker = FaceTracker()
        d = det()
        tracker.update([d], 0)
        old = d.track_id
        d = det()
        tracker.update([d], 4)
        self.assertNotEqual(d.track_id, old)

    def test_long_gap_clears_votes(self):
        tracker = FaceTracker()
        for i in range(3):
            tracker.update([det()], i * 0.1)
        d = det()
        self.assertEqual(tracker.update([d], 1.2), [])
        self.assertFalse(d.confirmed)

    def test_spoof_requires_recent_repeated_evidence(self):
        tracker = FaceTracker()
        events = []
        for i in range(10):
            events += tracker.update([det("spoof")], i * 0.2)
        self.assertEqual([e.status for e in events], ["spoof"])

    def test_prior_live_votes_do_not_suppress_later_spoof(self):
        tracker = FaceTracker()
        for i in range(20):
            tracker.update([det()], i * 0.2)
        events = []
        for i in range(7):
            events += tracker.update([det("spoof")], 4 + i * 0.2)
        self.assertEqual([e.status for e in events], ["spoof"])

    def test_unknown_labels_and_dwell_event_once(self):
        tracker = FaceTracker(cfg={"unknown_dwell_seconds": 2})
        events = []
        for i in range(25):
            events += tracker.update(
                [det("unknown", embedding=np.array([1, 0]))], i * 0.2
            )
        self.assertEqual([e.status for e in events], ["unknown", "unknown_dwell"])
        self.assertEqual(events[0].name, events[1].name)
        self.assertGreaterEqual(events[1].duration, 2)

    def test_unknown_dwell_resets_on_uncertain(self):
        tracker = FaceTracker(cfg={"unknown_dwell_seconds": 2})
        events = []
        for i in range(10):
            events += tracker.update([det("unknown")], i * 0.2)
        tracker.update([det("uncertain")], 2)
        for i in range(8):
            events += tracker.update([det("unknown")], 2.2 + i * 0.2)
        self.assertNotIn("unknown_dwell", [e.status for e in events])

    def test_far_capture_is_not_identity_or_spoof(self):
        tracker = FaceTracker()
        events = []
        for i in range(15):
            events += tracker.update(
                [det("poor_quality", reliable=False, reason="TOO FAR")], i * 0.2
            )
        self.assertEqual([e.status for e in events], ["far_face"])

    def test_returning_unknown_conservatively_deduplicated(self):
        tracker = FaceTracker()
        events = []
        for start in (0, 6):
            for i in range(11):
                events += tracker.update(
                    [det("unknown", embedding=[1, 0])], start + i * 0.2
                )
        self.assertEqual([e.status for e in events], ["unknown"])
        self.assertEqual(tracker.tracks[0].visitor, "Visitor-001")

    def test_one_to_one_association(self):
        tracker = FaceTracker()
        a = det()
        b = det()
        tracker.update([a, b], 0)
        self.assertNotEqual(a.track_id, b.track_id)

    def test_appearance_prevents_inheriting_other_person_votes(self):
        tracker = FaceTracker()
        for i in range(4):
            tracker.update([det(embedding=[1, 0])], i * 0.1)
        d = det(name="B", embedding=[0, 1])
        tracker.update([d], 0.4)
        self.assertFalse(d.confirmed)
        self.assertEqual(len(tracker.tracks), 2)


class AttendanceTests(unittest.TestCase):
    def known(self, name="A", tid=1):
        d = det(name=name)
        d.track_id = tid
        d.confirmed = True
        return d

    def test_continuous_confirmed_dwell_and_once_per_session(self):
        gate = AttendanceGate(1)
        self.assertEqual(gate.update([self.known()], 0), [])
        self.assertEqual(gate.update([self.known()], 0.5), [])
        self.assertEqual(gate.update([self.known()], 1), ["A"])
        self.assertEqual(gate.update([self.known()], 1.5), [])

    def test_absence_spoof_uncertainty_and_unconfirmed_reset(self):
        for interruption in ([], [det("spoof")], [det("uncertain")], [det()]):
            gate = AttendanceGate(1)
            gate.update([self.known()], 0)
            gate.update(interruption, 0.5)
            self.assertEqual(gate.update([self.known()], 1), [])
            self.assertEqual(gate.update([self.known()], 1.5), [])
            self.assertEqual(gate.update([self.known()], 2), ["A"])

    def test_identity_change_and_long_stall_reset(self):
        gate = AttendanceGate(1)
        gate.update([self.known()], 0)
        self.assertEqual(gate.update([self.known("B")], 0.5), [])
        self.assertEqual(gate.update([self.known("B")], 1), [])
        self.assertEqual(gate.update([self.known("B")], 2), [])

    def test_two_tracks_cannot_share_a_dwell_timer(self):
        gate = AttendanceGate(1)
        gate.update([self.known()], 0)
        self.assertEqual(gate.update([self.known(tid=2)], 0.5), [])
        self.assertEqual(gate.update([self.known(tid=2)], 1), [])
