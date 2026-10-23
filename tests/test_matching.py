import unittest

from engines.matching import Gallery


class MatchingTests(unittest.TestCase):
    def test_group_samples_by_identity_before_margin(self):
        gallery = Gallery([("A", [1, 0]), ("A", [0.99, 0.01]), ("B", [0, 1])])
        self.assertEqual(gallery.match([1, 0]).name, "A")

    def test_ambiguous_neighbours_are_not_named(self):
        gallery = Gallery([("A", [1, 0]), ("B", [0.99, 0.01])])
        result = gallery.match([1, 0])
        self.assertEqual(result.status, "uncertain")
        self.assertEqual(result.name, "Unknown")

    def test_reject_below_threshold(self):
        self.assertEqual(Gallery([("A", [1, 0])]).match([0, 1]).status, "unknown")

    def test_normalize_before_cosine(self):
        self.assertAlmostEqual(Gallery([("A", [10, 0])]).match([20, 0]).score, 1)

    def test_empty_zero_invalid_and_wrong_shape_fail_closed(self):
        self.assertEqual(Gallery([]).match([1, 0]).status, "unknown")
        gallery = Gallery([("A", [1, 0]), ("B", [float("nan"), 0]), ("C", [0, 0])])
        self.assertEqual(len(gallery.names), 1)
        for vec in ([0, 0], [float("nan"), 1], [1, 0, 0]):
            self.assertEqual(gallery.match(vec).status, "unknown")

    def test_best_sample_can_recognize_side_angle(self):
        gallery = Gallery([("A", [1, 0, 0]), ("A", [0, 1, 0]), ("B", [0, 0, 1])])
        self.assertEqual(gallery.match([0, 1, 0]).name, "A")
