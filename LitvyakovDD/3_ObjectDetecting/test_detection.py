import unittest

from metrics import calculate_frame_stats, calculate_metrics, iou


class TestDetection(unittest.TestCase):
    def test_iou(self):
        self.assertEqual(iou((0, 0, 10, 10), (0, 0, 5, 10)), 0.5)

    def test_duplicate(self):
        car = (0, 0, 10, 10)
        detections = [(0.9, car), (0.8, car)]
        self.assertEqual(calculate_frame_stats(detections, [car]), (1, 1, 0))

    def test_empty_frame(self):
        self.assertEqual(calculate_frame_stats([], [(0, 0, 10, 10)]), (0, 0, 1))
        self.assertEqual(calculate_frame_stats([(0.9, (0, 0, 5, 5))], []), (0, 1, 0))
        self.assertEqual(calculate_metrics(0, 0, 0), (0, 0))

    def test_metrics(self):
        self.assertEqual(calculate_metrics(4, 1, 4), (0.5, 0.2))
