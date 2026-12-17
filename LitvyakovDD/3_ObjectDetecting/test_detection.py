import unittest

import numpy as np

from metrics import calculate_frame_stats, calculate_metrics, iou
from models import process_output


class TestYOLO(unittest.TestCase):
    def test_filter_and_nms(self):
        # Первые две рамки дублируют машину, третья слабая, на четвёртой автобус.
        output = np.zeros((1, 84, 4), dtype=np.float32)
        output[0, :4] = [[100, 101, 200, 300], [50] * 4, [40] * 4, [20] * 4]
        output[0, 6] = [0.9, 0.8, 0.2, 0.6]  # car
        output[0, 9, 3] = 0.95  # bus
        cars = process_output(output, (480, 640, 3), car_id=2, conf=0.25)
        self.assertEqual(len(cars), 1)
        self.assertAlmostEqual(cars[0][0], 0.9)
        self.assertEqual(cars[0][1], (80, 40, 120, 60))

    def test_resize_and_clip(self):
        output = np.zeros((1, 84, 1), dtype=np.float32)
        output[0, :4, 0] = [10, 450, 60, 100]
        output[0, 6, 0] = 0.75
        cars = process_output(output, (240, 1280, 3), car_id=2, conf=0.25)
        self.assertEqual(cars, [(0.75, (0, 200, 80, 240))])
        self.assertEqual(process_output(output, (240, 1280, 3), 2, 0.9), [])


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
