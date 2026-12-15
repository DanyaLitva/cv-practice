import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from frames import FrameReader, FrameWriter
from metrics import calculate_frame_stats, calculate_metrics, load_ground_truth
from models import YOLOv5, YOLOv8And11
from utils import Detection, Image


# Проверяет работу с кадрами, обработку предсказаний и подсчёт метрик.
class Tests(unittest.TestCase):
    # Проверяем, что после удаления полей рамка вернулась на своё место.
    def test_padding(self):
        image = Image(np.zeros((480, 640, 3), np.uint8))
        self.assertEqual(image.blob().shape, (1, 3, 640, 640))
        boxes = np.array([[320, 320, 640, 480]])
        self.assertEqual(image.restore(boxes).tolist(), [[0, 0, 640, 480]])

    # Проверяем дубли, пустые кадры и совпадение ровно на пороге IoU.
    def test_matching(self):
        box = (0, 0, 20, 20)
        car = Detection(box, 0.9)
        self.assertEqual(calculate_frame_stats([car, car], [box], 0.5), (1, 1, 0))
        self.assertEqual(calculate_frame_stats([car], [], 0.5), (0, 1, 0))
        self.assertEqual(calculate_frame_stats([], [box], 0.5), (0, 0, 1))
        self.assertEqual(calculate_frame_stats([car], [(0, 0, 10, 20)], 0.5), (1, 0, 0))
        self.assertEqual(calculate_metrics(2, 2, 6), (0.25, 0.5))
        self.assertEqual(calculate_metrics(0, 0, 0), (0, 0))

    # Проверяем порядок кадров и исключение автобусов из разметки.
    def test_io(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            labels = path / "labels.txt"
            labels.write_text("2 BUS 0 0 4 4\n10 CAR 0 0 5 5\n")
            self.assertEqual(load_ground_truth(labels), {10: [(0, 0, 5, 5)]})
            frame = np.zeros((48, 64, 3), np.uint8)
            FrameWriter.create(path, 25).write_all([[(10, frame), (2, frame)]])
            reader = FrameReader.create(path)
            self.assertEqual([i for i, _ in reader], [2, 10])

    # Проверяем оба формата выхода сети и подавление дублей на искусственных данных.
    def test_decoding_and_nms(self):
        image = Image(np.zeros((640, 640, 3), np.uint8))
        for cls in (YOLOv5, YOLOv8And11):
            model = cls.__new__(cls)
            model.classes, model.car = 2, 1
            model.confidence, model.nms = 0.25, 0.45
            rows = np.array([[50, 50, 20, 20, 0, 0.9],
                             [51, 51, 20, 20, 0, 0.8],
                             [90, 90, 20, 20, 0.8, 0.4]], np.float32)
            if cls is YOLOv5:
                output = np.insert(rows, 4, 0.5, axis=1)[None]
            else:
                output = rows.T[None]
            cars = model.process_output(output, image)
            self.assertEqual(len(cars), 1)
            self.assertAlmostEqual(cars[0].score, 0.45 if cls is YOLOv5 else 0.9)


if __name__ == "__main__":
    unittest.main()
