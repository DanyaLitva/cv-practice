from pathlib import Path

import cv2


MODELS = Path(__file__).resolve().parent / "models"


class Detector:
    def __init__(self, name, weights, classes, conf):
        self.name = name
        self.conf = conf
        names = classes.read_text(encoding="utf-8").splitlines()
        self.car_id = names.index("car")

        if name == "yolox":
            path = weights or MODELS / "yolox_s.onnx"
            self.net = cv2.dnn.readNetFromONNX(str(path))
        else:
            path = weights or MODELS / f"{name}.pb"
            self.net = cv2.dnn.DetectionModel(str(path), str(path.with_suffix(".pbtxt")))
            size = (300, 300) if name == "ssd" else (800, 600)
            self.net.setInputParams(size=size, swapRB=True)
            if name == "ssd":
                self.car_id += 1  # у SSD нулевой класс отведён под фон

    def detect(self, image):
        if self.name == "yolox":
            return self.detect_yolox(image)

        # Для SSD и Faster R-CNN OpenCV сам выполняет предобработку и разбирает выход.
        ids, scores, boxes = self.net.detect(image, self.conf, 0.45)
        cars = []
        for label, score, box in zip(ids, scores, boxes):
            if label == self.car_id:
                x, y, w, h = map(int, box)
                cars.append((score, (x, y, x + w, y + h)))
        return cars

    def detect_yolox(self, image):
        height, width = image.shape[:2]
        blob = cv2.dnn.blobFromImage(image, size=(640, 640))
        self.net.setInput(blob)
        rows = self.net.forward()[0]

        boxes, scores = [], []
        for row in rows:
            # Вероятность объекта умножаем на оценку класса car.
            score = row[4] * row[5 + self.car_id]
            if score <= self.conf:
                continue
            cx, cy, w, h = row[:4]
            x1 = max(0, round((cx - w / 2) * width / 640))
            y1 = max(0, round((cy - h / 2) * height / 640))
            x2 = min(width, round((cx + w / 2) * width / 640))
            y2 = min(height, round((cy + h / 2) * height / 640))
            if x2 > x1 and y2 > y1:
                boxes.append((x1, y1, x2 - x1, y2 - y1))
                scores.append(float(score))

        # NMS оставляет одну рамку из нескольких перекрывающихся.
        keep = cv2.dnn.NMSBoxes(boxes, scores, self.conf, 0.45)
        cars = []
        for i in keep:
            x, y, w, h = boxes[i]
            cars.append((scores[i], (x, y, x + w, y + h)))
        return cars
