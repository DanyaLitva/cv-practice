import cv2


INPUT_SIZE = (640, 480)  # ширина и высота входа всех трёх моделей


class YOLO:
    def __init__(self, weights, classes, conf):
        self.net = cv2.dnn.readNetFromONNX(str(weights))
        names = classes.read_text(encoding="utf-8").splitlines()
        self.car_id = names.index("car")
        self.conf = conf

    def detect(self, image):
        # Из BGR-кадра получаем RGB-тензор со значениями от 0 до 1.
        blob = cv2.dnn.blobFromImage(image, 1 / 255, INPUT_SIZE, swapRB=True)
        self.net.setInput(blob)
        output = self.net.forward()
        if output.shape != (1, 84, 6300):
            raise ValueError(f"Ожидался выход (1, 84, 6300), получен {output.shape}")
        return process_output(output, image.shape, self.car_id, self.conf)


def process_output(output, shape, car_id, conf):
    # Из (1, 84, 6300) получаем по одной строке на каждую рамку.
    rows = output[0].T
    car_scores = rows[:, 4 + car_id]
    height, width = shape[:2]
    scale_x = width / INPUT_SIZE[0]
    scale_y = height / INPUT_SIZE[1]

    boxes, scores = [], []
    for row in rows[car_scores > conf]:
        # Оставляем рамку, если среди 80 классов победил car.
        if row[4:].argmax() != car_id:
            continue
        cx, cy, w, h = row[:4]
        x1 = max(0, round((cx - w / 2) * scale_x))
        y1 = max(0, round((cy - h / 2) * scale_y))
        x2 = min(width, round((cx + w / 2) * scale_x))
        y2 = min(height, round((cy + h / 2) * scale_y))
        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2 - x1, y2 - y1))
            scores.append(float(row[4 + car_id]))

    # OpenCV принимает (x, y, ширина, высота) и возвращает индексы оставшихся рамок.
    keep = cv2.dnn.NMSBoxes(boxes, scores, conf, 0.45)
    cars = []
    for i in keep:
        x, y, w, h = boxes[i]
        cars.append((scores[i], (x, y, x + w, y + h)))
    return cars
