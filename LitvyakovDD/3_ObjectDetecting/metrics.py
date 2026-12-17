def load_ground_truth(path):
    cars = {}
    with open(path, encoding="utf-8-sig") as file:
        for line in file:
            if not line.strip():
                continue
            frame, label, x1, y1, x2, y2 = line.split()
            if label == "CAR":
                box = (int(x1), int(y1), int(x2), int(y2))
                if box[0] >= box[2] or box[1] >= box[3]:
                    raise ValueError(f"Некорректная рамка на кадре {frame}")
                cars.setdefault(int(frame), []).append(box)
    return cars


def iou(a, b):
    # IoU = площадь пересечения / площадь объединения.
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area_a + area_b - intersection)


def calculate_frame_stats(detections, truth):
    remaining = truth.copy()
    tp = 0
    # Сначала сопоставляем самые уверенные предсказания.
    for score, box in sorted(detections, reverse=True):
        if not remaining:
            break
        overlaps = [iou(box, target) for target in remaining]
        best = max(overlaps)
        if best >= 0.5:
            tp += 1
            remaining.pop(overlaps.index(best))  # одну машину учитываем один раз
    fp = len(detections) - tp
    fn = len(remaining)
    return tp, fp, fn


def calculate_metrics(tp, fp, fn):
    tpr = tp / (tp + fn) if tp + fn else 0
    fdr = fp / (tp + fp) if tp + fp else 0
    return tpr, fdr
