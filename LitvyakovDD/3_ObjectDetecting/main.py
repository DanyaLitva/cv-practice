import argparse
from pathlib import Path

import cv2

from download_models import MODEL_DIR, SOURCES
from metrics import load_ground_truth, calculate_frame_stats, calculate_metrics
from models import YOLO


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "car_detection_dataset"
FRAMES = DATA / "imgs_MOV03478"


def cli_argument_parser():
    parser = argparse.ArgumentParser(description="Поиск автомобилей на изображениях")
    parser.add_argument("mode", choices=["image", "sequence", "validate"])
    parser.add_argument("-m", "--model", choices=list(SOURCES), default="yolov8n")
    parser.add_argument("-i", "--input", type=Path, help="Снимок или папка кадров")
    parser.add_argument("-o", "--output", type=Path, help="Папка для готовых изображений")
    parser.add_argument("--show", action="store_true", help="Просмотр кадров по нажатию клавиши")
    parser.add_argument("--limit", type=int, help="Обработать первые N кадров")
    parser.add_argument("--conf", type=float, default=0.25, help="Порог уверенности")
    parser.add_argument("--weights", type=Path, help="Своя ONNX-модель с тем же входом и выходом")
    parser.add_argument("--classes", type=Path, default=ROOT / "coco.names")
    parser.add_argument("-a", "--annotations", type=Path, help="Разметка для validate")
    args = parser.parse_args()
    if not 0 <= args.conf <= 1 or (args.limit is not None and args.limit < 1):
        parser.error("Нужны порог от 0 до 1 и положительное число кадров")
    if args.mode == "validate" and not args.annotations:
        if args.input and args.input.resolve() != FRAMES.resolve():
            parser.error("Для своей папки укажите файл разметки через --annotations")
        args.annotations = DATA / "mov03478_bboxes.txt"
    return args


def draw_rectangles(image, detections):
    color = (90, 237, 135)
    for score, (x1, y1, x2, y2) in detections:
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        x = max(0, min(x1, image.shape[1] - 80))
        y = max(y1, 21)
        cv2.rectangle(image, (x, y - 21), (x + 80, y), color, -1)
        cv2.putText(image, f"CAR {score:.2f}", (x + 3, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)


def image_paths(args):
    if args.mode == "image":
        return [args.input or FRAMES / "000000.jpg"]
    folder = args.input or FRAMES
    paths = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    if not paths:
        raise ValueError(f"В папке {folder} нет изображений")
    if all(p.stem.isdigit() for p in paths):
        paths.sort(key=lambda p: int(p.stem))
    elif args.mode == "validate":
        raise ValueError("Для валидации имена файлов должны быть номерами кадров")
    else:
        paths.sort()
    return paths[:args.limit]


def main():
    args = cli_argument_parser()
    paths = image_paths(args)

    if args.output:
        if args.output.resolve() == paths[0].parent.resolve():
            raise ValueError("Для результатов выберите отдельную папку")
        args.output.mkdir(parents=True, exist_ok=True)

    weights = args.weights or MODEL_DIR / f"{args.model}.onnx"
    if not weights.is_file():
        raise FileNotFoundError(f"Нет файла {weights}. Запустите python download_models.py")
    model = YOLO(weights, args.classes, args.conf)
    if args.mode == "validate":
        truth = load_ground_truth(args.annotations)
        tp = fp = fn = 0

    for number, path in enumerate(paths, 1):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Не удалось прочитать {path}")
        detections = model.detect(image)

        if args.mode == "validate":
            frame_id = int(path.stem)  # 000123.jpg соответствует кадру 123
            found, extra, missed = calculate_frame_stats(detections, truth.get(frame_id, []))
            tp += found
            fp += extra
            fn += missed
            if number % 250 == 0 or number == len(paths):
                print(f"Обработано {number} из {len(paths)}")
        else:
            print(f"{path.name} — найдено {len(detections)}")
            for score, box in detections:
                print(f"  CAR {score:.2f} {box}")

        if args.output or args.show:
            draw_rectangles(image, detections)
        if args.output and not cv2.imwrite(str(args.output / path.name), image):
            raise OSError(f"Не удалось сохранить {path.name}")
        if args.show:
            cv2.imshow("CAR", image)
            if cv2.waitKey(0) == 27:  # Esc
                print(f"Просмотр остановлен на кадре {number}")
                break

    if args.show:
        cv2.destroyAllWindows()
    if args.mode == "validate":
        tpr, fdr = calculate_metrics(tp, fp, fn)
        print(f"TP={tp}  FP={fp}  FN={fn}")
        print(f"TPR={tpr:.4f}  FDR={fdr:.4f}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, cv2.error) as error:
        raise SystemExit(f"Ошибка — {error}")
