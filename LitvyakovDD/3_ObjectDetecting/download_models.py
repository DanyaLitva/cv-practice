"""Однократная загрузка весов из OpenCV и TensorFlow Model Zoo."""

from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve


FOLDER = Path(__file__).resolve().parent / "models"
SOURCES = {
    "ssd": "ssd_mobilenet_v1_coco_2017_11_17",
    "rcnn": "faster_rcnn_inception_v2_coco_2018_01_28",
}


def download_models():
    FOLDER.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=FOLDER) as temp:
        temp = Path(temp)
        for name, source in SOURCES.items():
            weights = FOLDER / f"{name}.pb"
            config = FOLDER / f"{name}.pbtxt"
            if weights.exists() and config.exists():
                continue
            print(f"Загрузка {name}...")
            url = "https://storage.googleapis.com/download.tensorflow.org/models/object_detection/"
            urlretrieve(url + source + ".tar.gz", temp / "model.tar.gz")
            with tarfile.open(temp / "model.tar.gz") as archive:
                graph = archive.extractfile(source + "/frozen_inference_graph.pb")
                (temp / "model.pb").write_bytes(graph.read())
            url = "https://raw.githubusercontent.com/opencv/opencv_extra/4.x/testdata/dnn/"
            urlretrieve(url + source + ".pbtxt", temp / "model.pbtxt")
            (temp / "model.pb").replace(weights)
            (temp / "model.pbtxt").replace(config)

        if not (FOLDER / "yolox_s.onnx").exists():
            print("Загрузка YOLOX-S...")
            url = "https://dl.opencv.org/models/yolox/yolox_s_inf_decoder.onnx"
            urlretrieve(url, temp / "yolox_s.onnx")
            (temp / "yolox_s.onnx").replace(FOLDER / "yolox_s.onnx")
    print("Все три модели готовы")


if __name__ == "__main__":
    download_models()
