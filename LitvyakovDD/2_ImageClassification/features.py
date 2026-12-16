from abc import ABC, abstractmethod

import cv2
import numpy as np


class FeatureExtractor(ABC):
    layer = None

    @abstractmethod
    def detect_and_compute(self, image):
        pass
        
    @staticmethod
    def create(name, layer=None):
        if name == "resnet18":
            return ResNetExtractor(layer)
        if name == "mobilenet":
            return MobileNetExtractor(layer)
        if layer is not None:
            raise ValueError("--layer доступен только для resnet18 и mobilenet.")
        return {"sift": SiftExtractor, "orb": OrbExtractor}[name]()


class ClassicalExtractor(FeatureExtractor):
    @abstractmethod
    def make_detector(self):
        pass

    def __init__(self):
        self.detector = self.make_detector()

    def detect_and_compute(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        scale = min(1, 800 / max(gray.shape))
        if scale < 1:
            gray = cv2.resize(gray, (max(1, round(gray.shape[1] * scale)),
                                     max(1, round(gray.shape[0] * scale))),
                              interpolation=cv2.INTER_AREA)
        _, descriptors = self.detector.detectAndCompute(gray, None)
        if descriptors is None:
            descriptors = np.empty((0, self.detector.descriptorSize()), np.uint8)
        return self.convert(descriptors)

    def convert(self, descriptors):
        return descriptors.astype(np.float32)


class SiftExtractor(ClassicalExtractor):
    # Вокруг ключевой точки SIFT берёт сетку 4×4. В каждой ячейке копит
    # силу перепадов яркости по 8 направлениям: 16 ячеек × 8 значений = 128.
    def make_detector(self):
        return cv2.SIFT_create(nfeatures=400)


class OrbExtractor(ClassicalExtractor):
    # Вокруг точки ORB сравнивает яркость в 256 парах позиций с учётом поворота.
    # Каждое сравнение даёт бит = 0 или 1. Т.е. 256 признаков. Эти биты упаковываются в 32 байта.
    def make_detector(self):
        return cv2.ORB_create(nfeatures=400)

    # 32 байта распаковываются в 256 чисел, чтобы их можно было использовать в k-средних.
    def convert(self, descriptors):
        return np.unpackbits(descriptors, axis=1).astype(np.float32)


class CnnExtractorBase(FeatureExtractor):
    @abstractmethod
    def build_network(self):
        pass

    def __init__(self, layer=None):
        self.layer = self.default_layer if layer is None else layer
        self.network, self.transform = self.build_network()
        self.network.eval()

    def detect_and_compute(self, image):
        import torch
        from PIL import Image

        rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        with torch.inference_mode():
            feature_map = self.network(self.transform(rgb).unsqueeze(0))[0]
        # Каждая позиция на карте признаков станет строкой в таблице.
        return feature_map.flatten(1).T.contiguous().numpy()


class ResNetExtractor(CnnExtractorBase):
    # До конца layer3 сторона изображения уменьшается с 224 до 14.
    # У блока 256 выходных каналов - числа double. Берём по числу из каждого канала
    # в одной позиции: получается 196 участков по 256 признаков.
    default_layer = "layer3"

    def build_network(self):
        if self.layer not in ("layer1", "layer2", "layer3", "layer4"):
            raise ValueError("Для resnet18 выберите --layer layer1, layer2, layer3 или layer4.")

        from torch import nn
        from torchvision.models import ResNet18_Weights, resnet18

        weights = ResNet18_Weights.IMAGENET1K_V1
        network = resnet18(weights=weights)
        blocks = []
        for name, block in network.named_children():
            blocks.append(block)
            if name == self.layer:
                break
        return nn.Sequential(*blocks), weights.transforms()


class MobileNetExtractor(CnnExtractorBase):
    # В блоке features сторона уменьшается с 224 до 7.
    # Последняя свёртка выдаёт 576 каналов, поэтому для каждой из 49
    # позиций собираем 576 double чисел — по одному из каждого канала.
    default_layer = "features"

    def build_network(self):
        if self.layer != "features" and self.layer not in {f"features.{i}" for i in range(13)}:
            raise ValueError("Для mobilenet выберите --layer features или features.0 … features.12.")

        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
        network = mobilenet_v3_small(weights=weights)
        blocks = network.features
        if self.layer != "features":
            index = int(self.layer.split(".")[1])
            blocks = blocks[:index + 1]
        return blocks, weights.transforms()
