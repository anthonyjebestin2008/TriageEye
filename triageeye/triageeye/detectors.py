"""Object detectors. 'color' is a dependency-free backend for the synthetic demo
videos; 'yolo' (ultralytics) is the backend for real CCTV footage."""
from typing import List

import cv2
import numpy as np

from .models import Detection

COLOR_RANGES = {   # HSV (OpenCV scale) ranges used by the synthetic scenes
    "motorcycle": ((100, 120, 80), (130, 255, 255)),
    "car": ((45, 120, 80), (75, 255, 255)),
    "person": ((140, 120, 80), (165, 255, 255)),
}


class ColorDetector:
    name = "color"

    def __init__(self, min_area: int = 60):
        self.min_area = min_area
        self.k = np.ones((3, 3), np.uint8)

    def detect(self, frame) -> List[Detection]:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        out = []
        for cls, (lo, hi) in COLOR_RANGES.items():
            m = cv2.inRange(hsv, np.array(lo), np.array(hi))
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self.k)
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                if cv2.contourArea(c) < self.min_area:
                    continue
                x, y, w, h = cv2.boundingRect(c)
                out.append(Detection(cls, (x, y, x + w, y + h), 1.0))
        return out


class YoloDetector:
    name = "yolo"
    COCO = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

    def __init__(self, weights: str = "yolov8n.pt", conf: float = 0.35):
        try:
            from ultralytics import YOLO
        except ImportError as e:  # pragma: no cover
            raise SystemExit("The 'yolo' backend needs: pip install ultralytics") from e
        self.model = YOLO(weights)
        self.conf = conf

    def detect(self, frame) -> List[Detection]:  # pragma: no cover (needs weights)
        res = self.model.predict(frame, conf=self.conf, classes=list(self.COCO),
                                 verbose=False)[0]
        out = []
        for b in res.boxes:
            x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
            out.append(Detection(self.COCO[int(b.cls)], (x1, y1, x2, y2), float(b.conf)))
        return out


def make_detector(cfg):
    return YoloDetector(cfg.yolo_weights, cfg.yolo_conf) if cfg.backend == "yolo" else ColorDetector()
