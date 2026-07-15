from dataclasses import dataclass

import numpy as np
from ultralytics import YOLO


@dataclass
class Detection:
    label: str
    confidence: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "box": [round(v, 1) for v in self.box],
        }


class Detector:
    def __init__(self, weights: str, confidence: float, device: str) -> None:
        self.model = YOLO(weights)
        self.confidence = confidence
        self.device = None if device == "auto" else device

    def infer(self, frame: np.ndarray) -> tuple[np.ndarray, list[Detection]]:
        results = self.model.predict(
            frame,
            conf=self.confidence,
            device=self.device,
            verbose=False,
        )[0]

        detections = [
            Detection(
                label=self.model.names[int(box.cls[0])],
                confidence=float(box.conf[0]),
                box=tuple(float(v) for v in box.xyxy[0]),
            )
            for box in results.boxes
        ]

        return results.plot(), detections
