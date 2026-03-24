"""
services/detector.py
─────────────────────
YOLOv8-based person detector.
Wraps the model and converts raw boxes into Detection dataclass instances.
"""

from typing import List

from ultralytics import YOLO

from config.settings import DetectionConfig
from models.worker import BoundingBox, Detection


class WorkerDetector:
    """
    Detects people in a single video frame using YOLOv8.

    Tuned for overhead warehouse cameras: uses the bottom-centre of each
    bounding box as the ground position (feet), which is more stable than
    the body centre for top-down views.
    """

    def __init__(self, cfg: DetectionConfig):
        self.cfg = cfg
        print(f"  Loading YOLOv8-{cfg.model_size} …")
        self.model = YOLO(f"yolov8{cfg.model_size}.pt")

    def detect(self, frame) -> List[Detection]:
        """
        Run inference on one BGR frame (numpy array).
        Returns a list of Detection objects — one per person found.
        """
        results = self.model(
            frame,
            classes=[self.cfg.person_class_id],
            conf=self.cfg.confidence,
            iou=self.cfg.iou_threshold,
            verbose=False,
        )[0]

        detections: List[Detection] = []
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf[0])
            bbox = BoundingBox(x1, y1, x2, y2)
            centroid = bbox.feet if self.cfg.use_feet_position else bbox.center
            detections.append(Detection(bbox=bbox, confidence=conf, centroid=centroid))

        return detections
