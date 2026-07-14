"""YOLOv11 detection over a single frame."""

from dataclasses import dataclass


@dataclass
class Detection:
    cls: str
    confidence: float
    box: tuple  # x1, y1, x2, y2 in pixels


class Detector:
    def __init__(self, model_path, confidence=0.25, classes=None, imgsz=640):
        from ultralytics import YOLO

        self.model = YOLO(model_path)
        self.confidence = confidence
        self.imgsz = imgsz
        self.class_ids = None
        if classes:
            name_to_id = {v: k for k, v in self.model.names.items()}
            unknown = [c for c in classes if c not in name_to_id]
            if unknown:
                raise SystemExit(
                    f"Unknown class name(s): {', '.join(unknown)}. "
                    f"Model knows: {', '.join(sorted(name_to_id))}"
                )
            self.class_ids = [name_to_id[c] for c in classes]

    def detect(self, frame) -> list[Detection]:
        results = self.model.predict(
            frame, imgsz=self.imgsz, conf=self.confidence,
            classes=self.class_ids, verbose=False,
        )[0]
        out = []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            out.append(Detection(
                cls=self.model.names[cls_id],
                confidence=round(float(box.conf[0]), 4),
                box=tuple(round(float(v), 1) for v in box.xyxy[0].tolist()),
            ))
        return out
