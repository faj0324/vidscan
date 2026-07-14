"""Aggregates per-frame detections into a JSON report.

Counts are detection occurrences (how many frames a class was seen in),
not unique tracked object instances -- vidscan does frame-by-frame
detection, not multi-object tracking, to stay dependency-light on the Pi
(ByteTrack/BoT-SORT need scipy/lap, which this project deliberately skips).
"""

from datetime import datetime, timezone


class ReportBuilder:
    def __init__(self, video_path, video_info, model_path, confidence, classes, imgsz):
        self.video_path = str(video_path)
        self.video_info = video_info
        self.model_path = str(model_path)
        self.confidence = confidence
        self.classes = classes
        self.imgsz = imgsz
        self.frames = []
        self.class_counts = {}
        self.class_first_last = {}

    def add_frame(self, index, timestamp, detections):
        self.frames.append({
            "frame": index,
            "t": round(timestamp, 3),
            "detections": [
                {"class": d.cls, "confidence": d.confidence, "box": list(d.box)}
                for d in detections
            ],
        })

        for d in detections:
            self.class_counts[d.cls] = self.class_counts.get(d.cls, 0) + 1
            fl = self.class_first_last.setdefault(
                d.cls, {"first_s": timestamp, "last_s": timestamp})
            fl["first_s"] = min(fl["first_s"], timestamp)
            fl["last_s"] = max(fl["last_s"], timestamp)

    def build(self):
        return {
            "video": self.video_path,
            "fps": self.video_info.fps,
            "width": self.video_info.width,
            "height": self.video_info.height,
            "frame_count": self.video_info.frame_count,
            "duration_s": round(self.video_info.duration_s, 3),
            "model": self.model_path,
            "confidence_threshold": self.confidence,
            "classes_filter": self.classes,
            "imgsz": self.imgsz,
            "generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "class_counts": dict(sorted(self.class_counts.items(), key=lambda kv: -kv[1])),
            "class_first_last": {
                k: {"first_s": round(v["first_s"], 3), "last_s": round(v["last_s"], 3)}
                for k, v in self.class_first_last.items()
            },
            "frames": self.frames,
        }
