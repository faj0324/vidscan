"""Draws detections onto frames and writes the annotated output video."""

import zlib

import cv2

# BGR colors (cv2 draws in BGR), same hues as the dataviz-skill palette used
# for vidscan's chart -- keeps a class' color meaning stable across outputs.
_PALETTE = [
    (214, 120, 42),
    (122, 175, 27),
    (0, 161, 237),
    (0, 131, 0),
    (167, 58, 74),
]


def _color_for(cls_name: str):
    # crc32, not hash(), so class->color is stable across runs regardless of
    # PYTHONHASHSEED (Python randomizes str hash() per process by default).
    return _PALETTE[zlib.crc32(cls_name.encode()) % len(_PALETTE)]


def draw_detections(frame, detections):
    for d in detections:
        x1, y1, x2, y2 = (int(v) for v in d.box)
        color = _color_for(d.cls)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        label = f"{d.cls} {d.confidence:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        label_y0 = max(y1 - th - baseline - 4, 0)
        cv2.rectangle(frame, (x1, label_y0), (x1 + tw + 4, label_y0 + th + baseline + 4), color, -1)
        cv2.putText(frame, label, (x1 + 2, label_y0 + th + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


class VideoWriter:
    def __init__(self, path, fps, width, height):
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
        if not self.writer.isOpened():
            raise SystemExit(f"Cannot open output video for writing: {path}")

    def write(self, frame):
        self.writer.write(frame)

    def release(self):
        self.writer.release()
