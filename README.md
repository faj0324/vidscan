# vidscan

A CLI tool that scans a video with YOLOv11 (via [Ultralytics](https://github.com/ultralytics/ultralytics))
and OpenCV, and writes:

- an **annotated video** with bounding boxes and labels drawn on every frame
- a **JSON report**: per-class detection counts, first/last appearance
  timestamps, and the full per-frame detection list
- a **summary chart** (matplotlib) of detections over time, one line per class

Built to run on a Raspberry Pi 5: CPU-only inference, `opencv-python-headless`
(no GUI/display deps), and no object-tracking dependencies (see
[Design notes](#design-notes)).

## Install

```
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

Or `pip install -r requirements.txt` to run from source without installing
the package.

The first run downloads YOLOv11n weights (`yolo11n.pt`, ~5.6 MB) via
Ultralytics if you don't already have a copy — pass `--model /path/to/weights.pt`
to use a local file instead (see `--model` below).

## Usage

```
vidscan driveway.mp4
```

Scans `driveway.mp4` with `yolo11n.pt` at confidence ≥ 0.25, and writes to
`vidscan_out/`:

- `driveway_annotated.mp4` — the input video with boxes + labels drawn on it
- `report.json` — detection counts, first/last timestamps, per-frame detections
- `detections_chart.png` — detections-per-time-bin, one line per class

### Flags

| Flag | Default | Meaning |
|---|---|---|
| `--model PATH` | `yolo11n.pt` | Ultralytics model path or name |
| `--classes NAMES` | all | comma-separated class names to keep, e.g. `person,car` |
| `--confidence N` | `0.25` | minimum detection confidence (0-1) |
| `--imgsz N` | `640` | inference size |
| `--output DIR` | `vidscan_out` | output directory |
| `--no-video` | off | skip writing the annotated video (report + chart only, faster) |

### Examples

Only track people and cars, at a higher confidence bar:

```
vidscan driveway.mp4 --classes person,car --confidence 0.4
```

Report + chart only, skipping the (slower) annotated video render:

```
vidscan driveway.mp4 --no-video --output reports/driveway
```

Use a different model or a smaller inference size for more speed on the Pi:

```
vidscan driveway.mp4 --model yolo11n.pt --imgsz 320
```

List a model's class names (any Ultralytics model, before running a full scan):

```
python -c "from ultralytics import YOLO; print(YOLO('yolo11n.pt').names)"
```

## Report format

```jsonc
{
  "video": "driveway.mp4",
  "fps": 12.0,
  "width": 768, "height": 432,
  "frame_count": 647,
  "duration_s": 53.9,
  "model": "yolo11n.pt",
  "confidence_threshold": 0.25,
  "classes_filter": null,
  "imgsz": 640,
  "generated": "2026-07-15T02:04:38Z",
  "class_counts": { "person": 71, "skateboard": 1 },
  "class_first_last": {
    "person": { "first_s": 1.25, "last_s": 6.583 }
  },
  "frames": [
    { "frame": 0, "t": 0.0, "detections": [] },
    { "frame": 15, "t": 1.25, "detections": [
      { "class": "person", "confidence": 0.7102, "box": [519.4, 398.8, 570.3, 432.0] }
    ] }
  ]
}
```

`box` is `[x1, y1, x2, y2]` in pixel coordinates.

## Design notes

- **Counts are detection occurrences, not unique objects.** vidscan does
  frame-by-frame detection, not multi-object tracking, so `class_counts` is
  "how many frames had a person," not "how many distinct people appeared."
  Real object tracking (ByteTrack/BoT-SORT, built into Ultralytics via
  `model.track()`) needs `scipy`/`lap`, which this project skips to stay
  light on the Pi. `first_s`/`last_s` are still meaningful per class: the
  first and last timestamp that class was seen anywhere in the frame.
- **The chart caps at 5 series.** Colors are assigned to a video's 5
  most-detected classes in a fixed order; anything past that is summed into
  a single "Other" line rather than generating more hues.
- **`opencv-python-headless`**, not `opencv-python` — no GUI bindings, since
  vidscan never opens a window.

## Performance on Raspberry Pi 5

CPU-only PyTorch inference with `yolo11n.pt` at 640px runs roughly 3-4 FPS on
a Pi 5 (4-core, no GPU/NPU) — see the
[edge AI benchmark project](https://github.com/faj0324/edgeai-project) for
measured numbers across PyTorch/ONNX/NCNN/TFLite. `--imgsz 320` or a
faster-exported model format will speed this up at some accuracy cost;
`vidscan` currently only loads plain Ultralytics model files (`.pt`, `.onnx`,
NCNN dirs — anything `ultralytics.YOLO()` accepts).

## Package layout

- `src/vidscan/cli.py` — argparse entry point, wires everything together
- `src/vidscan/video.py` — video I/O: open a source, iterate frames with timestamps
- `src/vidscan/detector.py` — YOLO wrapper: per-frame detection with confidence/class filtering
- `src/vidscan/annotate.py` — draws boxes+labels on a frame, writes the annotated video
- `src/vidscan/report.py` — aggregates per-frame detections into the JSON report structure
- `src/vidscan/chart.py` — builds the detections-over-time chart (matplotlib, `Agg` backend)
