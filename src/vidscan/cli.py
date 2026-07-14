"""vidscan: scan a video with YOLOv11 -- annotated video, JSON report, chart."""

import argparse
import json
from pathlib import Path

from .annotate import VideoWriter, draw_detections
from .chart import plot_detections_over_time
from .detector import Detector
from .report import ReportBuilder
from .video import iter_frames, open_video


def run(args):
    source = Path(args.source)
    outdir = Path(args.output)
    outdir.mkdir(parents=True, exist_ok=True)

    classes = [c.strip() for c in args.classes.split(",")] if args.classes else None

    cap, info = open_video(source)
    detector = Detector(args.model, confidence=args.confidence, classes=classes, imgsz=args.imgsz)
    report = ReportBuilder(source, info, args.model, args.confidence, classes, args.imgsz)

    annotated_path = outdir / f"{source.stem}_annotated.mp4"
    writer = None if args.no_video else VideoWriter(annotated_path, info.fps, info.width, info.height)

    print(f"Scanning {source} ({info.width}x{info.height}, {info.fps:.1f} fps, "
          f"{info.frame_count} frames, ~{info.duration_s:.1f}s) ...")

    n = 0
    try:
        for i, t, frame in iter_frames(cap, info.fps):
            dets = detector.detect(frame)
            report.add_frame(i, t, dets)
            if writer:
                draw_detections(frame, dets)
                writer.write(frame)
            n += 1
            if n % 100 == 0:
                print(f"  {n}/{info.frame_count} frames ...")
    finally:
        cap.release()
        if writer:
            writer.release()

    report_dict = report.build()
    report_path = outdir / "report.json"
    with open(report_path, "w") as f:
        json.dump(report_dict, f, indent=2)

    chart_path = outdir / "detections_chart.png"
    plot_detections_over_time(report_dict, chart_path)

    print(f"\nProcessed {n} frames.")
    if writer:
        print(f"Annotated video: {annotated_path}")
    print(f"Report: {report_path}")
    print(f"Chart: {chart_path}")

    if report_dict["class_counts"]:
        print("Detections by class:")
        for cls, count in report_dict["class_counts"].items():
            fl = report_dict["class_first_last"][cls]
            print(f"  {cls}: {count} (first {fl['first_s']}s, last {fl['last_s']}s)")
    else:
        print("No detections.")


def build_parser():
    ap = argparse.ArgumentParser(
        prog="vidscan",
        description="Scan a video with YOLOv11: annotated output video, JSON detection "
                     "report, and a detections-over-time chart.",
    )
    ap.add_argument("source", help="path to the input video file")
    ap.add_argument("--model", default="yolo11n.pt",
                     help="Ultralytics model path or name (default: yolo11n.pt)")
    ap.add_argument("--classes", help="comma-separated class names to keep (default: all)")
    ap.add_argument("--confidence", type=float, default=0.25,
                     help="minimum detection confidence (default: 0.25)")
    ap.add_argument("--imgsz", type=int, default=640, help="inference size (default: 640)")
    ap.add_argument("--output", default="vidscan_out",
                     help="output directory (default: vidscan_out)")
    ap.add_argument("--no-video", action="store_true",
                     help="skip writing the annotated video (report + chart only, faster)")
    ap.set_defaults(func=run)
    return ap


def main():
    ap = build_parser()
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
