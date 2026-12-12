"""Command-line interface for exporting models and running UAV tracking."""

import argparse
import logging
from pathlib import Path

from aerial_guardian.config import PipelineConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aerial-guardian",
        description="Edge-optimized UAV multi-object tracking pipeline.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    exp = sub.add_parser("export", help="Export YOLOv11 weights to ONNX / OpenVINO.")
    exp.add_argument("--weights", default="yolo11n.pt", help="Base Ultralytics weights.")
    exp.add_argument(
        "--formats",
        nargs="+",
        default=["onnx", "openvino"],
        choices=["onnx", "openvino"],
        help="Target export formats.",
    )
    exp.add_argument("--imgsz", type=int, default=640, help="Export input resolution.")
    exp.add_argument("--output-dir", type=Path, default=Path("models"))

    run = sub.add_parser("run", help="Run tracking pipeline on VisDrone frame sequences.")
    run.add_argument(
        "--input-dir",
        type=Path,
        default=Path("VisDrone2019-MOT-val/sequences"),
        help="Directory containing frame sequence folders.",
    )
    run.add_argument("--output-dir", type=Path, default=Path("output_videos"))
    run.add_argument("--model", type=Path, default=Path("models/yolo11n.onnx"))
    run.add_argument("--interval", type=int, default=4, help="Run YOLO every N frames.")
    run.add_argument("--conf", type=float, default=0.45, help="Detection confidence threshold.")
    run.add_argument("--device", default="cpu", help="Inference device (cpu or cuda:0).")
    run.add_argument(
        "--display",
        action="store_true",
        help="Show live OpenCV preview window (disabled by default for headless/Docker runs).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)

    if args.command == "export":
        from aerial_guardian.export import export_model

        exported = export_model(
            weights=args.weights,
            formats=args.formats,
            imgsz=args.imgsz,
            output_dir=args.output_dir,
        )
        for path in exported:
            logging.info("Exported artifact: %s", path)
        return 0

    from aerial_guardian.pipeline import AerialTrackingPipeline

    config = PipelineConfig(
        model_path=args.model,
        device=args.device,
        confidence_threshold=args.conf,
        inference_interval=args.interval,
        headless=not args.display,
    )
    pipeline = AerialTrackingPipeline(config)
    summaries = pipeline.process_directory(args.input_dir, args.output_dir)
    for s in summaries:
        logging.info(
            "Completed %s: %d frames @ %.2f FPS -> %s",
            s["sequence"],
            s["frames_processed"],
            s["avg_fps"],
            s["output_path"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
