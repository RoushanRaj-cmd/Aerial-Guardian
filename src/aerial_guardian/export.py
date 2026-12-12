"""Model export utility converting YOLOv11 PyTorch weights to ONNX and OpenVINO."""

from pathlib import Path
from typing import Iterable, List


def export_model(
    weights: str = "yolo11n.pt",
    formats: Iterable[str] = ("onnx", "openvino"),
    imgsz: int = 640,
    output_dir: Path | None = None,
) -> List[Path]:
    """Compile YOLOv11 weights into edge-optimized inference runtimes."""
    from ultralytics import YOLO

    model = YOLO(weights)
    exported_paths: List[Path] = []

    for fmt in formats:
        exported = Path(model.export(format=fmt, imgsz=imgsz))
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            dest = output_dir / exported.name
            if exported.resolve() != dest.resolve():
                if dest.exists():
                    import shutil

                    if dest.is_dir():
                        shutil.rmtree(dest)
                    else:
                        dest.unlink()
                exported.rename(dest)
                exported = dest
        exported_paths.append(exported)

    return exported_paths
