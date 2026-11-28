"""Pre-exported ONNX pose model registry and automatic downloader for Colab T4."""

from __future__ import annotations

import logging
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "yolo11s-pose"
DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent / "models"


@dataclass(frozen=True)
class ModelSpec:
    """Downloadable static-shape ONNX pose estimation model."""

    name: str
    filename: str
    urls: tuple[str, ...]
    approx_size_mb: float
    description: str


AVAILABLE_MODELS: dict[str, ModelSpec] = {
    "yolo11n-pose": ModelSpec(
        name="yolo11n-pose",
        filename="yolo11n-pose.onnx",
        urls=(
            "https://huggingface.co/unileon-robotics/YOLO11-ONNX/resolve/main/yolo11n-pose.onnx",
            "https://huggingface.co/MikeLud/ObjectDetectionYOLO11-ONNX/resolve/main/yolo11n-pose.onnx",
        ),
        approx_size_mb=11.8,
        description="YOLO11 Nano Pose (ultra-fast on T4; 200+ FPS raw inference)",
    ),
    "yolo11s-pose": ModelSpec(
        name="yolo11s-pose",
        filename="yolo11s-pose.onnx",
        urls=(
            "https://huggingface.co/unileon-robotics/YOLO11-ONNX/resolve/main/yolo11s-pose.onnx",
            "https://huggingface.co/MikeLud/ObjectDetectionYOLO11-ONNX/resolve/main/yolo11s-pose.onnx",
        ),
        approx_size_mb=38.5,
        description="YOLO11 Small Pose (default for Colab T4; great speed + accuracy)",
    ),
    "yolo11m-pose": ModelSpec(
        name="yolo11m-pose",
        filename="yolo11m-pose.onnx",
        urls=(
            "https://huggingface.co/unileon-robotics/YOLO11-ONNX/resolve/main/yolo11m-pose.onnx",
            "https://huggingface.co/MikeLud/ObjectDetectionYOLO11-ONNX/resolve/main/yolo11m-pose.onnx",
        ),
        approx_size_mb=84.0,
        description="YOLO11 Medium Pose (excellent accuracy for multi-person sports on T4)",
    ),
    "yolo11l-pose": ModelSpec(
        name="yolo11l-pose",
        filename="yolo11l-pose.onnx",
        urls=(
            "https://huggingface.co/unileon-robotics/YOLO11-ONNX/resolve/main/yolo11l-pose.onnx",
            "https://huggingface.co/MikeLud/ObjectDetectionYOLO11-ONNX/resolve/main/yolo11l-pose.onnx",
        ),
        approx_size_mb=105.0,
        description="YOLO11 Large Pose (high accuracy on T4 15 GB VRAM)",
    ),
    "yolo11x-pose": ModelSpec(
        name="yolo11x-pose",
        filename="yolo11x-pose.onnx",
        urls=(
            "https://huggingface.co/unileon-robotics/YOLO11-ONNX/resolve/main/yolo11x-pose.onnx",
            "https://huggingface.co/MikeLud/ObjectDetectionYOLO11-ONNX/resolve/main/yolo11x-pose.onnx",
        ),
        approx_size_mb=235.0,
        description="YOLO11 Extra-Large Pose (maximum accuracy for offline T4 video jobs)",
    ),
    "yolov8n-pose": ModelSpec(
        name="yolov8n-pose",
        filename="yolov8n-pose.onnx",
        urls=("https://huggingface.co/Xenova/yolov8-pose-onnx/resolve/main/yolov8n-pose.onnx",),
        approx_size_mb=13.2,
        description="YOLOv8 Nano Pose (lightweight classic baseline)",
    ),
    "yolov8s-pose": ModelSpec(
        name="yolov8s-pose",
        filename="yolov8s-pose.onnx",
        urls=("https://huggingface.co/Xenova/yolov8-pose-onnx/resolve/main/yolov8s-pose.onnx",),
        approx_size_mb=46.5,
        description="YOLOv8 Small Pose",
    ),
    "yolov8m-pose": ModelSpec(
        name="yolov8m-pose",
        filename="yolov8m-pose.onnx",
        urls=("https://huggingface.co/Xenova/yolov8-pose-onnx/resolve/main/yolov8m-pose.onnx",),
        approx_size_mb=106.0,
        description="YOLOv8 Medium Pose",
    ),
}


ProgressCallback = Callable[[int, int | None], None]


def list_models(cache_dir: Path | None = None) -> list[dict[str, object]]:
    """Return registry metadata plus whether each model is downloaded locally."""
    target_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    items: list[dict[str, object]] = []
    for spec in AVAILABLE_MODELS.values():
        local_path = target_dir / spec.filename
        cached = local_path.is_file() and local_path.stat().st_size > 1024
        actual_mb = round(local_path.stat().st_size / (1024 * 1024), 2) if cached else None
        items.append(
            {
                "name": spec.name,
                "filename": spec.filename,
                "approx_size_mb": spec.approx_size_mb,
                "actual_size_mb": actual_mb,
                "cached": cached,
                "path": str(local_path),
                "description": spec.description,
            }
        )
    return items


def _download_file(
    url: str,
    destination: Path,
    progress_cb: ProgressCallback | None = None,
    timeout: int = 45,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(destination.suffix + ".tmp")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "pose-colab/0.1 (+https://onnxruntime.ai)"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            total_header = response.headers.get("Content-Length")
            total_bytes = int(total_header) if total_header and total_header.isdigit() else None
            downloaded = 0
            chunk_size = 1024 * 256
            with open(tmp_path, "wb") as handle:
                while True:
                    chunk = response.read(chunk_size)
                    if not chunk:
                        break
                    handle.write(chunk)
                    downloaded += len(chunk)
                    if progress_cb is not None:
                        progress_cb(downloaded, total_bytes)
        if tmp_path.stat().st_size < 1024:
            raise IOError(f"Downloaded file from {url} is unexpectedly small.")
        tmp_path.replace(destination)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def resolve_model_path(
    model_spec: str | Path = DEFAULT_MODEL_NAME,
    cache_dir: Path | None = None,
    progress_cb: ProgressCallback | None = None,
    allow_download: bool = True,
) -> Path:
    """Resolve a model name or local `.onnx` file path, downloading if needed."""
    candidate = Path(model_spec)
    if candidate.is_file():
        return candidate.resolve()

    key = str(model_spec).strip().lower()
    if key.endswith(".onnx"):
        key = key[:-5]

    if key not in AVAILABLE_MODELS:
        available = ", ".join(AVAILABLE_MODELS.keys())
        raise ValueError(
            f"Unknown model '{model_spec}'. Provide an existing .onnx file path "
            f"or one of: {available}"
        )

    spec = AVAILABLE_MODELS[key]
    target_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    destination = target_dir / spec.filename
    if destination.is_file() and destination.stat().st_size > 1024:
        return destination.resolve()

    if not allow_download:
        raise FileNotFoundError(
            f"Model '{spec.name}' is not cached at {destination} and auto-download is disabled."
        )

    last_error: Exception | None = None
    for url in spec.urls:
        logger.info("Downloading %s (~%.1f MB) from %s ...", spec.filename, spec.approx_size_mb, url)
        try:
            _download_file(url, destination, progress_cb=progress_cb)
            return destination.resolve()
        except Exception as exc:
            logger.warning("Download failed from %s: %s", url, exc)
            last_error = exc

    raise RuntimeError(
        f"Failed to download model '{spec.name}' from all mirrors. Last error: {last_error}"
    )
