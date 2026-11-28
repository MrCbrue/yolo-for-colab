"""Google Colab runtime utilities (T4 checks, inline video playback, MJPEG iframe, Drive mount)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from .cuda import is_cuda_available, is_tensorrt_available, list_cuda_devices, select_best_device


def is_colab() -> bool:
    """Return True when running inside a Google Colab notebook runtime."""
    return "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ


def mount_drive(mount_point: str = "/content/drive") -> Path:
    """Mount Google Drive inside Google Colab and return the mount path."""
    if not is_colab():
        raise RuntimeError("mount_drive() is only available inside Google Colab.")
    from google.colab import drive  # type: ignore[import-not-found]

    drive.mount(mount_point)
    return Path(mount_point)


def check_t4_environment() -> dict[str, Any]:
    """Inspect and print Google Colab / NVIDIA T4 CUDA readiness."""
    import onnxruntime as ort

    gpus = list_cuda_devices()
    best = select_best_device(gpus)
    cuda_ok = is_cuda_available()
    trt_ok = is_tensorrt_available()

    summary: dict[str, Any] = {
        "in_colab": is_colab(),
        "onnxruntime_version": ort.__version__,
        "available_providers": list(ort.get_available_providers()),
        "cuda_ready": cuda_ok,
        "tensorrt_ready": trt_ok,
        "gpus": [g.to_dict() for g in gpus],
        "selected_gpu": best.to_dict() if best else None,
        "recommended_model": "yolo11s-pose" if cuda_ok else "yolo11n-pose",
    }
    return summary


def display_video(video_path: str | Path, width: int = 800) -> Any:
    """Display a browser-playable H.264 MP4 video inline inside Jupyter / Google Colab."""
    from IPython.display import Video, display  # type: ignore[import-not-found]

    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")
    widget = Video(str(path), embed=True, width=width)
    display(widget)
    return widget


def display_mjpeg_iframe(port: int = 8080, height: int = 620) -> None:
    """Embed the Pose-Colab live MJPEG + JSON viewer directly in a Colab output cell."""
    if not is_colab():
        print(f"Open http://127.0.0.1:{port} in your browser.")
        return
    from google.colab import output  # type: ignore[import-not-found]

    output.serve_kernel_port_as_iframe(port, height=str(height))
