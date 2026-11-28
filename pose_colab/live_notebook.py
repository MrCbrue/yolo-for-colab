"""Direct Google Colab notebook live webcam interface (zero Gradio, zero tunnels).

Uses `google.colab.kernel.invokeFunction` so the browser captures the webcam at
native HD locally, uploads only compact downscaled JPEG frames directly to the
Colab T4 Python kernel, receives ONLY JSON skeleton coordinates back, and renders
the skeleton overlay on an HTML5 `<canvas>` directly over the local `<video>`.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from .colab_utils import is_colab
from .live_server import build_client_overlay_html, decode_data_url
from .models import DEFAULT_MODEL_NAME
from .pose import PoseEstimator
from .tracker import PersonTracker


class DirectNotebookWebcamSession:
    """Manages a live T4 CUDA pose session bound directly to a Colab notebook kernel."""

    def __init__(
        self,
        model: str | Path = DEFAULT_MODEL_NAME,
        device_id: int | None = None,
        force_cpu: bool = False,
        use_tensorrt: bool = False,
        conf_threshold: float = 0.30,
        iou_threshold: float = 0.45,
        kp_threshold: float = 0.30,
        enable_tracking: bool = True,
        warmup_runs: int = 5,
    ) -> None:
        self.estimator = PoseEstimator(
            model=model,
            device_id=device_id,
            force_cpu=force_cpu,
            use_tensorrt=use_tensorrt,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            kp_threshold=kp_threshold,
            warmup_runs=warmup_runs,
        )
        self.tracker = PersonTracker() if enable_tracking else None
        self._lock = threading.Lock()
        self.frames_processed = 0

    def infer_data_url(self, data_url: str, frame_index: int | None = None) -> dict[str, Any]:
        """Decode a base64 JPEG from the browser, run T4 inference, and return JSON points only."""
        t0 = time.perf_counter()
        frame_bgr = decode_data_url(data_url)
        with self._lock:
            idx = self.frames_processed if frame_index is None else int(frame_index)
            result = self.estimator.estimate(
                frame_bgr,
                frame_index=idx,
                timestamp_sec=round(time.time(), 4),
            )
            if self.tracker is not None:
                self.tracker.update(result.people)
            self.frames_processed += 1

        payload = result.to_dict()
        payload["server"] = {
            "provider_label": self.estimator.provider_label,
            "device_name": self.estimator.info.device_name,
            "using_cuda": self.estimator.info.using_cuda,
            "using_tensorrt": self.estimator.info.using_tensorrt,
            "server_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        return payload

    def reset_tracker(self) -> dict[str, Any]:
        with self._lock:
            if self.tracker is not None:
                self.tracker.reset()
        return {"ok": True}

    def register_and_display(self, default_upload_width: int = 640) -> None:
        """Register Colab kernel callbacks and render the client-side overlay widget inline."""
        if not is_colab():
            raise RuntimeError(
                "start_notebook_webcam() requires a Google Colab notebook runtime. "
                "Outside Colab, use `pose-colab serve` + `python client_live.py --url ...`."
            )

        from google.colab import output as colab_output  # type: ignore[import-not-found]
        from IPython.display import HTML, JSON, display  # type: ignore[import-not-found]

        def _cb_infer(data_url: str, frame_index: int = 0) -> Any:
            return JSON(self.infer_data_url(data_url, frame_index=frame_index))

        def _cb_reset() -> Any:
            return JSON(self.reset_tracker())

        colab_output.register_callback("pose_colab.infer_frame", _cb_infer)
        colab_output.register_callback("pose_colab.reset_tracker", _cb_reset)

        html = build_client_overlay_html(mode="colab", default_upload_width=default_upload_width)
        display(HTML(html))


def start_notebook_webcam(
    model: str | Path = DEFAULT_MODEL_NAME,
    conf_threshold: float = 0.30,
    kp_threshold: float = 0.30,
    use_tensorrt: bool = False,
    enable_tracking: bool = True,
    default_upload_width: int = 640,
) -> DirectNotebookWebcamSession:
    """Launch the direct Colab notebook webcam interface (no Gradio, JSON-only return)."""
    session = DirectNotebookWebcamSession(
        model=model,
        use_tensorrt=use_tensorrt,
        conf_threshold=conf_threshold,
        kp_threshold=kp_threshold,
        enable_tracking=enable_tracking,
    )
    print(f"Direct Notebook Pose Kernel ready ({session.estimator.provider_label})")
    session.register_and_display(default_upload_width=default_upload_width)
    return session
