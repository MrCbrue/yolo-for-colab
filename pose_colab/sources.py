"""Video input abstractions for video files, RTSP/HTTP streams, and Linux/local cameras."""

from __future__ import annotations

import logging
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .colab_utils import is_colab

logger = logging.getLogger(__name__)

_STREAM_PREFIXES = (
    "rtsp://",
    "rtsps://",
    "rtmp://",
    "rtmps://",
    "http://",
    "https://",
    "udp://",
    "tcp://",
    "mms://",
)

DEFAULT_WEBCAM_PRESETS: tuple[tuple[int, int, float], ...] = (
    (1920, 1080, 30.0),
    (1280, 720, 30.0),
)


@dataclass(frozen=True)
class SourceInfo:
    """Metadata for an opened video input source."""

    source_type: str  # "webcam" | "stream" | "file"
    source_label: str
    width: int
    height: int
    fps: float
    total_frames: int | None
    is_live: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_source_spec(source: str | int) -> tuple[str, int | str]:
    """Classify a source specifier into ('webcam', int), ('stream', url), or ('file', path)."""
    if isinstance(source, int):
        return "webcam", source

    text = str(source).strip()
    if not text:
        raise ValueError("Video source cannot be empty.")

    if text.isdigit():
        return "webcam", int(text)

    if text.lower().startswith(_STREAM_PREFIXES):
        return "stream", text

    return "file", text


def _open_capture(source_type: str, target: int | str) -> cv2.VideoCapture:
    """Open an OpenCV VideoCapture with platform-appropriate backend selection."""
    if source_type == "webcam":
        assert isinstance(target, int)
        if sys.platform.startswith("linux"):
            cap = cv2.VideoCapture(target, cv2.CAP_V4L2)
            if cap.isOpened():
                return cap
            cap.release()
        elif sys.platform == "win32":
            cap = cv2.VideoCapture(target, cv2.CAP_DSHOW)
            if cap.isOpened():
                return cap
            cap.release()
        return cv2.VideoCapture(target)

    if source_type == "stream":
        cap = cv2.VideoCapture(str(target), cv2.CAP_FFMPEG)
        if cap.isOpened():
            return cap
        cap.release()
        return cv2.VideoCapture(str(target))

    return cv2.VideoCapture(str(target))


def _configure_webcam_capture(
    cap: cv2.VideoCapture,
    width: int | None,
    height: int | None,
    fps: float | None,
    prefer_mjpg: bool = True,
) -> tuple[bool, np.ndarray | None]:
    """Apply webcam format properties and verify a frame can be captured."""
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    if prefer_mjpg:
        try:
            cap.set(cv2.CAP_PROP_FOURCC, float(cv2.VideoWriter_fourcc(*"MJPG")))
        except Exception:
            pass
    if width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
    if height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
    if fps:
        cap.set(cv2.CAP_PROP_FPS, float(fps))
    ok, frame = cap.read()
    if ok and frame is not None and frame.size > 0:
        return True, frame
    return False, None


def detect_cameras(max_index: int = 5) -> list[dict[str, Any]]:
    """Probe local camera indices (returns empty in headless cloud VMs like Colab)."""
    if is_colab():
        return []

    found: list[dict[str, Any]] = []
    prev_level = None
    try:
        if hasattr(cv2, "setLogLevel"):
            prev_level = cv2.getLogLevel()
            cv2.setLogLevel(0)
    except Exception:
        prev_level = None

    try:
        for idx in range(max(1, max_index)):
            cap = _open_capture("webcam", idx)
            try:
                if not cap.isOpened():
                    continue
                ok, frame = _configure_webcam_capture(cap, 3840, 2160, 30.0, prefer_mjpg=True)
                if not ok or frame is None:
                    cap.release()
                    cap = _open_capture("webcam", idx)
                    if not cap.isOpened():
                        continue
                    ok, frame = cap.read()
                if ok and frame is not None:
                    h, w = frame.shape[:2]
                    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                    if fps <= 0.0 or fps > 240.0:
                        fps = 30.0
                    found.append(
                        {
                            "index": idx,
                            "width": int(w),
                            "height": int(h),
                            "fps": round(fps, 1),
                            "label": f"Camera {idx} (up to {w}x{h})" if w and h else f"Camera {idx}",
                        }
                    )
            finally:
                cap.release()
    finally:
        if prev_level is not None:
            try:
                cv2.setLogLevel(prev_level)
            except Exception:
                pass
    return found


class VideoSource:
    """Unified reader for video files, live RTSP/RTMP/HTTP streams, and local cameras."""

    def __init__(
        self,
        source: str | int,
        threaded_live: bool = True,
        capture_width: int | None = None,
        capture_height: int | None = None,
        capture_fps: float | None = None,
        reconnect_attempts: int = 3,
    ) -> None:
        self.raw_source = source
        self.source_type, self.target = parse_source_spec(source)
        self.is_live = self.source_type in ("webcam", "stream")
        self.threaded_live = bool(threaded_live and self.is_live)
        self.capture_width = capture_width
        self.capture_height = capture_height
        self.capture_fps = capture_fps
        self.reconnect_attempts = max(0, int(reconnect_attempts))

        self._cap: cv2.VideoCapture | None = None
        self._info: SourceInfo | None = None
        self._frame_index = 0
        self._start_monotonic = 0.0

        self._lock = threading.Lock()
        self._frame_event = threading.Event()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest_frame: np.ndarray | None = None
        self._latest_seq = 0
        self._last_consumed_seq = 0
        self._latest_ts = 0.0
        self._stream_ended = False

    def open(self) -> SourceInfo:
        if self.source_type == "webcam" and is_colab():
            raise RuntimeError(
                "Physical webcams (e.g. --source 0) cannot be accessed directly via OpenCV "
                "inside a remote Google Colab VM. Use the Gradio Web App (`pose-colab web --share`) "
                "to stream your local browser webcam to the Colab T4 GPU, or pass a video file / RTSP URL."
            )

        if self.source_type == "file":
            path = Path(str(self.target))
            if not path.is_file():
                raise FileNotFoundError(f"Video file not found: {path}")

        cap = _open_capture(self.source_type, self.target)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to open {self.source_type} source: {self.raw_source}")

        first_frame: np.ndarray | None = None

        if self.source_type == "webcam":
            if self.capture_width or self.capture_height:
                attempts: list[tuple[int | None, int | None, float | None]] = [
                    (self.capture_width, self.capture_height, self.capture_fps or 30.0)
                ]
            else:
                target_fps = self.capture_fps or 30.0
                attempts = [(w, h, target_fps) for w, h, _ in DEFAULT_WEBCAM_PRESETS]

            negotiated = False
            for req_w, req_h, req_fps in attempts:
                ok, probe = _configure_webcam_capture(cap, req_w, req_h, req_fps, prefer_mjpg=True)
                if ok and probe is not None:
                    first_frame = probe
                    negotiated = True
                    break
                cap.release()
                cap = _open_capture(self.source_type, self.target)
                if not cap.isOpened():
                    break

            if not negotiated:
                if not cap.isOpened():
                    cap = _open_capture(self.source_type, self.target)
                if not cap.isOpened():
                    raise RuntimeError(f"Failed to open webcam source: {self.raw_source}")
                ok, probe = cap.read()
                if ok and probe is not None:
                    first_frame = probe
        elif self.is_live:
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            if self.capture_width:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.capture_width))
            if self.capture_height:
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.capture_height))
            if self.capture_fps:
                cap.set(cv2.CAP_PROP_FPS, float(self.capture_fps))

        if first_frame is not None:
            height, width = first_frame.shape[:2]
        else:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0.0 or fps > 240.0:
            fps = float(self.capture_fps or 30.0)

        total_frames: int | None = None
        if not self.is_live:
            raw_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            total_frames = raw_count if raw_count > 0 else None

        if width <= 0 or height <= 0:
            ok, probe = cap.read()
            if not ok or probe is None:
                cap.release()
                raise RuntimeError(f"Opened source '{self.raw_source}' but could not read initial frame.")
            height, width = probe.shape[:2]
            first_frame = probe

        self._cap = cap
        self._start_monotonic = time.perf_counter()
        self._frame_index = 0
        self._info = SourceInfo(
            source_type=self.source_type,
            source_label=str(self.raw_source),
            width=width,
            height=height,
            fps=round(fps, 3),
            total_frames=total_frames,
            is_live=self.is_live,
        )

        if first_frame is not None:
            self._latest_frame = first_frame
            self._latest_seq = 1
            self._latest_ts = 0.0
            self._frame_event.set()

        if self.threaded_live:
            self._stop_event.clear()
            self._stream_ended = False
            self._thread = threading.Thread(
                target=self._grab_loop,
                name=f"VideoSource-{self.source_type}",
                daemon=True,
            )
            self._thread.start()

        return self._info

    @property
    def info(self) -> SourceInfo:
        if self._info is None:
            raise RuntimeError("VideoSource has not been opened yet.")
        return self._info

    def _grab_loop(self) -> None:
        retries = 0
        while not self._stop_event.is_set():
            cap = self._cap
            if cap is None:
                break
            ok, frame = cap.read()
            if ok and frame is not None:
                retries = 0
                ts = time.perf_counter() - self._start_monotonic
                with self._lock:
                    self._latest_frame = frame
                    self._latest_seq += 1
                    self._latest_ts = ts
                self._frame_event.set()
            else:
                if self.source_type == "stream" and retries < self.reconnect_attempts:
                    retries += 1
                    logger.warning(
                        "Live stream read failed; attempting reconnect %d/%d...",
                        retries,
                        self.reconnect_attempts,
                    )
                    time.sleep(0.5)
                    try:
                        cap.release()
                    except Exception:
                        pass
                    new_cap = _open_capture(self.source_type, self.target)
                    if new_cap.isOpened():
                        self._cap = new_cap
                        continue
                    new_cap.release()
                self._stream_ended = True
                self._frame_event.set()
                break

    def read(self, timeout: float = 3.0) -> tuple[bool, np.ndarray | None, int, float]:
        """Read the next frame as (ok, frame_bgr, frame_index, timestamp_sec)."""
        if self._cap is None or self._info is None:
            raise RuntimeError("VideoSource must be opened before calling read().")

        if self.threaded_live:
            deadline = time.perf_counter() + timeout
            while True:
                with self._lock:
                    if self._latest_seq > self._last_consumed_seq and self._latest_frame is not None:
                        frame = self._latest_frame.copy()
                        self._last_consumed_seq = self._latest_seq
                        ts = self._latest_ts
                        idx = self._frame_index
                        self._frame_index += 1
                        self._frame_event.clear()
                        return True, frame, idx, ts
                    if self._stream_ended:
                        return False, None, self._frame_index, 0.0

                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    return False, None, self._frame_index, 0.0
                self._frame_event.wait(timeout=min(0.1, remaining))

        if self._latest_frame is not None and self._frame_index == 0 and self._latest_seq == 1:
            frame = self._latest_frame
            self._latest_frame = None
            idx = self._frame_index
            self._frame_index += 1
            return True, frame, idx, 0.0

        ok, frame = self._cap.read()
        if not ok or frame is None:
            return False, None, self._frame_index, 0.0

        idx = self._frame_index
        self._frame_index += 1
        if self.is_live:
            ts = time.perf_counter() - self._start_monotonic
        else:
            ts = idx / max(self._info.fps, 1e-3)
        return True, frame, idx, ts

    def release(self) -> None:
        self._stop_event.set()
        self._frame_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    def __enter__(self) -> VideoSource:
        self.open()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()
