"""End-to-end 3-stage overlapped video pose estimation pipeline for Google Colab CUDA T4."""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .models import DEFAULT_MODEL_NAME
from .outputs import (
    JsonlSkeletonWriter,
    JsonSkeletonWriter,
    LiveWindowSink,
    MjpegStreamServer,
    VideoFileWriter,
)
from .pose import FramePoseResult, PoseEstimator
from .renderer import RenderOptions, render_frame
from .sources import VideoSource
from .tracker import PersonTracker

logger = logging.getLogger(__name__)

_SENTINEL = object()


@dataclass
class PipelineConfig:
    """Configuration for a complete CUDA pose tracking run."""

    source: str | int = ""
    model: str | Path = DEFAULT_MODEL_NAME
    device_id: int | None = None
    force_cpu: bool = False
    use_tensorrt: bool = False
    cudnn_algo_search: str = "HEURISTIC"
    conf_threshold: float = 0.30
    iou_threshold: float = 0.45
    kp_threshold: float = 0.30
    enable_tracking: bool = True

    # Input tuning
    threaded_live: bool = True
    capture_width: int | None = None
    capture_height: int | None = None
    capture_fps: float | None = None
    max_frames: int | None = None

    # Outputs (any combination can be active simultaneously)
    show_live_window: bool = False
    window_title: str = "Pose-Colab Live Feed"
    mjpeg_port: int | None = None
    mjpeg_host: str = "0.0.0.0"
    output_video: str | Path | None = None
    video_codec: str | None = None
    web_compatible_h264: bool = True
    output_json: str | Path | None = None
    output_jsonl: str | Path | None = None
    stdout_json: bool = False
    pretty_json: bool = True

    # Rendering options
    render_options: RenderOptions = field(default_factory=RenderOptions)
    cache_dir: Path | None = None


@dataclass
class PipelineStats:
    """Live and final performance telemetry for a pipeline execution."""

    frames_processed: int = 0
    fps: float = 0.0
    avg_inference_ms: float = 0.0
    last_inference_ms: float = 0.0
    current_people: int = 0
    max_people: int = 0
    elapsed_sec: float = 0.0
    total_frames: int | None = None
    using_gpu: bool = False
    using_cuda: bool = False
    using_tensorrt: bool = False
    device_name: str = "CPU"
    mjpeg_url: str | None = None

    @property
    def progress(self) -> float | None:
        if self.total_frames and self.total_frames > 0:
            return min(1.0, self.frames_processed / float(self.total_frames))
        return None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["progress"] = self.progress
        return data


FrameCallback = Callable[[np.ndarray, FramePoseResult, PipelineStats], None]
ProgressCallback = Callable[[PipelineStats], None]
StatusCallback = Callable[[str], None]


def _queue_put(q: queue.Queue[Any], item: Any, stop_event: threading.Event) -> bool:
    """Bounded queue put that aborts cleanly if stop_event is set."""
    while not stop_event.is_set():
        try:
            q.put(item, timeout=0.1)
            return True
        except queue.Full:
            continue
    return False


def _queue_put_sentinel(q: queue.Queue[Any]) -> None:
    """Ensure a consumer waiting on `q` always receives a termination sentinel."""
    while True:
        try:
            q.put(_SENTINEL, timeout=0.05)
            return
        except queue.Full:
            try:
                q.get_nowait()
            except queue.Empty:
                pass


class PosePipeline:
    """Runs pose estimation from a video/live source to any combination of outputs.

    Uses a 3-stage overlapped pipeline so the Colab T4 GPU stays saturated while
    CPU threads handle video decode/preprocessing and rendering/encoding in parallel:

      Stage 1 (Reader Thread): Video decode + letterbox/blobFromImage preprocess
      Stage 2 (CUDA Thread)  : Dedicated GPU inference + postprocess + tracker
      Stage 3 (Caller Thread): Optional in-place render + H.264 video / JSON / MJPEG
    """

    def __init__(
        self,
        config: PipelineConfig,
        on_frame: FrameCallback | None = None,
        on_progress: ProgressCallback | None = None,
        on_status: StatusCallback | None = None,
        stop_event: threading.Event | None = None,
        pause_event: threading.Event | None = None,
    ) -> None:
        self.config = config
        self.on_frame = on_frame
        self.on_progress = on_progress
        self.on_status = on_status
        self.stop_event = stop_event or threading.Event()
        self.pause_event = pause_event or threading.Event()
        self.stats = PipelineStats()

    def _emit_status(self, message: str) -> None:
        logger.info("%s", message)
        if self.on_status is not None:
            try:
                self.on_status(message)
            except Exception:
                pass

    def _needs_rendered_frame(self) -> bool:
        cfg = self.config
        return bool(
            cfg.show_live_window
            or cfg.output_video is not None
            or cfg.mjpeg_port is not None
            or self.on_frame is not None
        )

    def run(self) -> PipelineStats:
        cfg = self.config

        def _download_progress(downloaded: int, total: int | None) -> None:
            if total and total > 0:
                pct = downloaded * 100.0 / total
                self._emit_status(
                    f"Downloading model... {pct:.0f}% ({downloaded / 1e6:.1f}/{total / 1e6:.1f} MB)"
                )
            else:
                self._emit_status(f"Downloading model... {downloaded / 1e6:.1f} MB")

        self._emit_status(f"Loading model '{cfg.model}' for CUDA GPU...")
        init_ready = threading.Event()
        init_state: dict[str, Any] = {}
        worker_errors: list[BaseException] = []

        source = VideoSource(
            cfg.source,
            threaded_live=cfg.threaded_live,
            capture_width=cfg.capture_width,
            capture_height=cfg.capture_height,
            capture_fps=cfg.capture_fps,
        )
        source_info = source.open()
        self._emit_status(
            f"Opened {source_info.source_type}: {source_info.source_label} "
            f"({source_info.width}x{source_info.height} @ {source_info.fps:.1f} FPS)"
        )

        q_depth = 2 if source_info.is_live else 6
        q_pre: queue.Queue[Any] = queue.Queue(maxsize=q_depth)
        q_out: queue.Queue[Any] = queue.Queue(maxsize=q_depth)

        def _infer_thread_fn() -> None:
            try:
                estimator = PoseEstimator(
                    model=cfg.model,
                    device_id=cfg.device_id,
                    force_cpu=cfg.force_cpu,
                    use_tensorrt=cfg.use_tensorrt,
                    cudnn_algo_search=cfg.cudnn_algo_search,
                    conf_threshold=cfg.conf_threshold,
                    iou_threshold=cfg.iou_threshold,
                    kp_threshold=cfg.kp_threshold,
                    cache_dir=cfg.cache_dir,
                    progress_cb=_download_progress,
                    warmup_runs=5,
                )
                init_state["estimator"] = estimator
                init_ready.set()

                tracker = PersonTracker() if cfg.enable_tracking else None
                while True:
                    item = q_pre.get()
                    if item is _SENTINEL:
                        break
                    if self.stop_event.is_set():
                        continue
                    frame, tensor, scale, pad_x, pad_y, frame_idx, timestamp_sec = item
                    orig_h, orig_w = frame.shape[:2]
                    result = estimator.estimate_preprocessed(
                        tensor=tensor,
                        orig_w=orig_w,
                        orig_h=orig_h,
                        scale=scale,
                        pad_x=pad_x,
                        pad_y=pad_y,
                        frame_index=frame_idx,
                        timestamp_sec=timestamp_sec,
                    )
                    if tracker is not None:
                        tracker.update(result.people)
                    if not _queue_put(q_out, (frame, result), self.stop_event):
                        break
            except BaseException as exc:
                worker_errors.append(exc)
                init_state.setdefault("error", exc)
                init_ready.set()
                self.stop_event.set()
            finally:
                _queue_put_sentinel(q_out)

        infer_thread = threading.Thread(
            target=_infer_thread_fn,
            name="PoseCudaStage",
            daemon=True,
        )
        infer_thread.start()

        while not init_ready.wait(timeout=0.1):
            if self.stop_event.is_set():
                break

        if "error" in init_state:
            source.release()
            infer_thread.join(timeout=2.0)
            raise init_state["error"]

        if "estimator" not in init_state:
            source.release()
            infer_thread.join(timeout=2.0)
            return self.stats

        estimator: PoseEstimator = init_state["estimator"]
        provider_tag = estimator.provider_label
        self._emit_status(f"Inference ready ({provider_tag})")

        def _reader_thread_fn() -> None:
            read_count = 0
            try:
                while not self.stop_event.is_set():
                    if self.pause_event.is_set():
                        time.sleep(0.03)
                        continue
                    if cfg.max_frames is not None and read_count >= cfg.max_frames:
                        break
                    ok, frame, frame_idx, timestamp_sec = source.read()
                    if not ok or frame is None:
                        break
                    tensor, scale, pad_x, pad_y = estimator.preprocess(frame)
                    read_count += 1
                    if not _queue_put(
                        q_pre,
                        (frame, tensor, scale, pad_x, pad_y, frame_idx, timestamp_sec),
                        self.stop_event,
                    ):
                        break
            except BaseException as exc:
                worker_errors.append(exc)
                self.stop_event.set()
            finally:
                _queue_put_sentinel(q_pre)

        reader_thread = threading.Thread(
            target=_reader_thread_fn,
            name="PoseReaderPreprocessStage",
            daemon=True,
        )

        source_meta = source_info.to_dict()
        model_meta = estimator.metadata()

        video_writer: VideoFileWriter | None = None
        json_writer: JsonSkeletonWriter | None = None
        jsonl_writer: JsonlSkeletonWriter | None = None
        window_sink: LiveWindowSink | None = None
        mjpeg_server: MjpegStreamServer | None = None

        self.stats = PipelineStats(
            total_frames=source_info.total_frames,
            using_gpu=estimator.info.using_gpu,
            using_cuda=estimator.info.using_cuda,
            using_tensorrt=estimator.info.using_tensorrt,
            device_name=estimator.info.device_name,
        )

        try:
            if cfg.output_video is not None:
                video_writer = VideoFileWriter(
                    cfg.output_video,
                    fps=source_info.fps,
                    codec=cfg.video_codec,
                    web_compatible_h264=cfg.web_compatible_h264,
                )
            if cfg.output_json is not None:
                json_writer = JsonSkeletonWriter(
                    cfg.output_json,
                    source_meta=source_meta,
                    model_meta=model_meta,
                    pretty=cfg.pretty_json,
                )
            if cfg.output_jsonl is not None or cfg.stdout_json:
                jsonl_writer = JsonlSkeletonWriter(
                    output_path=cfg.output_jsonl,
                    to_stdout=cfg.stdout_json,
                    source_meta=source_meta,
                    model_meta=model_meta,
                )
            if cfg.show_live_window:
                window_sink = LiveWindowSink(
                    window_name=cfg.window_title,
                    render_options=cfg.render_options,
                )
            if cfg.mjpeg_port is not None:
                mjpeg_server = MjpegStreamServer(host=cfg.mjpeg_host, port=cfg.mjpeg_port)
                url = mjpeg_server.start()
                self.stats.mjpeg_url = url
                self._emit_status(f"Live MJPEG & JSON stream available at {url}")

            render_needed = self._needs_rendered_frame()
            start_time = time.perf_counter()
            ema_fps = 0.0
            prev_loop_t = start_time
            total_infer_ms = 0.0

            reader_thread.start()

            while True:
                item = q_out.get()
                if item is _SENTINEL:
                    break

                frame, result = item

                now = time.perf_counter()
                dt = max(now - prev_loop_t, 1e-6)
                prev_loop_t = now
                inst_fps = 1.0 / dt
                ema_fps = inst_fps if ema_fps == 0.0 else (ema_fps * 0.85 + inst_fps * 0.15)

                self.stats.frames_processed += 1
                total_infer_ms += result.inference_ms
                self.stats.elapsed_sec = now - start_time
                self.stats.fps = ema_fps
                self.stats.last_inference_ms = result.inference_ms
                self.stats.avg_inference_ms = total_infer_ms / self.stats.frames_processed
                self.stats.current_people = len(result.people)
                if len(result.people) > self.stats.max_people:
                    self.stats.max_people = len(result.people)

                if json_writer is not None:
                    json_writer.write(result)
                if jsonl_writer is not None:
                    jsonl_writer.write(result)

                annotated: np.ndarray | None = None
                if render_needed:
                    active_render_opts = (
                        window_sink.render_options if window_sink is not None else cfg.render_options
                    )
                    annotated = render_frame(
                        frame,
                        result,
                        options=active_render_opts,
                        fps=self.stats.fps,
                        provider_label=provider_tag,
                        in_place=True,
                    )

                if video_writer is not None and annotated is not None:
                    video_writer.write(annotated)
                if mjpeg_server is not None and annotated is not None:
                    mjpeg_server.update(annotated, result, status=self.stats.to_dict())
                if self.on_frame is not None and annotated is not None:
                    self.on_frame(annotated, result, self.stats)
                if self.on_progress is not None:
                    self.on_progress(self.stats)
                if window_sink is not None and annotated is not None:
                    if not window_sink.show(annotated):
                        self.stop_event.set()
                        break

        except KeyboardInterrupt:
            self.stop_event.set()
            self._emit_status("Interrupted by user — finalizing outputs...")
        finally:
            self.stop_event.set()
            for q in (q_pre, q_out):
                while True:
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        break
            if reader_thread.is_alive():
                reader_thread.join(timeout=2.0)
            if infer_thread.is_alive():
                infer_thread.join(timeout=2.0)
            source.release()
            if window_sink is not None:
                window_sink.close()
            if mjpeg_server is not None:
                mjpeg_server.close()
            if video_writer is not None:
                video_writer.close()
            if json_writer is not None:
                json_writer.close()
            if jsonl_writer is not None:
                jsonl_writer.close()

        if worker_errors:
            raise worker_errors[0]

        self._emit_status(
            f"Finished: {self.stats.frames_processed} frames in {self.stats.elapsed_sec:.2f}s "
            f"(avg inference {self.stats.avg_inference_ms:.1f} ms, max people {self.stats.max_people})"
        )
        return self.stats
