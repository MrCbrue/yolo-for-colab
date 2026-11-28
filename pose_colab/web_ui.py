"""Gradio Web App designed for Google Colab NVIDIA T4 GPUs.

Provides browser-based live webcam streaming (since Colab cloud VMs cannot open
local USB cameras via OpenCV), video file upload / Google Drive batch processing
with inline H.264 video playback, RTSP/HTTP stream capture, and downloadable JSON
skeleton positions.
"""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .colab_utils import is_colab
from .cuda import is_cuda_available, is_tensorrt_available, list_cuda_devices, select_best_device
from .models import AVAILABLE_MODELS, DEFAULT_MODEL_NAME
from .outputs import JsonlSkeletonWriter
from .pipeline import PipelineConfig, PosePipeline
from .pose import PoseEstimator
from .renderer import RenderOptions, render_frame
from .tracker import PersonTracker


class _EstimatorCache:
    """Thread-safe cache keeping the active CUDA/T4 PoseEstimator warm between webcam frames."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._key: tuple[str, bool, bool] | None = None
        self._estimator: PoseEstimator | None = None
        self._tracker = PersonTracker()
        self._frame_idx = 0
        self._last_t = 0.0
        self._ema_fps = 0.0
        self._jsonl_writer: JsonlSkeletonWriter | None = None
        self._jsonl_path: Path | None = None

    def get(
        self,
        model: str,
        use_tensorrt: bool,
        force_cpu: bool,
        conf: float,
        kp_conf: float,
    ) -> PoseEstimator:
        key = (model, bool(use_tensorrt), bool(force_cpu))
        with self._lock:
            if self._estimator is None or self._key != key:
                self._estimator = PoseEstimator(
                    model=model,
                    use_tensorrt=use_tensorrt,
                    force_cpu=force_cpu,
                    conf_threshold=conf,
                    kp_threshold=kp_conf,
                    warmup_runs=5,
                )
                self._key = key
                self._tracker.reset()
                self._frame_idx = 0
            else:
                self._estimator.conf_threshold = float(conf)
                self._estimator.kp_threshold = float(kp_conf)
            return self._estimator

    def process_webcam_rgb(
        self,
        frame_rgb: np.ndarray | None,
        model: str,
        use_tensorrt: bool,
        force_cpu: bool,
        conf: float,
        kp_conf: float,
        track_ids: bool,
        show_skeleton: bool,
        show_boxes: bool,
        show_positions: bool,
        show_labels: bool,
        show_hud: bool,
        record_jsonl: bool,
    ) -> tuple[np.ndarray | None, dict[str, Any], str]:
        if frame_rgb is None:
            return None, {"people": []}, "Waiting for browser webcam frame..."

        estimator = self.get(model, use_tensorrt, force_cpu, conf, kp_conf)
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        with self._lock:
            now = time.perf_counter()
            dt = max(now - self._last_t, 1e-6) if self._last_t > 0 else 0.033
            self._last_t = now
            inst_fps = 1.0 / dt
            self._ema_fps = inst_fps if self._ema_fps == 0.0 else (self._ema_fps * 0.8 + inst_fps * 0.2)

            idx = self._frame_idx
            self._frame_idx += 1
            result = estimator.estimate(frame_bgr, frame_index=idx, timestamp_sec=round(now, 3))
            if track_ids:
                self._tracker.update(result.people)

            if record_jsonl:
                if self._jsonl_writer is None:
                    out_dir = Path("outputs")
                    out_dir.mkdir(parents=True, exist_ok=True)
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    self._jsonl_path = out_dir / f"webcam_poses_{stamp}.jsonl"
                    h, w = frame_bgr.shape[:2]
                    self._jsonl_writer = JsonlSkeletonWriter(
                        output_path=self._jsonl_path,
                        source_meta={
                            "source_type": "browser_webcam",
                            "source_label": "gradio_webcam",
                            "width": w,
                            "height": h,
                            "fps": round(self._ema_fps, 1),
                            "total_frames": None,
                            "is_live": True,
                        },
                        model_meta=estimator.metadata(),
                    )
                self._jsonl_writer.write(result)

            opts = RenderOptions(
                show_skeleton=show_skeleton,
                show_keypoints=show_skeleton,
                show_boxes=show_boxes,
                show_positions=show_positions,
                show_labels=show_labels,
                show_hud=show_hud,
            )
            annotated_bgr = render_frame(
                frame_bgr,
                result,
                options=opts,
                fps=self._ema_fps,
                provider_label=estimator.provider_label,
                in_place=True,
            )
            annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
            status = (
                f"{estimator.provider_label} | Infer: {result.inference_ms:.1f} ms | "
                f"Stream FPS: {self._ema_fps:.1f} | People: {len(result.people)}"
            )
            return annotated_rgb, result.to_dict(), status

    def export_webcam_jsonl(self) -> tuple[str | None, str]:
        with self._lock:
            if self._jsonl_writer is None or self._jsonl_path is None:
                return None, "Enable 'Record JSONL while streaming' first to capture frames."
            frames = self._jsonl_writer.frames_written
            path = str(self._jsonl_path.resolve())
            self._jsonl_writer.close()
            self._jsonl_writer = None
            return path, f"Saved {frames} live frames to {path}"

    def reset_tracker(self) -> str:
        with self._lock:
            self._tracker.reset()
            self._frame_idx = 0
            return "Tracker IDs reset."


def _gpu_banner_markdown() -> str:
    gpus = list_cuda_devices()
    best = select_best_device(gpus)
    cuda_ok = is_cuda_available()
    trt_ok = is_tensorrt_available()
    if cuda_ok and best:
        trt_note = " | TensorRT FP16 available" if trt_ok else ""
        return f"**GPU Active:** `{best.display_label}` via `CUDAExecutionProvider`{trt_note}"
    if cuda_ok:
        return "**GPU Active:** `CUDAExecutionProvider` ready"
    return (
        "**GPU Warning:** `CUDAExecutionProvider` not detected. "
        "In Google Colab, select **Runtime -> Change runtime type -> T4 GPU** and install `onnxruntime-gpu[cuda,cudnn]`."
    )


def build_gradio_app() -> Any:
    """Build and return the interactive Gradio Blocks application for Colab T4."""
    import gradio as gr

    cache = _EstimatorCache()
    model_choices = list(AVAILABLE_MODELS.keys())
    trt_supported = is_tensorrt_available()

    def _run_video_job(
        uploaded_video: str | None,
        drive_path: str,
        model: str,
        use_trt: bool,
        force_cpu: bool,
        conf: float,
        kp_conf: float,
        track_ids: bool,
        export_video: bool,
        export_json: bool,
        export_jsonl: bool,
        show_skeleton: bool,
        show_boxes: bool,
        show_positions: bool,
        show_labels: bool,
        show_hud: bool,
        max_frames_val: float,
        progress: gr.Progress = gr.Progress(),
    ) -> tuple[str | None, str | None, str | None, dict[str, Any], str]:
        source = (drive_path or "").strip() or uploaded_video
        if not source:
            raise gr.Error("Upload a video file or enter a Google Drive / local video path.")
        if not any([export_video, export_json, export_jsonl]):
            raise gr.Error("Enable at least one output (Annotated Video, JSON, or JSONL).")

        out_dir = Path("outputs")
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_video = out_dir / f"pose_video_{stamp}.mp4" if export_video else None
        out_json = out_dir / f"pose_skeletons_{stamp}.json" if export_json else None
        out_jsonl = out_dir / f"pose_skeletons_{stamp}.jsonl" if export_jsonl else None
        max_frames = int(max_frames_val) if max_frames_val and int(max_frames_val) > 0 else None

        def _on_progress(stats: Any) -> None:
            if stats.progress is not None:
                progress(
                    stats.progress,
                    desc=f"Frame {stats.frames_processed}/{stats.total_frames} | {stats.fps:.1f} FPS | {stats.last_inference_ms:.1f} ms",
                )
            else:
                progress(
                    0.5,
                    desc=f"Frame {stats.frames_processed} | {stats.fps:.1f} FPS",
                )

        cfg = PipelineConfig(
            source=source,
            model=model,
            force_cpu=force_cpu,
            use_tensorrt=use_trt,
            conf_threshold=float(conf),
            kp_threshold=float(kp_conf),
            enable_tracking=track_ids,
            max_frames=max_frames,
            output_video=out_video,
            web_compatible_h264=True,
            output_json=out_json,
            output_jsonl=out_jsonl,
            render_options=RenderOptions(
                show_skeleton=show_skeleton,
                show_keypoints=show_skeleton,
                show_boxes=show_boxes,
                show_positions=show_positions,
                show_labels=show_labels,
                show_hud=show_hud,
            ),
        )
        progress(0.0, desc="Initializing CUDA T4 model...")
        stats = PosePipeline(cfg, on_progress=_on_progress).run()

        preview_json: dict[str, Any] = stats.to_dict()
        if out_json and out_json.is_file():
            try:
                full = json.loads(out_json.read_text(encoding="utf-8"))
                preview_json = {
                    "model": full.get("model"),
                    "summary": full.get("summary"),
                    "sample_first_nonempty_frame": next(
                        (f for f in full.get("frames", []) if f.get("person_count", 0) > 0),
                        full.get("frames", [{}])[0] if full.get("frames") else {},
                    ),
                }
            except Exception:
                pass

        wall_fps = stats.frames_processed / max(stats.elapsed_sec, 1e-6)
        summary_md = (
            f"**Done!** Processed **{stats.frames_processed} frames** in **{stats.elapsed_sec:.2f}s** "
            f"(**{wall_fps:.1f} wall FPS**, **{stats.fps:.1f} pipeline FPS**) on **{stats.device_name}** "
            f"| Avg infer: **{stats.avg_inference_ms:.2f} ms** | Max people in frame: **{stats.max_people}**"
        )
        return (
            str(out_video) if out_video and out_video.is_file() else None,
            str(out_json) if out_json and out_json.is_file() else None,
            str(out_jsonl) if out_jsonl and out_jsonl.is_file() else None,
            preview_json,
            summary_md,
        )

    def _run_stream_job(
        stream_url: str,
        model: str,
        use_trt: bool,
        conf: float,
        kp_conf: float,
        max_frames_val: float,
        export_video: bool,
        export_jsonl: bool,
    ) -> tuple[str | None, str | None, str]:
        url = (stream_url or "").strip()
        if not url:
            raise gr.Error("Enter an RTSP, RTMP, or HTTP/MJPEG live stream URL.")
        out_dir = Path("outputs")
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_video = out_dir / f"stream_pose_{stamp}.mp4" if export_video else None
        out_jsonl = out_dir / f"stream_pose_{stamp}.jsonl" if export_jsonl else None
        max_frames = max(10, int(max_frames_val or 150))

        cfg = PipelineConfig(
            source=url,
            model=model,
            use_tensorrt=use_trt,
            conf_threshold=float(conf),
            kp_threshold=float(kp_conf),
            max_frames=max_frames,
            output_video=out_video,
            web_compatible_h264=True,
            output_jsonl=out_jsonl,
        )
        stats = PosePipeline(cfg).run()
        msg = (
            f"Captured **{stats.frames_processed} frames** from stream in **{stats.elapsed_sec:.2f}s** "
            f"({stats.fps:.1f} FPS, avg infer {stats.avg_inference_ms:.2f} ms on {stats.device_name})."
        )
        return (
            str(out_video) if out_video and out_video.is_file() else None,
            str(out_jsonl) if out_jsonl and out_jsonl.is_file() else None,
            msg,
        )

    with gr.Blocks(title="Pose-Colab (NVIDIA T4 CUDA)") as demo:
        gr.Markdown("# Pose-Colab — Multi-Person Pose Positioning on NVIDIA T4 (CUDA)")
        gr.Markdown(_gpu_banner_markdown())

        with gr.Tabs():
            # --- Tab 1: Live Browser Webcam ---
            with gr.Tab("Live Webcam Stream"):
                gr.Markdown(
                    "Streams frames from your local browser camera to the Colab T4 GPU and returns "
                    "live annotated skeletons + live JSON joint/foot positions. *(Use `--share` in Colab for HTTPS camera access.)*"
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        cam_in = gr.Image(
                            sources=["webcam"],
                            streaming=True,
                            type="numpy",
                            label="Browser Webcam Input",
                        )
                        wc_model = gr.Dropdown(model_choices, value=DEFAULT_MODEL_NAME, label="Pose Model")
                        with gr.Row():
                            wc_conf = gr.Slider(0.10, 0.90, value=0.30, step=0.05, label="Person Conf")
                            wc_kp = gr.Slider(0.10, 0.90, value=0.30, step=0.05, label="Keypoint Conf")
                        with gr.Row():
                            wc_trt = gr.Checkbox(value=False, label="TensorRT FP16", interactive=trt_supported)
                            wc_cpu = gr.Checkbox(value=False, label="Force CPU")
                            wc_track = gr.Checkbox(value=True, label="Track IDs")
                        with gr.Row():
                            wc_skel = gr.Checkbox(value=True, label="Skeleton")
                            wc_box = gr.Checkbox(value=True, label="Boxes")
                            wc_pos = gr.Checkbox(value=True, label="Foot Pos")
                            wc_lbl = gr.Checkbox(value=True, label="Labels")
                            wc_hud = gr.Checkbox(value=True, label="HUD")
                        wc_record = gr.Checkbox(value=False, label="Record JSONL while streaming")
                        with gr.Row():
                            btn_reset = gr.Button("Reset Track IDs")
                            btn_export_wc = gr.Button("Finalize & Download JSONL")
                        wc_jsonl_file = gr.File(label="Recorded Live Skeleton JSONL")
                    with gr.Column(scale=2):
                        cam_out = gr.Image(type="numpy", label="Live Pose Output (T4 GPU)")
                        wc_status = gr.Textbox(label="Telemetry", interactive=False)
                        wc_json = gr.JSON(label="Live Skeleton Positions JSON")

                cam_in.stream(
                    fn=cache.process_webcam_rgb,
                    inputs=[
                        cam_in,
                        wc_model,
                        wc_trt,
                        wc_cpu,
                        wc_conf,
                        wc_kp,
                        wc_track,
                        wc_skel,
                        wc_box,
                        wc_pos,
                        wc_lbl,
                        wc_hud,
                        wc_record,
                    ],
                    outputs=[cam_out, wc_json, wc_status],
                    stream_every=0.08,
                )
                btn_reset.click(fn=cache.reset_tracker, outputs=[wc_status])
                btn_export_wc.click(fn=cache.export_webcam_jsonl, outputs=[wc_jsonl_file, wc_status])

            # --- Tab 2: Video File / Google Drive ---
            with gr.Tab("Video File / Google Drive"):
                with gr.Row():
                    with gr.Column(scale=1):
                        vid_upload = gr.Video(label="Upload Input Video")
                        vid_drive = gr.Textbox(
                            label="Or Google Drive / Colab File Path (optional)",
                            placeholder="/content/drive/MyDrive/videos/match.mp4",
                        )
                        v_model = gr.Dropdown(model_choices, value=DEFAULT_MODEL_NAME, label="Pose Model")
                        with gr.Row():
                            v_conf = gr.Slider(0.10, 0.90, value=0.30, step=0.05, label="Person Conf")
                            v_kp = gr.Slider(0.10, 0.90, value=0.30, step=0.05, label="Keypoint Conf")
                        with gr.Row():
                            v_trt = gr.Checkbox(value=False, label="TensorRT FP16", interactive=trt_supported)
                            v_cpu = gr.Checkbox(value=False, label="Force CPU")
                            v_track = gr.Checkbox(value=True, label="Track IDs")
                        with gr.Row():
                            v_out_vid = gr.Checkbox(value=True, label="Output H.264 Video")
                            v_out_json = gr.Checkbox(value=True, label="Output JSON")
                            v_out_jsonl = gr.Checkbox(value=False, label="Output JSONL")
                        with gr.Row():
                            v_skel = gr.Checkbox(value=True, label="Skeleton")
                            v_box = gr.Checkbox(value=True, label="Boxes")
                            v_pos = gr.Checkbox(value=True, label="Foot Pos")
                            v_lbl = gr.Checkbox(value=True, label="Labels")
                            v_hud = gr.Checkbox(value=True, label="HUD")
                        v_max_frames = gr.Number(value=0, precision=0, label="Max Frames (0 = full video)")
                        btn_run_vid = gr.Button("Run Pose Tracking on T4", variant="primary")
                    with gr.Column(scale=2):
                        v_status = gr.Markdown("Upload a video or paste a Drive path and click **Run Pose Tracking on T4**.")
                        v_result_video = gr.Video(label="Annotated Output Video (H.264)")
                        with gr.Row():
                            v_result_json = gr.File(label="Download Skeleton JSON")
                            v_result_jsonl = gr.File(label="Download Skeleton JSONL")
                        v_json_preview = gr.JSON(label="Summary & Sample Frame Skeleton JSON")

                btn_run_vid.click(
                    fn=_run_video_job,
                    inputs=[
                        vid_upload,
                        vid_drive,
                        v_model,
                        v_trt,
                        v_cpu,
                        v_conf,
                        v_kp,
                        v_track,
                        v_out_vid,
                        v_out_json,
                        v_out_jsonl,
                        v_skel,
                        v_box,
                        v_pos,
                        v_lbl,
                        v_hud,
                        v_max_frames,
                    ],
                    outputs=[v_result_video, v_result_json, v_result_jsonl, v_json_preview, v_status],
                )

            # --- Tab 3: Live Network Stream URL ---
            with gr.Tab("Live Network Stream (RTSP / HTTP)"):
                with gr.Row():
                    with gr.Column(scale=1):
                        s_url = gr.Textbox(
                            label="Live Stream URL",
                            placeholder="rtsp://host:554/stream  or  http://host/mjpeg",
                        )
                        s_model = gr.Dropdown(model_choices, value=DEFAULT_MODEL_NAME, label="Pose Model")
                        with gr.Row():
                            s_conf = gr.Slider(0.10, 0.90, value=0.30, step=0.05, label="Person Conf")
                            s_kp = gr.Slider(0.10, 0.90, value=0.30, step=0.05, label="Keypoint Conf")
                        s_trt = gr.Checkbox(value=False, label="TensorRT FP16", interactive=trt_supported)
                        s_max = gr.Number(value=150, precision=0, label="Frames to Capture")
                        with gr.Row():
                            s_out_vid = gr.Checkbox(value=True, label="Save H.264 Clip")
                            s_out_jsonl = gr.Checkbox(value=True, label="Save Streaming JSONL")
                        btn_run_stream = gr.Button("Capture Live Stream", variant="primary")
                    with gr.Column(scale=2):
                        s_status = gr.Markdown("Enter a reachable RTSP/RTMP/HTTP stream URL.")
                        s_res_vid = gr.Video(label="Captured Annotated Stream")
                        s_res_jsonl = gr.File(label="Captured Skeleton JSONL")

                btn_run_stream.click(
                    fn=_run_stream_job,
                    inputs=[s_url, s_model, s_trt, s_conf, s_kp, s_max, s_out_vid, s_out_jsonl],
                    outputs=[s_res_vid, s_res_jsonl, s_status],
                )

    return demo


def launch_web_ui(
    share: bool | None = None,
    server_name: str = "0.0.0.0",
    server_port: int | None = None,
    inline: bool | None = None,
) -> None:
    """Launch the Gradio web UI (defaults to `share=True` inside Google Colab for webcam HTTPS)."""
    in_colab = is_colab()
    resolved_share = in_colab if share is None else bool(share)
    resolved_inline = in_colab if inline is None else bool(inline)
    demo = build_gradio_app()
    demo.queue().launch(
        share=resolved_share,
        server_name=server_name,
        server_port=server_port,
        inline=resolved_inline,
    )
