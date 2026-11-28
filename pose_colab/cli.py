"""Command-line interface for Pose-Colab (NVIDIA T4 CUDA)."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from .colab_utils import is_colab
from .cuda import (
    is_cuda_available,
    is_tensorrt_available,
    list_cuda_devices,
    select_best_device,
)
from .models import AVAILABLE_MODELS, DEFAULT_MODEL_NAME, list_models, resolve_model_path
from .pipeline import PipelineConfig, PosePipeline
from .pose import PoseEstimator
from .renderer import RenderOptions


def _configure_logging(verbose: bool, quiet: bool) -> None:
    level = logging.DEBUG if verbose else (logging.WARNING if quiet else logging.INFO)
    logging.basicConfig(
        level=level,
        format="[%(levelname)s] %(message)s",
        stream=sys.stderr,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pose-colab",
        description=(
            "Multi-person pose estimation & position tracking for Google Colab NVIDIA T4 GPUs (CUDA). "
            "Run with no arguments to launch the Gradio web app."
        ),
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging.")
    parser.add_argument("-q", "--quiet", action="store_true", help="Reduce console output.")

    sub = parser.add_subparsers(dest="command")

    # --- run ---
    p_run = sub.add_parser(
        "run",
        help="Run pose positioning on a video file or live stream URL.",
    )
    p_run.add_argument(
        "-s",
        "--source",
        required=True,
        help="Video file path (e.g. /content/drive/MyDrive/match.mp4), live stream URL (rtsp://, http://), or local camera index.",
    )
    p_run.add_argument(
        "-m",
        "--model",
        default=DEFAULT_MODEL_NAME,
        help=f"Pose model name ({', '.join(AVAILABLE_MODELS.keys())}) or path to local .onnx file (default: {DEFAULT_MODEL_NAME}).",
    )
    p_run.add_argument(
        "--device-id",
        type=int,
        default=None,
        help="CUDA GPU index (default: 0 / highest VRAM GPU).",
    )
    p_run.add_argument(
        "--trt",
        action="store_true",
        help="Enable TensorRT FP16 Tensor Core execution on T4 (if TensorRT is installed).",
    )
    p_run.add_argument(
        "--cudnn-algo",
        choices=("HEURISTIC", "EXHAUSTIVE", "DEFAULT"),
        default="HEURISTIC",
        help="cuDNN convolution search strategy (EXHAUSTIVE tunes kernels slower on start, faster per frame).",
    )
    p_run.add_argument("--cpu", action="store_true", help="Force CPUExecutionProvider instead of CUDA.")
    p_run.add_argument("--conf", type=float, default=0.30, help="Person confidence threshold (default: 0.30).")
    p_run.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold (default: 0.45).")
    p_run.add_argument("--kp-conf", type=float, default=0.30, help="Keypoint visibility threshold (default: 0.30).")
    p_run.add_argument("--no-track", action="store_true", help="Disable persistent cross-frame person ID tracking.")

    # Outputs
    p_run.add_argument(
        "--show",
        action="store_true",
        help="Show OpenCV window (desktop Linux/Windows only; use `pose-colab web` or `--mjpeg-port` in Colab).",
    )
    p_run.add_argument(
        "--mjpeg-port",
        type=int,
        default=None,
        help="Serve live annotated video feed & live JSON over HTTP (e.g. --mjpeg-port 8080).",
    )
    p_run.add_argument(
        "--mjpeg-host",
        default="0.0.0.0",
        help="Bind host for the live MJPEG HTTP server (default: 0.0.0.0).",
    )
    p_run.add_argument(
        "-ov",
        "--output-video",
        default=None,
        help="Path to save annotated output video file (auto-transcoded to web H.264 MP4 when ffmpeg is present).",
    )
    p_run.add_argument("--codec", default=None, help="FourCC video codec override (e.g. mp4v, avc1, XVID).")
    p_run.add_argument(
        "--no-h264",
        action="store_true",
        help="Skip ffmpeg H.264 web-compatibility transcoding on .mp4 output.",
    )
    p_run.add_argument(
        "-oj",
        "--output-json",
        default=None,
        help="Path to save structured JSON skeleton positions (e.g. outputs/poses.json).",
    )
    p_run.add_argument("--compact-json", action="store_true", help="Write minified JSON.")
    p_run.add_argument(
        "-ojl",
        "--output-jsonl",
        default=None,
        help="Path to stream newline-delimited JSONL skeleton frames in real time.",
    )
    p_run.add_argument(
        "--stdout-json",
        action="store_true",
        help="Stream per-frame JSON skeleton positions to stdout (NDJSON).",
    )

    # Overlay flags
    p_run.add_argument("--no-boxes", action="store_true", help="Hide person bounding boxes.")
    p_run.add_argument("--no-skeleton", action="store_true", help="Hide skeleton bone connections.")
    p_run.add_argument("--no-keypoints", action="store_true", help="Hide keypoint joint circles.")
    p_run.add_argument("--no-labels", action="store_true", help="Hide person ID/confidence labels.")
    p_run.add_argument("--no-positions", action="store_true", help="Hide foot/ground position markers.")
    p_run.add_argument("--no-hud", action="store_true", help="Hide top-left FPS/CUDA HUD.")

    # Capture / stream controls
    p_run.add_argument("--width", type=int, default=None, help="Requested capture width.")
    p_run.add_argument("--height", type=int, default=None, help="Requested capture height.")
    p_run.add_argument("--fps", type=float, default=None, help="Requested capture FPS.")
    p_run.add_argument("--max-frames", type=int, default=None, help="Stop after processing N frames.")
    p_run.add_argument(
        "--no-drop-frames",
        action="store_true",
        help="Read live sources synchronously without dropping queued frames.",
    )

    # --- serve (direct JSON-only live webcam inference server) ---
    p_srv = sub.add_parser(
        "serve",
        help="Start direct JSON-only pose inference server for live webcam clients (no Gradio).",
    )
    p_srv.add_argument("-m", "--model", default=DEFAULT_MODEL_NAME, help="Pose model name or .onnx path.")
    p_srv.add_argument("--host", default="0.0.0.0", help="Server bind host (default: 0.0.0.0).")
    p_srv.add_argument("--port", type=int, default=8765, help="Server port (default: 8765).")
    p_srv.add_argument("--device-id", type=int, default=None, help="CUDA GPU index.")
    p_srv.add_argument("--trt", action="store_true", help="Enable TensorRT FP16 on T4.")
    p_srv.add_argument("--cpu", action="store_true", help="Force CPU execution.")
    p_srv.add_argument("--conf", type=float, default=0.30, help="Person confidence threshold.")
    p_srv.add_argument("--kp-conf", type=float, default=0.30, help="Keypoint visibility threshold.")
    p_srv.add_argument("--no-track", action="store_true", help="Disable cross-frame person tracking.")
    p_srv.add_argument(
        "--tunnel",
        choices=("none", "cloudflared"),
        default="none",
        help="Expose HTTPS endpoint via free Cloudflare Quick Tunnel (`cloudflared`, no account required).",
    )

    # --- client (local webcam client overlaying returned JSON points) ---
    p_cli = sub.add_parser(
        "client",
        help="Run local webcam client: upload compact JPEGs to notebook server, overlay returned JSON locally.",
    )
    p_cli.add_argument("--url", required=True, help="Notebook server URL (e.g. https://xxxx.trycloudflare.com).")
    p_cli.add_argument("-s", "--source", default="0", help="Local webcam index (default: 0) or stream URL.")
    p_cli.add_argument("--width", type=int, default=1920, help="Local webcam width (default: 1920).")
    p_cli.add_argument("--height", type=int, default=1080, help="Local webcam height (default: 1080).")
    p_cli.add_argument("--fps", type=float, default=30.0, help="Local webcam FPS (default: 30).")
    p_cli.add_argument("--upload-width", type=int, default=640, help="Downscaled JPEG width uploaded to Colab (default: 640).")
    p_cli.add_argument("--jpeg-quality", type=int, default=70, help="Uploaded JPEG quality 30-95 (default: 70).")
    p_cli.add_argument("--conf", type=float, default=None, help="Override person confidence threshold.")
    p_cli.add_argument("--kp-conf", type=float, default=None, help="Override keypoint confidence threshold.")
    p_cli.add_argument("--no-track", action="store_true", help="Disable cross-frame person tracking.")
    p_cli.add_argument("--mirror", action="store_true", help="Mirror local webcam horizontally.")
    p_cli.add_argument("--no-show", action="store_true", help="Disable local OpenCV preview window.")
    p_cli.add_argument("-ov", "--output-video", default=None, help="Save local annotated HD video file.")
    p_cli.add_argument("-ojl", "--output-jsonl", default=None, help="Save received JSONL skeleton frames locally.")
    p_cli.add_argument("--stdout-json", action="store_true", help="Stream received skeleton JSON to stdout.")
    p_cli.add_argument("--max-frames", type=int, default=None, help="Stop after N local frames.")

    # --- web (optional Gradio UI) ---
    p_web = sub.add_parser("web", help="(Optional) Launch the Gradio web app (requires `pip install gradio`).")
    p_web.add_argument("--share", action="store_true", help="Create a public HTTPS gradio.live link (auto-enabled in Colab).")
    p_web.add_argument("--no-share", action="store_true", help="Disable public share link even inside Colab.")
    p_web.add_argument("--host", default="0.0.0.0", help="Server bind host (default: 0.0.0.0).")
    p_web.add_argument("--port", type=int, default=None, help="Server port (default: Gradio auto).")

    # --- devices ---
    sub.add_parser("devices", help="Inspect NVIDIA CUDA / T4 GPUs and ONNX Runtime providers.")

    # --- models ---
    p_mod = sub.add_parser("models", help="List or pre-download ONNX pose estimation models.")
    p_mod.add_argument("--download", default=None, help="Model name to download immediately (e.g. yolo11s-pose).")

    # --- benchmark ---
    p_bench = sub.add_parser("benchmark", help="Benchmark NVIDIA CUDA T4 GPU vs CPU inference speed.")
    p_bench.add_argument("-m", "--model", default=DEFAULT_MODEL_NAME, help="Model name or .onnx path.")
    p_bench.add_argument("--device-id", type=int, default=None, help="CUDA GPU index.")
    p_bench.add_argument("--trt", action="store_true", help="Benchmark TensorRT FP16 execution provider.")
    p_bench.add_argument("--runs", type=int, default=50, help="Number of timed inference runs (default: 50).")
    p_bench.add_argument("--no-cpu", action="store_true", help="Skip CPU comparison baseline.")

    return parser


def _cmd_devices() -> int:
    import onnxruntime as ort

    cuda_ready = is_cuda_available()
    trt_ready = is_tensorrt_available()
    print(f"Environment          : {'Google Colab' if is_colab() else sys.platform}")
    print(f"ONNX Runtime version : {ort.__version__}")
    print(f"Available providers  : {', '.join(ort.get_available_providers())}")
    print(f"CUDA ready           : {'YES' if cuda_ready else 'NO'}")
    print(f"TensorRT FP16 ready  : {'YES' if trt_ready else 'NO'}")
    print()

    gpus = list_cuda_devices()
    best = select_best_device(gpus)
    if not gpus:
        print("No NVIDIA GPUs detected by nvidia-smi.")
        if is_colab():
            print("  -> In Colab: Runtime -> Change runtime type -> Hardware accelerator: T4 GPU")
    else:
        print("NVIDIA CUDA GPUs:")
        for gpu in gpus:
            marker = "  <-- auto-selected" if best and gpu.device_id == best.device_id else ""
            print(f"  {gpu.display_label}{marker}")
    return 0


def _cmd_models(download_name: str | None) -> int:
    if download_name:
        def _progress(done: int, total: int | None) -> None:
            if total:
                pct = done * 100.0 / total
                print(f"\rDownloading {download_name}: {pct:5.1f}% ({done / 1e6:.1f}/{total / 1e6:.1f} MB)", end="", flush=True)
            else:
                print(f"\rDownloading {download_name}: {done / 1e6:.1f} MB", end="", flush=True)

        path = resolve_model_path(download_name, progress_cb=_progress)
        print(f"\nModel ready at: {path}")
        return 0

    print("Available ONNX Pose Models:")
    for item in list_models():
        status = f"CACHED ({item['actual_size_mb']} MB)" if item["cached"] else f"~{item['approx_size_mb']} MB"
        print(f"  {item['name']:<14} [{status:<18}]  {item['description']}")
    return 0


def _cmd_benchmark(model: str, device_id: int | None, use_trt: bool, runs: int, skip_cpu: bool) -> int:
    runs = max(5, int(runs))
    dummy_frame = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)

    def _bench(force_cpu: bool) -> tuple[str, float, float]:
        est = PoseEstimator(
            model=model,
            device_id=device_id,
            force_cpu=force_cpu,
            use_tensorrt=(use_trt and not force_cpu),
            warmup_runs=5,
        )
        times_ms = [est.estimate(dummy_frame, frame_index=i).inference_ms for i in range(runs)]
        avg_ms = float(np.mean(times_ms))
        fps = 1000.0 / max(avg_ms, 1e-6)
        return est.provider_label, avg_ms, fps

    print(f"Benchmarking model '{model}' over {runs} frames (1280x720 input)...")
    gpu_label, gpu_ms, gpu_fps = _bench(force_cpu=False)
    print(f"  {gpu_label:<38} : {gpu_ms:6.2f} ms/frame  ({gpu_fps:6.1f} FPS)")

    if not skip_cpu:
        cpu_label, cpu_ms, cpu_fps = _bench(force_cpu=True)
        print(f"  {cpu_label:<38} : {cpu_ms:6.2f} ms/frame  ({cpu_fps:6.1f} FPS)")
        if gpu_ms > 0:
            print(f"  GPU speedup vs CPU                     : {cpu_ms / gpu_ms:.2f}x")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    has_output = any(
        [
            args.show,
            args.mjpeg_port is not None,
            args.output_video is not None,
            args.output_json is not None,
            args.output_jsonl is not None,
            args.stdout_json,
        ]
    )
    if not has_output:
        if is_colab():
            raise SystemExit(
                "No output flag specified. On Google Colab, pass --output-video, --output-json, "
                "--output-jsonl, --mjpeg-port 8080, or run `pose-colab web --share`."
            )
        logging.getLogger(__name__).info(
            "No output flags specified; defaulting to live MJPEG stream on port 8080."
        )
        args.mjpeg_port = 8080

    render_opts = RenderOptions(
        show_skeleton=not args.no_skeleton,
        show_keypoints=not args.no_keypoints,
        show_boxes=not args.no_boxes,
        show_labels=not args.no_labels,
        show_positions=not args.no_positions,
        show_hud=not args.no_hud,
    )

    config = PipelineConfig(
        source=args.source,
        model=args.model,
        device_id=args.device_id,
        force_cpu=args.cpu,
        use_tensorrt=args.trt,
        cudnn_algo_search=args.cudnn_algo,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        kp_threshold=args.kp_conf,
        enable_tracking=not args.no_track,
        threaded_live=not args.no_drop_frames,
        capture_width=args.width,
        capture_height=args.height,
        capture_fps=args.fps,
        max_frames=args.max_frames,
        show_live_window=bool(args.show),
        mjpeg_port=args.mjpeg_port,
        mjpeg_host=args.mjpeg_host,
        output_video=args.output_video,
        video_codec=args.codec,
        web_compatible_h264=not args.no_h264,
        output_json=args.output_json,
        output_jsonl=args.output_jsonl,
        stdout_json=args.stdout_json,
        pretty_json=not args.compact_json,
        render_options=render_opts,
    )

    last_log_t = 0.0

    def _on_progress(stats: object) -> None:
        nonlocal last_log_t
        if args.stdout_json or args.quiet:
            return
        now = time.perf_counter()
        if now - last_log_t >= 2.0:
            last_log_t = now
            prog = getattr(stats, "progress", None)
            prog_str = f" ({prog * 100:.0f}%)" if prog is not None else ""
            sys.stderr.write(
                f"\r[PROGRESS] Frame {getattr(stats, 'frames_processed', 0)}{prog_str} | "
                f"{getattr(stats, 'fps', 0.0):.1f} FPS | "
                f"Infer {getattr(stats, 'last_inference_ms', 0.0):.1f} ms | "
                f"People: {getattr(stats, 'current_people', 0)}   "
            )
            sys.stderr.flush()

    pipeline = PosePipeline(
        config,
        on_progress=_on_progress if not (args.show or args.stdout_json) else None,
    )
    stats = pipeline.run()
    if not args.stdout_json and not args.quiet:
        sys.stderr.write("\n")
        backend = "TensorRT FP16" if stats.using_tensorrt else ("CUDA" if stats.using_cuda else ("GPU" if stats.using_gpu else "CPU"))
        print(
            f"Done! Processed {stats.frames_processed} frames in {stats.elapsed_sec:.2f}s "
            f"| Device: {stats.device_name} ({backend}) "
            f"| Avg infer: {stats.avg_inference_ms:.1f} ms | Max people: {stats.max_people}"
        )
        if args.output_video:
            print(f"  Output video : {Path(args.output_video).resolve()}")
        if args.output_json:
            print(f"  Output JSON  : {Path(args.output_json).resolve()}")
        if args.output_jsonl:
            print(f"  Output JSONL : {Path(args.output_jsonl).resolve()}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _configure_logging(verbose=args.verbose, quiet=args.quiet)

    if args.command is None:
        parser.print_help()
        return 0
    if args.command == "serve":
        from .live_server import PoseInferenceServer

        server = PoseInferenceServer(
            model=args.model,
            host=args.host,
            port=args.port,
            device_id=args.device_id,
            force_cpu=args.cpu,
            use_tensorrt=args.trt,
            conf_threshold=args.conf,
            kp_threshold=args.kp_conf,
            enable_tracking=not args.no_track,
        )
        local_url = server.start(background=True)
        print(f"Direct JSON Pose Server active ({server.estimator.provider_label}) at {local_url}")
        if args.tunnel == "cloudflared":
            public_url = server.start_cloudflared_tunnel()
            print(f"Public HTTPS Endpoint : {public_url}")
            print(f"  Browser live client : {public_url}")
            print(f"  Local Python client : python client_live.py --url {public_url} --source 0")
        print("Press Ctrl+C to stop.")
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            print("\nStopping server...")
        finally:
            server.stop()
        return 0
    if args.command == "client":
        from .live_client import run_live_webcam_client

        summary = run_live_webcam_client(
            server_url=args.url,
            source=args.source,
            width=args.width,
            height=args.height,
            fps=args.fps,
            upload_width=args.upload_width,
            jpeg_quality=args.jpeg_quality,
            conf=args.conf,
            kp_conf=args.kp_conf,
            track=not args.no_track,
            show=not args.no_show,
            output_video=args.output_video,
            output_jsonl=args.output_jsonl,
            stdout_json=args.stdout_json,
            max_frames=args.max_frames,
            mirror=args.mirror,
        )
        if not args.stdout_json:
            print(f"Client finished: {summary}")
        return 0
    if args.command == "web":
        from .web_ui import launch_web_ui

        share = True if args.share else (False if args.no_share else None)
        launch_web_ui(share=share, server_name=args.host, server_port=args.port)
        return 0
    if args.command == "devices":
        return _cmd_devices()
    if args.command == "models":
        return _cmd_models(download_name=args.download)
    if args.command == "benchmark":
        return _cmd_benchmark(
            model=args.model,
            device_id=args.device_id,
            use_trt=args.trt,
            runs=args.runs,
            skip_cpu=args.no_cpu,
        )
    if args.command == "run":
        return _cmd_run(args)

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
