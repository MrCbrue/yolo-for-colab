"""Output sinks: H.264 web-ready video writer, JSON/JSONL skeleton exporters, and MJPEG server."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import threading
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .pose import COCO_KEYPOINT_NAMES, COCO_SKELETON_EDGES, FramePoseResult
from .renderer import RenderOptions

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "1.0"


def build_skeleton_schema_metadata(
    source_meta: dict[str, Any],
    model_meta: dict[str, Any],
) -> dict[str, Any]:
    """Common top-level metadata embedded in JSON and JSONL skeleton outputs."""
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": source_meta,
        "model": model_meta,
        "keypoint_names": list(COCO_KEYPOINT_NAMES),
        "skeleton_edges": [
            {
                "from_index": a,
                "to_index": b,
                "from": COCO_KEYPOINT_NAMES[a],
                "to": COCO_KEYPOINT_NAMES[b],
                "group": group,
            }
            for a, b, group in COCO_SKELETON_EDGES
        ],
    }


def transcode_to_web_h264(video_path: Path) -> bool:
    """Fast-transcode an MP4 (e.g. OpenCV mp4v) to browser-playable H.264 yuv420p via ffmpeg.

    Essential for inline `<video>` playback in Google Colab notebooks and Gradio UIs.
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not video_path.is_file() or video_path.suffix.lower() != ".mp4":
        return False

    tmp_h264 = video_path.with_name(f"{video_path.stem}.h264_tmp.mp4")
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp_h264),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=300)
        if proc.returncode == 0 and tmp_h264.is_file() and tmp_h264.stat().st_size > 0:
            tmp_h264.replace(video_path)
            return True
        logger.debug("ffmpeg H.264 transcode failed: %s", proc.stderr.strip())
    except Exception as exc:
        logger.debug("ffmpeg H.264 transcode skipped: %s", exc)
    finally:
        if tmp_h264.exists():
            tmp_h264.unlink(missing_ok=True)
    return False


class VideoFileWriter:
    """Writes annotated video frames to disk with automatic browser-playable H.264 transcode."""

    def __init__(
        self,
        output_path: str | Path,
        fps: float = 30.0,
        codec: str | None = None,
        web_compatible_h264: bool = True,
    ) -> None:
        self.output_path = Path(output_path)
        self.fps = max(1.0, float(fps))
        self.requested_codec = codec
        self.web_compatible_h264 = bool(web_compatible_h264)
        self.codec_used: str | None = None
        self.transcoded_h264 = False
        self.frames_written = 0
        self._writer: cv2.VideoWriter | None = None
        self._size: tuple[int, int] | None = None

    def _candidate_codecs(self) -> list[str]:
        if self.requested_codec:
            return [self.requested_codec]
        ext = self.output_path.suffix.lower()
        if ext == ".avi":
            return ["XVID", "MJPG", "mp4v"]
        if ext == ".mkv":
            return ["mp4v", "XVID", "MJPG"]
        return ["mp4v", "avc1", "MJPG"]

    def _ensure_open(self, width: int, height: int) -> None:
        if self._writer is not None:
            return
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        for fourcc_name in self._candidate_codecs():
            fourcc = cv2.VideoWriter_fourcc(*fourcc_name)
            writer = cv2.VideoWriter(str(self.output_path), fourcc, self.fps, (width, height))
            if writer.isOpened():
                self._writer = writer
                self._size = (width, height)
                self.codec_used = fourcc_name
                return
            writer.release()
        raise RuntimeError(
            f"Could not open VideoWriter for '{self.output_path}' with codecs {self._candidate_codecs()}."
        )

    def write(self, frame_bgr: np.ndarray) -> None:
        h, w = frame_bgr.shape[:2]
        self._ensure_open(w, h)
        assert self._writer is not None and self._size is not None
        if (w, h) != self._size:
            frame_bgr = cv2.resize(frame_bgr, self._size)
        self._writer.write(frame_bgr)
        self.frames_written += 1

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
            if (
                self.web_compatible_h264
                and self.frames_written > 0
                and self.output_path.suffix.lower() == ".mp4"
                and self.codec_used not in ("avc1", "H264", "h264")
            ):
                if transcode_to_web_h264(self.output_path):
                    self.transcoded_h264 = True
                    self.codec_used = "h264"


class JsonSkeletonWriter:
    """Collects per-frame pose detections and writes a single structured JSON file."""

    def __init__(
        self,
        output_path: str | Path,
        source_meta: dict[str, Any],
        model_meta: dict[str, Any],
        pretty: bool = True,
    ) -> None:
        self.output_path = Path(output_path)
        self.source_meta = source_meta
        self.model_meta = model_meta
        self.pretty = pretty
        self._frames: list[dict[str, Any]] = []
        self._unique_ids: set[int] = set()
        self._max_people = 0
        self._total_infer_ms = 0.0
        self._closed = False

    def write(self, result: FramePoseResult) -> None:
        self._frames.append(result.to_dict())
        self._total_infer_ms += result.inference_ms
        if len(result.people) > self._max_people:
            self._max_people = len(result.people)
        for person in result.people:
            self._unique_ids.add(person.person_id)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        count = len(self._frames)
        payload = build_skeleton_schema_metadata(self.source_meta, self.model_meta)
        payload["summary"] = {
            "total_frames": count,
            "avg_inference_ms": round(self._total_infer_ms / count, 2) if count else 0.0,
            "max_people_in_frame": self._max_people,
            "unique_person_ids": sorted(self._unique_ids),
        }
        payload["frames"] = self._frames

        tmp_path = self.output_path.with_suffix(self.output_path.suffix + ".tmp")
        with open(tmp_path, "w", encoding="utf-8") as handle:
            if self.pretty:
                json.dump(payload, handle, indent=2)
            else:
                json.dump(payload, handle, separators=(",", ":"))
        tmp_path.replace(self.output_path)


class JsonlSkeletonWriter:
    """Streams newline-delimited JSON (NDJSON/JSONL) per frame to file or stdout."""

    def __init__(
        self,
        output_path: str | Path | None = None,
        to_stdout: bool = False,
        source_meta: dict[str, Any] | None = None,
        model_meta: dict[str, Any] | None = None,
    ) -> None:
        self.output_path = Path(output_path) if output_path is not None else None
        self.to_stdout = to_stdout
        self._handle: Any = None
        self.frames_written = 0

        if self.output_path is not None:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = open(self.output_path, "w", encoding="utf-8")

        if source_meta is not None and model_meta is not None:
            header = {
                "type": "header",
                **build_skeleton_schema_metadata(source_meta, model_meta),
            }
            self._emit(header)

    def _emit(self, obj: dict[str, Any]) -> None:
        line = json.dumps(obj, separators=(",", ":")) + "\n"
        if self._handle is not None:
            self._handle.write(line)
            self._handle.flush()
        if self.to_stdout:
            sys.stdout.write(line)
            sys.stdout.flush()

    def write(self, result: FramePoseResult) -> None:
        self._emit({"type": "frame", **result.to_dict()})
        self.frames_written += 1

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None


class LiveWindowSink:
    """Desktop OpenCV window sink (raises helpful guidance when run on headless Colab)."""

    def __init__(
        self,
        window_name: str = "Pose-Colab Live Feed",
        render_options: RenderOptions | None = None,
        snapshot_dir: Path | None = None,
    ) -> None:
        if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
            raise RuntimeError(
                "OpenCV GUI windows (--show) are unavailable on headless Linux / Google Colab. "
                "Use the Gradio Web App (`pose-colab web --share`) or `--mjpeg-port 8080` instead."
            )
        self.window_name = window_name
        self.render_options = render_options or RenderOptions()
        self.snapshot_dir = snapshot_dir or Path("outputs")
        self.paused = False
        self._opened = False

    def show(self, frame_bgr: np.ndarray) -> bool:
        if not self._opened:
            try:
                cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            except cv2.error as exc:
                raise RuntimeError(
                    "OpenCV GUI support is unavailable (`opencv-python-headless` installed). "
                    "Use `pose-colab web --share` or `--mjpeg-port 8080` for live viewing."
                ) from exc
            self._opened = True

        cv2.imshow(self.window_name, frame_bgr)
        while True:
            key = cv2.waitKey(30 if self.paused else 1) & 0xFF
            if key in (ord("q"), 27):
                return False
            if key in (ord("p"), ord(" ")):
                self.paused = not self.paused
            elif key == ord("b"):
                self.render_options.show_boxes = not self.render_options.show_boxes
            elif key == ord("k"):
                self.render_options.show_skeleton = not self.render_options.show_skeleton
                self.render_options.show_keypoints = self.render_options.show_skeleton
            elif key == ord("g"):
                self.render_options.show_positions = not self.render_options.show_positions
            elif key == ord("l"):
                self.render_options.show_labels = not self.render_options.show_labels
            elif key == ord("h"):
                self.render_options.show_hud = not self.render_options.show_hud
            elif key == ord("s"):
                self.snapshot_dir.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                snap_path = self.snapshot_dir / f"pose_snapshot_{stamp}.png"
                cv2.imwrite(str(snap_path), frame_bgr)
                logger.info("Saved snapshot to %s", snap_path)

            try:
                if cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE) < 1:
                    return False
            except cv2.error:
                return False

            if not self.paused:
                return True

    def close(self) -> None:
        if self._opened:
            try:
                cv2.destroyWindow(self.window_name)
            except cv2.error:
                pass
            self._opened = False


_VIEWER_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Pose-Colab Live Feed (CUDA T4)</title>
  <style>
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: #0f141b; color: #e6edf3; }
    header { padding: 12px 20px; background: #161d27; border-bottom: 1px solid #263142; display: flex; justify-content: space-between; align-items: center; }
    .badge { background: #1e3a2f; color: #56d364; padding: 4px 10px; border-radius: 999px; font-size: 13px; }
    main { display: grid; grid-template-columns: 2fr 1fr; gap: 16px; padding: 16px; }
    @media (max-width: 960px) { main { grid-template-columns: 1fr; } }
    .card { background: #161d27; border: 1px solid #263142; border-radius: 10px; overflow: hidden; }
    .card h2 { margin: 0; padding: 10px 14px; font-size: 14px; border-bottom: 1px solid #263142; color: #9fb1c8; }
    img { width: 100%; display: block; background: #000; }
    pre { margin: 0; padding: 12px; font-size: 12px; max-height: 75vh; overflow: auto; color: #9cdcfe; }
  </style>
</head>
<body>
  <header>
    <strong>Pose-Colab Live Stream (NVIDIA CUDA)</strong>
    <span id="status" class="badge">Connecting...</span>
  </header>
  <main>
    <div class="card">
      <h2>Live Annotated Video (<code>/video</code>)</h2>
      <img src="/video" alt="Live Pose Stream" />
    </div>
    <div class="card">
      <h2>Live Skeleton Positions JSON (<code>/latest.json</code>)</h2>
      <pre id="json">{}</pre>
    </div>
  </main>
  <script>
    async function poll() {
      try {
        const [sRes, jRes] = await Promise.all([fetch('/status'), fetch('/latest.json')]);
        if (sRes.ok) {
          const s = await sRes.json();
          document.getElementById('status').textContent =
            `${s.device_name || 'CUDA'} | ${s.fps?.toFixed?.(1) || 0} FPS | ${s.current_people || 0} people`;
        }
        if (jRes.ok) {
          const j = await jRes.json();
          document.getElementById('json').textContent = JSON.stringify(j, null, 2);
        }
      } catch (e) {}
      setTimeout(poll, 350);
    }
    poll();
  </script>
</body>
</html>
"""


class MjpegStreamServer:
    """Lightweight HTTP server streaming live MJPEG video and live JSON skeletons."""

    def __init__(self, host: str = "0.0.0.0", port: int = 8080, jpeg_quality: int = 82) -> None:
        self.host = host
        self.port = int(port)
        self.jpeg_quality = int(np.clip(jpeg_quality, 30, 98))

        self._cond = threading.Condition()
        self._latest_jpeg: bytes | None = None
        self._frame_seq = 0
        self._latest_json: bytes = b"{}"
        self._status_json: bytes = b"{}"
        self._stop_event = threading.Event()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        actual_port = self._server.server_address[1] if self._server else self.port
        display_host = "127.0.0.1" if self.host == "0.0.0.0" else self.host
        return f"http://{display_host}:{actual_port}"

    def start(self) -> str:
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                if path in ("/", "/index.html"):
                    body = _VIEWER_HTML.encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif path == "/latest.json":
                    with parent._cond:
                        body = parent._latest_json
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif path == "/status":
                    with parent._cond:
                        body = parent._status_json
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif path == "/video":
                    self.send_response(HTTPStatus.OK)
                    self.send_header(
                        "Content-Type",
                        "multipart/x-mixed-replace; boundary=frame",
                    )
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    last_seq = -1
                    while not parent._stop_event.is_set():
                        with parent._cond:
                            if parent._frame_seq == last_seq:
                                parent._cond.wait(timeout=0.5)
                            if parent._stop_event.is_set():
                                break
                            if parent._latest_jpeg is None or parent._frame_seq == last_seq:
                                continue
                            jpeg = parent._latest_jpeg
                            last_seq = parent._frame_seq
                        try:
                            self.wfile.write(
                                b"--frame\r\n"
                                b"Content-Type: image/jpeg\r\n"
                                + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                                + jpeg
                                + b"\r\n"
                            )
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            break
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)

        self._stop_event.clear()
        self._server = ThreadingHTTPServer((self.host, self.port), _Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.2},
            name="MjpegStreamServer",
            daemon=True,
        )
        self._thread.start()
        return self.url

    def update(
        self,
        frame_bgr: np.ndarray,
        result: FramePoseResult,
        status: dict[str, Any] | None = None,
    ) -> None:
        ok, buf = cv2.imencode(
            ".jpg",
            frame_bgr,
            [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
        )
        if not ok:
            return
        jpeg_bytes = buf.tobytes()
        result_bytes = json.dumps(result.to_dict(), separators=(",", ":")).encode("utf-8")
        status_bytes = json.dumps(status or {}, separators=(",", ":")).encode("utf-8")
        with self._cond:
            self._latest_jpeg = jpeg_bytes
            self._latest_json = result_bytes
            self._status_json = status_bytes
            self._frame_seq += 1
            self._cond.notify_all()

    def close(self) -> None:
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass
            self._server = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None
