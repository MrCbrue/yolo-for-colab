"""Client-side live webcam app that offloads pose ML to a Colab T4 notebook server.

Runs on your local computer with ZERO local GPU or ONNX Runtime required:
  1. Captures your local webcam at full native HD (1920x1080 @ 30/60 FPS).
  2. Uploads compact downscaled JPEG frames (~15-25 KB) to `<notebook_url>/infer`
     over a persistent HTTP/1.1 keep-alive connection on a background thread.
  3. Receives ONLY tiny JSON skeleton coordinates (~1-2 KB) back from the T4.
  4. Draws skeletons, bounding boxes, and ground/foot positions locally onto the
     full-resolution live webcam feed (plus optional local MP4 / JSON / JSONL export).
"""

from __future__ import annotations

import argparse
import http.client
import json
import ssl
import sys
import threading
import time
import urllib.parse
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

# Kept self-contained (stdlib + cv2 + numpy only) so this client can run on any PC
# without installing onnxruntime or gradio.
COCO_KEYPOINT_NAMES: tuple[str, ...] = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)

COCO_SKELETON_EDGES: tuple[tuple[int, int, str], ...] = (
    (0, 1, "head"),
    (0, 2, "head"),
    (1, 3, "head"),
    (2, 4, "head"),
    (5, 6, "torso"),
    (5, 11, "torso"),
    (6, 12, "torso"),
    (11, 12, "torso"),
    (5, 7, "left_arm"),
    (7, 9, "left_arm"),
    (6, 8, "right_arm"),
    (8, 10, "right_arm"),
    (11, 13, "left_leg"),
    (13, 15, "left_leg"),
    (12, 14, "right_leg"),
    (14, 16, "right_leg"),
)

_LIMB_COLORS: dict[str, tuple[int, int, int]] = {
    "head": (255, 220, 90),
    "torso": (60, 200, 255),
    "left_arm": (110, 235, 110),
    "right_arm": (255, 175, 70),
    "left_leg": (95, 120, 255),
    "right_leg": (240, 105, 240),
}

_PERSON_PALETTE: tuple[tuple[int, int, int], ...] = (
    (80, 230, 140),
    (255, 185, 65),
    (95, 130, 255),
    (230, 120, 255),
    (65, 225, 255),
    (160, 255, 90),
    (255, 125, 125),
    (120, 200, 255),
)


class _KeepAlivePoseClient:
    """Persistent HTTP/1.1 / HTTPS client for low-latency JPEG->JSON inference calls."""

    def __init__(self, base_url: str, timeout: float = 10.0) -> None:
        self.base_url = base_url.rstrip("/")
        parsed = urllib.parse.urlsplit(self.base_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"Invalid server URL: {base_url!r} (expected http:// or https://)")
        self.scheme = parsed.scheme
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or (443 if self.scheme == "https" else 80)
        self.base_path = parsed.path.rstrip("/")
        self.timeout = float(timeout)
        self._conn: http.client.HTTPConnection | None = None

    def _ensure_conn(self) -> http.client.HTTPConnection:
        if self._conn is None:
            if self.scheme == "https":
                ctx = ssl.create_default_context()
                self._conn = http.client.HTTPSConnection(
                    self.host, self.port, timeout=self.timeout, context=ctx
                )
            else:
                self._conn = http.client.HTTPConnection(
                    self.host, self.port, timeout=self.timeout
                )
        return self._conn

    def _reset_conn(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def _request_json(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        content_type: str | None = None,
    ) -> dict[str, Any]:
        full_path = f"{self.base_path}{path}"
        headers = {"Connection": "keep-alive"}
        if content_type:
            headers["Content-Type"] = content_type
        if body is not None:
            headers["Content-Length"] = str(len(body))

        last_exc: Exception | None = None
        for attempt in range(2):
            conn = self._ensure_conn()
            try:
                conn.request(method, full_path, body=body, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                if resp.status >= 400:
                    raise RuntimeError(f"Server returned HTTP {resp.status}: {raw.decode('utf-8', 'replace')}")
                return json.loads(raw.decode("utf-8"))
            except (http.client.HTTPException, OSError) as exc:
                last_exc = exc
                self._reset_conn()
                if attempt == 0:
                    continue
                raise
        raise RuntimeError(f"Request failed: {last_exc}")

    def health(self) -> dict[str, Any]:
        return self._request_json("GET", "/health")

    def reset_tracker(self) -> dict[str, Any]:
        return self._request_json("POST", "/reset", body=b"")

    def infer_jpeg(
        self,
        jpeg_bytes: bytes,
        frame_index: int,
        conf: float | None = None,
        kp_conf: float | None = None,
        track: bool = True,
    ) -> dict[str, Any]:
        params = [f"frame_index={frame_index}", f"track={'1' if track else '0'}"]
        if conf is not None:
            params.append(f"conf={conf:.2f}")
        if kp_conf is not None:
            params.append(f"kp_conf={kp_conf:.2f}")
        query = "&".join(params)
        return self._request_json(
            "POST",
            f"/infer?{query}",
            body=jpeg_bytes,
            content_type="image/jpeg",
        )

    def close(self) -> None:
        self._reset_conn()


def draw_json_pose_overlay(
    canvas: np.ndarray,
    pose_json: dict[str, Any] | None,
    *,
    show_skeleton: bool = True,
    show_boxes: bool = True,
    show_positions: bool = True,
    show_labels: bool = True,
    show_hud: bool = True,
    hud_text: str | None = None,
) -> np.ndarray:
    """Overlay normalized [0..1] JSON skeleton points directly onto a full-res client frame."""
    h, w = canvas.shape[:2]
    people = (pose_json or {}).get("people", [])

    for person in people:
        pid = int(person.get("id", 1))
        conf = float(person.get("confidence", 0.0))
        accent = _PERSON_PALETTE[(max(1, pid) - 1) % len(_PERSON_PALETTE)]

        bbox = person.get("bbox")
        x1 = y1 = 0
        if bbox:
            x1 = int(round(float(bbox["x1_norm"]) * w))
            y1 = int(round(float(bbox["y1_norm"]) * h))
            x2 = int(round(float(bbox["x2_norm"]) * w))
            y2 = int(round(float(bbox["y2_norm"]) * h))
            if show_boxes:
                cv2.rectangle(canvas, (x1, y1), (x2, y2), accent, 2, cv2.LINE_AA)

        kps = person.get("keypoints") or {}
        if show_skeleton and kps:
            for idx_a, idx_b, grp in COCO_SKELETON_EDGES:
                ka = kps.get(COCO_KEYPOINT_NAMES[idx_a])
                kb = kps.get(COCO_KEYPOINT_NAMES[idx_b])
                if ka and kb and ka.get("visible") and kb.get("visible"):
                    pa = (int(round(float(ka["x_norm"]) * w)), int(round(float(ka["y_norm"]) * h)))
                    pb = (int(round(float(kb["x_norm"]) * w)), int(round(float(kb["y_norm"]) * h)))
                    cv2.line(canvas, pa, pb, _LIMB_COLORS.get(grp, accent), 2, cv2.LINE_AA)
            for kp in kps.values():
                if kp and kp.get("visible"):
                    pt = (int(round(float(kp["x_norm"]) * w)), int(round(float(kp["y_norm"]) * h)))
                    cv2.circle(canvas, pt, 5, (20, 20, 20), -1, cv2.LINE_AA)
                    cv2.circle(canvas, pt, 4, (255, 255, 255), -1, cv2.LINE_AA)

        pos = person.get("position") or {}
        foot = pos.get("foot")
        if show_positions and foot:
            fx = int(round(float(foot["x_norm"]) * w))
            fy = int(round(float(foot["y_norm"]) * h))
            cv2.circle(canvas, (fx, fy), 8, (18, 18, 18), 3, cv2.LINE_AA)
            cv2.circle(canvas, (fx, fy), 8, accent, 2, cv2.LINE_AA)
            cv2.drawMarker(canvas, (fx, fy), accent, cv2.MARKER_CROSS, 12, 2, cv2.LINE_AA)

        if show_labels and bbox:
            if foot:
                label = f"P{pid} {conf:.0%} ({float(foot['x_norm']):.2f}, {float(foot['y_norm']):.2f})"
            else:
                label = f"P{pid} {conf:.0%}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            (tw, th), baseline = cv2.getTextSize(label, font, 0.55, 1)
            ly = max(th + 8, y1 - 4)
            cv2.rectangle(canvas, (x1, ly - th - 6), (x1 + tw + 10, ly + baseline), accent, -1)
            cv2.putText(canvas, label, (x1 + 5, ly - 3), font, 0.55, (15, 15, 15), 1, cv2.LINE_AA)

    if show_hud and hud_text:
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), baseline = cv2.getTextSize(hud_text, font, 0.55, 1)
        pad_x, pad_y = 12, 8
        box_w = min(w - 16, tw + pad_x * 2)
        box_h = min(h - 16, th + baseline + pad_y * 2)
        if box_w > 0 and box_h > 0:
            roi = canvas[8 : 8 + box_h, 8 : 8 + box_w]
            bg = np.empty_like(roi)
            bg[:] = (18, 22, 28)
            cv2.addWeighted(bg, 0.72, roi, 0.28, 0.0, roi)
            cv2.rectangle(canvas, (8, 8), (8 + box_w, 8 + box_h), (70, 95, 125), 1, cv2.LINE_AA)
            cv2.putText(
                canvas,
                hud_text,
                (8 + pad_x, 8 + pad_y + th),
                font,
                0.55,
                (240, 245, 250),
                1,
                cv2.LINE_AA,
            )

    return canvas


def _open_local_webcam(
    source: int | str,
    width: int = 1920,
    height: int = 1080,
    fps: float = 30.0,
) -> cv2.VideoCapture:
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    if isinstance(source, int):
        if sys.platform == "win32":
            cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(source)
        elif sys.platform.startswith("linux"):
            cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(source)
        else:
            cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open local webcam index {source}")
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FOURCC, float(cv2.VideoWriter_fourcc(*"MJPG")))
        except Exception:
            pass
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
        cap.set(cv2.CAP_PROP_FPS, float(fps))
        return cap

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open local live stream source: {source}")
    return cap


def run_live_webcam_client(
    server_url: str,
    source: int | str = 0,
    width: int = 1920,
    height: int = 1080,
    fps: float = 30.0,
    upload_width: int = 640,
    jpeg_quality: int = 70,
    conf: float | None = None,
    kp_conf: float | None = None,
    track: bool = True,
    show: bool = True,
    output_video: str | Path | None = None,
    output_jsonl: str | Path | None = None,
    stdout_json: bool = False,
    max_frames: int | None = None,
    mirror: bool = False,
) -> dict[str, Any]:
    """Run the local client: capture local HD webcam, upload small JPEGs, overlay returned JSON."""
    client = _KeepAlivePoseClient(server_url)
    health = client.health()
    provider_label = health.get("provider_label", "Colab T4")
    print(f"Connected to notebook server: {server_url} ({provider_label})", file=sys.stderr)

    cap = _open_local_webcam(source, width=width, height=height, fps=fps)
    ok, first = cap.read()
    if not ok or first is None:
        cap.release()
        client.close()
        raise RuntimeError(f"Opened webcam {source} but failed to read initial frame.")

    actual_h, actual_w = first.shape[:2]
    actual_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if actual_fps <= 0 or actual_fps > 240:
        actual_fps = fps
    print(
        f"Local webcam active: {actual_w}x{actual_h} @ {actual_fps:.1f} FPS "
        f"(uploading {upload_width}px JPEGs @ Q{jpeg_quality}, receiving JSON points only)",
        file=sys.stderr,
    )

    # Shared async inference state between local camera loop and network upload worker.
    lock = threading.Lock()
    new_frame_evt = threading.Event()
    stop_evt = threading.Event()
    pending_frame: list[np.ndarray | None] = [first]
    latest_pose: list[dict[str, Any] | None] = [None]
    net_stats: dict[str, Any] = {
        "rtt_ms": 0.0,
        "infer_ms": 0.0,
        "pose_fps": 0.0,
        "payload_kb": 0.0,
        "responses": 0,
        "last_error": None,
    }

    jsonl_handle = None
    if output_jsonl:
        p = Path(output_jsonl)
        p.parent.mkdir(parents=True, exist_ok=True)
        jsonl_handle = open(p, "w", encoding="utf-8")
        jsonl_handle.write(
            json.dumps(
                {
                    "type": "header",
                    "server_url": server_url,
                    "server_health": health,
                    "local_webcam": {"width": actual_w, "height": actual_h, "fps": actual_fps},
                },
                separators=(",", ":"),
            )
            + "\n"
        )
        jsonl_handle.flush()

    video_writer: cv2.VideoWriter | None = None
    if output_video:
        vp = Path(output_video)
        vp.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(str(vp), fourcc, actual_fps, (actual_w, actual_h))

    def _upload_worker() -> None:
        idx = 0
        last_resp_t = 0.0
        ema_pose_fps = 0.0
        while not stop_evt.is_set():
            if not new_frame_evt.wait(timeout=0.1):
                continue
            with lock:
                frame = pending_frame[0]
                pending_frame[0] = None
                new_frame_evt.clear()
            if frame is None:
                continue

            fh, fw = frame.shape[:2]
            if upload_width > 0 and fw > upload_width:
                uh = max(2, int(round(fh * upload_width / float(fw))))
                small = cv2.resize(frame, (upload_width, uh), interpolation=cv2.INTER_AREA)
            else:
                small = frame

            enc_ok, buf = cv2.imencode(
                ".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), int(np.clip(jpeg_quality, 30, 95))]
            )
            if not enc_ok:
                continue
            jpeg_bytes = buf.tobytes()

            t0 = time.perf_counter()
            try:
                res = client.infer_jpeg(
                    jpeg_bytes,
                    frame_index=idx,
                    conf=conf,
                    kp_conf=kp_conf,
                    track=track,
                )
                idx += 1
                now = time.perf_counter()
                rtt_ms = (now - t0) * 1000.0
                if last_resp_t > 0:
                    inst = 1.0 / max(now - last_resp_t, 1e-6)
                    ema_pose_fps = inst if ema_pose_fps == 0.0 else (ema_pose_fps * 0.8 + inst * 0.2)
                last_resp_t = now

                with lock:
                    latest_pose[0] = res
                    net_stats["rtt_ms"] = rtt_ms
                    net_stats["infer_ms"] = float(res.get("inference_ms", 0.0))
                    net_stats["pose_fps"] = ema_pose_fps
                    net_stats["payload_kb"] = len(jpeg_bytes) / 1024.0
                    net_stats["responses"] += 1
                    net_stats["last_error"] = None

                if jsonl_handle is not None:
                    jsonl_handle.write(json.dumps({"type": "frame", **res}, separators=(",", ":")) + "\n")
                    jsonl_handle.flush()
                if stdout_json:
                    sys.stdout.write(json.dumps(res, separators=(",", ":")) + "\n")
                    sys.stdout.flush()
            except Exception as exc:
                with lock:
                    net_stats["last_error"] = str(exc)
                time.sleep(0.2)

    worker = threading.Thread(target=_upload_worker, name="ColabPoseUploader", daemon=True)
    worker.start()
    new_frame_evt.set()

    show_skeleton = True
    show_boxes = True
    show_positions = True
    show_labels = True
    show_hud = True
    paused = False
    window_name = "Pose-Colab Client Live Webcam (Local HD + Remote T4 JSON)"
    if show:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    frames_shown = 0
    ema_cam_fps = 0.0
    prev_t = time.perf_counter()
    start_t = prev_t
    frame = first

    try:
        while not stop_evt.is_set():
            if max_frames is not None and frames_shown >= max_frames:
                break

            if frames_shown > 0:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
            if mirror:
                frame = cv2.flip(frame, 1)

            # Hand latest frame to async uploader without blocking local HD preview.
            with lock:
                pending_frame[0] = frame
                new_frame_evt.set()
                pose_snapshot = latest_pose[0]
                rtt_ms = net_stats["rtt_ms"]
                infer_ms = net_stats["infer_ms"]
                pose_fps = net_stats["pose_fps"]
                payload_kb = net_stats["payload_kb"]
                err = net_stats["last_error"]

            now = time.perf_counter()
            dt = max(now - prev_t, 1e-6)
            prev_t = now
            inst_fps = 1.0 / dt
            ema_cam_fps = inst_fps if ema_cam_fps == 0.0 else (ema_cam_fps * 0.85 + inst_fps * 0.15)
            frames_shown += 1

            people_count = len((pose_snapshot or {}).get("people", []))
            if err:
                hud = f"Cam {ema_cam_fps:.0f}fps | Reconnecting: {err[:45]}"
            else:
                hud = (
                    f"Cam {ema_cam_fps:.0f}fps | Pose {pose_fps:.1f}Hz | "
                    f"T4 {infer_ms:.1f}ms | RTT {rtt_ms:.0f}ms | Up {payload_kb:.0f}KB | "
                    f"People: {people_count} | {provider_label}"
                )

            annotated = frame.copy() if (video_writer is not None or show) else frame
            if video_writer is not None or show:
                draw_json_pose_overlay(
                    annotated,
                    pose_snapshot,
                    show_skeleton=show_skeleton,
                    show_boxes=show_boxes,
                    show_positions=show_positions,
                    show_labels=show_labels,
                    show_hud=show_hud,
                    hud_text=hud,
                )

            if video_writer is not None:
                video_writer.write(annotated)

            if show:
                cv2.imshow(window_name, annotated)
                while True:
                    key = cv2.waitKey(30 if paused else 1) & 0xFF
                    if key in (ord("q"), 27):
                        stop_evt.set()
                        break
                    if key in (ord("p"), ord(" ")):
                        paused = not paused
                    elif key == ord("b"):
                        show_boxes = not show_boxes
                    elif key == ord("k"):
                        show_skeleton = not show_skeleton
                    elif key == ord("g"):
                        show_positions = not show_positions
                    elif key == ord("l"):
                        show_labels = not show_labels
                    elif key == ord("h"):
                        show_hud = not show_hud
                    elif key == ord("r"):
                        try:
                            client.reset_tracker()
                        except Exception:
                            pass
                    elif key == ord("s"):
                        Path("outputs").mkdir(parents=True, exist_ok=True)
                        snap = Path("outputs") / f"client_snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                        cv2.imwrite(str(snap), annotated)
                        print(f"Saved snapshot: {snap}", file=sys.stderr)
                    try:
                        if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                            stop_evt.set()
                            break
                    except cv2.error:
                        stop_evt.set()
                        break
                    if not paused:
                        break
    except KeyboardInterrupt:
        pass
    finally:
        stop_evt.set()
        new_frame_evt.set()
        worker.join(timeout=2.0)
        cap.release()
        if video_writer is not None:
            video_writer.release()
        if jsonl_handle is not None:
            jsonl_handle.close()
        if show:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
        client.close()

    elapsed = time.perf_counter() - start_t
    return {
        "frames_shown": frames_shown,
        "elapsed_sec": round(elapsed, 2),
        "cam_fps": round(ema_cam_fps, 1),
        "pose_responses": net_stats["responses"],
        "avg_pose_fps": round(net_stats["pose_fps"], 1),
        "last_rtt_ms": round(net_stats["rtt_ms"], 1),
        "last_infer_ms": round(net_stats["infer_ms"], 1),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="client_live.py",
        description=(
            "Local webcam client for Pose-Colab: streams compact JPEGs to a Google Colab T4 "
            "notebook server, receives ONLY JSON skeleton coordinates, and overlays them locally "
            "over your full-resolution webcam feed."
        ),
    )
    parser.add_argument("--url", required=True, help="Colab notebook server URL (e.g. https://xxxx.trycloudflare.com).")
    parser.add_argument("-s", "--source", default="0", help="Local webcam index (default: 0) or live stream URL.")
    parser.add_argument("--width", type=int, default=1920, help="Local webcam capture width (default: 1920).")
    parser.add_argument("--height", type=int, default=1080, help="Local webcam capture height (default: 1080).")
    parser.add_argument("--fps", type=float, default=30.0, help="Local webcam capture FPS (default: 30).")
    parser.add_argument("--upload-width", type=int, default=640, help="Downscaled JPEG width uploaded to Colab (default: 640).")
    parser.add_argument("--jpeg-quality", type=int, default=70, help="Uploaded JPEG quality 30-95 (default: 70).")
    parser.add_argument("--conf", type=float, default=None, help="Override person confidence threshold on server.")
    parser.add_argument("--kp-conf", type=float, default=None, help="Override keypoint confidence threshold on server.")
    parser.add_argument("--no-track", action="store_true", help="Disable cross-frame person ID tracking.")
    parser.add_argument("--mirror", action="store_true", help="Mirror webcam horizontally.")
    parser.add_argument("--no-show", action="store_true", help="Run without local OpenCV preview window.")
    parser.add_argument("-ov", "--output-video", default=None, help="Save local annotated HD video file.")
    parser.add_argument("-ojl", "--output-jsonl", default=None, help="Save received JSONL skeleton positions locally.")
    parser.add_argument("--stdout-json", action="store_true", help="Print each received skeleton JSON frame to stdout.")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after N local frames.")

    args = parser.parse_args(argv)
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
        print(f"Client finished: {json.dumps(summary)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
