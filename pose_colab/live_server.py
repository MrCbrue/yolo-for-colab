"""Direct HTTP/1.1 JSON-only pose inference server for Google Colab T4 live webcams.

Receives compact JPEG frames from a client app (or browser), runs YOLO-Pose on the
Colab T4 GPU via ONNX Runtime CUDA, and returns ONLY lightweight JSON skeleton points
so the client can overlay them locally over its full-resolution webcam video.
"""

from __future__ import annotations

import base64
import json
import logging
import re
import shutil
import stat
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .models import DEFAULT_MODEL_NAME
from .pose import COCO_KEYPOINT_NAMES, COCO_SKELETON_EDGES, PoseEstimator
from .tracker import PersonTracker

logger = logging.getLogger(__name__)

_TRYCLOUDFLARE_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")


def decode_jpeg_bytes(raw_bytes: bytes) -> np.ndarray:
    """Decode raw JPEG/PNG bytes into a BGR numpy frame."""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        raise ValueError("Invalid or empty image payload.")
    return frame


def decode_data_url(data_url: str) -> np.ndarray:
    """Decode a base64 string or `data:image/jpeg;base64,...` URL into a BGR frame."""
    encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
    return decode_jpeg_bytes(base64.b64decode(encoded))


def build_client_overlay_html(mode: str = "http", default_upload_width: int = 640) -> str:
    """Return self-contained HTML5 + Canvas client that uploads small JPEGs and draws JSON skeletons.

    `mode="colab"`: invokes `google.colab.kernel.invokeFunction('pose_colab.infer_frame', ...)`
    directly inside the notebook (zero Gradio, zero tunnels).
    `mode="http"`: POSTs compact binary JPEG blobs to `/infer` on the direct notebook server.
    """
    edges_json = json.dumps([[a, b, grp] for a, b, grp in COCO_SKELETON_EDGES])
    kp_names_json = json.dumps(list(COCO_KEYPOINT_NAMES))
    mode_js = json.dumps(mode)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Pose-Colab Direct Live Client (JSON Overlay)</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: system-ui, -apple-system, sans-serif; background: #0d1117; color: #e6edf3; }}
    .wrap {{ max-width: 1180px; margin: 0 auto; padding: 12px; }}
    .bar {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 10px 12px; margin-bottom: 10px; }}
    button {{ background: #238636; color: #fff; border: none; border-radius: 6px; padding: 7px 14px; font-weight: 600; cursor: pointer; }}
    button.stop {{ background: #da3633; }}
    button.sec {{ background: #30363d; }}
    button:disabled {{ opacity: 0.45; cursor: not-allowed; }}
    label {{ font-size: 13px; color: #c9d1d9; display: inline-flex; align-items: center; gap: 5px; }}
    select, input[type=range] {{ accent-color: #388bfd; }}
    select {{ background: #21262d; color: #e6edf3; border: 1px solid #30363d; border-radius: 5px; padding: 4px 6px; }}
    .grid {{ display: grid; grid-template-columns: 2.3fr 1fr; gap: 12px; }}
    @media (max-width: 900px) {{ .grid {{ grid-template-columns: 1fr; }} }}
    .stage {{ position: relative; background: #000; border: 1px solid #30363d; border-radius: 10px; overflow: hidden; min-height: 360px; }}
    video {{ width: 100%; height: auto; display: block; }}
    canvas.overlay {{ position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }}
    .mirror {{ transform: scaleX(-1); }}
    .hud-pill {{ background: #1b3a2d; color: #56d364; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-family: ui-monospace, monospace; margin-left: auto; }}
    .panel {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; display: flex; flex-direction: column; overflow: hidden; }}
    .panel h3 {{ margin: 0; padding: 9px 12px; font-size: 13px; border-bottom: 1px solid #30363d; color: #79c0ff; }}
    pre {{ margin: 0; padding: 10px; font-size: 11px; line-height: 1.4; overflow: auto; max-height: 460px; color: #9cdcfe; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="bar">
      <button id="btnStart">Start Webcam</button>
      <button id="btnStop" class="stop" disabled>Stop</button>
      <button id="btnReset" class="sec">Reset IDs</button>
      <button id="btnDownload" class="sec" disabled>Download JSONL (0)</button>
      <label><input type="checkbox" id="chkRecord" /> Record JSONL</label>
      <label><input type="checkbox" id="chkSkel" checked /> Skeleton</label>
      <label><input type="checkbox" id="chkBox" checked /> Boxes</label>
      <label><input type="checkbox" id="chkFoot" checked /> Foot Pos</label>
      <label><input type="checkbox" id="chkMirror" /> Mirror</label>
      <label>Upload W:
        <select id="selWidth">
          <option value="480">480px</option>
          <option value="640" selected>640px</option>
          <option value="800">800px</option>
        </select>
      </label>
      <label>JPEG Q: <input type="range" id="rngQual" min="0.4" max="0.9" step="0.05" value="0.65" style="width:72px" /></label>
      <span id="telemetry" class="hud-pill">Idle</span>
    </div>

    <div class="grid">
      <div class="stage" id="stage">
        <video id="video" autoplay playsinline muted></video>
        <canvas id="overlay" class="overlay"></canvas>
      </div>
      <div class="panel">
        <h3>Returned Skeleton JSON (Client-Side Overlay Only)</h3>
        <pre id="jsonOut">{{"people": []}}</pre>
      </div>
    </div>
  </div>

<script>
(() => {{
  const MODE = {mode_js};
  const SKELETON_EDGES = {edges_json};
  const KEYPOINT_NAMES = {kp_names_json};
  const LIMB_COLORS = {{
    head: "#5adcb4",
    torso: "#ffc83c",
    left_arm: "#6eeb6e",
    right_arm: "#46afff",
    left_leg: "#ff785f",
    right_leg: "#f069f0",
  }};
  const PERSON_COLORS = ["#50e68c", "#ffb941", "#5f82ff", "#e678ff", "#41e1ff", "#a0ff5a", "#ff7d7d", "#78c8ff"];

  const video = document.getElementById("video");
  const overlay = document.getElementById("overlay");
  const ctx = overlay.getContext("2d");
  const telemetry = document.getElementById("telemetry");
  const jsonOut = document.getElementById("jsonOut");
  const btnStart = document.getElementById("btnStart");
  const btnStop = document.getElementById("btnStop");
  const btnReset = document.getElementById("btnReset");
  const btnDownload = document.getElementById("btnDownload");
  const chkRecord = document.getElementById("chkRecord");
  const chkSkel = document.getElementById("chkSkel");
  const chkBox = document.getElementById("chkBox");
  const chkFoot = document.getElementById("chkFoot");
  const chkMirror = document.getElementById("chkMirror");
  const selWidth = document.getElementById("selWidth");
  const rngQual = document.getElementById("rngQual");

  selWidth.value = String({int(default_upload_width)});

  const captureCanvas = document.createElement("canvas");
  const captureCtx = captureCanvas.getContext("2d");

  let stream = null;
  let running = false;
  let inFlight = false;
  let frameIndex = 0;
  let latestResult = null;
  let latestRttMs = 0;
  let latestInferMs = 0;
  let latestPayloadKb = 0;
  let latestDevice = "T4 GPU";
  let emaPoseFps = 0;
  let lastResultTs = 0;
  let lastJsonPaint = 0;
  let recordedLines = [];

  function syncMirror() {{
    const m = chkMirror.checked;
    video.classList.toggle("mirror", m);
    overlay.classList.toggle("mirror", m);
  }}
  chkMirror.addEventListener("change", syncMirror);

  async function inferViaColab(dataUrl, idx) {{
    const res = await google.colab.kernel.invokeFunction(
      "pose_colab.infer_frame",
      [dataUrl, idx],
      {{}}
    );
    if (res && res.data) {{
      if (res.data["application/json"]) return res.data["application/json"];
      if (res.data["text/plain"]) return JSON.parse(res.data["text/plain"]);
    }}
    return null;
  }}

  async function inferViaHttp(blob, idx) {{
    const resp = await fetch(`/infer?frame_index=${{idx}}`, {{
      method: "POST",
      headers: {{ "Content-Type": "image/jpeg" }},
      body: blob,
    }});
    if (!resp.ok) throw new Error(`HTTP ${{resp.status}}`);
    return await resp.json();
  }}

  async function sendOneFrame() {{
    if (!running || inFlight || video.readyState < 2 || !video.videoWidth) return;
    inFlight = true;
    try {{
      const targetW = Math.min(video.videoWidth, parseInt(selWidth.value, 10) || 640);
      const targetH = Math.max(2, Math.round((video.videoHeight * targetW) / video.videoWidth));
      if (captureCanvas.width !== targetW || captureCanvas.height !== targetH) {{
        captureCanvas.width = targetW;
        captureCanvas.height = targetH;
      }}
      captureCtx.drawImage(video, 0, 0, targetW, targetH);
      const qual = parseFloat(rngQual.value) || 0.65;
      const idx = frameIndex++;
      const t0 = performance.now();

      let data = null;
      if (MODE === "colab") {{
        const dataUrl = captureCanvas.toDataURL("image/jpeg", qual);
        latestPayloadKb = (dataUrl.length * 0.75) / 1024;
        data = await inferViaColab(dataUrl, idx);
      }} else {{
        const blob = await new Promise((resolve) => captureCanvas.toBlob(resolve, "image/jpeg", qual));
        latestPayloadKb = blob.size / 1024;
        data = await inferViaHttp(blob, idx);
      }}

      const now = performance.now();
      latestRttMs = now - t0;
      if (lastResultTs > 0) {{
        const inst = 1000 / Math.max(1, now - lastResultTs);
        emaPoseFps = emaPoseFps === 0 ? inst : emaPoseFps * 0.8 + inst * 0.2;
      }}
      lastResultTs = now;

      if (data) {{
        latestResult = data;
        latestInferMs = data.inference_ms || 0;
        if (data.server && data.server.provider_label) {{
          latestDevice = data.server.provider_label;
        }}
        if (chkRecord.checked) {{
          recordedLines.push(JSON.stringify(data));
          btnDownload.disabled = false;
          btnDownload.textContent = `Download JSONL (${{recordedLines.length}})`;
        }}
        if (now - lastJsonPaint > 220) {{
          lastJsonPaint = now;
          jsonOut.textContent = JSON.stringify({{
            frame_index: data.frame_index,
            inference_ms: data.inference_ms,
            person_count: data.person_count,
            people: data.people,
          }}, null, 2);
        }}
      }}
    }} catch (err) {{
      telemetry.textContent = `Error: ${{err.message || err}}`;
    }} finally {{
      inFlight = false;
      if (running) setTimeout(sendOneFrame, 0);
    }}
  }}

  function drawOverlay() {{
    if (!running) return;
    const w = video.videoWidth || 640;
    const h = video.videoHeight || 480;
    if (overlay.width !== w || overlay.height !== h) {{
      overlay.width = w;
      overlay.height = h;
    }}
    ctx.clearRect(0, 0, w, h);

    const people = (latestResult && latestResult.people) || [];
    for (const p of people) {{
      const color = PERSON_COLORS[(Math.max(1, p.id || 1) - 1) % PERSON_COLORS.length];
      const b = p.bbox;
      if (chkBox.checked && b) {{
        const x1 = b.x1_norm * w, y1 = b.y1_norm * h;
        const bw = (b.x2_norm - b.x1_norm) * w, bh = (b.y2_norm - b.y1_norm) * h;
        ctx.strokeStyle = color;
        ctx.lineWidth = Math.max(2, w / 480);
        ctx.strokeRect(x1, y1, bw, bh);

        const foot = p.position && p.position.foot;
        const tag = foot
          ? `P${{p.id}} ${{Math.round((p.confidence || 0) * 100)}}% (${{foot.x_norm.toFixed(2)}}, ${{foot.y_norm.toFixed(2)}})`
          : `P${{p.id}}`;
        ctx.font = `600 ${{Math.max(13, Math.round(w / 68))}}px system-ui, sans-serif`;
        const tw = ctx.measureText(tag).width + 10;
        const th = Math.max(20, Math.round(w / 46));
        ctx.fillStyle = color;
        ctx.fillRect(x1, Math.max(0, y1 - th), tw, th);
        ctx.fillStyle = "#0d1117";
        ctx.fillText(tag, x1 + 5, Math.max(th - 5, y1 - 5));
      }}

      const kps = p.keypoints || {{}};
      if (chkSkel.checked) {{
        ctx.lineWidth = Math.max(2.5, w / 420);
        for (const [ia, ib, grp] of SKELETON_EDGES) {{
          const ka = kps[KEYPOINT_NAMES[ia]];
          const kb = kps[KEYPOINT_NAMES[ib]];
          if (ka && kb && ka.visible && kb.visible) {{
            ctx.strokeStyle = LIMB_COLORS[grp] || color;
            ctx.beginPath();
            ctx.moveTo(ka.x_norm * w, ka.y_norm * h);
            ctx.lineTo(kb.x_norm * w, kb.y_norm * h);
            ctx.stroke();
          }}
        }}
        const r = Math.max(3.5, w / 260);
        for (const name of KEYPOINT_NAMES) {{
          const kp = kps[name];
          if (kp && kp.visible) {{
            ctx.fillStyle = "#111";
            ctx.beginPath();
            ctx.arc(kp.x_norm * w, kp.y_norm * h, r + 1.2, 0, Math.PI * 2);
            ctx.fill();
            ctx.fillStyle = "#fff";
            ctx.beginPath();
            ctx.arc(kp.x_norm * w, kp.y_norm * h, r, 0, Math.PI * 2);
            ctx.fill();
          }}
        }}
      }}

      if (chkFoot.checked && p.position && p.position.foot) {{
        const fx = p.position.foot.x_norm * w;
        const fy = p.position.foot.y_norm * h;
        ctx.strokeStyle = color;
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.arc(fx, fy, 9, 0, Math.PI * 2);
        ctx.moveTo(fx - 13, fy); ctx.lineTo(fx + 13, fy);
        ctx.moveTo(fx, fy - 13); ctx.lineTo(fx, fy + 13);
        ctx.stroke();
      }}
    }}

    telemetry.textContent = `${{latestDevice}} | Pose ${{emaPoseFps.toFixed(1)}} Hz | Infer ${{latestInferMs.toFixed(1)}}ms | RTT ${{latestRttMs.toFixed(0)}}ms | Up ${{latestPayloadKb.toFixed(0)}}KB | People: ${{people.length}}`;
    requestAnimationFrame(drawOverlay);
  }}

  btnStart.addEventListener("click", async () => {{
    try {{
      stream = await navigator.mediaDevices.getUserMedia({{
        video: {{ width: {{ ideal: 1280 }}, height: {{ ideal: 720 }}, frameRate: {{ ideal: 30 }} }},
        audio: false,
      }});
      video.srcObject = stream;
      await video.play();
      running = true;
      btnStart.disabled = true;
      btnStop.disabled = false;
      requestAnimationFrame(drawOverlay);
      sendOneFrame();
    }} catch (err) {{
      telemetry.textContent = `Camera error: ${{err.message || err}}`;
    }}
  }});

  btnStop.addEventListener("click", () => {{
    running = false;
    if (stream) {{
      stream.getTracks().forEach((t) => t.stop());
      stream = null;
    }}
    video.srcObject = null;
    ctx.clearRect(0, 0, overlay.width, overlay.height);
    btnStart.disabled = false;
    btnStop.disabled = true;
    telemetry.textContent = "Stopped";
  }});

  btnReset.addEventListener("click", async () => {{
    if (MODE === "colab") {{
      await google.colab.kernel.invokeFunction("pose_colab.reset_tracker", [], {{}});
    }} else {{
      await fetch("/reset", {{ method: "POST" }});
    }}
    frameIndex = 0;
  }});

  btnDownload.addEventListener("click", () => {{
    if (!recordedLines.length) return;
    const blob = new Blob([recordedLines.join("\\n") + "\\n"], {{ type: "application/x-ndjson" }});
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `colab_live_poses_${{Date.now()}}.jsonl`;
    a.click();
    URL.revokeObjectURL(a.href);
  }});
}})();
</script>
</body>
</html>
"""


class PoseInferenceServer:
    """Lightweight HTTP/1.1 keep-alive server returning ONLY JSON skeleton points.

    Designed to run directly in a Google Colab T4 notebook cell and serve either:
    - a local Python client app (`pose-colab client --url ... --source 0`) overlaying
      JSON skeletons onto crisp full-HD local webcam video, or
    - any browser opening `GET /` (zero Gradio required).
    """

    def __init__(
        self,
        model: str | Path = DEFAULT_MODEL_NAME,
        host: str = "0.0.0.0",
        port: int = 8765,
        device_id: int | None = None,
        force_cpu: bool = False,
        use_tensorrt: bool = False,
        cudnn_algo_search: str = "HEURISTIC",
        conf_threshold: float = 0.30,
        iou_threshold: float = 0.45,
        kp_threshold: float = 0.30,
        enable_tracking: bool = True,
        warmup_runs: int = 5,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.enable_tracking = bool(enable_tracking)

        self.estimator = PoseEstimator(
            model=model,
            device_id=device_id,
            force_cpu=force_cpu,
            use_tensorrt=use_tensorrt,
            cudnn_algo_search=cudnn_algo_search,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            kp_threshold=kp_threshold,
            warmup_runs=warmup_runs,
        )
        self.tracker = PersonTracker() if enable_tracking else None

        self._infer_lock = threading.Lock()
        self._frames_served = 0
        self._total_infer_ms = 0.0
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._tunnel_proc: subprocess.Popen[str] | None = None
        self.public_url: str | None = None
        self._client_html = build_client_overlay_html(mode="http").encode("utf-8")

    @property
    def local_url(self) -> str:
        actual_port = self._server.server_address[1] if self._server else self.port
        display_host = "127.0.0.1" if self.host == "0.0.0.0" else self.host
        return f"http://{display_host}:{actual_port}"

    def infer_image_bytes(
        self,
        raw_bytes: bytes,
        frame_index: int | None = None,
        conf: float | None = None,
        kp_conf: float | None = None,
        track: bool | None = None,
    ) -> dict[str, Any]:
        """Decode JPEG/PNG bytes, run T4 CUDA pose estimation, and return JSON dict."""
        t0 = time.perf_counter()
        frame_bgr = decode_jpeg_bytes(raw_bytes)
        with self._infer_lock:
            if conf is not None:
                self.estimator.conf_threshold = float(conf)
            if kp_conf is not None:
                self.estimator.kp_threshold = float(kp_conf)

            idx = self._frames_served if frame_index is None else int(frame_index)
            result = self.estimator.estimate(
                frame_bgr,
                frame_index=idx,
                timestamp_sec=round(time.time(), 4),
            )
            use_track = self.enable_tracking if track is None else bool(track)
            if use_track and self.tracker is not None:
                self.tracker.update(result.people)

            self._frames_served += 1
            self._total_infer_ms += result.inference_ms

        payload = result.to_dict()
        payload["server"] = {
            "provider_label": self.estimator.provider_label,
            "device_name": self.estimator.info.device_name,
            "using_cuda": self.estimator.info.using_cuda,
            "using_tensorrt": self.estimator.info.using_tensorrt,
            "server_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        return payload

    def reset_tracker(self) -> None:
        with self._infer_lock:
            if self.tracker is not None:
                self.tracker.reset()

    def health_dict(self) -> dict[str, Any]:
        with self._infer_lock:
            served = self._frames_served
            avg_ms = round(self._total_infer_ms / served, 2) if served else 0.0
        return {
            "ok": True,
            "model": self.estimator.metadata(),
            "provider_label": self.estimator.provider_label,
            "keypoint_names": list(COCO_KEYPOINT_NAMES),
            "skeleton_edges": [
                {"from_index": a, "to_index": b, "group": grp}
                for a, b, grp in COCO_SKELETON_EDGES
            ],
            "frames_served": served,
            "avg_inference_ms": avg_ms,
        }

    def start(self, background: bool = True) -> str:
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_bytes(
                self,
                status: int,
                body: bytes,
                content_type: str,
            ) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def _send_json(self, status: int, data: dict[str, Any]) -> None:
                body = json.dumps(data, separators=(",", ":")).encode("utf-8")
                self._send_bytes(status, body, "application/json")

            def do_OPTIONS(self) -> None:  # noqa: N802
                self._send_bytes(HTTPStatus.NO_CONTENT, b"", "text/plain")

            def do_GET(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlsplit(self.path)
                if parsed.path in ("/", "/index.html"):
                    self._send_bytes(HTTPStatus.OK, parent._client_html, "text/html; charset=utf-8")
                elif parsed.path == "/health":
                    self._send_json(HTTPStatus.OK, parent.health_dict())
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {parsed.path}"})

            def do_POST(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlsplit(self.path)
                qs = urllib.parse.parse_qs(parsed.query)
                content_len = int(self.headers.get("Content-Length") or "0")
                raw_body = self.rfile.read(content_len) if content_len > 0 else b""

                if parsed.path == "/reset":
                    parent.reset_tracker()
                    self._send_json(HTTPStatus.OK, {"ok": True, "tracker_reset": True})
                    return

                if parsed.path != "/infer":
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {parsed.path}"})
                    return

                try:
                    ctype = (self.headers.get("Content-Type") or "").lower()
                    if "application/json" in ctype:
                        req_json = json.loads(raw_body.decode("utf-8"))
                        img_b64 = req_json.get("image_base64") or req_json.get("image")
                        if not img_b64:
                            raise ValueError("JSON body must include 'image_base64'.")
                        encoded = img_b64.split(",", 1)[1] if "," in img_b64 else img_b64
                        img_bytes = base64.b64decode(encoded)
                        frame_index = req_json.get("frame_index")
                        conf = req_json.get("conf")
                        kp_conf = req_json.get("kp_conf")
                        track = req_json.get("track")
                    else:
                        img_bytes = raw_body
                        frame_index = int(qs["frame_index"][0]) if "frame_index" in qs else None
                        conf = float(qs["conf"][0]) if "conf" in qs else None
                        kp_conf = float(qs["kp_conf"][0]) if "kp_conf" in qs else None
                        track = (qs["track"][0] not in ("0", "false", "False")) if "track" in qs else None

                    result = parent.infer_image_bytes(
                        img_bytes,
                        frame_index=frame_index,
                        conf=conf,
                        kp_conf=kp_conf,
                        track=track,
                    )
                    self._send_json(HTTPStatus.OK, result)
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

        self._server = ThreadingHTTPServer((self.host, self.port), _Handler)
        self._server.daemon_threads = True
        if background:
            self._thread = threading.Thread(
                target=self._server.serve_forever,
                kwargs={"poll_interval": 0.2},
                name="PoseInferenceServer",
                daemon=True,
            )
            self._thread.start()
        else:
            try:
                self._server.serve_forever(poll_interval=0.2)
            except KeyboardInterrupt:
                pass
        return self.local_url

    def start_cloudflared_tunnel(self, timeout_sec: float = 25.0) -> str:
        """Expose the server over a free HTTPS trycloudflare.com URL (zero account required)."""
        if self._server is None:
            self.start(background=True)
        actual_port = self._server.server_address[1] if self._server else self.port
        proc, url = start_cloudflared_tunnel(actual_port, timeout_sec=timeout_sec)
        self._tunnel_proc = proc
        self.public_url = url
        return url

    def stop(self) -> None:
        if self._tunnel_proc is not None:
            try:
                self._tunnel_proc.terminate()
                self._tunnel_proc.wait(timeout=3)
            except Exception:
                try:
                    self._tunnel_proc.kill()
                except Exception:
                    pass
            self._tunnel_proc = None
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass
            self._server = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None


def _ensure_cloudflared_binary() -> str:
    """Locate `cloudflared` on PATH or download the official Linux amd64 binary for Colab."""
    existing = shutil.which("cloudflared")
    if existing:
        return existing

    if not sys.platform.startswith("linux"):
        raise RuntimeError(
            "`cloudflared` was not found on PATH. Install Cloudflare Tunnel (`cloudflared`) "
            "or run this inside Google Colab Linux where it auto-downloads."
        )

    target = Path.home() / ".local" / "bin" / "cloudflared"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.is_file():
        url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
        logger.info("Downloading cloudflared binary for Colab HTTPS tunnel...")
        tmp = target.with_suffix(".tmp")
        urllib.request.urlretrieve(url, tmp)
        tmp.chmod(tmp.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        tmp.replace(target)
    return str(target)


def start_cloudflared_tunnel(
    port: int,
    timeout_sec: float = 25.0,
) -> tuple[subprocess.Popen[str], str]:
    """Start a quick HTTPS Cloudflare Tunnel pointing to `http://127.0.0.1:<port>`."""
    binary = _ensure_cloudflared_binary()
    proc = subprocess.Popen(
        [binary, "tunnel", "--url", f"http://127.0.0.1:{int(port)}", "--no-autoupdate"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    deadline = time.perf_counter() + timeout_sec
    found_url: list[str] = []
    recent_lines: list[str] = []

    def _reader() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            recent_lines.append(line.strip())
            if len(recent_lines) > 30:
                recent_lines.pop(0)
            m = _TRYCLOUDFLARE_RE.search(line)
            if m and not found_url:
                found_url.append(m.group(0))

    t = threading.Thread(target=_reader, daemon=True)
    t.start()

    while time.perf_counter() < deadline:
        if found_url:
            return proc, found_url[0]
        if proc.poll() is not None:
            break
        time.sleep(0.15)

    proc.terminate()
    tail = "\n".join(recent_lines[-8:])
    raise RuntimeError(f"Timed out waiting for cloudflared tunnel URL. Output:\n{tail}")


def start_colab_pose_server(
    model: str = DEFAULT_MODEL_NAME,
    port: int = 8765,
    tunnel: str = "cloudflared",
    use_tensorrt: bool = False,
    conf_threshold: float = 0.30,
    kp_threshold: float = 0.30,
) -> PoseInferenceServer:
    """Convenience one-liner for a Colab notebook cell: starts JSON server + HTTPS tunnel."""
    server = PoseInferenceServer(
        model=model,
        host="0.0.0.0",
        port=port,
        use_tensorrt=use_tensorrt,
        conf_threshold=conf_threshold,
        kp_threshold=kp_threshold,
    )
    local = server.start(background=True)
    print(f"Direct JSON Pose Server running ({server.estimator.provider_label}) at {local}")
    if tunnel == "cloudflared":
        public = server.start_cloudflared_tunnel()
        print(f"\nPublic HTTPS Endpoint (zero Gradio): {public}")
        print(f"  - Open in browser for client-side webcam overlay : {public}")
        print(f"  - Connect local Python desktop client            :")
        print(f"      python client_live.py --url {public} --source 0 --show")
    return server
