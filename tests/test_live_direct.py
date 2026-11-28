"""Tests for direct notebook webcam callback, JSON-only HTTP server, and local live client."""

from __future__ import annotations

import base64
import json
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from pose_colab.live_client import _KeepAlivePoseClient, draw_json_pose_overlay, run_live_webcam_client
from pose_colab.live_notebook import DirectNotebookWebcamSession
from pose_colab.live_server import PoseInferenceServer, build_client_overlay_html


def _encode_sample_jpeg(width: int = 640, height: int = 360) -> bytes:
    img = np.full((height, width, 3), 90, dtype=np.uint8)
    cv2.circle(img, (width // 2, height // 2), 40, (200, 180, 140), -1)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    assert ok
    return buf.tobytes()


def test_direct_notebook_webcam_session_returns_json_points_only() -> None:
    session = DirectNotebookWebcamSession(model="yolo11n-pose", force_cpu=True, warmup_runs=1)
    jpeg = _encode_sample_jpeg()
    data_url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")

    res = session.infer_data_url(data_url, frame_index=7)
    assert res["frame_index"] == 7
    assert "people" in res
    assert "inference_ms" in res
    assert "server" in res and "provider_label" in res["server"]
    # Confirm no image payload is sent back (JSON coordinates only).
    assert "image" not in res and "frame" not in res
    assert session.reset_tracker() == {"ok": True}


def test_client_overlay_html_modes() -> None:
    colab_html = build_client_overlay_html(mode="colab")
    assert "google.colab.kernel.invokeFunction" in colab_html
    assert "pose_colab.infer_frame" in colab_html

    http_html = build_client_overlay_html(mode="http")
    assert "/infer?frame_index=" in http_html


def test_pose_inference_server_http_keepalive_and_live_client_end_to_end(tmp_path: Path) -> None:
    server = PoseInferenceServer(
        model="yolo11n-pose",
        host="127.0.0.1",
        port=0,
        force_cpu=True,
        warmup_runs=1,
    )
    url = server.start(background=True)
    try:
        # 1. Verify standalone HTML browser client at GET /
        with urllib.request.urlopen(f"{url}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
            assert "Pose-Colab Direct Live Client" in html

        # 2. Verify HTTP/1.1 keep-alive client health, binary JPEG /infer, and /reset
        client = _KeepAlivePoseClient(url)
        try:
            health = client.health()
            assert health["ok"] is True
            assert len(health["keypoint_names"]) == 17

            jpeg = _encode_sample_jpeg()
            r1 = client.infer_jpeg(jpeg, frame_index=0)
            r2 = client.infer_jpeg(jpeg, frame_index=1, conf=0.35, kp_conf=0.30)
            assert r1["frame_index"] == 0
            assert r2["frame_index"] == 1
            assert client.reset_tracker()["tracker_reset"] is True
        finally:
            client.close()

        # 3. Verify JSON base64 POST /infer compatibility
        jpeg = _encode_sample_jpeg()
        body = json.dumps(
            {
                "image_base64": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii"),
                "frame_index": 9,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{url}/infer",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            r3 = json.loads(resp.read().decode("utf-8"))
            assert r3["frame_index"] == 9

        # 4. End-to-end local client app against live server using a 1080p clip as webcam stand-in
        in_clip = tmp_path / "webcam_sim.mp4"
        out_vid = tmp_path / "client_overlay.mp4"
        out_jsonl = tmp_path / "client_poses.jsonl"
        vw = cv2.VideoWriter(str(in_clip), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (1280, 720))
        for _ in range(8):
            vw.write(np.full((720, 1280, 3), 60, dtype=np.uint8))
        vw.release()

        summary = run_live_webcam_client(
            server_url=url,
            source=str(in_clip),
            upload_width=640,
            jpeg_quality=65,
            show=False,
            output_video=out_vid,
            output_jsonl=out_jsonl,
            max_frames=8,
        )
        assert summary["frames_shown"] == 8
        assert summary["pose_responses"] >= 1
        assert out_vid.is_file() and out_vid.stat().st_size > 0
        assert out_jsonl.is_file() and len(out_jsonl.read_text(encoding="utf-8").splitlines()) >= 2
    finally:
        server.stop()


def test_draw_json_pose_overlay_scales_normalized_points_onto_hd_frame() -> None:
    hd_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    fake_pose = {
        "people": [
            {
                "id": 1,
                "confidence": 0.92,
                "bbox": {"x1_norm": 0.25, "y1_norm": 0.2, "x2_norm": 0.5, "y2_norm": 0.9},
                "position": {"foot": {"x_norm": 0.375, "y_norm": 0.88}},
                "keypoints": {
                    "left_shoulder": {"x_norm": 0.32, "y_norm": 0.35, "visible": True},
                    "right_shoulder": {"x_norm": 0.43, "y_norm": 0.35, "visible": True},
                },
            }
        ]
    }
    drawn = draw_json_pose_overlay(hd_frame, fake_pose, hud_text="Test HUD")
    assert drawn.shape == (1080, 1920, 3)
    # Pixels must have been rendered onto the black canvas.
    assert int(drawn.sum()) > 0
