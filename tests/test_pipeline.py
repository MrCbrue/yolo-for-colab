"""End-to-end tests for Pose-Colab inference, video/JSON/JSONL export, MJPEG, and web handler."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from pose_colab.outputs import MjpegStreamServer
from pose_colab.pipeline import PipelineConfig, PosePipeline
from pose_colab.pose import PoseEstimator
from pose_colab.web_ui import _EstimatorCache


def _create_sample_video(path: Path, num_frames: int = 6, width: int = 640, height: int = 480) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 15.0, (width, height))
    assert writer.isOpened()
    for i in range(num_frames):
        frame = np.full((height, width, 3), 35, dtype=np.uint8)
        cx = 160 + i * 30
        cv2.circle(frame, (cx, 180), 30, (200, 180, 160), -1)
        cv2.rectangle(frame, (cx - 25, 210), (cx + 25, 360), (90, 150, 220), -1)
        writer.write(frame)
    writer.release()


def test_pose_estimator_runs_and_reports_metadata() -> None:
    estimator = PoseEstimator(model="yolo11n-pose", warmup_runs=1)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    result = estimator.estimate(frame, frame_index=0, timestamp_sec=0.0)
    assert result.width == 640
    assert result.height == 480
    assert result.inference_ms > 0.0
    meta = estimator.metadata()
    assert "execution_provider" in meta
    assert "using_cuda" in meta
    assert "using_tensorrt" in meta


def test_pipeline_video_file_to_video_json_and_jsonl(tmp_path: Path) -> None:
    in_video = tmp_path / "sample_in.mp4"
    out_video = tmp_path / "sample_out.mp4"
    out_json = tmp_path / "poses.json"
    out_jsonl = tmp_path / "poses.jsonl"
    _create_sample_video(in_video, num_frames=6)

    cfg = PipelineConfig(
        source=str(in_video),
        model="yolo11n-pose",
        output_video=out_video,
        output_json=out_json,
        output_jsonl=out_jsonl,
        show_live_window=False,
    )
    stats = PosePipeline(cfg).run()
    assert stats.frames_processed == 6

    assert out_video.is_file() and out_video.stat().st_size > 0
    cap = cv2.VideoCapture(str(out_video))
    try:
        assert cap.isOpened()
        read_count = 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            assert img.shape == (480, 640, 3)
            read_count += 1
        assert read_count == 6
    finally:
        cap.release()

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "1.0"
    assert len(payload["keypoint_names"]) == 17
    assert payload["summary"]["total_frames"] == 6
    assert len(payload["frames"]) == 6

    lines = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 7
    assert lines[0]["type"] == "header"
    assert all(item["type"] == "frame" for item in lines[1:])


def test_mjpeg_live_stream_server() -> None:
    estimator = PoseEstimator(model="yolo11n-pose", warmup_runs=1)
    frame = np.full((360, 640, 3), 80, dtype=np.uint8)
    result = estimator.estimate(frame, frame_index=0, timestamp_sec=0.0)

    server = MjpegStreamServer(host="127.0.0.1", port=0)
    url = server.start()
    try:
        server.update(frame, result, status={"device_name": estimator.info.device_name, "fps": 60.0})

        with urllib.request.urlopen(f"{url}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
            assert "Pose-Colab Live Stream" in html

        with urllib.request.urlopen(f"{url}/latest.json", timeout=5) as resp:
            latest = json.loads(resp.read().decode("utf-8"))
            assert latest["frame_index"] == 0
            assert "people" in latest

        with urllib.request.urlopen(f"{url}/video", timeout=5) as resp:
            ctype = resp.headers.get("Content-Type", "")
            assert "multipart/x-mixed-replace" in ctype
            chunk = resp.read(2048)
            assert b"--frame" in chunk
            assert b"\xff\xd8" in chunk
    finally:
        server.close()


def test_gradio_webcam_frame_processor_and_jsonl_export(tmp_path: Path, monkeypatch: object) -> None:
    monkeypatch.chdir(tmp_path)  # type: ignore[attr-defined]
    cache = _EstimatorCache()
    rgb_frame = np.full((480, 640, 3), 120, dtype=np.uint8)
    out_img, payload, status = cache.process_webcam_rgb(
        rgb_frame,
        model="yolo11n-pose",
        use_tensorrt=False,
        force_cpu=True,
        conf=0.30,
        kp_conf=0.30,
        track_ids=True,
        show_skeleton=True,
        show_boxes=True,
        show_positions=True,
        show_labels=True,
        show_hud=True,
        record_jsonl=True,
    )
    assert out_img is not None and out_img.shape == (480, 640, 3)
    assert payload["frame_index"] == 0
    assert "Infer:" in status

    jsonl_path, msg = cache.export_webcam_jsonl()
    assert jsonl_path is not None and Path(jsonl_path).is_file()
    assert "Saved 1 live frames" in msg
