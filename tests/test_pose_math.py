"""Unit tests for letterboxing, NMS, YOLO pose decoding, positions, tracking, and sources."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

from pose_colab.pose import (
    COCO_KEYPOINT_NAMES,
    BoundingBox,
    Keypoint,
    compute_person_position,
    letterbox_image,
    nms_boxes,
    parse_yolo_pose_output,
)
from pose_colab.sources import VideoSource, parse_source_spec
from pose_colab.tracker import PersonTracker


def test_letterbox_preserves_aspect_ratio_and_exact_dimensions() -> None:
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    padded, scale, pad_x, pad_y = letterbox_image(img, 640, 640)
    assert padded.shape == (640, 640, 3)
    assert abs(scale - 0.5) < 1e-6
    assert pad_x == 0.0
    assert pad_y == 140.0

    odd_img = np.zeros((721, 1281, 3), dtype=np.uint8)
    padded_odd, _, _, _ = letterbox_image(odd_img, 640, 640)
    assert padded_odd.shape == (640, 640, 3)


def test_nms_suppresses_duplicate_overlapping_boxes() -> None:
    boxes = np.array(
        [
            [10, 10, 100, 100],
            [12, 12, 98, 99],
            [300, 300, 400, 450],
        ],
        dtype=np.float32,
    )
    scores = np.array([0.92, 0.80, 0.85], dtype=np.float32)
    kept = nms_boxes(boxes, scores, iou_threshold=0.45)
    assert kept == [0, 2]


def test_parse_yolo_pose_output_unscales_letterbox_accurately() -> None:
    raw = np.zeros((1, 56, 10), dtype=np.float32)
    raw[0, 0:5, 0] = [320.0, 320.0, 100.0, 200.0, 0.91]
    raw[0, 5 + 15 * 3 : 5 + 16 * 3, 0] = [300.0, 410.0, 0.95]
    raw[0, 5 + 16 * 3 : 5 + 17 * 3, 0] = [340.0, 410.0, 0.90]
    raw[0, 0:5, 1] = [322.0, 319.0, 100.0, 200.0, 0.70]

    people = parse_yolo_pose_output(
        raw,
        orig_w=1280,
        orig_h=720,
        scale=0.5,
        pad_x=0.0,
        pad_y=140.0,
        conf_threshold=0.30,
        iou_threshold=0.45,
        kp_threshold=0.30,
    )
    assert len(people) == 1
    p = people[0]
    assert abs(p.bbox.x1 - 540.0) < 1e-3
    assert abs(p.bbox.y1 - 160.0) < 1e-3
    assert abs(p.bbox.x2 - 740.0) < 1e-3
    assert abs(p.bbox.y2 - 560.0) < 1e-3
    assert p.position.foot_source == "ankles"
    assert abs(p.position.foot_px[0] - 640.0) < 1e-3
    assert abs(p.position.foot_px[1] - 540.0) < 1e-3


def test_foot_position_fallback_when_ankles_not_visible() -> None:
    bbox = BoundingBox(100.0, 50.0, 200.0, 350.0)
    kps = [
        Keypoint(name=n, index=i, x=0.0, y=0.0, x_norm=0.0, y_norm=0.0, confidence=0.05, visible=False)
        for i, n in enumerate(COCO_KEYPOINT_NAMES)
    ]
    pos = compute_person_position(bbox, kps, img_w=640, img_h=480)
    assert pos.foot_source == "bbox_bottom"
    assert pos.foot_px == (150.0, 350.0)


def test_tracker_preserves_ids_across_frames_and_short_occlusions() -> None:
    def _make_person(x1: float, y1: float) -> object:
        raw = np.zeros((1, 56, 1), dtype=np.float32)
        raw[0, 0:5, 0] = [x1 + 50, y1 + 100, 100, 200, 0.9]
        return parse_yolo_pose_output(raw, 640, 640, 1.0, 0.0, 0.0)[0]

    tracker = PersonTracker(max_missed_frames=5)
    f1 = [_make_person(50, 100), _make_person(400, 100)]
    tracker.update(f1)
    assert [p.person_id for p in f1] == [1, 2]

    f2 = [_make_person(405, 102), _make_person(56, 98)]
    tracker.update(f2)
    assert [p.person_id for p in f2] == [1, 2]
    assert f2[0].bbox.x1 < 100
    assert f2[1].bbox.x1 > 350

    tracker.update([_make_person(410, 100)])
    f4 = [_make_person(60, 100), _make_person(412, 100)]
    tracker.update(f4)
    assert [p.person_id for p in f4] == [1, 2]


def test_parse_source_spec_and_colab_webcam_guard() -> None:
    assert parse_source_spec(0) == ("webcam", 0)
    assert parse_source_spec("1") == ("webcam", 1)
    assert parse_source_spec("rtsp://10.0.0.5:554/live") == ("stream", "rtsp://10.0.0.5:554/live")
    assert parse_source_spec("/content/drive/MyDrive/clip.mp4") == ("file", "/content/drive/MyDrive/clip.mp4")

    with patch("pose_colab.sources.is_colab", return_value=True):
        with pytest.raises(RuntimeError, match="Gradio"):
            VideoSource(0).open()
