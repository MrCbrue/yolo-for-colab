"""Multi-person 2D pose estimation powered by YOLO-Pose ONNX + NVIDIA CUDA (Colab T4)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .cuda import SessionInfo, create_cuda_session
from .models import DEFAULT_MODEL_NAME, resolve_model_path

# Standard 17 COCO pose keypoints in exact YOLO-Pose output order.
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

# Anatomical skeleton edges as (start_idx, end_idx, body_group).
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

_LEFT_ANKLE_IDX = 15
_RIGHT_ANKLE_IDX = 16
_TORSO_INDICES = (5, 6, 11, 12)


@dataclass
class Keypoint:
    """Single detected anatomical joint in pixel and normalized [0, 1] space."""

    name: str
    index: int
    x: float
    y: float
    x_norm: float
    y_norm: float
    confidence: float
    visible: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "x": round(self.x, 2),
            "y": round(self.y, 2),
            "x_norm": round(self.x_norm, 5),
            "y_norm": round(self.y_norm, 5),
            "confidence": round(self.confidence, 4),
            "visible": self.visible,
        }


@dataclass
class BoundingBox:
    """Axis-aligned person bounding box in pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)

    @property
    def area(self) -> float:
        return self.width * self.height

    def to_dict(self, img_w: int, img_h: int) -> dict[str, Any]:
        w_denom = max(1.0, float(img_w))
        h_denom = max(1.0, float(img_h))
        return {
            "x1": round(self.x1, 2),
            "y1": round(self.y1, 2),
            "x2": round(self.x2, 2),
            "y2": round(self.y2, 2),
            "width": round(self.width, 2),
            "height": round(self.height, 2),
            "x1_norm": round(self.x1 / w_denom, 5),
            "y1_norm": round(self.y1 / h_denom, 5),
            "x2_norm": round(self.x2 / w_denom, 5),
            "y2_norm": round(self.y2 / h_denom, 5),
        }


@dataclass
class PersonPosition:
    """Derived 2D position anchors locating where a person is in the frame."""

    center_px: tuple[float, float]
    center_norm: tuple[float, float]
    foot_px: tuple[float, float]
    foot_norm: tuple[float, float]
    foot_source: str
    torso_px: tuple[float, float]
    torso_norm: tuple[float, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "center": {
                "x": round(self.center_px[0], 2),
                "y": round(self.center_px[1], 2),
                "x_norm": round(self.center_norm[0], 5),
                "y_norm": round(self.center_norm[1], 5),
            },
            "foot": {
                "x": round(self.foot_px[0], 2),
                "y": round(self.foot_px[1], 2),
                "x_norm": round(self.foot_norm[0], 5),
                "y_norm": round(self.foot_norm[1], 5),
                "source": self.foot_source,
            },
            "torso": {
                "x": round(self.torso_px[0], 2),
                "y": round(self.torso_px[1], 2),
                "x_norm": round(self.torso_norm[0], 5),
                "y_norm": round(self.torso_norm[1], 5),
            },
        }


@dataclass
class PersonPose:
    """Detected person with tracking ID, position anchors, and 17 COCO keypoints."""

    person_id: int
    confidence: float
    bbox: BoundingBox
    position: PersonPosition
    keypoints: list[Keypoint]

    def to_dict(self, img_w: int, img_h: int) -> dict[str, Any]:
        return {
            "id": self.person_id,
            "confidence": round(self.confidence, 4),
            "bbox": self.bbox.to_dict(img_w, img_h),
            "position": self.position.to_dict(),
            "keypoints": {kp.name: kp.to_dict() for kp in self.keypoints},
        }


@dataclass
class FramePoseResult:
    """All detected person poses for a single video frame."""

    frame_index: int
    timestamp_sec: float
    width: int
    height: int
    inference_ms: float
    people: list[PersonPose]

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "timestamp_sec": round(self.timestamp_sec, 4),
            "inference_ms": round(self.inference_ms, 2),
            "person_count": len(self.people),
            "people": [p.to_dict(self.width, self.height) for p in self.people],
        }


def letterbox_image(
    image_bgr: np.ndarray,
    target_w: int,
    target_h: int,
    pad_color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, float, float]:
    """Resize preserving aspect ratio and pad symmetrically to (target_h, target_w)."""
    orig_h, orig_w = image_bgr.shape[:2]
    scale = min(target_w / float(orig_w), target_h / float(orig_h))
    new_w = int(round(orig_w * scale))
    new_h = int(round(orig_h * scale))

    pad_w = target_w - new_w
    pad_h = target_h - new_h
    pad_left = pad_w / 2.0
    pad_top = pad_h / 2.0

    if (orig_w, orig_h) != (new_w, new_h):
        resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = image_bgr

    top = int(round(pad_top - 0.1))
    bottom = int(round(pad_top + 0.1))
    left = int(round(pad_left - 0.1))
    right = int(round(pad_left + 0.1))

    if new_h + top + bottom != target_h:
        bottom = target_h - new_h - top
    if new_w + left + right != target_w:
        right = target_w - new_w - left

    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=pad_color,
    )
    return padded, scale, float(left), float(top)


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two (N, 4) and (M, 4) xyxy box arrays."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    ax1, ay1, ax2, ay2 = np.split(boxes_a, 4, axis=1)
    bx1, by1, bx2, by2 = np.split(boxes_b, 4, axis=1)

    inter_x1 = np.maximum(ax1, bx1.T)
    inter_y1 = np.maximum(ay1, by1.T)
    inter_x2 = np.minimum(ax2, bx2.T)
    inter_y2 = np.minimum(ay2, by2.T)

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a + area_b.T - inter_area
    return np.where(union > 0.0, inter_area / np.maximum(union, 1e-6), 0.0)


def nms_boxes(boxes_xyxy: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Pure NumPy greedy Non-Maximum Suppression on xyxy boxes."""
    if len(boxes_xyxy) == 0:
        return []

    x1 = boxes_xyxy[:, 0]
    y1 = boxes_xyxy[:, 1]
    x2 = boxes_xyxy[:, 2]
    y2 = boxes_xyxy[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = np.argsort(scores)[::-1]

    keep: list[int] = []
    while order.size > 0:
        idx = int(order[0])
        keep.append(idx)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[idx], x1[rest])
        yy1 = np.maximum(y1[idx], y1[rest])
        xx2 = np.minimum(x2[idx], x2[rest])
        yy2 = np.minimum(y2[idx], y2[rest])

        inter_w = np.maximum(0.0, xx2 - xx1)
        inter_h = np.maximum(0.0, yy2 - yy1)
        inter = inter_w * inter_h
        union = areas[idx] + areas[rest] - inter
        iou = np.where(union > 0.0, inter / np.maximum(union, 1e-6), 0.0)
        order = rest[iou <= iou_threshold]
    return keep


def compute_person_position(
    bbox: BoundingBox,
    keypoints: list[Keypoint],
    img_w: int,
    img_h: int,
) -> PersonPosition:
    """Estimate center, ground/foot anchor, and torso anchor for a person."""
    w_denom = max(1.0, float(img_w))
    h_denom = max(1.0, float(img_h))

    cx, cy = bbox.center
    center_px = (cx, cy)
    center_norm = (cx / w_denom, cy / h_denom)

    left_ankle = keypoints[_LEFT_ANKLE_IDX]
    right_ankle = keypoints[_RIGHT_ANKLE_IDX]
    if left_ankle.visible and right_ankle.visible:
        fx = (left_ankle.x + right_ankle.x) * 0.5
        fy = (left_ankle.y + right_ankle.y) * 0.5
        foot_source = "ankles"
    elif left_ankle.visible:
        fx, fy = left_ankle.x, left_ankle.y
        foot_source = "left_ankle"
    elif right_ankle.visible:
        fx, fy = right_ankle.x, right_ankle.y
        foot_source = "right_ankle"
    else:
        fx, fy = cx, bbox.y2
        foot_source = "bbox_bottom"

    foot_px = (fx, fy)
    foot_norm = (fx / w_denom, fy / h_denom)

    torso_kps = [keypoints[i] for i in _TORSO_INDICES if keypoints[i].visible]
    if torso_kps:
        tx = sum(kp.x for kp in torso_kps) / len(torso_kps)
        ty = sum(kp.y for kp in torso_kps) / len(torso_kps)
    else:
        tx, ty = cx, cy

    torso_px = (tx, ty)
    torso_norm = (tx / w_denom, ty / h_denom)

    return PersonPosition(
        center_px=center_px,
        center_norm=center_norm,
        foot_px=foot_px,
        foot_norm=foot_norm,
        foot_source=foot_source,
        torso_px=torso_px,
        torso_norm=torso_norm,
    )


def parse_yolo_pose_output(
    raw_output: np.ndarray,
    orig_w: int,
    orig_h: int,
    scale: float,
    pad_x: float,
    pad_y: float,
    conf_threshold: float = 0.30,
    iou_threshold: float = 0.45,
    kp_threshold: float = 0.30,
    max_detections: int = 100,
) -> list[PersonPose]:
    """Decode raw YOLO11/YOLOv8 pose ONNX output into PersonPose objects."""
    preds = np.asarray(raw_output, dtype=np.float32)
    if preds.ndim == 3:
        preds = preds[0]
    if preds.ndim != 2:
        raise ValueError(f"Unexpected YOLO pose output shape: {raw_output.shape}")

    end2end_format = False
    if preds.shape[0] == 56 and preds.shape[1] != 56:
        preds = preds.T
    elif preds.shape[1] == 57:
        end2end_format = True
    elif preds.shape[0] == 57 and preds.shape[1] != 57:
        preds = preds.T
        end2end_format = True
    elif preds.shape[1] != 56:
        raise ValueError(
            f"Unsupported pose tensor shape {raw_output.shape}; expected 56 or 57 features per detection."
        )

    scores = preds[:, 4]
    mask = scores >= conf_threshold
    if not np.any(mask):
        return []

    filtered = preds[mask]
    scores = filtered[:, 4]

    if end2end_format:
        boxes = filtered[:, :4].copy()
        kp_raw = filtered[:, 6:57].reshape(-1, 17, 3)
        keep_indices = list(np.argsort(scores)[::-1][:max_detections])
    else:
        cx = filtered[:, 0]
        cy = filtered[:, 1]
        bw = filtered[:, 2]
        bh = filtered[:, 3]
        boxes = np.stack([cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5], axis=1)
        kp_raw = filtered[:, 5:56].reshape(-1, 17, 3)
        keep_indices = nms_boxes(boxes, scores, iou_threshold)[:max_detections]

    inv_scale = 1.0 / max(scale, 1e-6)
    w_denom = max(1.0, float(orig_w))
    h_denom = max(1.0, float(orig_h))

    people: list[PersonPose] = []
    for det_rank, idx in enumerate(keep_indices, start=1):
        bx1, by1, bx2, by2 = boxes[idx]
        x1 = float(np.clip((bx1 - pad_x) * inv_scale, 0.0, orig_w))
        y1 = float(np.clip((by1 - pad_y) * inv_scale, 0.0, orig_h))
        x2 = float(np.clip((bx2 - pad_x) * inv_scale, 0.0, orig_w))
        y2 = float(np.clip((by2 - pad_y) * inv_scale, 0.0, orig_h))
        if x2 <= x1 or y2 <= y1:
            continue

        bbox = BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)
        keypoints: list[Keypoint] = []
        raw_kps = kp_raw[idx]
        for kp_idx, kp_name in enumerate(COCO_KEYPOINT_NAMES):
            kx = float(np.clip((raw_kps[kp_idx, 0] - pad_x) * inv_scale, 0.0, orig_w))
            ky = float(np.clip((raw_kps[kp_idx, 1] - pad_y) * inv_scale, 0.0, orig_h))
            kconf = float(np.clip(raw_kps[kp_idx, 2], 0.0, 1.0))
            keypoints.append(
                Keypoint(
                    name=kp_name,
                    index=kp_idx,
                    x=kx,
                    y=ky,
                    x_norm=kx / w_denom,
                    y_norm=ky / h_denom,
                    confidence=kconf,
                    visible=kconf >= kp_threshold,
                )
            )

        position = compute_person_position(bbox, keypoints, orig_w, orig_h)
        people.append(
            PersonPose(
                person_id=det_rank,
                confidence=float(scores[idx]),
                bbox=bbox,
                position=position,
                keypoints=keypoints,
            )
        )

    return people


class PoseEstimator:
    """High-level multi-person pose estimator executing on CUDA/TensorRT via ONNX Runtime."""

    def __init__(
        self,
        model: str | Path = DEFAULT_MODEL_NAME,
        device_id: int | None = None,
        force_cpu: bool = False,
        use_tensorrt: bool = False,
        cudnn_algo_search: str = "HEURISTIC",
        conf_threshold: float = 0.30,
        iou_threshold: float = 0.45,
        kp_threshold: float = 0.30,
        cache_dir: Path | None = None,
        progress_cb: Any = None,
        warmup_runs: int = 5,
    ) -> None:
        self.model_spec = str(model)
        self.model_path = resolve_model_path(
            model,
            cache_dir=cache_dir,
            progress_cb=progress_cb,
        )
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.kp_threshold = float(kp_threshold)

        self.session, self.session_info = create_cuda_session(
            self.model_path,
            device_id=device_id,
            force_cpu=force_cpu,
            use_tensorrt=use_tensorrt,
            cudnn_algo_search=cudnn_algo_search,
        )

        input_meta = self.session.get_inputs()[0]
        self.input_name: str = input_meta.name
        self.output_names: list[str] = [o.name for o in self.session.get_outputs()]
        self.input_dtype = np.float16 if input_meta.type == "tensor(float16)" else np.float32

        shape = input_meta.shape
        h_dim = shape[2] if len(shape) >= 4 and isinstance(shape[2], int) and shape[2] > 0 else 640
        w_dim = shape[3] if len(shape) >= 4 and isinstance(shape[3], int) and shape[3] > 0 else 640
        self.input_height = int(h_dim)
        self.input_width = int(w_dim)

        if warmup_runs > 0:
            self.warmup(runs=warmup_runs)

    @property
    def info(self) -> SessionInfo:
        return self.session_info

    @property
    def provider_label(self) -> str:
        if self.session_info.using_tensorrt:
            return f"TensorRT FP16: {self.session_info.device_name}"
        if self.session_info.using_cuda:
            return f"CUDA: {self.session_info.device_name}"
        if self.session_info.using_gpu:
            return f"GPU: {self.session_info.device_name}"
        return "CPU"

    def warmup(self, runs: int = 5) -> float:
        """Run dummy passes to initialize cuDNN kernels / TRT engine and warm GPU clocks."""
        dummy = np.zeros((1, 3, self.input_height, self.input_width), dtype=self.input_dtype)
        t0 = time.perf_counter()
        for _ in range(max(1, runs)):
            self.session.run(self.output_names, {self.input_name: dummy})
        return (time.perf_counter() - t0) * 1000.0

    def preprocess(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        """Letterbox, convert BGR->RGB, normalize to [0, 1], and transpose to NCHW in C++."""
        padded, scale, pad_x, pad_y = letterbox_image(
            frame_bgr, self.input_width, self.input_height
        )
        tensor = cv2.dnn.blobFromImage(
            padded,
            scalefactor=1.0 / 255.0,
            swapRB=True,
            crop=False,
        )
        if self.input_dtype != np.float32:
            tensor = tensor.astype(self.input_dtype)
        return tensor, scale, pad_x, pad_y

    def estimate_preprocessed(
        self,
        tensor: np.ndarray,
        orig_w: int,
        orig_h: int,
        scale: float,
        pad_x: float,
        pad_y: float,
        frame_index: int = 0,
        timestamp_sec: float = 0.0,
    ) -> FramePoseResult:
        """Run GPU inference and post-processing on an already preprocessed tensor."""
        t0 = time.perf_counter()
        outputs = self.session.run(self.output_names, {self.input_name: tensor})
        inference_ms = (time.perf_counter() - t0) * 1000.0

        people = parse_yolo_pose_output(
            outputs[0],
            orig_w=orig_w,
            orig_h=orig_h,
            scale=scale,
            pad_x=pad_x,
            pad_y=pad_y,
            conf_threshold=self.conf_threshold,
            iou_threshold=self.iou_threshold,
            kp_threshold=self.kp_threshold,
        )

        return FramePoseResult(
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            width=orig_w,
            height=orig_h,
            inference_ms=inference_ms,
            people=people,
        )

    def estimate(
        self,
        frame_bgr: np.ndarray,
        frame_index: int = 0,
        timestamp_sec: float = 0.0,
    ) -> FramePoseResult:
        """Run pose estimation on a single BGR frame."""
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Empty video frame passed to PoseEstimator.estimate().")

        orig_h, orig_w = frame_bgr.shape[:2]
        tensor, scale, pad_x, pad_y = self.preprocess(frame_bgr)
        return self.estimate_preprocessed(
            tensor=tensor,
            orig_w=orig_w,
            orig_h=orig_h,
            scale=scale,
            pad_x=pad_x,
            pad_y=pad_y,
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
        )

    def metadata(self) -> dict[str, Any]:
        """Serializable metadata about the model and CUDA/GPU backend."""
        primary_ep = (
            self.session_info.active_providers[0]
            if self.session_info.active_providers
            else "CPUExecutionProvider"
        )
        return {
            "model_spec": self.model_spec,
            "model_file": self.model_path.name,
            "input_width": self.input_width,
            "input_height": self.input_height,
            "conf_threshold": self.conf_threshold,
            "iou_threshold": self.iou_threshold,
            "kp_threshold": self.kp_threshold,
            "execution_provider": primary_ep,
            "using_gpu": self.session_info.using_gpu,
            "using_cuda": self.session_info.using_cuda,
            "using_tensorrt": self.session_info.using_tensorrt,
            "device_id": self.session_info.device_id,
            "device_name": self.session_info.device_name,
            "onnxruntime_version": self.session_info.ort_version,
        }
