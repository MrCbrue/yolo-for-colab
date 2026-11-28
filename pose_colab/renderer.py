"""Visualization renderer for skeletons, bounding boxes, positions, and HUD."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .pose import COCO_SKELETON_EDGES, FramePoseResult, PersonPose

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


@dataclass
class RenderOptions:
    """Controls which pose visual layers are drawn on output video frames."""

    show_skeleton: bool = True
    show_keypoints: bool = True
    show_boxes: bool = True
    show_labels: bool = True
    show_positions: bool = True
    show_hud: bool = True
    line_thickness: int = 2
    point_radius: int = 4


def _person_color(person_id: int) -> tuple[int, int, int]:
    return _PERSON_PALETTE[(max(1, person_id) - 1) % len(_PERSON_PALETTE)]


def _draw_person(canvas: np.ndarray, person: PersonPose, opts: RenderOptions) -> None:
    accent = _person_color(person.person_id)
    box = person.bbox
    x1, y1, x2, y2 = int(round(box.x1)), int(round(box.y1)), int(round(box.x2)), int(round(box.y2))

    if opts.show_boxes:
        cv2.rectangle(canvas, (x1, y1), (x2, y2), accent, max(1, opts.line_thickness), cv2.LINE_AA)

    if opts.show_skeleton:
        kps = person.keypoints
        for idx_a, idx_b, group in COCO_SKELETON_EDGES:
            kp_a = kps[idx_a]
            kp_b = kps[idx_b]
            if kp_a.visible and kp_b.visible:
                pt_a = (int(round(kp_a.x)), int(round(kp_a.y)))
                pt_b = (int(round(kp_b.x)), int(round(kp_b.y)))
                color = _LIMB_COLORS.get(group, accent)
                cv2.line(canvas, pt_a, pt_b, color, max(1, opts.line_thickness), cv2.LINE_AA)

    if opts.show_keypoints:
        for kp in person.keypoints:
            if kp.visible:
                pt = (int(round(kp.x)), int(round(kp.y)))
                cv2.circle(canvas, pt, opts.point_radius + 1, (20, 20, 20), -1, cv2.LINE_AA)
                cv2.circle(canvas, pt, opts.point_radius, (255, 255, 255), -1, cv2.LINE_AA)

    if opts.show_positions:
        fx, fy = int(round(person.position.foot_px[0])), int(round(person.position.foot_px[1]))
        cv2.circle(canvas, (fx, fy), 8, (18, 18, 18), 3, cv2.LINE_AA)
        cv2.circle(canvas, (fx, fy), 8, accent, 2, cv2.LINE_AA)
        cv2.drawMarker(canvas, (fx, fy), accent, cv2.MARKER_CROSS, 12, 2, cv2.LINE_AA)

    if opts.show_labels:
        fx_norm, fy_norm = person.position.foot_norm
        label = f"P{person.person_id} {person.confidence:.0%} ({fx_norm:.2f}, {fy_norm:.2f})"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.50
        thickness = 1
        (tw, th), baseline = cv2.getTextSize(label, font, scale, thickness)
        label_y = max(th + 8, y1 - 4)
        cv2.rectangle(
            canvas,
            (x1, label_y - th - 6),
            (x1 + tw + 10, label_y + baseline),
            accent,
            -1,
        )
        cv2.putText(
            canvas,
            label,
            (x1 + 5, label_y - 3),
            font,
            scale,
            (15, 15, 15),
            thickness,
            cv2.LINE_AA,
        )


def _draw_hud(
    canvas: np.ndarray,
    result: FramePoseResult,
    fps: float | None,
    provider_label: str | None,
) -> None:
    parts = [f"People: {len(result.people)}"]
    if fps is not None:
        parts.append(f"FPS: {fps:.1f}")
    parts.append(f"Infer: {result.inference_ms:.1f}ms")
    if provider_label:
        parts.append(provider_label)
    hud_text = "  |  ".join(parts)

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(hud_text, font, scale, thickness)
    pad_x, pad_y = 12, 8
    box_w = min(canvas.shape[1] - 16, tw + pad_x * 2)
    box_h = min(canvas.shape[0] - 16, th + baseline + pad_y * 2)
    if box_w <= 0 or box_h <= 0:
        return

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
        scale,
        (240, 245, 250),
        thickness,
        cv2.LINE_AA,
    )


def render_frame(
    frame_bgr: np.ndarray,
    result: FramePoseResult,
    options: RenderOptions | None = None,
    fps: float | None = None,
    provider_label: str | None = None,
    in_place: bool = False,
) -> np.ndarray:
    """Render detected poses, ground positions, and telemetry HUD onto a frame."""
    opts = options or RenderOptions()
    canvas = frame_bgr if in_place else frame_bgr.copy()

    for person in result.people:
        _draw_person(canvas, person, opts)

    if opts.show_hud:
        _draw_hud(canvas, result, fps=fps, provider_label=provider_label)

    return canvas
