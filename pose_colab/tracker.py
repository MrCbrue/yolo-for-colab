"""Lightweight multi-person tracker for stable person IDs across frames."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .pose import BoundingBox, PersonPose, compute_iou_matrix


@dataclass
class _Track:
    track_id: int
    bbox: BoundingBox
    center_norm: tuple[float, float]
    missed_frames: int = 0


class PersonTracker:
    """Associates detected people across consecutive frames via IoU + proximity."""

    def __init__(
        self,
        iou_threshold: float = 0.25,
        max_center_dist_norm: float = 0.18,
        max_missed_frames: int = 15,
    ) -> None:
        self.iou_threshold = float(iou_threshold)
        self.max_center_dist_norm = float(max_center_dist_norm)
        self.max_missed_frames = int(max_missed_frames)
        self._next_id = 1
        self._tracks: list[_Track] = []

    def reset(self) -> None:
        self._next_id = 1
        self._tracks.clear()

    def update(self, people: list[PersonPose]) -> list[PersonPose]:
        """Assign persistent `person_id` values in-place and return sorted list."""
        if not people:
            for track in self._tracks:
                track.missed_frames += 1
            self._tracks = [t for t in self._tracks if t.missed_frames <= self.max_missed_frames]
            return people

        if not self._tracks:
            for person in people:
                tid = self._next_id
                self._next_id += 1
                person.person_id = tid
                self._tracks.append(
                    _Track(
                        track_id=tid,
                        bbox=person.bbox,
                        center_norm=person.position.torso_norm,
                    )
                )
            return people

        track_boxes = np.array(
            [[t.bbox.x1, t.bbox.y1, t.bbox.x2, t.bbox.y2] for t in self._tracks],
            dtype=np.float32,
        )
        det_boxes = np.array(
            [[p.bbox.x1, p.bbox.y1, p.bbox.x2, p.bbox.y2] for p in people],
            dtype=np.float32,
        )
        iou_mat = compute_iou_matrix(track_boxes, det_boxes)

        candidates: list[tuple[float, int, int]] = []
        for ti, track in enumerate(self._tracks):
            tx, ty = track.center_norm
            for di, person in enumerate(people):
                iou = float(iou_mat[ti, di])
                dx = person.position.torso_norm[0] - tx
                dy = person.position.torso_norm[1] - ty
                dist = math.hypot(dx, dy)
                if iou >= self.iou_threshold or dist <= self.max_center_dist_norm:
                    prox_score = max(0.0, 1.0 - dist / max(self.max_center_dist_norm, 1e-6))
                    score = iou * 0.7 + prox_score * 0.3
                    candidates.append((score, ti, di))

        candidates.sort(key=lambda item: item[0], reverse=True)

        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        for _score, ti, di in candidates:
            if ti in matched_tracks or di in matched_dets:
                continue
            matched_tracks.add(ti)
            matched_dets.add(di)
            track = self._tracks[ti]
            person = people[di]
            person.person_id = track.track_id
            track.bbox = person.bbox
            track.center_norm = person.position.torso_norm
            track.missed_frames = 0

        for ti, track in enumerate(self._tracks):
            if ti not in matched_tracks:
                track.missed_frames += 1

        for di, person in enumerate(people):
            if di not in matched_dets:
                tid = self._next_id
                self._next_id += 1
                person.person_id = tid
                self._tracks.append(
                    _Track(
                        track_id=tid,
                        bbox=person.bbox,
                        center_norm=person.position.torso_norm,
                    )
                )

        self._tracks = [t for t in self._tracks if t.missed_frames <= self.max_missed_frames]
        people.sort(key=lambda p: p.person_id)
        return people
