from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from math import cos, isfinite, pi, sin
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from src.tracker import PersonTracker


TrackSample = tuple[float, float, float, float]


@dataclass(frozen=True)
class WaitingZoneSuggestion:
    polygon: list[list[int]]
    supporting_tracks: int


@dataclass(frozen=True)
class _Lane:
    forward: NDArray
    sideways: NDArray
    centers: NDArray
    scale: float
    score: tuple[int, float, float]


def _waiting_movements(
    tracks: Iterable[list[TrackSample]], width: int, height: int
) -> tuple[NDArray, NDArray]:
    movements = []
    ids = []

    for track_id, samples in enumerate(tracks):
        if len(samples) < 12:
            continue
        track = np.asarray(samples, dtype=np.float64)
        # Avoid interpreting a detection after an occlusion as a continuous move.
        breaks = np.flatnonzero(np.diff(track[:, 0]) > 0.45) + 1
        for episode in np.split(track, breaks):
            for index in range(4, len(episode) - 6):
                before = episode[index - 4:index + 1]
                center = np.median(before[:, 1:3], axis=0)
                scale = float(np.median(before[:, 3]))
                x, y = center
                if scale <= 0 or not width * 0.015 <= x < width * 0.985 or y >= height * 0.97:
                    continue
                if np.linalg.norm(before[:, 1:3] - center, axis=1).max() > max(4, 0.105 * scale):
                    continue

                after = episode[index + 1:index + 13]
                movement = np.median(after[-3:, 1:3], axis=0) - center
                distance = float(np.linalg.norm(movement))
                if 0.25 * scale <= distance <= 1.5 * scale:
                    movements.append((x, y, scale, *(movement / distance)))
                    ids.append(track_id)

    return np.asarray(movements, dtype=np.float64), np.asarray(ids, dtype=np.int64)


def suggest_waiting_polygon(
    tracks: Iterable[list[TrackSample]], width: int, height: int
) -> WaitingZoneSuggestion | None:
    """Look for several distinct tracks that pause and advance along one corridor."""
    movements, ids = _waiting_movements(tracks, width, height)
    if len(np.unique(ids)) < 3:
        return None

    lanes: list[_Lane] = []
    points = movements[:, :2]

    for angle in np.linspace(0, 2 * pi, 32, endpoint=False):
        forward = np.array([cos(angle), sin(angle)])
        sideways = np.array([-forward[1], forward[0]])
        alignment = movements[:, 3:5] @ forward
        aligned = alignment >= 0.81
        if len(np.unique(ids[aligned])) < 3:
            continue

        cross = points @ sideways
        half_width = float(np.median(movements[aligned, 2])) * 0.32
        best = None
        best_score = (0, 0.0, 0.0)
        for center in np.unique(cross[aligned]):
            in_lane = aligned & (np.abs(cross - center) <= half_width)
            matched = np.unique(ids[in_lane])
            if len(matched) < max(3, best_score[0]):
                continue

            # Each track contributes one point, so long stationary tracks do not dominate.
            centers = np.asarray([
                np.median(points[in_lane & (ids == track_id)], axis=0) for track_id in matched
            ])
            scale = float(np.median([
                np.median(movements[in_lane & (ids == track_id), 2]) for track_id in matched
            ]))
            span = float(np.ptp(centers @ forward))
            if span < 0.70 * scale:
                continue

            score = (len(matched), span, float(np.mean(alignment[in_lane])))
            if score > best_score:
                best_score = score
                best = _Lane(forward, sideways, centers, scale, score)

        if best is not None:
            lanes.append(best)

    if not lanes:
        return None

    lane = max(lanes, key=lambda option: option.score)
    center = np.median(lane.centers, axis=0)
    for other in lanes:
        if other.score[0] < lane.score[0] - 1:
            continue
        shift = np.median(other.centers, axis=0) - center
        separation = max(abs(shift @ lane.sideways), abs(shift @ other.sideways))
        if separation > 0.45 * max(lane.scale, other.scale):
            # Two different corridors are supported almost equally well.
            return None

    forward, sideways, centers, scale = lane.forward, lane.sideways, lane.centers, lane.scale
    along = centers @ forward
    across = centers @ sideways

    rear = along.min() - 0.28 * scale
    # Leave space before the most advanced pause, which may be at the counter.
    front = along.max() - 0.20 * scale
    waiting_points = along <= front
    if waiting_points.sum() < 2:
        return None

    positions = along[waiting_points]
    offsets = across[waiting_points]
    midpoint = float(np.mean(positions))
    slope = 0.0
    if np.ptp(positions) > 0.10 * scale:
        slope = float(np.clip(np.polyfit(positions - midpoint, offsets, 1)[0], -0.30, 0.30))
    middle = float(np.median(offsets - slope * (positions - midpoint)))
    spread = np.abs(offsets - (middle + slope * (positions - midpoint)))
    margin = max(0.18 * scale, float(np.quantile(spread, 0.9)) + 0.08 * scale)

    outline = np.asarray([
        a * forward + (middle + slope * (a - midpoint) + side * margin) * sideways
        for a, side in ((rear, -1), (front, -1), (front, 1), (rear, 1))
    ], dtype=np.float32)
    bounds = np.asarray(
        [(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)],
        dtype=np.float32,
    )
    area, clipped = cv2.intersectConvexConvex(outline, bounds)
    if area <= 0 or clipped is None:
        return None

    polygon = np.rint(clipped.reshape(-1, 2)).astype(np.int32)
    if cv2.contourArea(polygon) <= 0:
        return None
    return WaitingZoneSuggestion(polygon.tolist(), lane.score[0])


def suggest_waiting_zone(
    source: Path, progress: Callable[[int, int], None] | None = None
) -> WaitingZoneSuggestion | None:
    capture = cv2.VideoCapture(str(source))
    tracks: dict[int, list[TrackSample]] = defaultdict(list)

    try:
        if not capture.isOpened():
            raise RuntimeError(f"Impossible d'ouvrir la vidéo : {source.name}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not isfinite(fps) or fps <= 0:
            raise RuntimeError("Cadence vidéo indisponible pour la proposition de zone.")

        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        limit = min(frame_count, round(60 * fps)) if frame_count > 0 else round(60 * fps)
        sample_interval = max(1, round(fps / 5))
        tracker = PersonTracker()
        width = height = processed = 0
        last_time = -1.0

        for index in range(limit):
            ok, frame = capture.read()
            if not ok:
                break
            height, width = frame.shape[:2]
            boxes = tracker.track(frame).boxes
            timestamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not isfinite(timestamp) or timestamp < 0 or timestamp <= last_time:
                timestamp = max(index / fps, last_time + 1 / fps)
            last_time = timestamp

            if index % sample_interval == 0 and boxes is not None and boxes.id is not None:
                for track_id, (left, top, right, bottom) in zip(
                    boxes.id.int().tolist(), boxes.xyxy.tolist()
                ):
                    tracks[track_id].append((timestamp, (left + right) / 2, bottom, bottom - top))

            processed += 1
            if progress is not None and (processed == 1 or processed % 25 == 0 or processed == limit):
                progress(processed, limit)
    finally:
        capture.release()

    if not processed:
        raise RuntimeError("La vidéo ne contient aucune image lisible.")
    return suggest_waiting_polygon(tracks.values(), width, height)
