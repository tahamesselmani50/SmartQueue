import json
from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from ultralytics.engine.results import Boxes

from src.alerts import AlertStatus, QueueAlerts
from src.person_state import PersonState
from src.queue_events import QueueEvents
from src.tracker import PersonTracker
from src.visualization import VideoAnalytics
from src.zone_manager import point_in_zone


def waiting_ids(
    positions: Iterable[tuple[int, tuple[float, float]]],
    polygon: list[list[int]],
) -> set[int]:
    return {
        track_id
        for track_id, point in positions
        if point_in_zone(point, polygon)
    }


class QueueCounter:
    def __init__(
        self,
        config_path: Path,
        source: Path,
        width: int,
        height: int,
        alerts_config: Path | None = None,
        enable_analytics: bool = False,
        tracker: str = "bytetrack",
    ) -> None:
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            video_name = config["video"]
            resolution = config["resolution"]
            polygon = config["zones"]["waiting"]
            contour = np.asarray(polygon, dtype=np.int32)
            seating = config.get("seating_filter")
            if seating is not None:
                seating_region = np.asarray(seating["head_region"], dtype=np.int32)
                max_seated_height = int(seating["max_box_height"])
                if (
                    seating_region.ndim != 2 or seating_region.shape[1] != 2
                    or len(seating_region) < 3 or cv2.contourArea(seating_region) == 0
                    or max_seated_height <= 0
                ):
                    raise ValueError("Filtre de la zone des tables invalide.")
        except (ValueError, KeyError, TypeError, OverflowError) as error:
            raise RuntimeError(
                f"Configuration de zones invalide : {config_path}"
            ) from error

        if video_name != source.name:
            raise RuntimeError(f"Ce fichier de zones est prévu pour {video_name}.")
        if resolution != {"width": width, "height": height}:
            raise RuntimeError("La résolution de la vidéo diffère de celle des zones.")
        if contour.ndim != 2 or contour.shape[1] != 2 or len(contour) < 3:
            raise RuntimeError("La zone d'attente doit contenir au moins trois sommets.")
        if cv2.contourArea(contour) == 0:
            raise RuntimeError("La zone d'attente doit former une surface.")

        self.waiting_polygon = contour.tolist()
        self.waiting_contour = contour
        self.seating_filter = (seating_region, max_seated_height) if seating is not None else None
        self.verified_links = config.get("verified_track_links", {}).get(tracker, {})
        self.linked_ids: dict[int, int] = {}
        self.tracker = PersonTracker(tracker)
        self.events = QueueEvents(config["zones"], config.get("provisional_zones"))
        self.alerts = QueueAlerts.from_json(alerts_config) if alerts_config else None
        self.last_alert: AlertStatus | None = None
        self.analytics = VideoAnalytics(width, height) if enable_analytics else None

    def apply_verified_track_links(self, boxes: Boxes, timestamp: float) -> None:
        track_ids = boxes.id
        if track_ids is None:
            return
        original_ids = track_ids.int().tolist()
        visible = set(original_ids)
        replacements = []
        for index, track_id in enumerate(original_ids):
            previous_id = self.linked_ids.get(track_id)
            if previous_id is None:
                link = self.verified_links.get(str(track_id))
                if link is None or abs(timestamp - link["resume_at_s"]) > 0.12:
                    continue
                previous_id = link["previous_id"]
                timer = self.events.timers.get(previous_id)
                if previous_id in visible or timer is None or timer.machine.state != PersonState.WAITING:
                    continue
                last_seen = timer.machine.last_seen
                if last_seen is None or not 0 < timestamp - last_seen < timer.machine.lost_after_seconds:
                    continue
                self.linked_ids[track_id] = previous_id
                self.events.verified_track_ids.add(previous_id)
            if previous_id not in visible:
                replacements.append((index, previous_id))
        if replacements:
            boxes.data = boxes.data.clone()
            for index, previous_id in replacements:
                boxes.id[index] = previous_id

    def annotate(
        self,
        frame: NDArray,
        timestamp: float | None = None,
        *,
        log_events: bool = True,
        estimated_wait_seconds: float | None = None,
    ) -> NDArray:
        result = self.tracker.track(frame)
        boxes = result.boxes
        if self.seating_filter is not None and boxes is not None:
            region, max_height = self.seating_filter
            visible = [
                index for index, (left, top, right, bottom) in enumerate(boxes.xyxy.tolist())
                if bottom - top > max_height
                or cv2.pointPolygonTest(region, ((left + right) / 2, top), False) < 0
            ]
            result = result[visible]
        if self.verified_links and timestamp is not None and log_events and result.boxes is not None:
            self.apply_verified_track_links(result.boxes, timestamp)
        annotated = self.tracker.annotate_result(result)
        boxes = result.boxes
        positions: list[tuple[int, tuple[float, float]]] = []

        if boxes is not None and boxes.id is not None:
            last_row, last_column = frame.shape[0] - 1, frame.shape[1] - 1
            for track_id, (left, _, right, bottom) in zip(
                boxes.id.int().tolist(), boxes.xyxy.tolist()
            ):
                center = min((left + right) / 2, last_column)
                positions.append((track_id, (center, min(bottom, last_row))))

        if timestamp is not None and log_events:
            self.events.update_frame(positions, timestamp)

        counted_ids = waiting_ids(positions, self.waiting_polygon)
        yellow = (0, 220, 255)
        cv2.polylines(
            annotated, [self.waiting_contour],
            True, yellow, 2, cv2.LINE_AA,
        )

        wait_labels: list[tuple[int, int, int, int]] = []
        for track_id, (x, y) in positions:
            if track_id not in counted_ids:
                continue
            cv2.circle(annotated, (round(x), round(y)), 5, yellow, -1)
            timer = self.events.timers.get(track_id)
            if timer is None or timer.machine.state != PersonState.WAITING:
                continue

            wait_label = f"#{track_id} | {timer.observed_seconds:.1f} s obs."
            (width, height), baseline = cv2.getTextSize(
                wait_label, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1
            )
            left = max(4, min(round(x - width / 2), annotated.shape[1] - width - 4))
            bottom = max(height + 4, min(round(y) - 11, annotated.shape[0] - 75))
            label_left = left - 4
            label_right = left + width + 4
            while bottom >= height + 4:
                top = bottom - height - 4
                lower_edge = bottom + baseline + 2
                if not any(
                    label_left <= right and label_right >= other_left
                    and top <= other_bottom and lower_edge >= other_top
                    for other_left, other_top, right, other_bottom in wait_labels
                ):
                    break
                bottom -= height + baseline + 8
            else:
                continue

            wait_labels.append((label_left, top, label_right, lower_edge))
            cv2.rectangle(
                annotated, (label_left, top), (label_right, lower_edge), (25, 25, 25), -1,
            )
            cv2.putText(
                annotated, wait_label, (left, bottom), cv2.FONT_HERSHEY_SIMPLEX,
                0.50, yellow, 1, cv2.LINE_AA,
            )

        label = f"En attente : {len(counted_ids)}"
        y = annotated.shape[0] - 16
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2
        )
        cv2.rectangle(
            annotated, (10, y - text_height - 8),
            (text_width + 26, y + baseline + 4), (25, 25, 25), -1,
        )
        cv2.putText(
            annotated, label, (18, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.75, yellow, 2, cv2.LINE_AA,
        )
        if self.alerts is not None and timestamp is not None:
            status = self.alerts.update(len(counted_ids), estimated_wait_seconds, timestamp)
            alert_text = f"{status.level.value} | {status.message}"
            origin = (18, y - 40)
            for color, thickness in (((25, 25, 25), 5), (yellow, 2)):
                cv2.putText(
                    annotated, alert_text, origin, cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, color, thickness, cv2.LINE_AA,
                )
            if status != self.last_alert:
                print(f"[{timestamp:.2f} s] {alert_text}", flush=True)
                self.last_alert = status
        if self.analytics is not None and timestamp is not None:
            waiting_positions = [
                point for track_id, point in positions if track_id in counted_ids
            ]
            congestion = self.last_alert.level.value if self.last_alert else None
            self.analytics.observe(
                frame, timestamp, waiting_positions, len(counted_ids), congestion
            )
        return annotated
