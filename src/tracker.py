from collections import deque

import cv2
import numpy as np
from numpy.typing import NDArray
from ultralytics import YOLO
from ultralytics.engine.results import Results


class PersonTracker:
    def __init__(self, tracker: str = "bytetrack") -> None:
        self.tracker_config = {
            "bytetrack": "bytetrack.yaml",
            "botsort": "botsort.yaml",
        }[tracker]
        self.model = YOLO("yolo11n.pt")
        self.trails: dict[int, deque[tuple[int, int]]] = {}

    def track(self, frame: NDArray) -> Results:
        return self.model.track(
            source=frame,
            tracker=self.tracker_config,
            persist=True,
            classes=[0],
            conf=0.10,
            imgsz=640,
            device="cpu",
            verbose=False,
        )[0]

    def annotate(self, frame: NDArray) -> NDArray:
        return self.annotate_result(self.track(frame))

    def annotate_result(self, result: Results) -> NDArray:
        annotated = result.plot(conf=False, color_mode="instance")

        boxes = result.boxes
        current_trails: dict[int, deque[tuple[int, int]]] = {}

        if boxes is not None and boxes.id is not None:
            track_ids = boxes.id.int().tolist()
            coordinates = boxes.xyxy.tolist()

            for track_id, (left, _, right, bottom) in zip(track_ids, coordinates):
                point = (round((left + right) / 2), round(bottom))
                trail = self.trails.get(track_id)
                if trail is None:
                    trail = deque(maxlen=25)

                trail.append(point)
                current_trails[track_id] = trail

                if len(trail) >= 2:
                    cv2.polylines(
                        annotated,
                        [np.asarray(trail, dtype=np.int32)],
                        isClosed=False,
                        color=(0, 220, 255),
                        thickness=2,
                        lineType=cv2.LINE_AA,
                    )

        self.trails = current_trails
        return annotated
