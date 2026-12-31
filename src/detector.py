from numpy.typing import NDArray
from ultralytics import YOLO
from ultralytics.engine.results import Results


class PersonDetector:
    def __init__(self) -> None:
        self.model = YOLO("yolo11n.pt")

    def detect(self, frame: NDArray) -> Results:
        return self.model.predict(
            source=frame,
            classes=[0],
            conf=0.25,
            imgsz=640,
            device="cpu",
            verbose=False,
        )[0]

    def annotate(self, frame: NDArray) -> NDArray:
        return self.detect(frame).plot()
