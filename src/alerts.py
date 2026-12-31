import json
from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from pathlib import Path


class Congestion(StrEnum):
    LOW = "FAIBLE"
    MODERATE = "MODEREE"
    HIGH = "ELEVEE"


@dataclass(frozen=True)
class AlertThresholds:
    moderate_people: int
    high_people: int
    moderate_wait_seconds: float
    high_wait_seconds: float
    recommend_after_seconds: float

    def __post_init__(self) -> None:
        if not (
            type(self.moderate_people) is int
            and type(self.high_people) is int
            and 0 < self.moderate_people < self.high_people
        ):
            raise ValueError("Les seuils d'effectif doivent être des entiers positifs et croissants.")

        durations = (
            self.moderate_wait_seconds,
            self.high_wait_seconds,
            self.recommend_after_seconds,
        )
        if not all(isfinite(value) and value > 0 for value in durations):
            raise ValueError("Les seuils de temps doivent être positifs et finis.")
        if self.moderate_wait_seconds >= self.high_wait_seconds:
            raise ValueError("Les seuils d'attente doivent être croissants.")


@dataclass(frozen=True)
class AlertStatus:
    level: Congestion
    recommend_opening: bool

    @property
    def message(self) -> str:
        if self.recommend_opening:
            return "Ouvrir un guichet si disponible"
        return {
            Congestion.LOW: "File fluide",
            Congestion.MODERATE: "Surveiller la file",
            Congestion.HIGH: "Congestion elevee",
        }[self.level]


class QueueAlerts:
    def __init__(self, thresholds: AlertThresholds) -> None:
        self.thresholds = thresholds
        self.high_count_since: float | None = None
        self.high_wait_since: float | None = None
        self.last_timestamp: float | None = None

    @classmethod
    def from_json(cls, path: Path) -> "QueueAlerts":
        try:
            config = json.loads(path.read_text(encoding="utf-8-sig"))
            return cls(AlertThresholds(**config))
        except (OSError, TypeError, ValueError) as error:
            raise RuntimeError(f"Configuration d'alertes invalide : {path}") from error

    @staticmethod
    def update_since(
        since: float | None,
        threshold_reached: bool,
        timestamp: float,
    ) -> float | None:
        if not threshold_reached:
            return None
        return timestamp if since is None else since

    def update(
        self,
        waiting_count: int,
        estimated_wait_seconds: float | None,
        timestamp: float,
    ) -> AlertStatus:
        if (
            waiting_count < 0 or not isfinite(timestamp) or timestamp < 0
            or (self.last_timestamp is not None and timestamp < self.last_timestamp)
        ):
            raise ValueError("Effectif ou timestamp invalide.")
        if estimated_wait_seconds is not None and (
            not isfinite(estimated_wait_seconds) or estimated_wait_seconds < 0
        ):
            raise ValueError("L'estimation d'attente doit être positive ou nulle.")

        self.last_timestamp = timestamp
        limits = self.thresholds
        high_count = waiting_count >= limits.high_people
        high_wait = (
            estimated_wait_seconds is not None
            and estimated_wait_seconds >= limits.high_wait_seconds
        )
        moderate = waiting_count >= limits.moderate_people or (
            estimated_wait_seconds is not None
            and estimated_wait_seconds >= limits.moderate_wait_seconds
        )

        if high_count or high_wait:
            level = Congestion.HIGH
        elif moderate:
            level = Congestion.MODERATE
        else:
            level = Congestion.LOW

        self.high_count_since = self.update_since(
            self.high_count_since, high_count, timestamp
        )
        self.high_wait_since = self.update_since(
            self.high_wait_since, high_wait, timestamp
        )
        recommend = any(
            since is not None and timestamp - since >= limits.recommend_after_seconds
            for since in (self.high_count_since, self.high_wait_since)
        )
        return AlertStatus(level, recommend)
