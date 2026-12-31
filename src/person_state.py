from enum import StrEnum
from math import isfinite


class PersonState(StrEnum):
    OUTSIDE = "OUTSIDE"
    WAITING = "WAITING"
    IN_SERVICE = "IN_SERVICE"
    COMPLETED = "COMPLETED"
    ABANDONED = "ABANDONED"
    UNKNOWN = "UNKNOWN"


VALID_ZONES = {"outside", "entry", "waiting", "service", "exit"}

TRANSITIONS = {
    (PersonState.OUTSIDE, "waiting"): PersonState.WAITING,
    (PersonState.OUTSIDE, "service"): PersonState.IN_SERVICE,
    (PersonState.WAITING, "service"): PersonState.IN_SERVICE,
    (PersonState.WAITING, "exit"): PersonState.ABANDONED,
    (PersonState.IN_SERVICE, "exit"): PersonState.COMPLETED,
}

FINAL_STATES = {
    PersonState.COMPLETED,
    PersonState.ABANDONED,
    PersonState.UNKNOWN,
}


class PersonStateMachine:
    def __init__(
        self,
        confirm_seconds: float = 0.4,
        lost_after_seconds: float = 1.0,
    ) -> None:
        if not isfinite(confirm_seconds) or confirm_seconds < 0:
            raise ValueError("Le délai de confirmation doit être positif ou nul.")
        if not isfinite(lost_after_seconds) or lost_after_seconds <= 0:
            raise ValueError("Le délai de perte doit être strictement positif.")

        self.state = PersonState.OUTSIDE
        self.confirm_seconds = confirm_seconds
        self.lost_after_seconds = lost_after_seconds
        self.last_update: float | None = None
        self.last_seen: float | None = None
        self.candidate_zone: str | None = None
        self.candidate_since = 0.0

    def update(self, zone: str | None, timestamp: float) -> PersonState:
        if zone is not None and zone not in VALID_ZONES:
            raise ValueError(f"Zone inconnue : {zone}")
        if not isfinite(timestamp) or timestamp < 0:
            raise ValueError("Le timestamp doit être positif ou nul.")
        if self.last_update is not None and timestamp < self.last_update:
            raise ValueError("Les observations doivent être dans l'ordre vidéo.")
        self.last_update = timestamp

        if self.state in FINAL_STATES:
            return self.state

        if (
            self.last_seen is not None
            and timestamp - self.last_seen >= self.lost_after_seconds
        ):
            self.state = PersonState.UNKNOWN
            return self.state

        if zone is None:
            self.candidate_zone = None
            return self.state

        self.last_seen = timestamp

        if zone != self.candidate_zone:
            self.candidate_zone = zone
            self.candidate_since = timestamp

        if timestamp - self.candidate_since >= self.confirm_seconds:
            self.state = TRANSITIONS.get((self.state, zone), self.state)

        return self.state