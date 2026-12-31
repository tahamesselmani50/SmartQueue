from dataclasses import dataclass

from src.person_state import PersonState, PersonStateMachine


@dataclass(frozen=True)
class WaitingObservation:
    started_at: float | None
    service_at: float | None

    @property
    def duration_seconds(self) -> float | None:
        if self.started_at is None or self.service_at is None:
            return None
        return self.service_at - self.started_at


class WaitingTime:
    def __init__(self) -> None:
        self.machine = PersonStateMachine()
        self.entry_seen = False
        self.waiting_seen = False
        self.previous_zone: str | None = None
        self.observed_seconds = 0.0
        self.service_onset_seen = False
        self.started_at: float | None = None
        self.service_at: float | None = None

    def update(self, zone: str | None, timestamp: float) -> PersonState:
        previous_state = self.machine.state
        previous_update = self.machine.last_update
        state = self.machine.update(zone, timestamp)

        if (
            zone == self.previous_zone == "waiting"
            and previous_update is not None
            and (
                state == PersonState.WAITING
                or (state == PersonState.OUTSIDE and not self.waiting_seen)
            )
        ):
            self.observed_seconds += timestamp - previous_update
        elif not self.waiting_seen and state == PersonState.OUTSIDE:
            self.observed_seconds = 0.0

        if previous_state == PersonState.OUTSIDE:
            if zone == "entry":
                self.entry_seen = True
            elif zone is None:
                self.entry_seen = False

        if zone == "service" and self.previous_zone != "service":
            self.service_onset_seen = self.previous_zone is not None

        if state == PersonState.WAITING and not self.waiting_seen:
            self.waiting_seen = True
            if self.entry_seen:
                self.started_at = self.machine.candidate_since

        if (
            previous_state == PersonState.WAITING
            and state == PersonState.IN_SERVICE
            and self.service_onset_seen
        ):
            self.service_at = self.machine.candidate_since

        self.previous_zone = zone
        return state

    def observation(self) -> WaitingObservation | None:
        if not self.waiting_seen:
            return None
        return WaitingObservation(self.started_at, self.service_at)
