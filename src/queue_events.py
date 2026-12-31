import csv
from pathlib import Path
from uuid import uuid4

from src.person_state import PersonState
from src.waiting_time import WaitingTime
from src.zone_manager import point_in_zone


class QueueEvents:
    def __init__(
        self,
        zones: dict[str, list[list[int]]],
        provisional_zones: list[str] | None = None,
    ) -> None:
        provisional = set(provisional_zones or [])
        self.zones = {
            name: polygon for name, polygon in zones.items()
            if name not in provisional
        }
        self.timers: dict[int, WaitingTime] = {}
        self.verified_track_ids: set[int] = set()
        self.interrupted_waiting: set[int] = set()
        self.rows: list[tuple[float, int, str, float | None]] = []

    def zone_at(self, point: tuple[float, float]) -> str:
        for name in ("exit", "service", "waiting", "entry"):
            polygon = self.zones.get(name)
            if polygon is not None and point_in_zone(point, polygon):
                return name
        return "outside"

    def update_frame(
        self,
        positions: list[tuple[int, tuple[float, float]]],
        timestamp: float,
    ) -> None:
        visible = {track_id: self.zone_at(point) for track_id, point in positions}
        for track_id in sorted(self.timers.keys() | visible.keys()):
            self.observe(track_id, visible.get(track_id), timestamp)

    def observe(self, track_id: int, zone: str | None, timestamp: float) -> None:
        if track_id not in self.timers:
            self.timers[track_id] = WaitingTime()
        timer = self.timers[track_id]
        previous = timer.machine.state

        if previous == PersonState.WAITING:
            if zone is None:
                self.interrupted_waiting.add(track_id)
            elif zone == "waiting":
                self.interrupted_waiting.discard(track_id)
            elif zone == "exit" and track_id in self.interrupted_waiting:
                # Le trajet entre l'attente et la sortie a été interrompu.
                zone = "outside"

        current = timer.update(zone, timestamp)
        if current == previous:
            return

        transition_at = timer.machine.candidate_since
        if current == PersonState.WAITING and timer.started_at is not None:
            self.rows.append((timer.started_at, track_id, "ENTREE", None))
        elif current == PersonState.IN_SERVICE:
            observation = timer.observation()
            wait = observation.duration_seconds if observation is not None else None
            self.rows.append((transition_at, track_id, "DEBUT_SERVICE", wait))
        elif current in {PersonState.COMPLETED, PersonState.ABANDONED}:
            self.rows.append((transition_at, track_id, "SORTIE", None))
            event = (
                "SERVICE_TERMINE"
                if current == PersonState.COMPLETED
                else "ABANDON_CONFIRME"
            )
            self.rows.append((transition_at, track_id, event, None))
        elif current == PersonState.UNKNOWN and previous in {
            PersonState.WAITING, PersonState.IN_SERVICE
        }:
            self.rows.append((timestamp, track_id, "SUIVI_PERDU", None))

    def write_waiting_summary(self, path: Path) -> None:
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, delimiter=";")
            writer.writerow(("id_piste", "attente_observee_s", "attente_totale_s", "statut"))
            for track_id, timer in sorted(self.timers.items()):
                observation = timer.observation()
                if observation is None:
                    continue
                total = observation.duration_seconds
                if total is not None:
                    status = "Service atteint, attente totale mesurée"
                    if track_id in self.verified_track_ids:
                        status += " (raccord vérifié)"
                elif timer.machine.state == PersonState.ABANDONED:
                    status = "Abandon confirmé"
                elif timer.machine.state == PersonState.UNKNOWN:
                    status = "Suivi perdu"
                elif observation.service_at is not None:
                    status = "Service atteint, arrivée non observée"
                else:
                    status = "Attente incomplète à la fin de la vidéo"
                writer.writerow((
                    track_id, f"{timer.observed_seconds:.1f}",
                    "" if total is None else f"{total:.1f}", status,
                ))

    def write_csv(self, path: Path, end_timestamp: float) -> None:
        rows = self.rows.copy()
        for track_id, timer in self.timers.items():
            observation = timer.observation()
            if observation is not None and observation.duration_seconds is None:
                rows.append((end_timestamp, track_id, "ATTENTE_INCOMPLETE", None))

        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.stem}-{uuid4().hex}.csv")
        try:
            with temporary.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file, delimiter=";")
                writer.writerow(("temps_video_s", "id_piste", "evenement", "attente_s"))
                for timestamp, track_id, event, wait in sorted(rows, key=lambda row: row[0]):
                    writer.writerow((
                        f"{timestamp:.3f}",
                        track_id,
                        event,
                        "" if wait is None else f"{wait:.3f}",
                    ))
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
