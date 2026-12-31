import argparse
import csv
from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite
from pathlib import Path


@dataclass(frozen=True)
class WaitPrediction:
    seconds: float | None
    completed_services: int
    reason: str | None = None


def completed_service_times(path: Path) -> list[float]:
    first_completion_by_id: dict[int, float] = {}

    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter=";")
        required = {"temps_video_s", "id_piste", "evenement"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Le CSV ne contient pas les colonnes du journal d'événements.")

        for row in reader:
            if row["evenement"] != "SERVICE_TERMINE":
                continue

            track_id = int(row["id_piste"])
            timestamp = float(row["temps_video_s"])
            if not isfinite(timestamp) or timestamp < 0:
                raise ValueError("Timestamp de fin de service invalide.")

            previous = first_completion_by_id.get(track_id, timestamp)
            first_completion_by_id[track_id] = min(previous, timestamp)

    return list(first_completion_by_id.values())


def predict_wait(
    completions: Iterable[float],
    *,
    window_start: float,
    as_of: float,
    people_ahead: int,
    observed_counters: int | None = None,
    active_counters: int | None = None,
    busy_counters: int | None = None,
    min_services: int = 5,
    min_window_seconds: float = 60.0,
) -> WaitPrediction:
    if not all(isfinite(value) for value in (window_start, as_of, min_window_seconds)):
        raise ValueError("Les durées et les timestamps doivent être finis.")
    if window_start < 0 or as_of <= window_start:
        raise ValueError("La fin de la fenêtre doit suivre son début.")
    if people_ahead < 0 or min_services < 1 or min_window_seconds <= 0:
        raise ValueError("Longueur de file ou seuils invalides.")

    window_seconds = as_of - window_start
    count = sum(window_start < timestamp <= as_of for timestamp in completions)

    if count < min_services:
        return WaitPrediction(None, count, f"{count}/{min_services} services confirmés.")
    if window_seconds < min_window_seconds:
        return WaitPrediction(
            None, count,
            f"Fenêtre de {window_seconds:.1f} s, minimum {min_window_seconds:g} s.",
        )
    if observed_counters is None or active_counters is None or busy_counters is None:
        return WaitPrediction(None, count, "Le nombre de guichets n'est pas renseigné.")
    if observed_counters < 1 or active_counters < 0:
        raise ValueError("Nombre de guichets invalide.")
    if not 0 <= busy_counters <= active_counters:
        raise ValueError("Le nombre de guichets occupés dépasse la capacité active.")
    if active_counters == 0:
        return WaitPrediction(None, count, "Aucun guichet actif.")

    rate_per_counter = count / (window_seconds * observed_counters)
    forecast_rate = rate_per_counter * active_counters

    free_counters = active_counters - busy_counters
    completions_needed = max(0, people_ahead + 1 - free_counters)
    return WaitPrediction(completions_needed / forecast_rate, count)


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimer l'attente d'un nouveau client.")
    parser.add_argument("--events", required=True, type=Path)
    parser.add_argument("--window-start", required=True, type=float)
    parser.add_argument("--as-of", required=True, type=float)
    parser.add_argument("--ahead", required=True, type=int)
    parser.add_argument("--observed-counters", type=int)
    parser.add_argument("--active-counters", type=int)
    parser.add_argument("--busy-counters", type=int)
    parser.add_argument("--min-services", type=int, default=5)
    parser.add_argument("--min-window-seconds", type=float, default=60.0)
    args = parser.parse_args()

    try:
        prediction = predict_wait(
            completed_service_times(args.events),
            window_start=args.window_start,
            as_of=args.as_of,
            people_ahead=args.ahead,
            observed_counters=args.observed_counters,
            active_counters=args.active_counters,
            busy_counters=args.busy_counters,
            min_services=args.min_services,
            min_window_seconds=args.min_window_seconds,
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"Erreur : {error}\n")

    if prediction.seconds is None:
        print(f"Données insuffisantes : {prediction.reason}")
    else:
        print(
            f"Attente estimée : {prediction.seconds:.1f} s "
            f"({prediction.completed_services} services confirmés dans la fenêtre)."
        )


if __name__ == "__main__":
    main()