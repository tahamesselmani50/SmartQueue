import argparse
from collections.abc import Callable
from math import isfinite
from pathlib import Path
from uuid import uuid4

import cv2

from src.detector import PersonDetector
from src.queue_manager import QueueCounter
from src.tracker import PersonTracker


def process_video(
    source: Path,
    output: Path,
    max_frames: int | None,
    tracker: str | None = None,
    zones: Path | None = None,
    events_csv: Path | None = None,
    alerts_config: Path | None = None,
    analytics_dir: Path | None = None,
    progress_callback: Callable[[int, int | None], None] | None = None,
) -> None:
    capture = cv2.VideoCapture(str(source))
    writer = None
    processed = 0
    last_timestamp = -1.0
    temporary_output = output.with_name(f".{output.stem}-{uuid4().hex}.mp4")

    try:
        try:
            if not capture.isOpened():
                raise RuntimeError(f"Impossible d'ouvrir la vidéo : {source}")

            fps = capture.get(cv2.CAP_PROP_FPS)
            if not isfinite(fps) or fps <= 0:
                raise RuntimeError("Cadence vidéo introuvable ou invalide.")

            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            target = max_frames
            if frame_count > 0:
                target = min(frame_count, max_frames) if max_frames else frame_count

            success, frame = capture.read()
            if not success:
                raise RuntimeError("Impossible de lire la première image.")

            height, width = frame.shape[:2]
            if zones is not None:
                analyzer = QueueCounter(
                    zones, source, width, height, alerts_config,
                    enable_analytics=analytics_dir is not None,
                    tracker=tracker or "bytetrack",
                )
            elif tracker is not None:
                analyzer = PersonTracker(tracker)
            else:
                analyzer = PersonDetector()
            output.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(
                str(temporary_output),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width, height),
            )
            if not writer.isOpened():
                raise RuntimeError(f"Impossible de créer la vidéo : {output}")

            while success:
                if isinstance(analyzer, QueueCounter):
                    timestamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
                    if not isfinite(timestamp) or timestamp < 0 or timestamp <= last_timestamp:
                        timestamp = max(processed / fps, last_timestamp + 1 / fps)
                    writer.write(analyzer.annotate(frame, timestamp))
                    last_timestamp = timestamp
                else:
                    writer.write(analyzer.annotate(frame))
                processed += 1

                if processed == 1 or processed % 25 == 0 or processed == target:
                    progress = f"{processed}/{target}" if target else str(processed)
                    print(f"Images traitées : {progress}", flush=True)
                    if progress_callback is not None:
                        progress_callback(processed, target)

                if max_frames is not None and processed >= max_frames:
                    break
                success, frame = capture.read()

            if target is not None and processed < target:
                raise RuntimeError(
                    f"Lecture interrompue après {processed} images sur {target}."
                )
        finally:
            capture.release()
            if writer is not None:
                writer.release()

        if temporary_output.stat().st_size == 0:
            raise RuntimeError("La vidéo produite est vide.")
        temporary_output.replace(output)
    finally:
        temporary_output.unlink(missing_ok=True)

    print(f"Vidéo enregistrée : {output} ({processed} images)")
    if events_csv is not None and isinstance(analyzer, QueueCounter):
        analyzer.events.write_csv(events_csv, last_timestamp)
        print(f"Événements enregistrés : {events_csv}")

    if analytics_dir is not None and isinstance(analyzer, QueueCounter):
        if analyzer.analytics is not None:
            analyzer.analytics.write(analytics_dir, analyzer.events)
            print(f"Historique et carte de chaleur enregistrés : {analytics_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Détection et suivi de personnes sur vidéo.")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--tracker", choices=["bytetrack", "botsort"])
    parser.add_argument("--zones", type=Path)
    parser.add_argument("--events-csv", type=Path)
    parser.add_argument("--alerts-config", type=Path)
    parser.add_argument("--analytics-dir", type=Path)
    args = parser.parse_args()

    if not args.source.is_file() or args.source.suffix.lower() not in {".mp4", ".avi"}:
        parser.error("--source doit désigner un fichier MP4 ou AVI existant.")
    if args.output.suffix.lower() != ".mp4":
        parser.error("--output doit se terminer par .mp4.")
    if args.source.resolve() == args.output.resolve():
        parser.error("Choisis un fichier de sortie différent de la source.")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames doit être supérieur ou égal à 1.")

    if args.zones is not None:
        if not args.zones.is_file():
            parser.error("--zones doit désigner un fichier JSON existant.")
        if args.tracker is None:
            parser.error("--zones nécessite --tracker bytetrack ou botsort.")

    if args.events_csv is not None:
        if args.zones is None:
            parser.error("--events-csv nécessite --zones.")
        if args.events_csv.suffix.lower() != ".csv":
            parser.error("--events-csv doit se terminer par .csv.")

    if args.alerts_config is not None:
        if args.zones is None:
            parser.error("--alerts-config nécessite --zones.")
        if not args.alerts_config.is_file():
            parser.error("Le fichier de configuration d'alertes est introuvable.")

    if args.analytics_dir is not None and args.zones is None:
        parser.error("--analytics-dir nécessite --zones.")

    try:
        process_video(
            args.source, args.output, args.max_frames, args.tracker, args.zones,
            args.events_csv, args.alerts_config, args.analytics_dir,
        )
    except (RuntimeError, OSError) as error:
        parser.exit(1, f"Erreur : {error}\n")


if __name__ == "__main__":
    main()
