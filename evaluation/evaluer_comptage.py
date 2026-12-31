import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import cv2
import numpy as np

from src.zone_manager import read_reference_frame


def prepare(video: Path, zones_file: Path, folder: Path) -> None:
    annotations = folder / "annotations.csv"
    if annotations.exists():
        raise ValueError(f"Le fichier {annotations} existe déjà.")

    config = json.loads(zones_file.read_text(encoding="utf-8-sig"))
    if config["video"] != video.name:
        raise ValueError("Le JSON des zones correspond à une autre vidéo.")
    waiting = np.asarray(config["zones"]["waiting"], dtype=np.int32)
    if waiting.ndim != 2 or waiting.shape[1] != 2 or len(waiting) < 3:
        raise ValueError("La zone d'attente doit contenir au moins trois sommets.")
    if cv2.contourArea(waiting) <= 0:
        raise ValueError("La zone d'attente doit former une surface.")
    resolution = config["resolution"]

    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError(f"Vidéo illisible : {video}")
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()

    if frame_count < 6:
        raise ValueError("Il faut au moins six images pour cet échantillon.")

    indices = [(2 * index + 1) * frame_count // 12 for index in range(6)]
    images_folder = folder / "images"
    images_folder.mkdir(parents=True, exist_ok=True)

    for index in indices:
        frame = read_reference_frame(video, index)
        height, width = frame.shape[:2]
        if resolution != {"width": width, "height": height}:
            raise ValueError("La résolution de la vidéo diffère de celle des zones.")
        cv2.polylines(frame, [waiting], True, (0, 220, 255), 2, cv2.LINE_AA)
        destination = images_folder / f"image_{index:04d}.png"
        if not cv2.imwrite(str(destination), frame):
            raise OSError(f"Impossible d'écrire {destination}")

    with annotations.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter=";")
        writer.writerow(("indice_image", "comptage_manuel"))
        writer.writerows((index, "") for index in indices)

    print(f"Six images préparées. Remplis {annotations}")


def compare(annotations: Path, history: Path) -> None:
    with history.open(encoding="utf-8-sig", newline="") as handle:
        automatic = [
            int(row["personnes_en_attente"])
            for row in csv.DictReader(handle, delimiter=";")
        ]

    comparisons = []
    ignored = 0
    seen = set()
    with annotations.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle, delimiter=";"):
            index = int(row["indice_image"])
            manual = row["comptage_manuel"].strip().upper()
            if index in seen or not 0 <= index < len(automatic):
                raise ValueError(f"Indice répété ou absent de l'historique : {index}")
            seen.add(index)

            if manual == "NA":
                ignored += 1
                continue
            if not manual:
                raise ValueError(f"Complète le comptage manuel de l'image {index}.")
            expected = int(manual)
            if expected < 0:
                raise ValueError(f"Comptage négatif à l'image {index}.")

            observed = automatic[index]
            comparisons.append((index, expected, observed, abs(expected - observed)))

    if not comparisons:
        raise ValueError("Aucune image annotée exploitable.")
    for index, expected, observed, error in comparisons:
        print(f"Image {index:4d} | manuel {expected} | auto {observed} | erreur {error}")
    print(f"Images comparées : {len(comparisons)} | Incertaines exclues : {ignored}")
    print(f"MAE : {mean(row[3] for row in comparisons):.2f} personne(s) par image")


def main() -> None:
    parser = argparse.ArgumentParser(description="Évaluer le comptage de SmartQueue AI.")
    actions = parser.add_subparsers(dest="action", required=True)

    preparation = actions.add_parser("preparer")
    preparation.add_argument("--video", type=Path, required=True)
    preparation.add_argument("--zones", type=Path, required=True)
    preparation.add_argument("--dossier", type=Path, required=True)

    comparison = actions.add_parser("comparer")
    comparison.add_argument("--annotations", type=Path, required=True)
    comparison.add_argument("--historique", type=Path, required=True)
    args = parser.parse_args()

    try:
        if args.action == "preparer":
            prepare(args.video, args.zones, args.dossier)
        else:
            compare(args.annotations, args.historique)
    except (OSError, ValueError, KeyError, RuntimeError, cv2.error) as error:
        parser.exit(1, f"Erreur : {error}\n")


if __name__ == "__main__":
    main()
