import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray


ZONES = (
    ("entry", "Entree", (255, 180, 0)),
    ("waiting", "Attente", (0, 220, 255)),
    ("service", "Service", (0, 210, 40)),
    ("exit", "Sortie", (180, 100, 255)),
)
WINDOW = "SmartQueue AI - Editeur de zones"
HEADER_HEIGHT = 58


def point_in_zone(
    point: tuple[float, float],
    polygon: list[list[int]],
) -> bool:
    contour = np.asarray(polygon, dtype=np.int32)
    return cv2.pointPolygonTest(contour, point, False) >= 0


def read_reference_frame(source: Path, frame_index: int) -> NDArray:
    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Impossible d'ouvrir la vidéo : {source}")
        if frame_index > 0 and not capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index):
            raise RuntimeError(f"Impossible de sélectionner l'image {frame_index}.")
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"Impossible de lire l'image {frame_index}.")
        return frame
    finally:
        capture.release()


def draw_polygon(
    canvas: NDArray,
    points: list[tuple[int, int]],
    color: tuple[int, int, int],
    closed: bool,
) -> None:
    if len(points) >= 2:
        cv2.polylines(
            canvas, [np.asarray(points, dtype=np.int32)],
            closed, color, 2, cv2.LINE_AA,
        )
    for point in points:
        cv2.circle(canvas, point, 4, color, -1)


def edit_zones(
    frame: NDArray,
) -> dict[str, list[tuple[int, int]]] | None:
    height, width = frame.shape[:2]
    scale = min(1.0, 960 / width, 540 / height)
    preview_width = max(1, round(width * scale))
    preview_height = max(1, round(height * scale))
    preview = cv2.resize(frame, (preview_width, preview_height))
    background = cv2.copyMakeBorder(
        preview, HEADER_HEIGHT, 0, 0, 0,
        cv2.BORDER_CONSTANT, value=(28, 28, 28),
    )

    saved: dict[str, list[tuple[int, int]]] = {}
    draft: list[tuple[int, int]] = []
    status = ""

    def on_mouse(event: int, x: int, y: int, flags: int, userdata: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN or len(saved) == len(ZONES):
            return
        image_y = y - HEADER_HEIGHT
        if 0 <= x < preview_width and 0 <= image_y < preview_height:
            draft.append((x * width // preview_width, image_y * height // preview_height))

    def on_screen(vertices: list[tuple[int, int]]) -> list[tuple[int, int]]:
        return [
            (
                round(x * preview_width / width),
                HEADER_HEIGHT + round(y * preview_height / height),
            )
            for x, y in vertices
        ]

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    try:
        cv2.setMouseCallback(WINDOW, on_mouse)

        while True:
            canvas = background.copy()
            for name, label, color in ZONES[:len(saved)]:
                points = on_screen(saved[name])
                draw_polygon(canvas, points, color, closed=True)
                cv2.putText(
                    canvas, label, points[0], cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, color, 2, cv2.LINE_AA,
                )

            if len(saved) < len(ZONES):
                name, label, color = ZONES[len(saved)]
                draw_polygon(canvas, on_screen(draft), color, closed=False)
                title = f"Zone {len(saved) + 1}/4 - {label}"
            else:
                title = "4 zones validees - S pour enregistrer"

            cv2.putText(
                canvas, status or title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 1, cv2.LINE_AA,
            )
            cv2.putText(
                canvas, "Clic: ajouter | N: valider | U: annuler un point | R: recommencer | S: sauver",
                (10, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (220, 220, 220), 1, cv2.LINE_AA,
            )
            cv2.imshow(WINDOW, canvas)
            key = cv2.waitKey(30) & 0xFF

            if key == 27 or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return None
            if key == ord("u") and draft:
                draft.pop()
                status = ""
            elif key == ord("r"):
                saved.clear()
                draft.clear()
                status = ""
            elif key == ord("n") and len(saved) < len(ZONES):
                if len(set(draft)) < 3 or cv2.contourArea(np.asarray(draft, dtype=np.int32)) == 0:
                    status = "Clique sur au moins trois sommets qui forment une surface."
                else:
                    saved[name] = draft.copy()
                    draft.clear()
                    status = ""
            elif key == ord("s"):
                if len(saved) == len(ZONES):
                    return saved
                status = "Valide les quatre zones avec N avant de sauvegarder."
    finally:
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Dessiner les zones d'une vidéo.")
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--frame", type=int, default=0)
    args = parser.parse_args()

    if not args.source.is_file() or args.source.suffix.lower() not in {".mp4", ".avi"}:
        parser.error("--source doit désigner un fichier MP4 ou AVI existant.")
    if args.frame < 0 or args.output.suffix.lower() != ".json":
        parser.error("Choisis un numéro d'image positif ou nul et une sortie .json.")

    try:
        frame = read_reference_frame(args.source, args.frame)
        zones = edit_zones(frame)
        if zones is None:
            print("Configuration annulée.")
            return

        height, width = frame.shape[:2]
        config = {
            "video": args.source.name,
            "resolution": {"width": width, "height": height},
            "reference_frame": args.frame,
            "zones": zones,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        print(f"Zones enregistrées dans {args.output}")
    except (RuntimeError, OSError, cv2.error) as error:
        parser.exit(1, f"Erreur : {error}\n")


if __name__ == "__main__":
    main()