from math import isfinite
from pathlib import Path

import cv2


DATASET_DIR = Path(__file__).resolve().parents[1] / "dataset"

# Relative path, expected frame count, expected FPS when known.
VIDEOS = (
    ("development/queue-management-demo.mp4", 815, 25.0),
    ("generalization/Retail.mp4", 166, 15.0),
    ("generalization/Transportation.mp4", 767, None),
    ("negative/Manufacturing.mp4", 292, 25.0),
)


def verify_video(
    relative_path: str, expected_frames: int, expected_fps: float | None
) -> bool:
    path = DATASET_DIR / relative_path
    if not path.is_file():
        print(f"[ERREUR] Fichier absent : {relative_path}")
        return False

    capture = cv2.VideoCapture(str(path))
    frame_count = 0
    width = height = 0

    try:
        if not capture.isOpened():
            print(f"[ERREUR] Ouverture impossible : {relative_path}")
            return False

        fps = capture.get(cv2.CAP_PROP_FPS)

        while True:
            success, frame = capture.read()
            if not success or frame is None or frame.size == 0:
                break
            if frame_count == 0:
                height, width = frame.shape[:2]
            frame_count += 1
    finally:
        capture.release()

    print(f"{relative_path} | {frame_count} images | {width}x{height} | {fps:.2f} FPS")

    if frame_count != expected_frames:
        print(f"  [ÉCART] {expected_frames} images attendues.")
        return False

    if not isfinite(fps) or fps <= 0:
        print("  [ÉCART] La cadence vidéo est indisponible.")
        return False

    if expected_fps is not None and abs(fps - expected_fps) > 0.05:
        print(f"  [ÉCART] {expected_fps:g} FPS attendus.")
        return False

    print("  [OK]")
    return True


def main() -> int:
    passed = sum(
        verify_video(path, frames, fps)
        for path, frames, fps in VIDEOS
    )
    print(f"\nBilan : {passed}/{len(VIDEOS)} vidéos conformes au contrôle.")
    return 0 if passed == len(VIDEOS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
