from __future__ import annotations

import base64
import io
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from face_friend_recognizer.config import KNOWN_FACES_DIR


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass(frozen=True)
class FaceDetection:
    bbox: tuple[int, int, int, int]
    image: Image.Image


def sanitize_person_name(name: str) -> str:
    cleaned = re.sub(r"[\\/]+", " ", name).strip()
    if not cleaned:
        raise ValueError("Name must contain at least one visible character.")
    return cleaned


def list_people() -> list[str]:
    if not KNOWN_FACES_DIR.exists():
        return []

    return sorted(
        directory.name
        for directory in KNOWN_FACES_DIR.iterdir()
        if directory.is_dir() and any(path.suffix.lower() in IMAGE_SUFFIXES for path in directory.iterdir())
    )


def load_reference_images(
    selected_names: list[str] | None,
    max_reference_images: int,
) -> dict[str, list[Path]]:
    if not KNOWN_FACES_DIR.exists():
        return {}

    allowed = {name.lower() for name in selected_names} if selected_names else None
    references: dict[str, list[Path]] = {}

    for person_dir in sorted(KNOWN_FACES_DIR.iterdir()):
        if not person_dir.is_dir():
            continue

        person_name = person_dir.name
        if allowed and person_name.lower() not in allowed:
            continue

        image_paths = sorted(
            path
            for path in person_dir.iterdir()
            if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file()
        )[:max_reference_images]

        if image_paths:
            references[person_name] = image_paths

    return references


def create_face_detector() -> cv2.CascadeClassifier:
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(cascade_path))
    if detector.empty():
        raise RuntimeError(f"Could not load Haar cascade from {cascade_path}")
    return detector


def open_camera(camera_index: int) -> cv2.VideoCapture:
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        raise RuntimeError(
            f"Could not open webcam at camera index {camera_index}. Try a different --camera-index."
        )
    return camera


def detect_primary_face(
    frame_bgr: np.ndarray,
    detector: cv2.CascadeClassifier,
    padding_ratio: float = 0.3,
) -> FaceDetection | None:
    detections = detect_faces(frame_bgr, detector, padding_ratio=padding_ratio, max_faces=1)
    if not detections:
        return None
    return detections[0]


def detect_faces(
    frame_bgr: np.ndarray,
    detector: cv2.CascadeClassifier,
    padding_ratio: float = 0.3,
    max_faces: int | None = 6,
) -> list[FaceDetection]:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    detections = _detect_faces(gray, detector)
    if len(detections) == 0:
        return []

    scored = sorted(
        detections,
        key=lambda detection: _score_detection(detection, frame_bgr.shape[1], frame_bgr.shape[0]),
        reverse=True,
    )
    if max_faces is not None:
        scored = scored[:max_faces]

    faces: list[FaceDetection] = []
    for x, y, w, h in scored:
        padding_x = int(w * padding_ratio)
        padding_y = int(h * padding_ratio)

        left = max(0, x - padding_x)
        top = max(0, y - padding_y)
        right = min(frame_bgr.shape[1], x + w + padding_x)
        bottom = min(frame_bgr.shape[0], y + h + padding_y)
        face_rgb = cv2.cvtColor(frame_bgr[top:bottom, left:right], cv2.COLOR_BGR2RGB)
        faces.append(
            FaceDetection(
                bbox=(left, top, right, bottom),
                image=Image.fromarray(face_rgb),
            )
        )

    faces.sort(key=lambda face: (face.bbox[1], face.bbox[0]))
    return faces


def _detect_faces(
    gray: np.ndarray,
    detector: cv2.CascadeClassifier,
) -> list[tuple[int, int, int, int]]:
    height, width = gray.shape
    min_dimension = min(height, width)
    primary_min_side = max(56, int(min_dimension * 0.1))
    relaxed_min_side = max(42, int(min_dimension * 0.07))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    equalized = clahe.apply(gray)

    attempts = [
        (gray, 1.08, 4, (primary_min_side, primary_min_side)),
        (equalized, 1.08, 4, (primary_min_side, primary_min_side)),
        (gray, 1.05, 3, (relaxed_min_side, relaxed_min_side)),
        (equalized, 1.05, 3, (relaxed_min_side, relaxed_min_side)),
    ]

    best_detections: list[tuple[int, int, int, int]] = []
    for source, scale_factor, min_neighbors, min_size in attempts:
        found = detector.detectMultiScale(
            source,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=min_size,
        )
        if len(found) > 0:
            best_detections = [tuple(int(value) for value in detection) for detection in found]
            break

    return best_detections


def _score_detection(
    detection: tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
) -> float:
    x, y, w, h = detection
    area = w * h
    center_x = x + (w / 2)
    center_y = y + (h / 2)
    frame_center_x = frame_width / 2
    frame_center_y = frame_height / 2
    center_distance = ((center_x - frame_center_x) ** 2 + (center_y - frame_center_y) ** 2) ** 0.5
    max_distance = ((frame_center_x**2) + (frame_center_y**2)) ** 0.5 or 1.0
    center_bonus = 1.0 - min(1.0, center_distance / max_distance)
    return area + (center_bonus * area * 0.25)


def resize_image(image: Image.Image, max_side: int = 768) -> Image.Image:
    resized = image.copy()
    resized.thumbnail((max_side, max_side))
    return resized


def encode_image_data_url(image: Image.Image, max_side: int = 768) -> str:
    resized = resize_image(image, max_side=max_side)
    buffer = io.BytesIO()
    resized.save(buffer, format="JPEG", quality=90)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def decode_image_data_url(data_url: str) -> Image.Image:
    try:
        header, encoded = data_url.split(",", 1)
    except ValueError as exc:
        raise ValueError("Image payload is not a valid data URL.") from exc

    if not header.startswith("data:image/"):
        raise ValueError("Only image data URLs are supported.")

    decoded = base64.b64decode(encoded)
    return Image.open(io.BytesIO(decoded)).convert("RGB")


def load_image_data_url(path: Path, max_side: int = 768) -> str:
    with Image.open(path) as image:
        return encode_image_data_url(image.convert("RGB"), max_side=max_side)


def save_face_image(image: Image.Image, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    resize_image(image, max_side=1024).save(destination, format="JPEG", quality=95)


def detect_primary_face_in_image(
    image: Image.Image,
    detector: cv2.CascadeClassifier,
    padding_ratio: float = 0.3,
) -> FaceDetection | None:
    detections = detect_faces_in_image(image, detector, padding_ratio=padding_ratio, max_faces=1)
    if not detections:
        return None
    return detections[0]


def detect_faces_in_image(
    image: Image.Image,
    detector: cv2.CascadeClassifier,
    padding_ratio: float = 0.3,
    max_faces: int | None = 6,
) -> list[FaceDetection]:
    frame_rgb = np.array(image.convert("RGB"))
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    return detect_faces(frame_bgr, detector, padding_ratio=padding_ratio, max_faces=max_faces)
