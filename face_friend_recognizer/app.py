from __future__ import annotations

import queue
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2

from face_friend_recognizer.config import KNOWN_FACES_DIR, load_lm_studio_config
from face_friend_recognizer.faces import (
    FaceDetection,
    create_face_detector,
    detect_primary_face,
    list_people as find_people,
    load_reference_images,
    open_camera,
    sanitize_person_name,
    save_face_image,
)
from face_friend_recognizer.lm_studio import LMStudioClient, RecognitionResult


@dataclass
class WorkerMessage:
    result: RecognitionResult | None = None
    error: str | None = None


class RecognitionWorker:
    def __init__(
        self,
        client: LMStudioClient,
        model_name: str,
        reference_images: dict[str, list[Path]],
    ) -> None:
        self.client = client
        self.model_name = model_name
        self.reference_images = reference_images
        self._requests: queue.Queue[object] = queue.Queue(maxsize=1)
        self._results: queue.Queue[WorkerMessage] = queue.Queue()
        self._busy = threading.Event()
        self._sentinel = object()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, face: FaceDetection) -> bool:
        if self._busy.is_set():
            return False

        self._busy.set()
        self._requests.put(face.image.copy())
        return True

    def _run(self) -> None:
        while True:
            item = self._requests.get()
            if item is self._sentinel:
                return

            try:
                result = self.client.identify_person(
                    target_face=item,
                    reference_images=self.reference_images,
                    model_name=self.model_name,
                )
                self._results.put(WorkerMessage(result=result))
            except Exception as exc:  # noqa: BLE001
                self._results.put(WorkerMessage(error=str(exc)))
            finally:
                self._busy.clear()

    def drain_messages(self) -> list[WorkerMessage]:
        messages: list[WorkerMessage] = []
        while True:
            try:
                messages.append(self._results.get_nowait())
            except queue.Empty:
                return messages

    def is_busy(self) -> bool:
        return self._busy.is_set()

    def close(self) -> None:
        if self._busy.is_set():
            self._thread.join(timeout=1.0)
        if self._busy.is_set():
            return
        self._requests.put(self._sentinel)
        self._thread.join(timeout=1.0)


def list_people() -> list[str]:
    return find_people()


def run_enroll(args) -> None:
    person_name = sanitize_person_name(args.name)
    person_dir = KNOWN_FACES_DIR / person_name
    detector = create_face_detector()
    camera = open_camera(args.camera_index)

    if person_dir.exists() and args.force:
        shutil.rmtree(person_dir)

    saved_count = len([path for path in person_dir.glob("*.jpg")]) if person_dir.exists() else 0

    print(f"Enrolling {person_name}. Press space to save a detected face, or q to quit.")
    try:
        while saved_count < args.samples:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Could not read a frame from the webcam.")

            detection = detect_primary_face(frame, detector)
            preview = frame.copy()
            status = f"{person_name}: {saved_count}/{args.samples}"

            if detection:
                left, top, right, bottom = detection.bbox
                cv2.rectangle(preview, (left, top), (right, bottom), (32, 205, 96), 2)
                status += " | face detected"
            else:
                status += " | no face detected"

            _draw_banner(preview, status)
            cv2.imshow("Enroll Friend", preview)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord(" ") and detection:
                saved_count += 1
                destination = person_dir / f"{saved_count:03d}.jpg"
                save_face_image(detection.image, destination)
                print(f"Saved {destination}")

        print(f"Saved {saved_count} face image(s) for {person_name}.")
    finally:
        camera.release()
        cv2.destroyAllWindows()


def run_recognize(args) -> None:
    reference_images = load_reference_images(args.friends, args.max_reference_images)
    if not reference_images:
        raise RuntimeError(
            "No enrolled friends found. Use `python main.py enroll \"Name\"` first."
        )

    config = load_lm_studio_config()
    client = LMStudioClient(config)
    model_name = client.resolve_model()
    detector = create_face_detector()
    camera = open_camera(args.camera_index)
    worker = RecognitionWorker(client, model_name, reference_images)
    last_result: RecognitionResult | None = None
    last_error: str | None = None
    next_submission_time = 0.0

    print(f"Using LM Studio model: {model_name}")
    print("Press q to quit.")
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Could not read a frame from the webcam.")

            detection = detect_primary_face(frame, detector)
            now = time.monotonic()

            for message in worker.drain_messages():
                if message.error:
                    last_error = message.error
                    print(f"LM Studio error: {last_error}")
                if message.result:
                    last_error = None
                    last_result = message.result
                    print(
                        f"Match: {last_result.match} "
                        f"({last_result.confidence}%) - {last_result.reason}"
                    )

            if detection and now >= next_submission_time and not worker.is_busy():
                if worker.submit(detection):
                    next_submission_time = now + args.interval

            preview = frame.copy()
            status = _status_text(detection, worker.is_busy(), last_result, last_error)
            _annotate_preview(preview, detection, status, last_result, last_error)
            cv2.imshow("Facial Recognition", preview)

            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    finally:
        worker.close()
        camera.release()
        cv2.destroyAllWindows()


def run_doctor(args) -> None:
    _check_lm_studio()
    _check_camera(args.camera_index)


def _status_text(
    detection: FaceDetection | None,
    busy: bool,
    last_result: RecognitionResult | None,
    last_error: str | None,
) -> str:
    if last_error:
        return f"LM Studio error: {last_error}"
    if detection is None:
        return "Show one face to the camera"
    if busy:
        return "Analyzing current face..."
    if last_result is None:
        return "Face detected. Waiting for first result..."
    return f"{last_result.match} ({last_result.confidence}%) - {last_result.reason}"


def _check_lm_studio() -> None:
    config = load_lm_studio_config()
    client = LMStudioClient(config)
    try:
        models = client.list_models()
    except Exception as exc:  # noqa: BLE001
        print(f"[lmstudio] not reachable at {config.base_url}: {exc}")
        print("[lmstudio] open LM Studio, go to Developer, and start the local server.")
        return

    if not models:
        print(f"[lmstudio] server reachable at {config.base_url}, but no models are visible.")
        return

    print(f"[lmstudio] server reachable at {config.base_url}")
    print(f"[lmstudio] visible models: {', '.join(models)}")


def _check_camera(camera_index: int) -> None:
    try:
        camera = open_camera(camera_index)
    except Exception as exc:  # noqa: BLE001
        print(f"[camera] unavailable on index {camera_index}: {exc}")
        print(
            "[camera] on macOS, rerun this from Terminal after granting Camera access, "
            "or try a different --camera-index."
        )
        return

    try:
        ok, _frame = camera.read()
    finally:
        camera.release()

    if ok:
        print(f"[camera] available on index {camera_index}")
    else:
        print(f"[camera] opened index {camera_index}, but no frame was captured")


def _annotate_preview(
    preview,
    detection: FaceDetection | None,
    status: str,
    last_result: RecognitionResult | None,
    last_error: str | None,
) -> None:
    if detection:
        left, top, right, bottom = detection.bbox
        color = (0, 0, 255) if last_error else (32, 205, 96)
        cv2.rectangle(preview, (left, top), (right, bottom), color, 2)
        if last_result and not last_error:
            _draw_label(
                preview,
                f"{last_result.match} ({last_result.confidence}%)",
                left,
                top,
                color,
            )

    _draw_banner(preview, status)


def _draw_label(frame, text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.6
    thickness = 2
    padding = 8
    (text_width, text_height), _ = cv2.getTextSize(text, font, scale, thickness)
    top = max(0, y - text_height - (padding * 2))
    right = x + text_width + (padding * 2)
    bottom = top + text_height + (padding * 2)
    cv2.rectangle(frame, (x, top), (right, bottom), color, cv2.FILLED)
    cv2.putText(
        frame,
        text,
        (x + padding, bottom - padding),
        font,
        scale,
        (0, 0, 0),
        thickness,
        cv2.LINE_AA,
    )


def _draw_banner(frame, text: str) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.6
    thickness = 2
    padding = 12
    (text_width, text_height), _ = cv2.getTextSize(text, font, scale, thickness)
    height = text_height + (padding * 2)
    cv2.rectangle(frame, (0, 0), (frame.shape[1], height), (0, 0, 0), cv2.FILLED)
    cv2.putText(
        frame,
        text,
        (padding, height - padding),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )
