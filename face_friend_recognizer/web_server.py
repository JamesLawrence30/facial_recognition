from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from face_friend_recognizer.config import KNOWN_FACES_DIR, load_lm_studio_config
from face_friend_recognizer.faces import (
    create_face_detector,
    decode_image_data_url,
    detect_faces_in_image,
    detect_primary_face_in_image,
    list_people,
    load_reference_images,
    sanitize_person_name,
    save_face_image,
)
from face_friend_recognizer.lm_studio import LMStudioClient


STATIC_DIR = Path(__file__).resolve().parent.parent / "web"


class AppState:
    def __init__(self) -> None:
        self.config = load_lm_studio_config()
        self.client = LMStudioClient(self.config)
        self.detector = create_face_detector()

    def doctor(self) -> dict:
        try:
            models = self.client.list_models()
            return {
                "lmstudio": {
                    "reachable": True,
                    "baseUrl": self.config.base_url,
                    "models": models,
                },
                "people": list_people(),
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "lmstudio": {
                    "reachable": False,
                    "baseUrl": self.config.base_url,
                    "error": str(exc),
                    "models": [],
                },
                "people": list_people(),
            }


def run_server(args) -> None:
    state = AppState()
    handler_class = _build_handler(state)
    server = ThreadingHTTPServer((args.host, args.port), handler_class)
    print(f"Serving browser UI at http://{args.host}:{args.port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server...")
    finally:
        server.server_close()


def _build_handler(state: AppState):
    class RequestHandler(BaseHTTPRequestHandler):
        server_version = "FaceFriendRecognizer/1.0"

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path in {"/", "/index.html"}:
                self._serve_file(STATIC_DIR / "index.html", "text/html; charset=utf-8")
                return
            if parsed.path == "/app.js":
                self._serve_file(STATIC_DIR / "app.js", "application/javascript; charset=utf-8")
                return
            if parsed.path == "/styles.css":
                self._serve_file(STATIC_DIR / "styles.css", "text/css; charset=utf-8")
                return
            if parsed.path == "/api/people":
                self._send_json({"people": list_people()})
                return
            if parsed.path == "/api/doctor":
                self._send_json(state.doctor())
                return

            self._send_json({"error": "Not found."}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/api/enroll":
                self._handle_enroll()
                return
            if parsed.path == "/api/detect":
                self._handle_detect()
                return
            if parsed.path == "/api/recognize":
                self._handle_recognize()
                return

            self._send_json({"error": "Not found."}, status=HTTPStatus.NOT_FOUND)

        def _handle_enroll(self) -> None:
            payload = self._read_json()
            person_name = sanitize_person_name(str(payload.get("name", "")))
            image = decode_image_data_url(str(payload.get("imageDataUrl", "")))
            detection = detect_primary_face_in_image(image, state.detector)
            if detection is None:
                self._send_json(
                    {"error": "No face detected in the captured frame."},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return

            person_dir = KNOWN_FACES_DIR / person_name
            existing = sorted(person_dir.glob("*.jpg"))
            destination = person_dir / f"{len(existing) + 1:03d}.jpg"
            save_face_image(detection.image, destination)
            self._send_json(
                {
                    "person": person_name,
                    "savedCount": len(existing) + 1,
                    "path": str(destination),
                }
            )

        def _handle_detect(self) -> None:
            payload = self._read_json()
            image = decode_image_data_url(str(payload.get("imageDataUrl", "")))
            detections = detect_faces_in_image(image, state.detector)
            if not detections:
                self._send_json(
                    {
                        "faceCount": 0,
                        "faces": [],
                        "frameSize": {
                            "width": image.width,
                            "height": image.height,
                        },
                    }
                )
                return

            faces = []
            for index, detection in enumerate(detections, start=1):
                left, top, right, bottom = detection.bbox
                faces.append(
                    {
                        "id": index,
                        "bbox": {
                            "left": left,
                            "top": top,
                            "right": right,
                            "bottom": bottom,
                        },
                    }
                )

            self._send_json(
                {
                    "faceCount": len(faces),
                    "faces": faces,
                    "frameSize": {
                        "width": image.width,
                        "height": image.height,
                    },
                }
            )

        def _handle_recognize(self) -> None:
            payload = self._read_json()
            image = decode_image_data_url(str(payload.get("imageDataUrl", "")))
            selected_names = payload.get("friends")
            if selected_names is not None and not isinstance(selected_names, list):
                raise ValueError("friends must be an array of names when provided.")

            max_reference_images = int(payload.get("maxReferenceImages", 1))
            reference_images = load_reference_images(selected_names, max_reference_images)
            if not reference_images:
                self._send_json(
                    {"error": "No enrolled friends found yet."},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return

            detections = detect_faces_in_image(image, state.detector)
            if not detections:
                self._send_json(
                    {"error": "No face detected in the captured frame."},
                    status=HTTPStatus.BAD_REQUEST,
                )
                return

            model_name = state.client.resolve_model()
            faces = []
            for index, detection in enumerate(detections, start=1):
                result = state.client.identify_person(
                    target_face=detection.image,
                    reference_images=reference_images,
                    model_name=model_name,
                )
                left, top, right, bottom = detection.bbox
                faces.append(
                    {
                        "id": index,
                        "match": result.match,
                        "confidence": result.confidence,
                        "reason": result.reason,
                        "bbox": {
                            "left": left,
                            "top": top,
                            "right": right,
                            "bottom": bottom,
                        },
                    }
                )

            self._send_json(
                {
                    "faceCount": len(faces),
                    "faces": faces,
                    "model": model_name,
                    "frameSize": {
                        "width": image.width,
                        "height": image.height,
                    },
                }
            )

        def _serve_file(self, path: Path, content_type: str) -> None:
            if not path.exists():
                self._send_json({"error": "Not found."}, status=HTTPStatus.NOT_FOUND)
                return

            data = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> dict:
            content_length = int(self.headers.get("Content-Length", "0"))
            if content_length <= 0:
                raise ValueError("Request body is required.")

            raw_body = self.rfile.read(content_length)
            try:
                return json.loads(raw_body.decode("utf-8"))
            except json.JSONDecodeError as exc:
                raise ValueError("Request body must be valid JSON.") from exc

        def _send_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
            encoded = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format, *args) -> None:  # noqa: A003
            return

        def handle_one_request(self) -> None:
            try:
                super().handle_one_request()
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            except Exception as exc:  # noqa: BLE001
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    return RequestHandler
