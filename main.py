from __future__ import annotations

import argparse
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Recognize friends from your MacBook webcam using LM Studio."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    enroll = subparsers.add_parser(
        "enroll", help="Capture labeled reference photos for one friend."
    )
    enroll.add_argument("name", help='Friend name, for example "Alice".')
    enroll.add_argument(
        "--samples",
        type=int,
        default=5,
        help="How many reference shots to save. Default: 5.",
    )
    enroll.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="Camera index for OpenCV. Default: 0.",
    )
    enroll.add_argument(
        "--force",
        action="store_true",
        help="Replace any existing saved images for this friend.",
    )

    recognize = subparsers.add_parser(
        "recognize", help="Run live recognition from the webcam."
    )
    recognize.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="Camera index for OpenCV. Default: 0.",
    )
    recognize.add_argument(
        "--interval",
        type=float,
        default=2.0,
        help="Seconds between LM Studio recognition requests. Default: 2.0.",
    )
    recognize.add_argument(
        "--max-reference-images",
        type=int,
        default=1,
        help="How many saved images to send per friend. Default: 1.",
    )
    recognize.add_argument(
        "--friends",
        nargs="*",
        help="Optional subset of friend names to recognize.",
    )

    doctor = subparsers.add_parser(
        "doctor", help="Check LM Studio connectivity and local camera access."
    )
    doctor.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="Camera index for OpenCV. Default: 0.",
    )

    serve = subparsers.add_parser(
        "serve", help="Run a local browser-based webcam UI."
    )
    serve.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host interface to bind. Default: 127.0.0.1.",
    )
    serve.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to serve the browser UI on. Default: 8000.",
    )

    subparsers.add_parser("list", help="List enrolled friends.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    try:
        from face_friend_recognizer.app import (
            list_people,
            run_doctor,
            run_enroll,
            run_recognize,
        )
        from face_friend_recognizer.web_server import run_server
    except ModuleNotFoundError as exc:
        if exc.name == "cv2":
            parser.exit(
                1,
                "opencv-python is not installed yet. Create a virtual environment and "
                "run `pip install -r requirements.txt`.\n",
            )
        raise

    try:
        if args.command == "enroll":
            run_enroll(args)
            return 0
        if args.command == "recognize":
            run_recognize(args)
            return 0
        if args.command == "list":
            for name in list_people():
                print(name)
            return 0
        if args.command == "doctor":
            run_doctor(args)
            return 0
        if args.command == "serve":
            run_server(args)
            return 0
    except Exception as exc:  # noqa: BLE001
        print(str(exc), file=sys.stderr)
        return 1

    parser.print_help(sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
