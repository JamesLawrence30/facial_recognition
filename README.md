# Facial Recognition

This project uses your MacBook webcam, OpenCV face detection, and a vision model loaded in LM Studio to label the face it sees as one of your friends or `unknown`.

It is built for a local LM Studio server and defaults to a model name hint of `heretic`.

## What it does

- `enroll`: capture a few labeled face images for each friend
- `recognize`: open the webcam, crop the main face in view, and ask LM Studio who it is
- `list`: show which friends you have already enrolled

## Setup

1. Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. In LM Studio:

- Load your Heretic vision model
- Start the local server
- Make sure the OpenAI-compatible API is listening on `http://127.0.0.1:1234`

3. Optional: set environment variables if your server or model name differs:

```bash
export LM_STUDIO_BASE_URL="http://127.0.0.1:1234/v1"
export LM_STUDIO_MODEL="heretic"
```

The recognizer first tries an exact model id match. If that fails, it looks for a loaded model whose id contains `heretic`.

## Enroll Friends

Capture a few clean reference shots for each person:

```bash
python main.py enroll "Alice"
python main.py enroll "Bob"
```

Controls:

- Press `space` to save the currently detected face
- Press `q` to quit

Reference images are saved under [`known_faces`](/Users/jlaw/projects/facial_recognition/known_faces).

## Run Live Recognition

```bash
python main.py recognize
```

Useful options:

```bash
python main.py recognize --interval 1.5
python main.py recognize --friends Alice Bob
python main.py recognize --max-reference-images 2
```

Controls:

- Press `q` to quit

## Debug Checks

Run a quick environment check:

```bash
python main.py doctor
```

This checks:

- whether LM Studio is reachable at `http://127.0.0.1:1234/v1`
- whether OpenCV can open your selected webcam

## Browser Fallback

If macOS keeps blocking Python/OpenCV camera access, use the browser UI instead:

```bash
python main.py serve
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in a browser and allow camera access there.

## Notes

- macOS may prompt you to allow camera access the first time OpenCV opens the webcam.
- The app uses OpenCV Haar cascades to find the main face before sending it to LM Studio.
- If the model is unsure, the face is blurry, or the person is not enrolled, it should return `unknown`.
- Accuracy depends heavily on the quality of the Heretic model, lighting, and the quality of the enrolled reference images.
- The project now defaults to one reference image per friend for faster recognition. Extra enrolled images can be kept in [`known_faces_archive`](/Users/jlaw/projects/facial_recognition/known_faces_archive).

## Troubleshooting

- If you see `Could not reach LM Studio`, open LM Studio, load the Heretic model, and start the local server before running `recognize`.
- If you see `Could not open webcam at camera index 0`, give camera permission to the app or terminal you are using under macOS Privacy & Security settings, then try again.
- If you use a different webcam, try `--camera-index 1`.
