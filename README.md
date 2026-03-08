# Emo-Map

Real-time webcam project that reads your facial expression + simple hand gestures, then maps them to emotes from Clash Royale in a separate output window.

This project uses:

- OpenCV for camera input and visualization
- MediaPipe Tasks API for face detection, face landmarks, and hand landmarks
- Lightweight logic for expression/gesture classification

## What It Detects

### Expressions

- `eyes_closed`
- `mouth_open`
- `smile`
- `neutral` (fallback)

### Gestures

- `chin_touch`
- `hand_over_mouth`
- `hand_over_eyes`

### Emote Priority

If both are present, gesture emotes override expression emotes.

## Project Structure

```text
Emo-Map/
	assets/
		emotes/
		models/
	src/
		main.py
		face_detector.py
		face_expression.py
		hand_detector.py
		gesture_detector.py
		mapper.py
		mp_tasks_models.py
	requirements.txt
```

## Setup

From `Emo-Map/`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run

```powershell
python src\main.py
```

On first run, model files are downloaded automatically into `assets/models/`.

## Controls

- Press `q` to quit
- Press `Esc` to quit

## How It Works (High Level)

1. `face_detector.py` finds the primary face bounding box.
2. `face_expression.py` gets face landmarks and computes heuristic ratios:
   mouth-open ratio, smile ratio, eye openness.
3. `hand_detector.py` extracts left/right hand landmarks.
4. `gesture_detector.py` checks proximity/overlap rules between hand regions and facial key points.
5. `mapper.py` selects and renders the final emote image.

## Notes

- This version is already migrated to MediaPipe Tasks (`mediapipe==0.10.32`).
- Camera index is currently `0` in `src/main.py`; change it if your webcam is on another index.

## Troubleshooting

### Camera window does not close

- Make sure the OpenCV window is focused, then press `q` or `Esc`.
- If needed, stop from terminal with `Ctrl + C`.

### No emote appears

- Ensure image names in `assets/emotes/` match labels (for example `smile.png`, `hand_over_mouth.png`).

### Model download fails

- Re-run the app; models are fetched by `src/mp_tasks_models.py`.
