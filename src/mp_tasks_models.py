from pathlib import Path
from urllib.request import urlretrieve


MODEL_URLS = {
    "face_detector": "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
    "face_landmarker": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "hand_landmarker": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
}


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _models_dir() -> Path:
    path = _project_root() / "assets" / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_model(model_key: str, filename: str) -> str:
    if model_key not in MODEL_URLS:
        raise ValueError(f"Unknown model key: {model_key}")

    model_path = _models_dir() / filename
    if model_path.exists() and model_path.stat().st_size > 0:
        return str(model_path)

    try:
        print(f"[Model] Downloading {model_key} model...")
        urlretrieve(MODEL_URLS[model_key], str(model_path))
    except Exception as exc:
        raise RuntimeError(
            f"Failed to download model '{model_key}' from {MODEL_URLS[model_key]}"
        ) from exc

    return str(model_path)
