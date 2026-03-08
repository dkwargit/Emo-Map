import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from mp_tasks_models import ensure_model

class FaceDetector:
    def __init__(self, min_conf=0.5):
        model_path = ensure_model("face_detector", "blaze_face_short_range.tflite")
        options = vision.FaceDetectorOptions(
            base_options=python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.IMAGE,
            min_detection_confidence=min_conf,
        )
        self.detector = vision.FaceDetector.create_from_options(options)

    def detect(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.detector.detect(mp_image)

        if not result.detections:
            return None

        bbox = result.detections[0].bounding_box
        return (bbox.origin_x, bbox.origin_y, bbox.width, bbox.height)
    


