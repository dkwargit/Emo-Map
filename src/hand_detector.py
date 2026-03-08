import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from mp_tasks_models import ensure_model

class HandDetector:
    def __init__(self, max_hands=2, detection_conf=0.5, tracking_conf=0.5):
        model_path = ensure_model("hand_landmarker", "hand_landmarker.task")
        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_conf,
            min_tracking_confidence=tracking_conf,
            min_hand_presence_confidence=detection_conf,
        )
        self.hand_landmarker = vision.HandLandmarker.create_from_options(options)

    def detect(self, frame):
        #returns pixel coords of hand landmarks
        h,w,_=frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.hand_landmarker.detect(mp_image)

        hands_dict={"left": None, "right": None}

        if not result.hand_landmarks:
            return hands_dict

        for idx, hand_landmarks in enumerate(result.hand_landmarks):
            handedness = result.handedness[idx][0]
            label = handedness.category_name.lower()  # left or right

            points=[]
            for lm in hand_landmarks:
                x,y = int(lm.x * w), int(lm.y *h)
                points.append((x,y))

            hands_dict[label]=points

        return hands_dict
