import cv2
import mediapipe as mp
import numpy as np
import joblib
from collections import deque, Counter
import os

MODEL_FILE = "models/random_forest_model.pkl"
CAMERA_INDEX = 0
CONFIDENCE_LIMIT = 0.60  # Adjust this threshold if needed.
SMOOTHING_FRAMES = 10

if not os.path.exists(MODEL_FILE):
    raise SystemExit(
        f"Model not found: {MODEL_FILE}\n"
        "Collect at least two signs, then run trainmodel.py first."
    )

model = joblib.load(MODEL_FILE)
if not hasattr(model, "predict_proba"):
    raise SystemExit("This model does not support probability/confidence output.")

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    hands.close()
    raise SystemExit("Could not open webcam. Check your camera or change CAMERA_INDEX.")

recent_predictions = deque(maxlen=SMOOTHING_FRAMES)

try:
    while True:
        success, frame = cap.read()
        if not success:
            print("Could not read from webcam.")
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        sign_text = "Show your hand"
        confidence_text = "Confidence: --"
        bar_value = 0

        if result.multi_hand_landmarks:
            hand_landmarks = result.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
            )

            features = []
            for point in hand_landmarks.landmark:
                features.extend([point.x, point.y, point.z])

            probabilities = model.predict_proba([np.array(features)])[0]
            best_index = int(np.argmax(probabilities))
            predicted_sign = str(model.classes_[best_index])
            confidence = float(probabilities[best_index])
            bar_value = int(confidence * 100)

            recent_predictions.append(predicted_sign)
            stable_sign = Counter(recent_predictions).most_common(1)[0][0]

            if confidence >= CONFIDENCE_LIMIT:
                sign_text = stable_sign
            else:
                sign_text = "Uncertain"

            confidence_text = f"Confidence: {confidence * 100:.1f}%"

        # Information panel.
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 125), (0, 0, 0), -1)
        cv2.putText(frame, f"Predicted Sign: {sign_text}", (15, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2)
        cv2.putText(frame, confidence_text, (15, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # Confidence bar.
        x1, y1, x2, y2 = 15, 92, 315, 108
        cv2.rectangle(frame, (x1, y1), (x2, y2), (180, 180, 180), 1)
        fill_width = int((x2 - x1) * bar_value / 100)
        if fill_width > 0:
            cv2.rectangle(frame, (x1, y1), (x1 + fill_width, y2),
                          (0, 200, 0), -1)

        cv2.putText(frame, "Press Q to quit", (15, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow("Real-Time Sign Language Prediction", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    hands.close()
    cv2.destroyAllWindows()
