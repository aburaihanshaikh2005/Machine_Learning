
import cv2
import mediapipe as mp
import csv
import os

# ---------------- SETTINGS ----------------
DATA_FILE = "dataset/alphabet_data.csv"
CAMERA_INDEX = 0
# ------------------------------------------

os.makedirs("dataset", exist_ok=True)

# Enter one sign
label = input("Enter ONE alphabet/sign to collect (A-Z): ").strip().upper()

if len(label) != 1 or label not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
    raise SystemExit("Invalid label. Enter one letter from A to Z.")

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
    raise SystemExit("Could not open webcam. Check your camera.")

saved = False

print("\nSign:", label)
print("Press S to save ONE sample.")
print("Press Q to exit without saving.")

try:
    while True:

        success, frame = cap.read()

        if not success:
            print("Could not read from webcam.")
            break

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        feature_row = None

        if result.multi_hand_landmarks:

            hand_landmarks = result.multi_hand_landmarks[0]

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            feature_row = []

            for point in hand_landmarks.landmark:
                feature_row.extend([
                    point.x,
                    point.y,
                    point.z
                ])

        # Display information
        cv2.rectangle(
            frame,
            (0, 0),
            (frame.shape[1], 115),
            (0, 0, 0),
            -1
        )

        cv2.putText(
            frame,
            f"Sign: {label}",
            (15, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 255),
            2
        )

        if feature_row is not None:
            status = "Hand detected - Press S to save"
            color = (0, 255, 0)
        else:
            status = "Show your hand"
            color = (0, 0, 255)

        cv2.putText(
            frame,
            status,
            (15, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

        cv2.imshow("Sign Language Data Collection", frame)

        key = cv2.waitKey(1) & 0xFF

        # Save exactly ONE sample and exit
        if key == ord('s'):

            if feature_row is not None:

                with open(DATA_FILE, "a", newline="") as file:

                    writer = csv.writer(file)

                    writer.writerow([label] + feature_row)

                saved = True

                print("\nSUCCESS!")
                print(f"One sample of sign {label} saved.")
                print("Camera will now close.")

                break

            else:
                print("No hand detected. Sample not saved.")

        # Exit without saving
        elif key == ord('q'):
            print("\nExited without saving.")
            break

finally:
    cap.release()
    hands.close()
    cv2.destroyAllWindows()

if saved:
    print(f"\nData saved successfully for sign: {label}")
    print("Run collect_data.py again to collect another sample.")
