import cv2
import joblib
import sklearn
from util import get_face_landmarks

# Define emotions (must match training labels order)
EMOTIONS = ["happy", "sad", "surprise"]


def test_emotion_model(model_file="model.pkl", camera_index=0):
    print(f"📝 Loading model from {model_file}")
    print(f"📝 Current scikit-learn version: {sklearn.__version__}")

    # Load trained model safely
    try:
        model = joblib.load(model_file)
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return

    # Open webcam
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("❌ Error: Could not open webcam.")
        return

    print("🎥 Webcam started. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠️ Failed to read frame.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frame_rgb = cv2.merge([gray, gray, gray])

        # Extract landmarks
        face_landmarks = get_face_landmarks(frame_rgb, draw=True, static_image_mode=False)

        if face_landmarks and isinstance(face_landmarks, (list, tuple)):
            try:
                prediction = model.predict([face_landmarks])
                emotion = EMOTIONS[int(prediction[0])]
                cv2.putText(frame, f"Emotion: {emotion}", (10, frame.shape[0] - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
            except Exception as e:
                cv2.putText(frame, "⚠️ Prediction error", (10, frame.shape[0] - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                print(f"Error during prediction: {e}")
        else:
            cv2.putText(frame, "No face detected", (10, frame.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

        cv2.imshow("Emotion Recognition", frame)

        if cv2.waitKey(25) & 0xFF == ord('q'):
            print("👋 Exiting...")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    test_emotion_model()

