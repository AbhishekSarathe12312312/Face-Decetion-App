import cv2
import numpy as np
from tensorflow.keras.models import load_model

# -----------------------------
# Load face detection model
# -----------------------------
face_cascade = cv2.CascadeClassifier(
    r"C:\Users\ABHISHEK\Desktop\Major Project\Emotion_Detection_Project\haarcascade_frontalface_default.xml"
)

# -----------------------------
# Load emotion detection model
# -----------------------------
model = load_model(
    r"C:\Users\ABHISHEK\Desktop\Major Project\Emotion_Detection_Project\emotion_model.hdf5",
    compile=False
)

# -----------------------------
# Emotion labels and colors
# -----------------------------
emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
colors = {
    'Angry': (0, 0, 255),
    'Disgust': (0, 128, 0),
    'Fear': (128, 0, 128),
    'Happy': (0, 255, 0),
    'Sad': (255, 0, 0),
    'Surprise': (0, 255, 255),
    'Neutral': (255, 255, 255)
}

# -----------------------------
# Start webcam
# -----------------------------
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        face_roi = gray[y:y+h, x:x+w]
        face_roi = cv2.resize(face_roi, (64, 64))
        face_roi = face_roi.astype('float') / 255.0
        face_roi = np.expand_dims(face_roi, axis=-1)
        face_roi = np.expand_dims(face_roi, axis=0)

        predictions = model.predict(face_roi)
        max_index = np.argmax(predictions[0])
        emotion = emotions[max_index]
        confidence = predictions[0][max_index]

        # Draw face rectangle
        cv2.rectangle(frame, (x, y), (x+w, y+h), colors[emotion], 2)

        # Draw emotion name and confidence
        cv2.putText(
            frame,
            f'{emotion} ({confidence*100:.1f}%)',
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            colors[emotion],
            2
        )

        # Draw animated probability bar
        bar_x = x
        bar_y = y + h + 10
        total_width = w
        filled_width = int(total_width * confidence)

        # Outline
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + total_width, bar_y + 10), (255, 255, 255), 1)
        # Fill bar
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + filled_width, bar_y + 10), colors[emotion], -1)

    cv2.imshow('Advanced Emotion Detection', frame)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()