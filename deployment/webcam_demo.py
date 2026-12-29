import os
import cv2
import numpy as np
import tensorflow as tf

# LOAD MODEL
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model = tf.keras.models.load_model(
    os.path.join(BASE_DIR, "saved_models", "best_mobilenet.keras")
)

# CLASS NAMES
classes = ["helmet", "no_helmet"]

# START WEBCAM
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam (camera index 0).")

IMG_SIZE = 224
cv2.namedWindow("PPE Detection")
while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Convert BGR (OpenCV) to RGB (Keras/MobileNetV2) and resize for model
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(rgb_frame, (IMG_SIZE, IMG_SIZE))

    img = img / 255.0

    img = np.expand_dims(img, axis=0)

    # Prediction
    prediction = model.predict(img, verbose=0)

    confidence = prediction[0][0]

    if confidence > 0.5:
        label = "NO HELMET"
        color = (0, 0, 255)
        score = confidence
    else:
        label = "HELMET"
        color = (0, 255, 0)
        score = 1 - confidence

    text = f"{label}: {score:.2f}"

    # Draw label
    cv2.putText(
        frame,
        text,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        color,
        2
    )

    cv2.imshow("PPE Detection", frame)

    # Press q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()