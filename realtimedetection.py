import cv2
from keras.models import model_from_json
import numpy as np
from collections import deque

# Load model
json_file = open("emotiondetector.json", "r")
model_json = json_file.read()
json_file.close()
model = model_from_json(model_json)
model.load_weights("emotiondetector.h5")

# Face detector
haar_file = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
face_cascade = cv2.CascadeClassifier(haar_file)

# Feature extraction
def extract_features(image):
    feature = np.array(image)
    feature = feature.reshape(1,48,48,1)
    return feature/255.0

# Webcam
webcam = cv2.VideoCapture(0)

# Labels
labels = {0:'angry', 1:'disgust', 2:'fear', 3:'happy', 4:'neutral', 5:'sad', 6:'surprise'}

# Colors for each emotion
colors = {
    'happy': (0,255,0),
    'sad': (255,0,0),
    'angry': (0,0,255),
    'surprise': (0,255,255),
    'neutral': (200,200,200),
    'fear': (255,255,0),
    'disgust': (255,0,255)
}

# Smooth predictions
pred_history = deque(maxlen=5)

while True:
    i, im = webcam.read()
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    try:
        for (p, q, r, s) in faces:
            image = gray[q:q+s, p:p+r]
            image = cv2.resize(image, (48,48))

            img = extract_features(image)
            pred = model.predict(img)
            prediction_label = labels[pred.argmax()]

            # Smooth label
            pred_history.append(prediction_label)
            prediction_label = max(set(pred_history), key=pred_history.count)

            color = colors.get(prediction_label, (255,255,255))

            # Face box
            cv2.rectangle(im, (p,q), (p+r,q+s), color, 2)

            # Label text (no background)
            cv2.putText(im, prediction_label, (p-10, q-10),
                        cv2.FONT_HERSHEY_COMPLEX_SMALL, 2, color, 2)

        cv2.imshow("Emotion Detector", im)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    except cv2.error:
        pass

webcam.release()
cv2.destroyAllWindows()