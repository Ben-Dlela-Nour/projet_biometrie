# recognize_live.py
import cv2
import numpy as np
import pickle
from skimage.feature import local_binary_pattern

# Charger le modèle
with open('models/face_model.pkl', 'rb') as f:
    data = pickle.load(f)
svm     = data['svm']
encoder = data['encoder']

detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

def extract_lbp(image_gray):
    resized = cv2.resize(image_gray, (128, 128))
    lbp = local_binary_pattern(resized, P=8, R=1, method='uniform')
    hist, _ = np.histogram(lbp.ravel(), bins=59, range=(0, 59))
    hist = hist.astype(float)
    hist /= (hist.sum() + 1e-6)
    return hist

cap = cv2.VideoCapture(0)
SEUIL_CONFIANCE = 0.65  # en dessous → "Inconnu"

print("Reconnaissance en cours — Q pour quitter")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))

    for (x, y, w, h) in faces:
        face_gray = gray[y:y+h, x:x+w]
        feat      = extract_lbp(face_gray)
        proba     = svm.predict_proba([feat])[0]
        idx       = np.argmax(proba)
        confiance = proba[idx]

        if confiance >= SEUIL_CONFIANCE:
            nom    = encoder.inverse_transform([idx])[0]
            label  = f"{nom} ({confiance*100:.0f}%)"
            couleur = (0, 255, 0)   # vert = reconnu
        else:
            label  = f"Inconnu ({confiance*100:.0f}%)"
            couleur = (0, 0, 255)   # rouge = inconnu

        cv2.rectangle(frame, (x, y), (x+w, y+h), couleur, 2)
        cv2.putText(frame, label, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, couleur, 2)

    cv2.imshow('Reconnaissance Faciale — Projet 3', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()