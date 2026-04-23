# collect_dataset.py
# Usage : python collect_dataset.py yasmine
# Capture 30 photos de la personne pour l'entraînement

import cv2
import os
import sys

if len(sys.argv) < 2:
    print("Usage: python collect_dataset.py <prenom>")
    exit()

name = sys.argv[1]
save_dir = f"dataset/{name}"
os.makedirs(save_dir, exist_ok=True)

detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

cap = cv2.VideoCapture(0)
count = 0
MAX_PHOTOS = 30

print(f"Capture pour {name} — regarder la caméra — 30 photos automatiques")

while count < MAX_PHOTOS:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))

    for (x, y, w, h) in faces:
        face_crop = gray[y:y+h, x:x+w]
        face_resized = cv2.resize(face_crop, (128, 128))
        path = f"{save_dir}/{count:03d}.jpg"
        cv2.imwrite(path, face_resized)
        count += 1
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, f'Photo {count}/{MAX_PHOTOS}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow('Collecte dataset', frame)
    if cv2.waitKey(100) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"Terminé — {count} photos sauvegardées dans {save_dir}/")