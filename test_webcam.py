# test_webcam.py
# Lancer avec : python test_webcam.py
# Quitter avec la touche Q

import cv2

# Charger le détecteur de visages (fourni avec OpenCV)
detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# Ouvrir la webcam (0 = webcam par défaut)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERREUR : impossible d'ouvrir la webcam")
    exit()

print("Webcam ouverte — appuyer sur Q pour quitter")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Erreur de lecture de la webcam")
        break

    # Convertir en niveaux de gris (détection plus rapide)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Détecter les visages
    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,   # zoom progressif pour chercher visages
        minNeighbors=5,    # robustesse (évite faux positifs)
        minSize=(60, 60)   # taille minimum du visage détecté
    )

    # Dessiner un rectangle autour de chaque visage
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, f'Visage detecte', (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Afficher le compteur de visages
    cv2.putText(frame, f'Visages: {len(faces)}', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    # Afficher la fenêtre
    cv2.imshow('Test Webcam - Projet 3', frame)

    # Quitter si Q est pressé
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Webcam fermée")