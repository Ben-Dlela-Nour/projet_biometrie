# train_model.py
import cv2
import os
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from skimage.feature import local_binary_pattern
import pickle

# ── 1. Extraction features LBP ──────────────────────────────────────────────
def extract_lbp(image_gray):
    resized = cv2.resize(image_gray, (128, 128))
    lbp = local_binary_pattern(resized, P=8, R=1, method='uniform')
    hist, _ = np.histogram(lbp.ravel(), bins=59, range=(0, 59))
    hist = hist.astype(float)
    hist /= (hist.sum() + 1e-6)
    return hist

# ── 2. Chargement du dataset ─────────────────────────────────────────────────
def load_dataset(dataset_dir='dataset'):
    features, labels = [], []
    persons = os.listdir(dataset_dir)
    print(f"Personnes trouvées : {persons}")

    for person in persons:
        person_dir = os.path.join(dataset_dir, person)
        if not os.path.isdir(person_dir):
            continue
        images = [f for f in os.listdir(person_dir) if f.endswith('.jpg')]
        print(f"  {person} : {len(images)} photos")
        for img_file in images:
            img_path = os.path.join(person_dir, img_file)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            feat = extract_lbp(img)
            features.append(feat)
            labels.append(person)

    return np.array(features), np.array(labels)

# ── 3. Entraînement ──────────────────────────────────────────────────────────
print("Chargement des données...")
X, y = load_dataset('dataset')
print(f"Total : {len(X)} images, {len(set(y))} personnes")

# Encodage des labels (nour→0, tasnim→1, ilef→2)
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)
print(f"Classes : {encoder.classes_}")

# Split train/test (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)
print(f"Entraînement : {len(X_train)} | Test : {len(X_test)}")

# Entraîner le SVM
print("\nEntraînement SVM en cours...")
svm = SVC(kernel='rbf', C=10, gamma='scale', probability=True)
svm.fit(X_train, y_train)

# ── 4. Évaluation ────────────────────────────────────────────────────────────
print("\n── Résultats ──────────────────────────────")
y_pred = svm.predict(X_test)
print(classification_report(y_test, y_pred, target_names=encoder.classes_))

# ── 5. Sauvegarde du modèle ──────────────────────────────────────────────────
os.makedirs('models', exist_ok=True)
model_data = {'svm': svm, 'encoder': encoder}
with open('models/face_model.pkl', 'wb') as f:
    pickle.dump(model_data, f)

print("Modèle sauvegardé dans models/face_model.pkl")