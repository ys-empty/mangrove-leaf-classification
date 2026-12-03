import json
import os
import sys
from datetime import datetime

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(CURRENT_DIR)
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from feature_extraction import FEATURE_NAMES_12, extract_12_features
from preprocessing import decode_image, segment_grabcut

TRAIN_DIR = os.path.join(BASE_DIR, "train")
VALID_DIR = os.path.join(BASE_DIR, "valid")
TEST_DIR = os.path.join(BASE_DIR, "test")
MODELS_DIR = os.path.join(BASE_DIR, "models")
VALID_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def _extract_split(folder, label_name):
    X, y = [], []
    counts = {}
    if not os.path.isdir(folder):
        return X, y, counts

    classes = sorted(d for d in os.listdir(folder) if os.path.isdir(os.path.join(folder, d)))
    print(f"Mengekstrak 12 fitur dari '{label_name}/'...")
    for cls in classes:
        cls_dir = os.path.join(folder, cls)
        files = [f for f in sorted(os.listdir(cls_dir)) if f.lower().endswith(VALID_EXT)]
        ok = 0
        for fname in files:
            fpath = os.path.join(cls_dir, fname)
            try:
                bgr = decode_image(fpath)
                seg = segment_grabcut(bgr)
                vec, _, _, _ = extract_12_features(seg["segmented"], seg["mask"])
                X.append(vec)
                y.append(cls)
                ok += 1
            except Exception as e:
                print(f"  [Lewati] {label_name}/{cls}/{fname}: {e}")
        counts[cls] = ok
        print(f"  - {cls}: {ok} gambar")
    return X, y, counts


def train_and_save():
    X_tr, y_tr, tr_cnt = _extract_split(TRAIN_DIR, "train")
    X_va, y_va, va_cnt = _extract_split(VALID_DIR, "valid")
    X_te, y_te, te_cnt = _extract_split(TEST_DIR, "test")

    if not X_tr or not X_te:
        raise RuntimeError("Pastikan folder train/ dan test/ berisi 5 subfolder spesies daun mangrove.")

    if X_va:
        X_tr.extend(X_va)
        y_tr.extend(y_va)

    X_train = np.array(X_tr, dtype=np.float64)
    y_train_raw = np.array(y_tr)
    X_test = np.array(X_te, dtype=np.float64)
    y_test_raw = np.array(y_te)

    le = LabelEncoder()
    y_train = le.fit_transform(y_train_raw)
    classes = le.classes_.tolist()

    mask_valid = np.isin(y_test_raw, le.classes_)
    X_test = X_test[mask_valid]
    y_test = le.transform(y_test_raw[mask_valid])

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    dt_model = DecisionTreeClassifier(max_depth=15, random_state=42)
    knn_model = KNeighborsClassifier(n_neighbors=min(5, len(X_train_sc)))

    dt_model.fit(X_train_sc, y_train)
    knn_model.fit(X_train_sc, y_train)

    def eval_model(model):
        pred = model.predict(X_test_sc)
        return {
            "accuracy": round(float(accuracy_score(y_test, pred)) * 100, 2),
            "precision": round(float(precision_score(y_test, pred, average="macro", zero_division=0)) * 100, 2),
            "recall": round(float(recall_score(y_test, pred, average="macro", zero_division=0)) * 100, 2),
            "f1_score": round(float(f1_score(y_test, pred, average="macro", zero_division=0)) * 100, 2),
            "confusion_matrix": confusion_matrix(y_test, pred, labels=list(range(len(classes)))).tolist(),
        }

    dt_metrics = eval_model(dt_model)
    knn_metrics = eval_model(knn_model)

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(dt_model, os.path.join(MODELS_DIR, "decision_tree.joblib"))
    joblib.dump(knn_model, os.path.join(MODELS_DIR, "knn.joblib"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.joblib"))
    joblib.dump(le, os.path.join(MODELS_DIR, "label_encoder.joblib"))

    class_counts = {
        c: tr_cnt.get(c, 0) + va_cnt.get(c, 0) + te_cnt.get(c, 0)
        for c in classes
    }

    metadata = {
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "feature_count": 12,
        "feature_names": FEATURE_NAMES_12,
        "classes": classes,
        "class_counts": class_counts,
        "total_samples": int(len(X_train) + len(X_test)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "decision_tree": dt_metrics,
        "knn": knn_metrics,
    }

    with open(os.path.join(MODELS_DIR, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print("\n=== Hasil Evaluasi 12 Fitur ===")
    print(f"Decision Tree | Akurasi: {dt_metrics['accuracy']}% | F1: {dt_metrics['f1_score']}%")
    print(f"KNN (K=5)     | Akurasi: {knn_metrics['accuracy']}% | F1: {knn_metrics['f1_score']}%")
    print(f"Model berhasil disimpan ke: {MODELS_DIR}")


if __name__ == "__main__":
    train_and_save()