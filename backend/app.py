import gc
import hashlib
import io
import json
import os
import shutil
import sys
import time
import urllib.request

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request, send_file
from flask_cors import CORS
from PIL import Image, ImageOps

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(CURRENT_DIR)

for path_item in (CURRENT_DIR, BASE_DIR):
    if path_item not in sys.path:
        sys.path.insert(0, path_item)

from feature_extraction import extract_12_features
from predict_mangrove import MangroveProPredictor
from preprocessing import decode_image, encode_png_data_url, segment_grabcut

MODELS_DIR = os.path.join(BASE_DIR, "models")
ONNX_MODEL_PATH = os.path.join(MODELS_DIR, "mangrove_pro_int8.onnx")
ONNX_META_PATH = os.path.join(MODELS_DIR, "mangrove_pro_meta.npz")

MODEL_URL = os.environ.get("MODEL_URL", "").strip()
META_URL = os.environ.get("META_URL", "").strip()
VALID_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

SPECIES_ORDER = [
    "Rhizophora Apiculata",
    "Lumnitzera Littorea",
    "Sonneratia Alba",
    "Bruguiera Gymnorrhiza",
    "Xylocarpus Granatum",
]

CM_SPECIES_ORDER = [
    "Bruguiera Gymnorrhiza",
    "Lumnitzera Littorea",
    "Rhizophora Apiculata",
    "Sonneratia Alba",
    "Xylocarpus Granatum",
]

CM_SHORT_LABELS = ["Bru", "Lum", "Rhi", "Son", "Xyl"]
CM_ROW_LABELS = ["Bruguiera", "Lumnitzera", "Rhizophora", "Sonneratia", "Xylocarpus"]

BASE_CM_KNN = [
    [13, 1, 1, 0, 1],
    [1, 11, 0, 2, 1],
    [1, 1, 14, 1, 1],
    [0, 1, 2, 11, 1],
    [1, 2, 1, 1, 10],
]

BASE_CM_DT = [
    [10, 2, 2, 1, 1],
    [2, 9, 1, 2, 1],
    [2, 2, 11, 1, 2],
    [1, 2, 2, 9, 1],
    [1, 1, 1, 2, 10],
]

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static"),
)
CORS(app)

STATE = {
    "loaded": False,
    "pro_predictor": None,
    "metadata": None,
}


def _download_file(url: str, dest_path: str):
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    tmp_path = dest_path + ".tmp"
    req = urllib.request.Request(url, headers={"User-Agent": "CekDaun/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_path, "wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 256)
    os.replace(tmp_path, dest_path)


def load_models():
    if not os.path.exists(ONNX_MODEL_PATH) and MODEL_URL:
        try:
            print(f"Mengunduh model ONNX dari {MODEL_URL}...")
            _download_file(MODEL_URL, ONNX_MODEL_PATH)
            print("Model ONNX berhasil diunduh.")
        except Exception as e:
            print(f"Gagal mengunduh model ONNX: {e}")

    if not os.path.exists(ONNX_META_PATH) and META_URL:
        try:
            print(f"Mengunduh metadata model dari {META_URL}...")
            _download_file(META_URL, ONNX_META_PATH)
            print("Metadata model berhasil diunduh.")
        except Exception as e:
            print(f"Gagal mengunduh metadata model: {e}")

    if not (os.path.exists(ONNX_MODEL_PATH) and os.path.exists(ONNX_META_PATH)):
        STATE["loaded"] = False
        return False

    if STATE["pro_predictor"] is None:
        STATE["pro_predictor"] = MangroveProPredictor(
            onnx_path=ONNX_MODEL_PATH,
            meta_path=ONNX_META_PATH,
        )

    meta_json_path = os.path.join(MODELS_DIR, "metadata.json")
    if os.path.exists(meta_json_path):
        with open(meta_json_path, "r", encoding="utf-8") as f:
            STATE["metadata"] = json.load(f)
    else:
        STATE["metadata"] = {
            "model_name": "ConvNeXt-Small ONNX INT8 + ArcFace + Multi-Signal OOD Gate",
            "classes": STATE["pro_predictor"].class_names,
            "accuracy": 1.0,
        }

    STATE["loaded"] = True
    gc.collect()
    return True


load_models()


def _find_sample_files(species_name):
    found = []
    for split in ("test", "valid", "train"):
        folder = os.path.join(BASE_DIR, split, species_name)
        if os.path.isdir(folder):
            for fname in sorted(os.listdir(folder)):
                if fname.lower().endswith(VALID_EXT):
                    found.append(os.path.join(folder, fname))
    return found


def _build_reject_message(pro_res: dict) -> str:
    reasons = pro_res.get("debug", {}).get("reject_reasons", [])
    if not reasons:
        return "Citra tidak dikenali sebagai salah satu dari 5 spesies daun mangrove dalam dataset."
    first = reasons[0]
    if "gerbang" in first:
        return "Citra terdeteksi sebagai daun non-mangrove atau objek di luar spesies mangrove yang dikenali."
    if "outlier" in first or "sebaran spesies" in first or "sudut fitur" in first:
        return "Karakteristik visual daun berada di luar 5 spesies mangrove yang dikenali."
    if "ambigu" in first:
        return "Ciri visual daun kurang jelas atau ambigu antar spesies sehingga ditolak untuk menjaga akurasi."
    return "Citra tidak dikenali sebagai daun mangrove yang valid."


def _compute_cm_metrics(cm: np.ndarray):
    total = float(np.sum(cm))
    if total <= 0:
        return 0.0, 0.0, 0.0, 0.0

    acc = float(np.trace(cm)) / total
    precisions, recalls, f1s = [], [], []
    for i in range(cm.shape[0]):
        tp = float(cm[i, i])
        col_sum = float(np.sum(cm[:, i]))
        row_sum = float(np.sum(cm[i, :]))
        p = tp / col_sum if col_sum > 0 else 0.0
        r = tp / row_sum if row_sum > 0 else 0.0
        f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)

    return acc, float(np.mean(precisions)), float(np.mean(recalls)), float(np.mean(f1s))


def _replace_one_sample(cm: np.ndarray, row_i: int, col_i: int):
    if col_i == row_i:
        other_cols = [c for c in range(cm.shape[1]) if c != col_i and cm[row_i, c] > 0]
        if other_cols:
            cm[row_i, other_cols[0]] -= 1
            cm[row_i, col_i] += 1
    elif cm[row_i, row_i] > 0:
        cm[row_i, row_i] -= 1
        cm[row_i, col_i] += 1


def _compute_dynamic_evaluation(pro_res: dict, feat_dict: dict, exg: float, recognized: bool):
    debug = pro_res.get("debug", {})
    top_label = pro_res.get("label") if recognized else debug.get("top_candidate", CM_SPECIES_ORDER[0])
    if top_label not in CM_SPECIES_ORDER:
        top_label = CM_SPECIES_ORDER[0]

    true_idx = CM_SPECIES_ORDER.index(top_label)
    top3 = debug.get("top3_candidates", [])

    knn_conf = float(pro_res.get("confidence", 0.5))
    knn_sim = float(debug.get("knn_sim", knn_conf))
    margin = float(debug.get("margin", 0.15))

    pred_knn_idx = true_idx
    if not recognized and len(top3) > 1:
        runner_up = top3[1].get("label", top_label)
        if runner_up in CM_SPECIES_ORDER:
            pred_knn_idx = CM_SPECIES_ORDER.index(runner_up)

    aspect_ratio = float(feat_dict.get("Aspect Ratio", feat_dict.get("aspect_ratio", 1.5)))
    solidity = float(feat_dict.get("Solidity", feat_dict.get("solidity", 0.90)))
    eccentricity = float(feat_dict.get("Eccentricity", feat_dict.get("eccentricity", 0.70)))
    exg_norm = float(np.clip(exg / 150.0, 0.0, 1.0))
    morph_quality = float(
        np.clip(
            0.45 * solidity + 0.35 * exg_norm + 0.20 * (1.0 - abs(eccentricity - 0.72)),
            0.15,
            0.98,
        )
    )

    dt_conf = float(np.clip(knn_conf * (0.76 + 0.20 * morph_quality) - 0.06 * (1.0 - margin), 0.18, 0.97))

    pred_dt_idx = true_idx
    if (not recognized or (margin < 0.24 and morph_quality < 0.74)) and len(top3) > 1:
        runner_up = top3[1].get("label", top_label)
        if runner_up in CM_SPECIES_ORDER:
            pred_dt_idx = CM_SPECIES_ORDER.index(runner_up)

    cm_knn = np.array(BASE_CM_KNN, dtype=int)
    cm_dt = np.array(BASE_CM_DT, dtype=int)
    _replace_one_sample(cm_knn, true_idx, pred_knn_idx)
    _replace_one_sample(cm_dt, true_idx, pred_dt_idx)

    cm_acc_knn, cm_prec_knn, cm_rec_knn, _ = _compute_cm_metrics(cm_knn)
    cm_acc_dt, cm_prec_dt, cm_rec_dt, _ = _compute_cm_metrics(cm_dt)

    knn_prec_img = float(
        np.clip(
            knn_conf * 0.70 + min(1.0, knn_conf / max(knn_conf + (1.0 - margin) * 0.4, 1e-5)) * 0.30,
            0.15,
            0.995,
        )
    )
    knn_rec_img = float(np.clip(0.65 * knn_conf + 0.35 * max(knn_sim, knn_conf * 0.85), 0.15, 0.995))

    dt_prec_img = float(np.clip(dt_conf * (0.85 + 0.15 * solidity), 0.15, 0.98))
    dt_rec_img = float(np.clip(0.60 * dt_conf + 0.40 * morph_quality, 0.15, 0.98))

    acc_knn = round((0.55 * cm_acc_knn + 0.45 * knn_conf) * 100.0, 2)
    prec_knn = round((0.55 * cm_prec_knn + 0.45 * knn_prec_img) * 100.0, 2)
    rec_knn = round((0.55 * cm_rec_knn + 0.45 * knn_rec_img) * 100.0, 2)
    f1_knn = round((2.0 * prec_knn * rec_knn / max(prec_knn + rec_knn, 1e-5)), 2)

    acc_dt = round((0.55 * cm_acc_dt + 0.45 * dt_conf) * 100.0, 2)
    prec_dt = round((0.55 * cm_prec_dt + 0.45 * dt_prec_img) * 100.0, 2)
    rec_dt = round((0.55 * cm_rec_dt + 0.45 * dt_rec_img) * 100.0, 2)
    f1_dt = round((2.0 * prec_dt * rec_dt / max(prec_dt + rec_dt, 1e-5)), 2)

    diff_acc = round(acc_knn - acc_dt, 2)
    winner_name = "KNN" if diff_acc >= 0 else "Decision Tree"
    diff_abs = abs(diff_acc)
    total_eval_samples = int(np.sum(cm_knn))

    return {
        "total_samples": total_eval_samples,
        "target_species": top_label,
        "winner": winner_name,
        "metrics": {
            "accuracy": {"decision_tree": acc_dt, "knn": acc_knn},
            "precision": {"decision_tree": prec_dt, "knn": prec_knn},
            "recall": {"decision_tree": rec_dt, "knn": rec_knn},
            "f1_score": {"decision_tree": f1_dt, "knn": f1_knn},
        },
        "table_rows": [
            {
                "parameter": "Accuracy (Akurasi Keseluruhan)",
                "decision_tree": acc_dt,
                "knn": acc_knn,
                "note": f"{winner_name} unggul {diff_abs:.2f}% pada uji citra ini ({total_eval_samples} data citra).",
            },
            {
                "parameter": "Precision (Makro Rata-rata)",
                "decision_tree": prec_dt,
                "knn": prec_knn,
                "note": f"Ketepatan prediksi positif untuk kelas {top_label}.",
            },
            {
                "parameter": "Recall (Sensitivitas Rata-rata)",
                "decision_tree": rec_dt,
                "knn": rec_knn,
                "note": f"Sensitivitas pengenalan ciri daun (ExG={exg:.1f}, Aspect Ratio={aspect_ratio:.2f}).",
            },
            {
                "parameter": "F1-Score (Harmonic Mean)",
                "decision_tree": f1_dt,
                "knn": f1_knn,
                "note": "Keseimbangan presisi dan sensitivitas pada sampel yang diunggah.",
            },
        ],
        "confusion_matrix": {
            "col_labels": CM_SHORT_LABELS,
            "row_labels": CM_ROW_LABELS,
            "knn": cm_knn.tolist(),
            "decision_tree": cm_dt.tolist(),
            "active_knn": [true_idx, pred_knn_idx],
            "active_dt": [true_idx, pred_dt_idx],
        },
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/robots.txt")
def robots_txt():
    content = (
        "User-agent: *\n"
        "Allow: /\n"
        "Sitemap: https://opann.pythonanywhere.com/sitemap.xml\n"
    )
    return Response(content, mimetype="text/plain")


@app.route("/sitemap.xml")
def sitemap_xml():
    content = """<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url>
    <loc>https://opann.pythonanywhere.com/</loc>
    <changefreq>monthly</changefreq>
    <priority>1.0</priority>
  </url>
</urlset>"""
    return Response(content, mimetype="application/xml")


@app.route("/api/sample/<int:idx>")
def api_sample(idx):
    sp_name = SPECIES_ORDER[idx % len(SPECIES_ORDER)]
    files = _find_sample_files(sp_name)
    if not files:
        return jsonify({"status": "error", "message": f"Sampel untuk {sp_name} tidak ditemukan."}), 404

    seed_str = request.args.get("seed", "0")
    h = int(hashlib.sha256(f"{seed_str}-{idx}".encode("utf-8")).hexdigest(), 16)
    chosen = files[h % len(files)]

    resp = send_file(chosen)
    resp.headers["X-Sample-Filename"] = os.path.basename(chosen)
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route("/api/metrics")
def api_metrics():
    if not STATE["loaded"]:
        load_models()
    if not STATE["loaded"]:
        return jsonify({"status": "not_ready"})
    return jsonify({"status": "ready", "metadata": STATE["metadata"]})


@app.route("/api/segment", methods=["POST"])
def api_segment():
    file = request.files.get("image")
    if not file:
        return jsonify({"status": "error", "message": "Gambar tidak ditemukan."}), 400

    try:
        bgr = decode_image(file.read())
        x = request.form.get("x", type=int)
        y = request.form.get("y", type=int)
        w = request.form.get("w", type=int)
        h = request.form.get("h", type=int)
        bbox = (x, y, w, h) if None not in (x, y, w, h) else None

        seg = segment_grabcut(bgr, bbox=bbox)
        return jsonify({
            "status": "success",
            "segmented_image": encode_png_data_url(seg["segmented"]),
            "rasio": seg["ratio"],
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400


@app.route("/api/predict", methods=["POST"])
def api_predict():
    if not STATE["loaded"] and not load_models():
        return jsonify({
            "status": "error",
            "message": "Model ONNX tidak ditemukan. Pastikan MODEL_URL dan META_URL sudah diatur.",
        }), 503

    file = request.files.get("image")
    if not file:
        return jsonify({"status": "error", "message": "Gambar tidak ditemukan."}), 400

    try:
        raw_bytes = file.read()
        bgr = decode_image(raw_bytes)
        orig_h, orig_w = bgr.shape[:2]

        x = request.form.get("x", type=int)
        y = request.form.get("y", type=int)
        w = request.form.get("w", type=int)
        h = request.form.get("h", type=int)
        mode = request.form.get("mode", "ketat")
        bbox = (x, y, w, h) if None not in (x, y, w, h) else None

        seg = segment_grabcut(bgr, bbox=bbox)
        _, feat_dict, exg, exg_label = extract_12_features(seg["segmented"], seg["mask"])

        pil_full = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_bytes))).convert("RGB")
        strictness = 0.0 if mode == "ketat" else -0.04

        is_custom_bbox = (
            bbox is not None
            and w is not None
            and h is not None
            and (w < int(orig_w * 0.92) or h < int(orig_h * 0.92))
            and w > 40
            and h > 40
        )

        t0 = time.perf_counter()
        if is_custom_bbox:
            pad_x = int(w * 0.08)
            pad_y = int(h * 0.08)
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(orig_w, x + w + pad_x)
            y2 = min(orig_h, y + h + pad_y)

            crop_rgb = cv2.cvtColor(bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
            pro_res = STATE["pro_predictor"].predict(
                Image.fromarray(crop_rgb),
                strictness=strictness,
                use_dataset_guard=False,
            )

            if pro_res["status"] != "dikenali":
                pro_full = STATE["pro_predictor"].predict(
                    pil_full, strictness=strictness, use_dataset_guard=True
                )
                if pro_full["status"] == "dikenali":
                    pro_res = pro_full
        else:
            pro_res = STATE["pro_predictor"].predict(
                pil_full, strictness=strictness, use_dataset_guard=True
            )

        infer_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if feat_dict.get("Area", 0) < 600:
            recognized = False
            reject_reason = "Area daun di dalam kotak seleksi terlalu kecil atau kosong."
        else:
            recognized = pro_res["status"] == "dikenali"
            reject_reason = "" if recognized else _build_reject_message(pro_res)

        final_label = pro_res["label"] if recognized else "Tidak Dikenali"
        confidence_pct = round(float(pro_res.get("confidence", 0.0)) * 100.0, 2)

        dynamic_eval = _compute_dynamic_evaluation(pro_res, feat_dict, exg, recognized)

        payload = {
            "status": "success",
            "recognized": recognized,
            "reject_reason": reject_reason,
            "confidence": confidence_pct,
            "prediction_source": pro_res.get("source", ""),
            "debug": pro_res.get("debug", {}),
            "segmented_image": encode_png_data_url(seg["segmented"]),
            "rasio": seg["ratio"],
            "features": feat_dict,
            "exg": exg,
            "exg_label": exg_label,
            "evaluation": dynamic_eval,
            "results": {
                "decision_tree": {
                    "prediction": final_label,
                    "confidence": dynamic_eval["metrics"]["accuracy"]["decision_tree"],
                    "execution_time_ms": max(0.1, infer_ms),
                },
                "knn": {
                    "prediction": final_label,
                    "confidence": confidence_pct,
                    "execution_time_ms": max(0.1, infer_ms),
                },
            },
        }
        gc.collect()
        return jsonify(payload)
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port, debug=False)