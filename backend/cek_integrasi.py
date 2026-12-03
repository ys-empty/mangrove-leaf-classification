import io
import os
import sys

import numpy as np
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.join(BASE_DIR, "backend")
sys.path.insert(0, BACKEND_DIR)
from backend import app as backend_app

client = backend_app.app.test_client()

print("=== 1. CEK MODEL YANG DIMUAT ===")
assert backend_app.STATE["loaded"], "GAGAL: Model belum dimuat."
assert backend_app.STATE["pro_predictor"] is not None, "GAGAL: MangroveProPredictor tidak aktif."
print("OK -> Bundel ConvNeXt-ArcFace aktif:", backend_app.PRO_BUNDLE_PATH)

print("\n=== 2. CEK ENDPOINT /api/metrics ===")
res_metrics = client.get("/api/metrics")
data_metrics = res_metrics.get_json()
assert res_metrics.status_code == 200 and data_metrics.get("status") == "ready", f"GAGAL metrics: {data_metrics}"
print("OK -> /api/metrics status:", data_metrics["status"])

print("\n=== 3. CEK PREDIKSI 5 SPESIES VIA /api/sample + /api/predict ===")
for idx, expected_species in enumerate(backend_app.SPECIES_ORDER):
    res_sample = client.get(f"/api/sample/{idx}")
    assert res_sample.status_code == 200, f"GAGAL ambil sampel {expected_species}"

    res_pred = client.post(
        "/api/predict",
        data={
            "image": (io.BytesIO(res_sample.data), f"sample_{idx}.jpg"),
            "mode": "ketat",
        },
        content_type="multipart/form-data",
    )
    payload = res_pred.get_json()
    assert res_pred.status_code == 200 and payload.get("status") == "success", f"GAGAL predict: {payload}"

    dt_pred = payload["results"]["decision_tree"]["prediction"]
    knn_pred = payload["results"]["knn"]["prediction"]
    src = payload.get("prediction_source", "")
    conf = payload.get("confidence", 0)

    assert payload["recognized"] is True, f"GAGAL: {expected_species} malah ditolak."
    assert dt_pred == expected_species and knn_pred == expected_species, (
        f"SALAH TEBAK: harusnya {expected_species}, hasil DT={dt_pred}, KNN={knn_pred}"
    )
    assert src != "", "GAGAL: field prediction_source kosong (bukan dari model baru)."
    print(f"OK -> {expected_species:23s} | Hasil: {dt_pred:23s} | Conf: {conf}% | Sumber: {src}")

print("\n=== 4. CEK PENOLAKAN NON-MANGROVE ===")
# Cari gambar di folder non-mangrove jika ada, jika tidak buat gambar sintetis non-daun
non_mangrove_bytes = None
for folder_name in ("non_mangrove", "bukan_mangrove", "negative", "ood", "non-mangrove"):
    folder_path = os.path.join(BASE_DIR, folder_name)
    if os.path.isdir(folder_path):
        for fn in os.listdir(folder_path):
            if fn.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                with open(os.path.join(folder_path, fn), "rb") as f:
                    non_mangrove_bytes = f.read()
                print(f"Menguji foto non-mangrove asli: {folder_name}/{fn}")
                break
    if non_mangrove_bytes:
        break

if non_mangrove_bytes is None:
    print("Folder non-mangrove tidak ditemukan otomatis, menguji gambar sintetis non-daun...")
    fake_img = Image.fromarray(np.full((300, 300, 3), [180, 60, 60], dtype=np.uint8))
    buf = io.BytesIO()
    fake_img.save(buf, format="JPEG")
    non_mangrove_bytes = buf.getvalue()

res_ood = client.post(
    "/api/predict",
    data={
        "image": (io.BytesIO(non_mangrove_bytes), "bukan_mangrove.jpg"),
        "mode": "ketat",
    },
    content_type="multipart/form-data",
)
ood_payload = res_ood.get_json()
assert ood_payload["recognized"] is False, f"GAGAL: Non-mangrove malah lolos sebagai {ood_payload['results']}"
assert ood_payload["results"]["decision_tree"]["prediction"] == "Tidak Dikenali"
print(f"OK -> Ditolak dengan benar | Label: {ood_payload['results']['decision_tree']['prediction']} | Alasan: {ood_payload['reject_reason']}")

print("\nSEMUA PEMERIKSAAN LULUS 100% — BACKEND & MODEL BARU TERSAMBUNG SEMPURNA.")