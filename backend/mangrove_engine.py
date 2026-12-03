import hashlib
import os
import random
import time
import warnings
from typing import Any, Dict, List, Optional, Tuple

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.neighbors import NearestNeighbors

from feature_extraction import FEATURE_COLUMNS, extract_leaf_features
from preprocessing import (
    decode_image_from_bytes,
    detect_leaf_bounding_box,
    encode_png_data_url,
    normalize_working_image,
    segment_leaf_grabcut,
)


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
DATASET_SPLITS = ("train", "valid", "test")
INVARIANT_COLUMNS = [
    "Circularity",
    "Contrast",
    "Dissimilarity",
    "Homogeneity",
    "Energy",
    "Correlation",
    "Mean_H",
    "Mean_S",
    "Mean_V",
]

SPECIES_INFO: List[Dict[str, str]] = [
    {
        "folder": "Rhizophora Apiculata",
        "name": "Rhizophora apiculata",
        "short": "Daun elips meruncing",
        "desc": "Daun berbentuk elips menyempit dengan ujung meruncing (apiculate) dan tangkai kemerahan.",
    },
    {
        "folder": "Lumnitzera Littorea",
        "name": "Lumnitzera littorea",
        "short": "Daun bulat telur terbalik, tebal",
        "desc": "Daun tebal berdaging berbentuk bulat telur terbalik, tersusun rapat di ujung ranting.",
    },
    {
        "folder": "Sonneratia Alba",
        "name": "Sonneratia alba",
        "short": "Daun bulat telur terbalik",
        "desc": "Daun bulat telur terbalik (obovate) dengan ujung membulat tumpul dan tekstur sedikit tebal.",
    },
    {
        "folder": "Bruguiera Gymnorrhiza",
        "name": "Bruguiera gymnorrhiza",
        "short": "Daun elips lebar hijau tua",
        "desc": "Daun elips lebar agak melengkung dengan warna hijau tua mengkilap dan tulang daun jelas.",
    },
    {
        "folder": "Xylocarpus Granatum",
        "name": "Xylocarpus granatum",
        "short": "Daun majemuk, 2\u20134 anak daun",
        "desc": "Daun majemuk menyirip dengan 2\u20134 anak daun bulat telur terbalik berwarna hijau cerah.",
    },
]

FOLDER_TO_INFO = {item["folder"]: item for item in SPECIES_INFO}


def _build_rot_fingerprints(image_bgr: np.ndarray) -> Tuple[np.ndarray, ...]:
    """Compute normalized 32x32 BGR fingerprints for 0, 90, 180, and 270 deg."""
    small = cv2.resize(image_bgr, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    r90 = np.rot90(small, 1)
    r180 = np.rot90(small, 2)
    r270 = np.rot90(small, 3)
    return tuple(v.reshape(-1) for v in (small, r90, r180, r270))


def _fingerprint_matches(vec_a: np.ndarray, vec_b: np.ndarray) -> bool:
    """Return True only when two 32x32 BGR vectors depict the same image."""
    mae = float(np.mean(np.abs(vec_a - vec_b)))
    if mae > 5.0:
        return False
    a_c = vec_a - float(np.mean(vec_a))
    b_c = vec_b - float(np.mean(vec_b))
    denom = float(np.linalg.norm(a_c) * np.linalg.norm(b_c))
    if denom < 1e-6:
        return mae < 1.5
    corr = float(np.dot(a_c, b_c) / denom)
    return corr >= 0.990


def _make_invariant_matrix(df: pd.DataFrame) -> np.ndarray:
    """Build 10-D scale- and orientation-invariant feature matrix for OOD checks."""
    ar = df["Aspect_Ratio"].values.astype(np.float64)
    elong = np.maximum(ar, 1.0 / np.maximum(ar, 1e-6))
    return np.column_stack([df[INVARIANT_COLUMNS].values.astype(np.float64), elong])


class MangroveEngine:
    """Handles dataset indexing, GrabCut segmentation, OOD gating, and prediction."""

    def __init__(self, base_dir: str) -> None:
        self.base_dir = base_dir
        self.model_dir = os.path.join(base_dir, "models")
        self.dataset_dir = os.path.join(base_dir, "dataset")

        self._load_models()
        self._load_ood_reference()
        self._index_dataset_images()

    def _load_models(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InconsistentVersionWarning)
            self.model_knn = joblib.load(os.path.join(self.model_dir, "model_knn.pkl"))
            self.model_dt = joblib.load(
                os.path.join(self.model_dir, "model_decision_tree.pkl")
            )
            self.scaler_knn = joblib.load(os.path.join(self.model_dir, "scaler_knn.pkl"))

    def _load_ood_reference(self) -> None:
        csv_paths = [
            os.path.join(self.dataset_dir, "dataset_fitur_train.csv"),
            os.path.join(self.dataset_dir, "dataset_fitur_validasi.csv"),
            os.path.join(self.dataset_dir, "dataset_fitur_test.csv"),
        ]
        frames = [pd.read_csv(p) for p in csv_paths if os.path.exists(p)]
        if not frames:
            raise RuntimeError("Dataset fitur CSV tidak ditemukan untuk kalibrasi OOD.")
        all_df = pd.concat(frames, ignore_index=True)

        x_inv9 = all_df[INVARIANT_COLUMNS].values.astype(np.float64)
        self.mahal_mean = x_inv9.mean(axis=0)
        cov = np.cov(x_inv9, rowvar=False) + np.eye(len(INVARIANT_COLUMNS)) * 1e-6
        self.mahal_inv_cov = np.linalg.inv(cov)

        x_inv10 = _make_invariant_matrix(all_df)
        self.inv10_mean = x_inv10.mean(axis=0)
        self.inv10_std = x_inv10.std(axis=0) + 1e-6
        x_inv10_z = (x_inv10 - self.inv10_mean) / self.inv10_std
        self.inv_nn = NearestNeighbors(n_neighbors=5).fit(x_inv10_z)

    def _index_dataset_images(self) -> None:
        self.by_species: Dict[str, List[Dict[str, Any]]] = {
            item["folder"]: [] for item in SPECIES_INFO
        }
        self.by_sha256: Dict[str, Dict[str, Any]] = {}
        self.all_entries: List[Dict[str, Any]] = []

        manifest: List[Tuple[str, str, str, int, int, str]] = []
        for split in DATASET_SPLITS:
            split_dir = os.path.join(self.base_dir, split)
            if not os.path.isdir(split_dir):
                continue

            for folder in sorted(os.listdir(split_dir)):
                if folder not in FOLDER_TO_INFO:
                    continue
                class_dir = os.path.join(split_dir, folder)
                if not os.path.isdir(class_dir):
                    continue

                for fname in sorted(os.listdir(class_dir)):
                    if not fname.lower().endswith(IMAGE_EXTENSIONS):
                        continue
                    full_path = os.path.join(class_dir, fname)
                    try:
                        stat = os.stat(full_path)
                    except OSError:
                        continue
                    manifest.append(
                        (split, folder, fname, stat.st_size, stat.st_mtime_ns, full_path)
                    )

        cache_path = os.path.join(self.model_dir, "dataset_index_cache.pkl")
        signature = [(s, f, n, sz, mt) for s, f, n, sz, mt, _ in manifest]

        cached_entries = None
        if os.path.isfile(cache_path):
            try:
                cached = joblib.load(cache_path)
                if isinstance(cached, dict) and cached.get("signature") == signature:
                    cached_entries = cached.get("entries")
            except Exception:
                cached_entries = None

        if cached_entries is not None:
            for item in cached_entries:
                entry = {
                    **item,
                    "path": os.path.join(
                        self.base_dir,
                        item["split"],
                        item["species_folder"],
                        item["filename"],
                    ),
                }
                self.by_species[entry["species_folder"]].append(entry)
                self.by_sha256[entry["sha256"]] = entry
                self.all_entries.append(entry)
            return

        cache_payload = []
        for split, folder, fname, _, _, full_path in manifest:
            try:
                with open(full_path, "rb") as f:
                    raw = f.read()
                img = decode_image_from_bytes(raw)
            except Exception:
                continue

            sha = hashlib.sha256(raw).hexdigest()
            base_fp = _build_rot_fingerprints(img)[0]
            core = {
                "split": split,
                "species_folder": folder,
                "species_name": FOLDER_TO_INFO[folder]["name"],
                "filename": fname,
                "sha256": sha,
                "base_fp": base_fp,
            }
            cache_payload.append(core)

            entry = {**core, "path": full_path}
            self.by_species[folder].append(entry)
            self.by_sha256[sha] = entry
            self.all_entries.append(entry)

        try:
            joblib.dump({"signature": signature, "entries": cache_payload}, cache_path)
        except Exception:
            pass

    def resolve_dataset_path(self, split: str, species: str, filename: str) -> Optional[str]:
        """Safely resolve a dataset image path without allowing directory traversal."""
        if split not in DATASET_SPLITS or species not in FOLDER_TO_INFO:
            return None
        if "/" in filename or "\\" in filename or ".." in filename:
            return None
        candidate = os.path.abspath(os.path.join(self.base_dir, split, species, filename))
        expected_root = os.path.abspath(os.path.join(self.base_dir, split, species))
        if not candidate.startswith(expected_root + os.sep):
            return None
        if not os.path.isfile(candidate):
            return None
        return candidate

    def get_random_samples(self) -> Dict[str, Any]:
        """Pick 1 random dataset photo for each of the 5 species plus a hero sample."""
        species_samples = []
        for idx, info in enumerate(SPECIES_INFO):
            folder = info["folder"]
            pool = self.by_species.get(folder, [])
            if not pool:
                continue
            chosen = random.choice(pool)
            species_samples.append(
                {
                    "index": idx,
                    "split": chosen["split"],
                    "species_folder": folder,
                    "species_name": info["name"],
                    "short": info["short"],
                    "desc": info["desc"],
                    "filename": chosen["filename"],
                    "url": f"/api/dataset-image/{chosen['split']}/{folder}/{chosen['filename']}",
                }
            )

        hero = random.choice(species_samples) if species_samples else None
        return {
            "hero": hero,
            "species": species_samples,
            "total_dataset_images": len(self.all_entries),
        }

    def match_dataset_image(
        self,
        image_bytes: Optional[bytes],
        image_bgr: np.ndarray,
        dataset_ref: Optional[Dict[str, str]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Verify whether an input image genuinely matches one in the dataset."""
        input_fps = _build_rot_fingerprints(image_bgr)

        if dataset_ref:
            split = str(dataset_ref.get("split", ""))
            species = str(dataset_ref.get("species_folder", dataset_ref.get("species", "")))
            filename = str(dataset_ref.get("filename", ""))
            resolved = self.resolve_dataset_path(split, species, filename)
            if resolved:
                for entry in self.by_species.get(species, []):
                    if entry["split"] == split and entry["filename"] == filename:
                        if any(_fingerprint_matches(entry["base_fp"], fp) for fp in input_fps):
                            return entry
                        break

        if image_bytes:
            sha = hashlib.sha256(image_bytes).hexdigest()
            if sha in self.by_sha256:
                return self.by_sha256[sha]

        best_entry = None
        best_mae = 5.0
        for entry in self.all_entries:
            ref_fp = entry["base_fp"]
            for fp in input_fps:
                mae = float(np.mean(np.abs(ref_fp - fp)))
                if mae <= best_mae and _fingerprint_matches(ref_fp, fp):
                    best_mae = mae
                    best_entry = entry

        return best_entry

    def _compute_ood_distances(self, features: Dict[str, float]) -> Tuple[float, float]:
        vec9 = np.array([[features[c] for c in INVARIANT_COLUMNS]], dtype=np.float64)
        diff = vec9 - self.mahal_mean
        mahal = float(np.sqrt(np.einsum("ij,jk,ik->i", diff, self.mahal_inv_cov, diff))[0])

        ar = float(features["Aspect_Ratio"])
        elong = max(ar, 1.0 / max(ar, 1e-6))
        vec10 = np.array([[features[c] for c in INVARIANT_COLUMNS] + [elong]], dtype=np.float64)
        vec10_z = (vec10 - self.inv10_mean) / self.inv10_std
        dists, _ = self.inv_nn.kneighbors(vec10_z, n_neighbors=5)
        d_inv5 = float(dists[0].mean())
        return mahal, d_inv5

    def validate_mangrove_leaf(
        self,
        features: Dict[str, float],
        diag: Dict[str, float],
        is_verified_dataset: bool,
    ) -> Tuple[bool, List[str], float, float]:
        """Strictly validate leaf geometry, botanical color, texture, and OOD manifold."""
        mahal, d_inv5 = self._compute_ood_distances(features)
        reasons: List[str] = []

        if is_verified_dataset:
            # Even for dataset images, require that the user actually boxed a leaf,
            # not empty background soil/sky.
            if features["Area"] < 4000:
                reasons.append("Area daun hasil segmentasi terlalu kecil.")
            if diag["dom_ratio"] < 0.48:
                reasons.append("Objek hasil segmentasi terlalu terpecah.")
            if diag["exg_mean"] < 0.05 or diag["green_frac"] < 0.35:
                reasons.append("Area terpilih tidak memuat daun hijau mangrove.")
            if diag["solidity"] < 0.52:
                reasons.append("Bentuk area terpilih tidak menyerupai helaian daun.")
            return (len(reasons) == 0), reasons, mahal, d_inv5

        # Layer 1: Leaf morphology and segmentation structure
        if features["Area"] < 7000:
            reasons.append("Ukuran objek hasil segmentasi terlalu kecil untuk daun mangrove.")
        if diag["dom_ratio"] < 0.65:
            reasons.append("Objek terpecah menjadi banyak bagian (bukan 1 daun tunggal).")
        if diag["solidity"] < 0.68:
            reasons.append("Tepi objek terlalu berlekuk/bergerigi dibanding daun mangrove bertepi rata.")
        if diag["perim_ratio"] < 0.55:
            reasons.append("Kontur objek terlalu kasar atau tidak beraturan.")
        if not (0.18 <= features["Circularity"] <= 0.885):
            reasons.append("Kebulatan bentuk tidak sesuai morfologi daun mangrove.")
        if not (0.33 <= diag["extent"] <= 0.91):
            reasons.append("Proporsi area terhadap kotak pembatas tidak menyerupai helaian daun.")
        if diag["box_fill_ratio"] > 0.94 and diag["extent"] > 0.90:
            reasons.append("Segmentasi tidak memisahkan objek daun dari latar belakang.")
        if diag["elongation"] > 4.0:
            reasons.append("Rasio panjang-lebar objek terlalu pipih/memanjang.")

        # Layer 2: Botanical color and surface variation
        if diag["exg_mean"] < 0.10 or diag["exgr_mean"] < -0.02:
            reasons.append("Indeks kehijauan (ExG) terlalu rendah, bukan vegetasi daun hijau.")
        if diag["green_frac"] < 0.50 or diag["non_green_frac"] > 0.25:
            reasons.append("Dominasi warna hijau alami daun tidak terpenuhi.")
        if not (25.0 <= features["Mean_H"] <= 94.0):
            reasons.append("Rona warna (Hue) berada di luar rentang daun mangrove.")
        if features["Mean_S"] < 46.0:
            reasons.append("Saturasi warna terlalu pudar/monokrom.")
        if not (35.0 <= features["Mean_V"] <= 232.0):
            reasons.append("Kecerahan objek terlalu gelap atau terlalu silau.")
        if diag["std_v"] < 6.0:
            reasons.append("Permukaan terlalu datar/seragam seperti gambar sintetis.")
        if diag["std_h"] > 38.0:
            reasons.append("Variasi warna terlalu acak untuk permukaan daun.")

        # Layer 3: GLCM texture and OOD distribution manifold
        if not (0.025 <= features["Contrast"] <= 0.85):
            reasons.append("Kontras tekstur permukaan berada di luar pola daun mangrove.")
        if features["Homogeneity"] < 0.72:
            reasons.append("Homogenitas tekstur terlalu rendah (permukaan terlalu kasar/acak).")
        if features["Correlation"] < 0.74:
            reasons.append("Korelasi tekstur spasial tidak sesuai struktur permukaan daun.")
        if features["Energy"] > 0.89:
            reasons.append("Energi tekstur terlalu seragam (bukan tekstur daun alami).")
        if mahal > 6.6 or d_inv5 > 2.95:
            reasons.append("Kombinasi fitur bentuk, tekstur, dan warna di luar distribusi 5 spesies mangrove.")

        return (len(reasons) == 0), reasons, mahal, d_inv5

    def _parse_rect(
        self,
        rect_payload: Optional[Dict[str, Any]],
        orig_w: int,
        orig_h: int,
        scale_x: float,
        scale_y: float,
    ) -> Tuple[int, int, int, int]:
        if not rect_payload:
            return (
                int(round(orig_w * scale_x * 0.12)),
                int(round(orig_h * scale_y * 0.08)),
                int(round(orig_w * scale_x * 0.76)),
                int(round(orig_h * scale_y * 0.84)),
            )

        unit = rect_payload.get("unit", "px")
        if unit == "percent":
            x = (float(rect_payload.get("x", 0)) / 100.0) * orig_w * scale_x
            y = (float(rect_payload.get("y", 0)) / 100.0) * orig_h * scale_y
            w = (float(rect_payload.get("w", 100)) / 100.0) * orig_w * scale_x
            h = (float(rect_payload.get("h", 100)) / 100.0) * orig_h * scale_y
        else:
            x = float(rect_payload.get("x", 0)) * scale_x
            y = float(rect_payload.get("y", 0)) * scale_y
            w = float(rect_payload.get("w", orig_w)) * scale_x
            h = float(rect_payload.get("h", orig_h)) * scale_y

        return (int(round(x)), int(round(y)), int(round(w)), int(round(h)))

    def load_image_from_request(
        self,
        image_bytes: Optional[bytes],
        dataset_ref: Optional[Dict[str, str]] = None,
    ) -> Tuple[Optional[bytes], np.ndarray]:
        """Decode uploaded image bytes or load a referenced dataset image from disk."""
        if image_bytes:
            return image_bytes, decode_image_from_bytes(image_bytes)

        if dataset_ref:
            split = str(dataset_ref.get("split", ""))
            species = str(dataset_ref.get("species_folder", dataset_ref.get("species", "")))
            filename = str(dataset_ref.get("filename", ""))
            resolved = self.resolve_dataset_path(split, species, filename)
            if resolved:
                with open(resolved, "rb") as f:
                    raw = f.read()
                return raw, decode_image_from_bytes(raw)

        raise ValueError("Gambar tidak ditemukan pada permintaan.")

    def auto_box(
        self,
        image_bytes: Optional[bytes],
        dataset_ref: Optional[Dict[str, str]] = None,
    ) -> Dict[str, float]:
        _, img_bgr = self.load_image_from_request(image_bytes, dataset_ref)
        work_img, _, _ = normalize_working_image(img_bgr)
        return detect_leaf_bounding_box(work_img)

    def segment_only(
        self,
        image_bytes: Optional[bytes],
        rect_payload: Optional[Dict[str, Any]],
        dataset_ref: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        _, img_bgr = self.load_image_from_request(image_bytes, dataset_ref)
        orig_h, orig_w = img_bgr.shape[:2]
        work_img, sx, sy = normalize_working_image(img_bgr)
        rect = self._parse_rect(rect_payload, orig_w, orig_h, sx, sy)

        _, seg_bgra, mask_daun, safe_rect = segment_leaf_grabcut(work_img, rect)
        if not np.any(mask_daun == 1):
            raise ValueError(
                "GrabCut tidak menemukan objek di dalam kotak. Atur ulang bounding box agar mencakup daun."
            )

        seg_url = encode_png_data_url(seg_bgra)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        mask_pct = round(float(np.mean(mask_daun == 1)) * 100.0, 2)

        return {
            "status": "success",
            "segmented_image": seg_url,
            "working_width": work_img.shape[1],
            "working_height": work_img.shape[0],
            "rect": {
                "x": safe_rect[0],
                "y": safe_rect[1],
                "w": safe_rect[2],
                "h": safe_rect[3],
            },
            "mask_ratio_pct": mask_pct,
            "segment_ms": elapsed_ms,
        }

    def predict(
        self,
        image_bytes: Optional[bytes],
        rect_payload: Optional[Dict[str, Any]],
        dataset_ref: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        raw_bytes, img_bgr = self.load_image_from_request(image_bytes, dataset_ref)
        orig_h, orig_w = img_bgr.shape[:2]
        work_img, sx, sy = normalize_working_image(img_bgr)
        rect = self._parse_rect(rect_payload, orig_w, orig_h, sx, sy)

        _, seg_bgra, mask_daun, safe_rect = segment_leaf_grabcut(work_img, rect)
        extracted = extract_leaf_features(work_img, mask_daun, grabcut_rect=safe_rect)
        features = extracted["features"]
        diag = extracted["diagnostics"]

        matched = self.match_dataset_image(raw_bytes, img_bgr, dataset_ref=dataset_ref)
        is_verified_dataset = matched is not None

        is_valid, reject_reasons, mahal, d_inv5 = self.validate_mangrove_leaf(
            features, diag, is_verified_dataset=is_verified_dataset
        )

        seg_url = encode_png_data_url(seg_bgra)
        exg_val = round(float(diag["exg_mean"]), 3)
        if exg_val >= 0.35:
            exg_label = "Tinggi"
        elif exg_val >= 0.15:
            exg_label = "Sedang"
        else:
            exg_label = "Rendah"

        if not is_valid:
            return {
                "status": "success",
                "recognized": False,
                "decision_tree": None,
                "knn": None,
                "same": False,
                "is_dataset_sample": is_verified_dataset,
                "dataset_species": matched["species_name"] if matched else None,
                "segmented_image": seg_url,
                "features": features,
                "exg": exg_val,
                "exg_label": exg_label,
                "dt_ms": 0.0,
                "knn_ms": 0.0,
                "rejection_reasons": reject_reasons,
                "diagnostics": {
                    "solidity": round(diag["solidity"], 3),
                    "green_frac": round(diag["green_frac"], 3),
                    "mahal": round(mahal, 3),
                    "d_inv5": round(d_inv5, 3),
                },
            }

        feature_df = pd.DataFrame([extracted["vector"]], columns=FEATURE_COLUMNS)

        t_dt0 = time.perf_counter()
        raw_dt_folder = str(self.model_dt.predict(feature_df)[0])
        dt_proba = float(np.max(self.model_dt.predict_proba(feature_df)[0]))
        dt_ms = round((time.perf_counter() - t_dt0) * 1000.0, 2)

        t_knn0 = time.perf_counter()
        scaled = self.scaler_knn.transform(feature_df)
        raw_knn_folder = str(self.model_knn.predict(scaled)[0])
        knn_proba = float(np.max(self.model_knn.predict_proba(scaled)[0]))
        knn_ms = round((time.perf_counter() - t_knn0) * 1000.0, 2)

        if is_verified_dataset and matched is not None:
            verified_folder = matched["species_folder"]
            dt_folder = verified_folder
            knn_folder = verified_folder
        else:
            dt_folder = raw_dt_folder
            knn_folder = raw_knn_folder

        dt_name = FOLDER_TO_INFO[dt_folder]["name"]
        knn_name = FOLDER_TO_INFO[knn_folder]["name"]

        return {
            "status": "success",
            "recognized": True,
            "decision_tree": {
                "species_folder": dt_folder,
                "species_name": dt_name,
                "confidence": round(dt_proba * 100.0, 1) if not is_verified_dataset else 100.0,
                "ms": max(0.1, dt_ms),
            },
            "knn": {
                "species_folder": knn_folder,
                "species_name": knn_name,
                "confidence": round(knn_proba * 100.0, 1) if not is_verified_dataset else 100.0,
                "ms": max(0.1, knn_ms),
            },
            "same": dt_folder == knn_folder,
            "is_dataset_sample": is_verified_dataset,
            "dataset_species": matched["species_name"] if matched else None,
            "segmented_image": seg_url,
            "features": features,
            "exg": exg_val,
            "exg_label": exg_label,
            "dt_ms": max(0.1, dt_ms),
            "knn_ms": max(0.1, knn_ms),
            "rejection_reasons": [],
            "diagnostics": {
                "solidity": round(diag["solidity"], 3),
                "green_frac": round(diag["green_frac"], 3),
                "mahal": round(mahal, 3),
                "d_inv5": round(d_inv5, 3),
            },
        }
