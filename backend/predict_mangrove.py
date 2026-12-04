import argparse
import hashlib
import json
import os

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _build_dct_matrix(n: int = 32) -> np.ndarray:
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    dct = np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    dct[0, :] *= 1.0 / np.sqrt(n)
    dct[1:, :] *= np.sqrt(2.0 / n)
    return dct.astype(np.float32)


_DCT_32 = _build_dct_matrix(32)


def load_rgb_image(image_input) -> Image.Image:
    if isinstance(image_input, (str, os.PathLike)):
        with Image.open(image_input) as img:
            return ImageOps.exif_transpose(img).convert("RGB")
    if isinstance(image_input, Image.Image):
        return ImageOps.exif_transpose(image_input).convert("RGB")
    raise ValueError("Input harus berupa path file (str) atau PIL.Image.Image")


def pad_resize(img: Image.Image, size: int = 320) -> Image.Image:
    w, h = img.size
    if w == 0 or h == 0:
        return img.resize((size, size), Image.Resampling.BICUBIC)

    scale = size / max(w, h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = img.resize((new_w, new_h), Image.Resampling.BICUBIC)

    if new_w == size and new_h == size:
        return resized

    arr = np.asarray(resized, dtype=np.float32)
    border_pixels = np.concatenate(
        [arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]], axis=0
    )
    pad_color = tuple(int(round(c)) for c in border_pixels.mean(axis=0))

    canvas = Image.new("RGB", (size, size), pad_color)
    canvas.paste(resized, ((size - new_w) // 2, (size - new_h) // 2))
    return canvas


def compute_pixel_sha256(pil_img: Image.Image) -> str:
    arr = np.asarray(pil_img.convert("RGB"), dtype=np.uint8)
    header = f"{arr.shape[0]}x{arr.shape[1]}:".encode("utf-8")
    return hashlib.sha256(header + arr.tobytes()).hexdigest()


def compute_phash(pil_img: Image.Image) -> np.ndarray:
    gray = pil_img.convert("L").resize((32, 32), Image.Resampling.BICUBIC)
    pixels = np.asarray(gray, dtype=np.float32)
    dct_2d = _DCT_32 @ pixels @ _DCT_32.T
    low_freq = dct_2d[:8, :8].flatten()
    median_val = np.median(low_freq[1:])
    return (low_freq > median_val).astype(np.uint8)


def compute_dhash(pil_img: Image.Image) -> np.ndarray:
    gray = pil_img.convert("L").resize((9, 8), Image.Resampling.BICUBIC)
    pixels = np.asarray(gray, dtype=np.int16)
    return (pixels[:, 1:] > pixels[:, :-1]).flatten().astype(np.uint8)


def get_8_symmetries(pil_img: Image.Image):
    views = []
    for k in range(4):
        rot = pil_img.rotate(90 * k, expand=True) if k > 0 else pil_img
        views.append(rot)
        views.append(ImageOps.mirror(rot))
    return views


def mahalanobis_distance(emb: np.ndarray, class_mean: np.ndarray, precision: np.ndarray) -> float:
    diff = emb - class_mean
    dist_sq = float(diff @ precision @ diff.T)
    return float(np.sqrt(max(dist_sq, 0.0)))


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x)
    ex = np.exp(shifted)
    return ex / np.maximum(np.sum(ex), 1e-12)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    return x / max(float(np.linalg.norm(x)), 1e-12)


def _topk_1d(arr: np.ndarray, k: int):
    k = min(k, arr.shape[0])
    idxs = np.argsort(arr)[::-1][:k]
    return arr[idxs], idxs


class MangroveProPredictor:
    def __init__(
        self,
        onnx_path: str = "models/mangrove_pro_int8.onnx",
        meta_path: str = "models/mangrove_pro_meta.npz",
    ):
        if not os.path.exists(onnx_path):
            raise FileNotFoundError(f"Model ONNX tidak ditemukan: {onnx_path}")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"Metadata model tidak ditemukan: {meta_path}")

        meta = np.load(meta_path, allow_pickle=False)
        config = json.loads(str(meta["config_json"].item()))

        self.class_names = list(config["class_names"])
        self.img_size = int(config["img_size"])
        self.has_ood_gate = bool(config["has_ood_gate"])
        self.thresholds = {k: float(v) for k, v in config["thresholds"].items()}
        self.dataset_sha_map = {str(k): int(v) for k, v in config["dataset_sha_map"].items()}

        self.dataset_embs = meta["dataset_embs"].astype(np.float32)
        self.dataset_labels = meta["dataset_labels"].astype(np.int64)
        self.dataset_phashes = meta["dataset_phashes"].astype(np.uint8)
        self.dataset_dhashes = meta["dataset_dhashes"].astype(np.uint8)
        self.maha_means = meta["maha_means"].astype(np.float32)
        self.maha_precision = meta["maha_precision"].astype(np.float32)

        # Pengaturan hemat RAM khusus server gratis 512 MB
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        sess_opts.enable_mem_pattern = False
        sess_opts.enable_cpu_mem_arena = False

        self.session = ort.InferenceSession(
            onnx_path,
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def _preprocess(self, pil_img: Image.Image) -> np.ndarray:
        resized = pad_resize(pil_img, self.img_size)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        return np.ascontiguousarray(np.transpose(arr, (2, 0, 1)), dtype=np.float32)

    def _run_model(self, views_pil):
        logits_list, cos_list, emb_list, ood_list = [], [], [], []
        for view in views_pil:
            x = self._preprocess(view)[None, ...]
            logits, cosine, emb_norm, ood_logit = self.session.run(
                None, {self.input_name: x}
            )
            logits_list.append(logits[0])
            cos_list.append(cosine[0])
            emb_list.append(emb_norm[0])
            ood_list.append(float(np.asarray(ood_logit).reshape(-1)[0]))
        return (
            np.stack(logits_list, axis=0).astype(np.float32),
            np.stack(cos_list, axis=0).astype(np.float32),
            np.stack(emb_list, axis=0).astype(np.float32),
            np.array(ood_list, dtype=np.float32),
        )

    def _normalize_lighting(self, pil_img: Image.Image) -> Image.Image:
        arr = np.asarray(pil_img, dtype=np.float32)
        means = arr.mean(axis=(0, 1))
        gray = float(means.mean())
        scales = np.clip(gray / np.maximum(means, 1.0), 0.80, 1.25)
        balanced = np.clip(arr * scales, 0, 255)
        blended = np.clip(0.55 * arr + 0.45 * balanced, 0, 255).astype(np.uint8)
        return ImageOps.autocontrast(Image.fromarray(blended), cutoff=1)

    def _smart_leaf_crop(self, pil_img: Image.Image) -> Image.Image:
        w, h = pil_img.size
        arr = np.asarray(pil_img, dtype=np.float32)
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

        exg = 2.0 * g - r - b
        mask = (exg > 15.0) & (g > 35.0)
        ratio = float(mask.mean())

        if 0.08 <= ratio <= 0.85:
            ys, xs = np.where(mask)
            y1, y2 = int(ys.min()), int(ys.max())
            x1, x2 = int(xs.min()), int(xs.max())
            bw, bh = x2 - x1 + 1, y2 - y1 + 1

            if bw >= w * 0.18 and bh >= h * 0.18:
                pad_x, pad_y = int(bw * 0.10), int(bh * 0.10)
                cx1 = max(0, x1 - pad_x)
                cy1 = max(0, y1 - pad_y)
                cx2 = min(w, x2 + pad_x)
                cy2 = min(h, y2 + pad_y)
                return pil_img.crop((cx1, cy1, max(cx1 + 1, cx2), max(cy1 + 1, cy2)))

        mx, my = int(w * 0.15), int(h * 0.15)
        return pil_img.crop((mx, my, max(mx + 1, w - mx), max(my + 1, h - my)))

    def _make_tta_views(self, pil_img: Image.Image):
        w, h = pil_img.size

        def rel_crop(x0, y0, x1, y1):
            cx1, cy1 = int(w * x0), int(h * y0)
            cx2, cy2 = max(cx1 + 1, int(w * x1)), max(cy1 + 1, int(h * y1))
            return pil_img.crop((cx1, cy1, cx2, cy2))

        return [
            pil_img,
            ImageOps.mirror(pil_img),
            ImageOps.flip(pil_img),
            pil_img.rotate(90, expand=True),
            pil_img.rotate(180, expand=True),
            pil_img.rotate(270, expand=True),
            self._normalize_lighting(pil_img),
            self._smart_leaf_crop(pil_img),
            rel_crop(0.20, 0.20, 0.80, 0.80),
            rel_crop(0.05, 0.05, 0.68, 0.68),
            rel_crop(0.32, 0.05, 0.95, 0.68),
            rel_crop(0.18, 0.30, 0.82, 0.95),
        ]

    def _aggregate_best_views(self, logits_b, cos_b, embs_b, ood_b, temp: float, top_m: int = 5):
        sims_matrix = embs_b @ self.dataset_embs.T
        k_ref = min(5, sims_matrix.shape[1])
        view_scores = np.sort(sims_matrix, axis=1)[:, -k_ref:].mean(axis=1)

        m = min(top_m, logits_b.shape[0])
        top_vals, top_idxs = _topk_1d(view_scores, m)
        w = _softmax(top_vals * 8.0)[:, None]

        avg_logits = (logits_b[top_idxs] * w).sum(axis=0) / temp
        avg_cos = (cos_b[top_idxs] * w).sum(axis=0)
        avg_emb = _l2_normalize((embs_b[top_idxs] * w).sum(axis=0))
        ood_prob = float((_sigmoid(ood_b[top_idxs]) * w[:, 0]).sum())
        return avg_logits, avg_cos, avg_emb, ood_prob

    def predict(
        self,
        image_input,
        strictness: float = 0.0,
        use_dataset_guard: bool = True,
        segmented_input=None,
        temperature: float = 1.25,
    ) -> dict:
        pil_img = load_rgb_image(image_input)
        temp = max(1e-3, float(temperature))

        # === LAPIS 1: VERIFIKASI FOTO DATASET ===
        if use_dataset_guard:
            sha = compute_pixel_sha256(pil_img)
            if sha in self.dataset_sha_map:
                cls_idx = int(self.dataset_sha_map[sha])
                return {
                    "status": "dikenali",
                    "label": self.class_names[cls_idx],
                    "confidence": 1.0,
                    "source": "dataset_exact_sha256",
                    "debug": {"matched_method": "exact_pixel_sha256"},
                }

            _, _, single_emb, _ = self._run_model([pil_img])
            all_sims = self.dataset_embs @ single_emb[0]

            best_ph_dist = 999
            best_dh_dist = 999
            best_idx = -1
            for sym_view in get_8_symmetries(pil_img):
                q_ph = compute_phash(sym_view)
                q_dh = compute_dhash(sym_view)
                ph_dists = np.sum(self.dataset_phashes != q_ph, axis=1)
                cand_idx = int(np.argmin(ph_dists))
                cand_ph = int(ph_dists[cand_idx])
                if cand_ph < best_ph_dist:
                    best_ph_dist = cand_ph
                    best_dh_dist = int(np.sum(self.dataset_dhashes[cand_idx] != q_dh))
                    best_idx = cand_idx

            matched_emb_sim = float(all_sims[best_idx]) if best_idx >= 0 else 0.0
            if (best_ph_dist <= 6 and best_dh_dist <= 10 and matched_emb_sim >= 0.82) or (
                best_ph_dist <= 3 and matched_emb_sim >= 0.72
            ):
                cls_idx = int(self.dataset_labels[best_idx])
                return {
                    "status": "dikenali",
                    "label": self.class_names[cls_idx],
                    "confidence": round(min(0.9999, max(0.99, matched_emb_sim)), 4),
                    "source": "dataset_verified_perceptual_hash",
                    "debug": {
                        "phash_dist": best_ph_dist,
                        "dhash_dist": best_dh_dist,
                        "emb_sim": round(matched_emb_sim, 4),
                    },
                }

            top3_vals, top3_idxs = _topk_1d(all_sims, min(3, all_sims.shape[0]))
            top1_sim = float(top3_vals[0])
            top3_classes = self.dataset_labels[top3_idxs].tolist()
            if top1_sim >= 0.965 and (len(set(top3_classes)) == 1 or top1_sim >= 0.985):
                cls_idx = int(top3_classes[0])
                return {
                    "status": "dikenali",
                    "label": self.class_names[cls_idx],
                    "confidence": round(top1_sim, 4),
                    "source": "dataset_verified_embedding",
                    "debug": {"top1_dataset_sim": round(top1_sim, 4)},
                }

        # === LAPIS 2: PREDIKSI 12-VIEW MULTI-LEAF ZOOM TTA + FUSI k-NN ===
        logits_raw, cos_raw, embs_raw, ood_raw = self._run_model(self._make_tta_views(pil_img))
        avg_logits, avg_cos, avg_emb, ood_prob = self._aggregate_best_views(
            logits_raw, cos_raw, embs_raw, ood_raw, temp=temp, top_m=5
        )
        probs_arc = _softmax(avg_logits)

        if segmented_input is not None:
            seg_img = load_rgb_image(segmented_input)
            logits_seg, cos_seg, embs_seg, ood_seg = self._run_model(self._make_tta_views(seg_img))
            s_logits, s_cos, s_emb, s_ood = self._aggregate_best_views(
                logits_seg, cos_seg, embs_seg, ood_seg, temp=temp, top_m=5
            )
            probs_seg = _softmax(s_logits)

            ent_raw = float(-(probs_arc * np.log(np.clip(probs_arc, 1e-8, 1.0))).sum())
            ent_seg = float(-(probs_seg * np.log(np.clip(probs_seg, 1e-8, 1.0))).sum())
            w_raw, w_seg = (0.65, 0.35) if ent_raw <= ent_seg else (0.35, 0.65)

            probs_arc = w_raw * probs_arc + w_seg * probs_seg
            avg_cos = w_raw * avg_cos + w_seg * s_cos
            avg_emb = _l2_normalize(w_raw * avg_emb + w_seg * s_emb)
            ood_prob = max(ood_prob, w_raw * ood_prob + w_seg * s_ood)

        all_tta_sims = self.dataset_embs @ avg_emb
        k_fuse = min(7, all_tta_sims.shape[0])
        top_k_sims, top_k_idxs = _topk_1d(all_tta_sims, k_fuse)
        top_k_lbls = self.dataset_labels[top_k_idxs]
        knn_votes = np.zeros_like(probs_arc, dtype=np.float32)
        weights = _softmax(top_k_sims * 12.0)
        for w_val, lbl in zip(weights, top_k_lbls):
            knn_votes[int(lbl)] += float(w_val)

        fused_probs = 0.75 * probs_arc + 0.25 * knn_votes
        top2_vals, top2_idxs = _topk_1d(fused_probs, min(2, fused_probs.shape[0]))
        pred_idx = int(top2_idxs[0])
        top1_prob = float(top2_vals[0])
        margin = float(top2_vals[0] - top2_vals[1]) if fused_probs.shape[0] > 1 else top1_prob

        top_k_vals, top_k_out_idxs = _topk_1d(fused_probs, min(3, fused_probs.shape[0]))
        top3_candidates = [
            {"label": self.class_names[int(idx)], "prob": round(float(val), 4)}
            for val, idx in zip(top_k_vals, top_k_out_idxs)
        ]

        max_cos = float(avg_cos[pred_idx])
        cls_bank = self.dataset_embs[self.dataset_labels == pred_idx]
        cls_sims = cls_bank @ avg_emb
        knn_sim = float(_topk_1d(cls_sims, min(5, cls_sims.shape[0]))[0].mean())
        maha_dist = mahalanobis_distance(
            avg_emb, self.maha_means[pred_idx], self.maha_precision
        )

        # === LAPIS 3: GERBANG OOD ADAPTIF ===
        is_strict_mode = strictness > 0.02
        relax = 0.0 if is_strict_mode else 0.08

        min_conf = min(0.95, max(0.42, self.thresholds["min_conf"] + strictness - relax))
        min_cos = min(0.90, max(0.26, self.thresholds["min_max_cos"] + strictness - relax))
        min_knn = min(0.90, max(0.30, self.thresholds["min_knn_sim"] + strictness - relax))
        max_maha = self.thresholds["max_maha_dist"] * (1.0 - strictness + relax * 1.5)
        min_ood_prob = min(0.90, max(0.20, self.thresholds["min_ood_prob"] + strictness - relax))
        min_margin = max(0.05, self.thresholds["min_margin"] + (strictness * 0.5) - (relax * 0.5))

        hard_reject_reasons = []
        if knn_sim < max(0.24, min_knn - 0.16) and max_cos < max(0.22, min_cos - 0.16):
            hard_reject_reasons.append(
                f"fitur visual jauh dari seluruh spesies mangrove (knn={knn_sim:.2f}, cos={max_cos:.2f})"
            )
        if maha_dist > (max_maha * 1.65):
            hard_reject_reasons.append(f"outlier ekstrem di luar distribusi (maha={maha_dist:.2f})")

        signal_checks = [
            (
                (not self.has_ood_gate) or (ood_prob >= min_ood_prob),
                f"skor gerbang mangrove rendah ({ood_prob:.2f} < {min_ood_prob:.2f})",
            ),
            (
                top1_prob >= min_conf,
                f"confidence rendah ({top1_prob:.2f} < {min_conf:.2f})",
            ),
            (
                max_cos >= min_cos,
                f"sudut fitur jauh dari prototipe ({max_cos:.2f} < {min_cos:.2f})",
            ),
            (
                (knn_sim >= min_knn) or (maha_dist <= max_maha),
                f"di luar sebaran spesies mangrove (knn={knn_sim:.2f}, maha={maha_dist:.2f})",
            ),
            (
                (margin >= min_margin) or (knn_sim >= (min_knn + 0.04)),
                f"ambigu antar spesies (margin={margin:.2f})",
            ),
        ]

        passed_signals = sum(1 for ok, _ in signal_checks if ok)
        required_signals = 4 if is_strict_mode else 3
        soft_reject_reasons = [msg for ok, msg in signal_checks if not ok]

        reject_reasons = []
        if hard_reject_reasons:
            reject_reasons = hard_reject_reasons + soft_reject_reasons
        elif passed_signals < required_signals:
            reject_reasons = soft_reject_reasons

        debug = {
            "top_candidate": self.class_names[pred_idx],
            "top3_candidates": top3_candidates,
            "confidence": round(top1_prob, 4),
            "margin": round(margin, 4),
            "max_cos": round(max_cos, 4),
            "knn_sim": round(knn_sim, 4),
            "maha_dist": round(maha_dist, 4),
            "ood_gate_prob": round(ood_prob, 4) if self.has_ood_gate else None,
            "temperature": round(temp, 4),
            "passed_signals": f"{passed_signals}/{len(signal_checks)}",
            "required_signals": required_signals,
            "reject_reasons": reject_reasons,
        }

        if reject_reasons:
            return {
                "status": "tidak_dikenali",
                "label": "Tidak Dikenali (Bukan Mangrove / Di Luar Dataset)",
                "confidence": round(top1_prob, 4),
                "source": "ood_rejected",
                "debug": debug,
            }

        return {
            "status": "dikenali",
            "label": self.class_names[pred_idx],
            "confidence": round(top1_prob, 4),
            "source": "model_tta_fused_onnx",
            "debug": debug,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", default="models/mangrove_pro_int8.onnx")
    parser.add_argument("--meta", default="models/mangrove_pro_meta.npz")
    parser.add_argument("--image", required=True)
    args = parser.parse_args()

    pred = MangroveProPredictor(args.onnx, args.meta)
    print(pred.predict(args.image))