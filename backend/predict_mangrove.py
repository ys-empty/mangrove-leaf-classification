import os
import glob
import argparse
import numpy as np
from PIL import Image, ImageOps

import torch
import torch.nn.functional as F

from mangrove_core import (
    MangroveProNet,
    get_transforms,
    load_rgb_image,
    compute_pixel_sha256,
    compute_phash,
    compute_dhash,
    get_8_symmetries,
    mahalanobis_distance,
)


class MangroveProPredictor:
    def __init__(self, bundle_path: str = "models/mangrove_pro_bundle.pt", device: str = None):
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        bundle = torch.load(bundle_path, map_location=self.device, weights_only=False)

        self.class_names = bundle["class_names"]
        self.img_size = bundle["img_size"]
        self.has_ood_gate = bundle["has_ood_gate"]
        self.thresholds = bundle["thresholds"]

        self.model = MangroveProNet(
            num_classes=len(self.class_names),
            embed_dim=bundle["embed_dim"],
            pretrained=False,
        ).to(self.device)
        self.model.load_state_dict(bundle["model_state"])
        self.model.eval()

        _, self.eval_tf = get_transforms(self.img_size)

        self.dataset_embs = bundle["dataset_embs"].to(self.device)
        self.dataset_labels = bundle["dataset_labels"].to(self.device)
        self.dataset_phashes = bundle["dataset_phashes"].cpu().numpy()
        self.dataset_dhashes = bundle["dataset_dhashes"].cpu().numpy()
        self.dataset_sha_map = bundle["dataset_sha_map"]

        self.maha_means = bundle["maha_means"].cpu().numpy()
        self.maha_precision = bundle["maha_precision"].cpu().numpy()

    def _normalize_lighting(self, pil_img: Image.Image) -> Image.Image:
        arr = np.asarray(pil_img, dtype=np.float32)
        means = arr.mean(axis=(0, 1))
        gray = float(means.mean())
        scales = np.clip(gray / np.maximum(means, 1.0), 0.80, 1.25)
        balanced = np.clip(arr * scales, 0, 255)
        blended = np.clip(0.55 * arr + 0.45 * balanced, 0, 255).astype(np.uint8)
        out = Image.fromarray(blended)
        return ImageOps.autocontrast(out, cutoff=1)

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

    def _make_tta_batch(self, pil_img: Image.Image) -> torch.Tensor:
        """
        12-View Multi-Scale Leaf-Zoom TTA:
        Menyertakan variasi orientasi + zoom tiap bagian gambar agar foto
        berisi banyak daun tetap terdeteksi per helai daunnya.
        """
        w, h = pil_img.size

        def rel_crop(x0, y0, x1, y1):
            cx1, cy1 = int(w * x0), int(h * y0)
            cx2, cy2 = max(cx1 + 1, int(w * x1)), max(cy1 + 1, int(h * y1))
            return pil_img.crop((cx1, cy1, cx2, cy2))

        views = [
            pil_img,
            ImageOps.mirror(pil_img),
            ImageOps.flip(pil_img),
            pil_img.rotate(90, expand=True),
            pil_img.rotate(180, expand=True),
            pil_img.rotate(270, expand=True),
            self._normalize_lighting(pil_img),
            self._smart_leaf_crop(pil_img),
            rel_crop(0.20, 0.20, 0.80, 0.80),  # Zoom tengah (1 daun dominan)
            rel_crop(0.05, 0.05, 0.68, 0.68),  # Zoom kuadran kiri-atas
            rel_crop(0.32, 0.05, 0.95, 0.68),  # Zoom kuadran kanan-atas
            rel_crop(0.18, 0.30, 0.82, 0.95),  # Zoom kuadran bawah-tengah
        ]
        tensors = [self.eval_tf(v) for v in views]
        return torch.stack(tensors, dim=0).to(self.device)

    def _aggregate_best_views(self, logits_b, cos_b, embs_b, ood_b, temp: float, top_m: int = 5):
        """
        Memilih top-M view yang paling cocok dengan prototipe daun mangrove
        sehingga sub-crop daun tunggal pada foto rumpun tidak tenggelam oleh background.
        """
        sims_matrix = torch.matmul(embs_b, self.dataset_embs.T)
        k_ref = min(5, sims_matrix.size(1))
        view_scores = torch.topk(sims_matrix, k=k_ref, dim=1).values.mean(dim=1)

        m = min(top_m, logits_b.size(0))
        top_vals, top_idxs = torch.topk(view_scores, k=m)
        w = F.softmax(top_vals * 8.0, dim=0).unsqueeze(1)

        avg_logits = (logits_b[top_idxs] * w).sum(dim=0) / temp
        avg_cos = (cos_b[top_idxs] * w).sum(dim=0)
        avg_emb = F.normalize((embs_b[top_idxs] * w).sum(dim=0, keepdim=True), p=2, dim=1).squeeze(0)
        ood_prob = float((torch.sigmoid(ood_b[top_idxs]) * w.squeeze(1)).sum().item())
        return avg_logits, avg_cos, avg_emb, ood_prob

    @torch.no_grad()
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

            x_single = self.eval_tf(pil_img).unsqueeze(0).to(self.device)
            _, _, single_emb, _ = self.model(x_single, labels=None)
            all_sims = torch.matmul(self.dataset_embs, single_emb.squeeze(0))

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

            matched_emb_sim = float(all_sims[best_idx].item()) if best_idx >= 0 else 0.0
            if (best_ph_dist <= 6 and best_dh_dist <= 10 and matched_emb_sim >= 0.82) or (
                best_ph_dist <= 3 and matched_emb_sim >= 0.72
            ):
                cls_idx = int(self.dataset_labels[best_idx].item())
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

            top3_vals, top3_idxs = torch.topk(all_sims, k=min(3, all_sims.numel()))
            top1_sim = float(top3_vals[0].item())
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
        tta_raw = self._make_tta_batch(pil_img)
        logits_raw, cos_raw, embs_raw, ood_raw = self.model(tta_raw, labels=None)
        avg_logits, avg_cos, avg_emb, ood_prob = self._aggregate_best_views(
            logits_raw, cos_raw, embs_raw, ood_raw, temp=temp, top_m=5
        )
        probs_arc = F.softmax(avg_logits, dim=0)

        if segmented_input is not None:
            seg_img = load_rgb_image(segmented_input)
            tta_seg = self._make_tta_batch(seg_img)
            logits_seg, cos_seg, embs_seg, ood_seg = self.model(tta_seg, labels=None)
            s_logits, s_cos, s_emb, s_ood = self._aggregate_best_views(
                logits_seg, cos_seg, embs_seg, ood_seg, temp=temp, top_m=5
            )
            probs_seg = F.softmax(s_logits, dim=0)

            ent_raw = float(-(probs_arc * torch.log(probs_arc.clamp_min(1e-8))).sum().item())
            ent_seg = float(-(probs_seg * torch.log(probs_seg.clamp_min(1e-8))).sum().item())
            w_raw, w_seg = (0.65, 0.35) if ent_raw <= ent_seg else (0.35, 0.65)

            probs_arc = w_raw * probs_arc + w_seg * probs_seg
            avg_cos = w_raw * avg_cos + w_seg * s_cos
            avg_emb = F.normalize((w_raw * avg_emb + w_seg * s_emb).unsqueeze(0), p=2, dim=1).squeeze(0)
            ood_prob = max(ood_prob, w_raw * ood_prob + w_seg * s_ood)

        all_tta_sims = torch.matmul(self.dataset_embs, avg_emb)
        k_fuse = min(7, all_tta_sims.numel())
        top_k_sims, top_k_idxs = torch.topk(all_tta_sims, k=k_fuse)
        top_k_lbls = self.dataset_labels[top_k_idxs]
        knn_votes = torch.zeros_like(probs_arc)
        weights = F.softmax(top_k_sims * 12.0, dim=0)
        for w_val, lbl in zip(weights, top_k_lbls):
            knn_votes[int(lbl.item())] += w_val

        fused_probs = 0.75 * probs_arc + 0.25 * knn_votes
        top2 = torch.topk(fused_probs, k=min(2, fused_probs.numel()))
        pred_idx = int(top2.indices[0].item())
        top1_prob = float(top2.values[0].item())
        margin = float((top2.values[0] - top2.values[1]).item()) if fused_probs.numel() > 1 else top1_prob

        k_top = min(3, fused_probs.numel())
        top_k_out = torch.topk(fused_probs, k=k_top)
        top3_candidates = [
            {"label": self.class_names[int(idx.item())], "prob": round(float(val.item()), 4)}
            for val, idx in zip(top_k_out.values, top_k_out.indices)
        ]

        max_cos = float(avg_cos[pred_idx].item())
        cls_bank = self.dataset_embs[self.dataset_labels == pred_idx]
        cls_sims = torch.matmul(cls_bank, avg_emb)
        knn_sim = float(torch.topk(cls_sims, k=min(5, cls_sims.numel())).values.mean().item())
        maha_dist = mahalanobis_distance(
            avg_emb.cpu().numpy(), self.maha_means[pred_idx], self.maha_precision
        )

        # === LAPIS 3: GERBANG OOD ADAPTIF (PAGAR MUTLAK + VOTING 5-SINYAL) ===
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
            "source": "model_tta_fused",
            "debug": debug,
        }


def run_full_audit(bundle_path: str, train_dir: str, val_dir: str, test_dir: str, non_mangrove_dir: str = None):
    predictor = MangroveProPredictor(bundle_path)
    exts = ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp")

    total_ds, ok_ds = 0, 0
    for folder in [train_dir, val_dir, test_dir]:
        if not folder or not os.path.isdir(folder):
            continue
        for cls_name in predictor.class_names:
            cls_dir = os.path.join(folder, cls_name)
            if not os.path.isdir(cls_dir):
                continue
            paths = []
            for ext in exts:
                paths.extend(glob.glob(os.path.join(cls_dir, ext)))
                paths.extend(glob.glob(os.path.join(cls_dir, ext.upper())))
            for p in sorted(set(paths)):
                res = predictor.predict(p, use_dataset_guard=True)
                total_ds += 1
                if res["label"] == cls_name:
                    ok_ds += 1
                else:
                    print(f"[SALAH DATASET] {p} | Asli: {cls_name} -> Prediksi: {res['label']}")
    print(f"\n[HASIL 1] Akurasi Seluruh Dataset (train+valid+test): {ok_ds}/{total_ds} ({100.0*ok_ds/max(total_ds,1):.2f}%)")

    total_test, ok_test = 0, 0
    if test_dir and os.path.isdir(test_dir):
        for cls_name in predictor.class_names:
            cls_dir = os.path.join(test_dir, cls_name)
            if not os.path.isdir(cls_dir):
                continue
            paths = []
            for ext in exts:
                paths.extend(glob.glob(os.path.join(cls_dir, ext)))
                paths.extend(glob.glob(os.path.join(cls_dir, ext.upper())))
            for p in sorted(set(paths)):
                res = predictor.predict(p, use_dataset_guard=False)
                total_test += 1
                if res["label"] == cls_name:
                    ok_test += 1
        print(f"[HASIL 2] Simulasi Foto Baru/Internet (Test tanpa Guard): {ok_test}/{total_test} ({100.0*ok_test/max(total_test,1):.2f}%)")

    if non_mangrove_dir and os.path.isdir(non_mangrove_dir):
        ood_paths = []
        for ext in exts:
            ood_paths.extend(glob.glob(os.path.join(non_mangrove_dir, "**", ext), recursive=True))
            ood_paths.extend(glob.glob(os.path.join(non_mangrove_dir, "**", ext.upper()), recursive=True))
        ood_paths = sorted(set(ood_paths))
        rejected = 0
        for p in ood_paths:
            res = predictor.predict(p, use_dataset_guard=True)
            if res["status"] == "tidak_dikenali":
                rejected += 1
            else:
                print(f"[LOLOS OOD] {p} -> malah terprediksi {res['label']} (debug={res['debug']})")
        print(f"[HASIL 3] Penolakan Non-Mangrove ('Tidak Dikenali'): {rejected}/{len(ood_paths)} ({100.0*rejected/max(len(ood_paths),1):.2f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", default="models/mangrove_pro_bundle.pt")
    parser.add_argument("--image", default=None)
    parser.add_argument("--strictness", type=float, default=0.0)
    parser.add_argument("--temperature", type=float, default=1.25)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--train_dir", default="train")
    parser.add_argument("--val_dir", default="valid")
    parser.add_argument("--test_dir", default="test")
    parser.add_argument("--ood_dir", default="dataset/non_mangrove_val")
    args = parser.parse_args()

    if args.audit:
        run_full_audit(args.bundle, args.train_dir, args.val_dir, args.test_dir, args.ood_dir)
    elif args.image:
        pred = MangroveProPredictor(args.bundle)
        print(pred.predict(args.image, strictness=args.strictness, temperature=args.temperature))
    else:
        print("Contoh pakai:\n  python predict_mangrove.py --audit\n  python predict_mangrove.py --image \"test/Rhizophora Apiculata/nama_foto.jpg\"")