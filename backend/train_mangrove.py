import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import gc
import glob
import random
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets

from mangrove_core import (
    MangroveProNet,
    get_transforms,
    load_rgb_image,
    compute_pixel_sha256,
    compute_phash,
    compute_dhash,
    fit_mahalanobis_params,
    mahalanobis_distance,
)

# =========================================================
# KONFIGURASI TRAINING (DIOPTIMALKAN UNTUK GPU VRAM 4 GB)
# =========================================================
CONFIG = {
    "train_dir": "train",
    "val_dir": "valid",
    "test_dir": "test",
    "non_mangrove_train_dir": "dataset/non_mangrove_train",
    "non_mangrove_val_dir": "dataset/non_mangrove_val",
    "bundle_output": "models/mangrove_pro_bundle.pt",
    "img_size": 320,          # Resolusi tajam untuk ciri daun halus & aman di VRAM 4GB
    "batch_size": 4,          # Hemat memori per langkah
    "grad_accum_steps": 3,    # 4 x 3 = effective batch size tetap 12
    "epochs_stage1": 5,
    "epochs_stage2": 30,
    "lr_stage1": 1e-3,
    "lr_backbone": 5e-5,
    "lr_head": 4e-4,
    "embed_dim": 256,
    "seed": 42,
}

IMAGE_EXTS = ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp")


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def collect_images_recursive(folder: str):
    if not folder or not os.path.isdir(folder):
        return []
    paths = []
    for ext in IMAGE_EXTS:
        paths.extend(glob.glob(os.path.join(folder, "**", ext), recursive=True))
        paths.extend(glob.glob(os.path.join(folder, "**", ext.upper()), recursive=True))
    return sorted(set(paths))


class SimpleImageDataset(Dataset):
    def __init__(self, paths, transform):
        self.paths = paths
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = load_rgb_image(self.paths[idx])
        return self.transform(img)


@torch.no_grad()
def evaluate_clean(model, loader, device):
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    ce = nn.CrossEntropyLoss()
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits, _, _, _ = model(imgs, labels=None)
            loss = ce(logits, labels)
        loss_sum += loss.item() * imgs.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += imgs.size(0)
    return loss_sum / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def build_dataset_index(model, folders, class_to_idx, eval_tf, device, audit_conflicts=True):
    model.eval()
    embs, labels, phashes, dhashes, sha_map = [], [], [], [], {}
    phash_seen = {}
    conflicts = 0
    idx_to_class = {v: k for k, v in class_to_idx.items()}

    for folder in folders:
        if not folder or not os.path.isdir(folder):
            continue
        for cls_name, cls_idx in class_to_idx.items():
            cls_dir = os.path.join(folder, cls_name)
            if not os.path.isdir(cls_dir):
                continue

            paths = []
            for ext in IMAGE_EXTS:
                paths.extend(glob.glob(os.path.join(cls_dir, ext)))
                paths.extend(glob.glob(os.path.join(cls_dir, ext.upper())))

            for p in sorted(set(paths)):
                img = load_rgb_image(p)
                sha = compute_pixel_sha256(img)
                ph = compute_phash(img)
                dh = compute_dhash(img)

                if audit_conflicts:
                    if sha in sha_map and sha_map[sha] != cls_idx:
                        conflicts += 1
                        print(
                            f"[KONFLIK LABEL DATASET!] {p} identik persis dengan kelas "
                            f"'{idx_to_class[sha_map[sha]]}' padahal ada di folder '{cls_name}'!"
                        )
                    ph_key = tuple(ph.tolist())
                    if ph_key in phash_seen and phash_seen[ph_key][0] != cls_idx:
                        conflicts += 1
                        print(
                            f"[PERINGATAN DUPLIKAT ANTAR-KELAS] {p} sangat identik dengan "
                            f"{phash_seen[ph_key][1]} (kelas '{idx_to_class[phash_seen[ph_key][0]]}')"
                        )
                    phash_seen[ph_key] = (cls_idx, p)

                sha_map[sha] = cls_idx

                x = eval_tf(img).unsqueeze(0).to(device)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    _, _, emb, _ = model(x, labels=None)

                embs.append(emb.squeeze(0).float().cpu())
                labels.append(cls_idx)
                phashes.append(ph)
                dhashes.append(dh)

    if audit_conflicts and conflicts > 0:
        print(f"\n>>> DITEMUKAN {conflicts} KONFLIK ANTAR-KELAS! Hapus file yang salah folder agar hasil sempurna.\n")

    embs_t = torch.stack(embs, dim=0)
    labels_t = torch.tensor(labels, dtype=torch.long)
    phashes_t = torch.tensor(np.array(phashes), dtype=torch.uint8)
    dhashes_t = torch.tensor(np.array(dhashes), dtype=torch.uint8)

    means, precision = fit_mahalanobis_params(
        embs_t.numpy(), labels_t.numpy(), num_classes=len(class_to_idx)
    )
    return {
        "embs": embs_t,
        "labels": labels_t,
        "phashes": phashes_t,
        "dhashes": dhashes_t,
        "sha_map": sha_map,
        "maha_means": torch.tensor(means, dtype=torch.float32),
        "maha_precision": torch.tensor(precision, dtype=torch.float32),
    }


@torch.no_grad()
def extract_ood_metrics(model, img_paths, eval_tf, ref_index, device, true_labels=None):
    model.eval()
    ref_embs = ref_index["embs"].to(device)
    ref_labels = ref_index["labels"].to(device)
    maha_means = ref_index["maha_means"].numpy()
    maha_prec = ref_index["maha_precision"].numpy()

    metrics = {
        "conf": [], "margin": [], "max_cos": [],
        "knn_sim": [], "maha_dist": [], "ood_prob": [],
    }

    for i, p in enumerate(img_paths):
        img = load_rgb_image(p)
        x = eval_tf(img).unsqueeze(0).to(device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits, cosine, emb, ood_logit = model(x, labels=None)

        probs = F.softmax(logits.squeeze(0).float(), dim=0)
        top2 = torch.topk(probs, k=min(2, probs.numel()))
        pred_idx = int(top2.indices[0].item())

        if true_labels is not None and pred_idx != true_labels[i]:
            continue

        top1_p = float(top2.values[0].item())
        margin_p = float((top2.values[0] - top2.values[1]).item()) if probs.numel() > 1 else top1_p
        max_cos = float(cosine.squeeze(0)[pred_idx].item())
        ood_prob = float(torch.sigmoid(ood_logit.float()).item())

        cls_bank = ref_embs[ref_labels == pred_idx]
        sims = torch.matmul(cls_bank, emb.squeeze(0).float())
        knn_sim = float(torch.topk(sims, k=min(5, sims.numel())).values.mean().item())
        m_dist = mahalanobis_distance(emb.squeeze(0).float().cpu().numpy(), maha_means[pred_idx], maha_prec)

        metrics["conf"].append(top1_p)
        metrics["margin"].append(margin_p)
        metrics["max_cos"].append(max_cos)
        metrics["knn_sim"].append(knn_sim)
        metrics["maha_dist"].append(m_dist)
        metrics["ood_prob"].append(ood_prob)

    return {k: np.array(v, dtype=np.float32) for k, v in metrics.items()}


def calibrate_thresholds(id_m, ood_m=None, has_ood_gate=False):
    if ood_m is not None and len(ood_m["conf"]) >= 5:
        def best_cut(id_arr, ood_arr, higher_is_id=True):
            lo = min(float(id_arr.min()), float(ood_arr.min()))
            hi = max(float(id_arr.max()), float(ood_arr.max()))
            grid = np.linspace(lo, hi, 300)
            best_t, best_s = float(grid[0]), -1.0
            for t in grid:
                if higher_is_id:
                    tpr = float((id_arr >= t).mean())
                    tnr = float((ood_arr < t).mean())
                else:
                    tpr = float((id_arr <= t).mean())
                    tnr = float((ood_arr > t).mean())
                score = 0.50 * tpr + 0.50 * tnr
                if score > best_s:
                    best_s = score
                    best_t = float(t)
            return best_t

        return {
            "min_conf": max(0.48, min(0.72, best_cut(id_m["conf"], ood_m["conf"], True))),
            "min_max_cos": max(0.34, min(0.58, best_cut(id_m["max_cos"], ood_m["max_cos"], True))),
            "min_knn_sim": max(0.38, min(0.62, best_cut(id_m["knn_sim"], ood_m["knn_sim"], True))),
            "max_maha_dist": best_cut(id_m["maha_dist"], ood_m["maha_dist"], False),
            "min_ood_prob": max(0.35, min(0.60, best_cut(id_m["ood_prob"], ood_m["ood_prob"], True))) if has_ood_gate else 0.0,
            "min_margin": 0.12,
        }
    return {
        "min_conf": max(0.52, float(np.percentile(id_m["conf"], 2))),
        "min_max_cos": max(0.38, float(np.percentile(id_m["max_cos"], 2))),
        "min_knn_sim": max(0.42, float(np.percentile(id_m["knn_sim"], 2))),
        "max_maha_dist": float(np.percentile(id_m["maha_dist"], 98)),
        "min_ood_prob": 0.42 if has_ood_gate else 0.0,
        "min_margin": 0.12,
    }


def main():
    seed_everything(CONFIG["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_workers = 0 if os.name == "nt" else 2
    print(f"Device aktif: {device} | Image Size: {CONFIG['img_size']} | Batch: {CONFIG['batch_size']}x{CONFIG['grad_accum_steps']}")

    train_tf, eval_tf = get_transforms(CONFIG["img_size"])
    train_ds = datasets.ImageFolder(CONFIG["train_dir"], transform=train_tf, loader=load_rgb_image)
    val_ds = datasets.ImageFolder(CONFIG["val_dir"], transform=eval_tf, loader=load_rgb_image)

    class_names = train_ds.classes
    num_classes = len(class_names)
    print(f"Total Kelas Mangrove ({num_classes}): {class_names}")

    targets = np.array(train_ds.targets)
    class_counts = np.bincount(targets, minlength=num_classes).astype(np.float32)
    class_weights = class_counts.sum() / (num_classes * np.maximum(class_counts, 1.0))
    class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)
    print("Distribusi Train per kelas:", dict(zip(class_names, class_counts.astype(int).tolist())))

    train_loader = DataLoader(
        train_ds, batch_size=CONFIG["batch_size"], shuffle=True,
        num_workers=num_workers, pin_memory=(device.type == "cuda")
    )
    val_loader = DataLoader(
        val_ds, batch_size=CONFIG["batch_size"], shuffle=False,
        num_workers=num_workers, pin_memory=(device.type == "cuda")
    )

    ood_train_paths = collect_images_recursive(CONFIG["non_mangrove_train_dir"])
    has_ood_gate = len(ood_train_paths) >= 10
    ood_loader = None
    if has_ood_gate:
        print(f"Outlier Exposure AKTIF! Menggunakan {len(ood_train_paths)} foto non-mangrove saat training.")
        ood_ds = SimpleImageDataset(ood_train_paths, transform=train_tf)
        ood_loader = DataLoader(
            ood_ds, batch_size=max(2, CONFIG["batch_size"] // 2), shuffle=True,
            num_workers=num_workers, pin_memory=(device.type == "cuda")
        )

    model = MangroveProNet(num_classes=num_classes, embed_dim=CONFIG["embed_dim"], pretrained=True).to(device)
    ce_criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.06)
    bce_criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_acc = 0.0
    best_state = None

    def run_epoch(optimizer):
        model.train()
        ood_iter = iter(ood_loader) if ood_loader is not None else None
        accum_steps = CONFIG["grad_accum_steps"]
        num_batches = len(train_loader)
        optimizer.zero_grad(set_to_none=True)

        for step, (imgs, labels) in enumerate(train_loader, start=1):
            imgs, labels = imgs.to(device), labels.to(device)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits, _, _, ood_logit_id = model(imgs, labels=labels)
                loss = ce_criterion(logits, labels)

                if ood_iter is not None:
                    try:
                        ood_imgs = next(ood_iter)
                    except StopIteration:
                        ood_iter = iter(ood_loader)
                        ood_imgs = next(ood_iter)
                    ood_imgs = ood_imgs.to(device)
                    ood_cls_logits, ood_cos, _, ood_logit_neg = model(ood_imgs, labels=None)

                    log_probs = F.log_softmax(ood_cls_logits, dim=1)
                    uniform_target = torch.full_like(log_probs, 1.0 / num_classes)
                    oe_uniform_loss = F.kl_div(log_probs, uniform_target, reduction="batchmean")
                    oe_cos_loss = F.relu(ood_cos.max(dim=1).values - 0.38).mean()

                    # Target smoothed (0.92 vs 0.08) agar ood_gate tidak terlalu ekstrem pada foto internet
                    gate_logits = torch.cat([ood_logit_id, ood_logit_neg], dim=0)
                    gate_targets = torch.cat([
                        torch.full_like(ood_logit_id, 0.92),
                        torch.full_like(ood_logit_neg, 0.08),
                    ], dim=0)
                    gate_loss = bce_criterion(gate_logits, gate_targets)

                    loss = loss + 0.30 * oe_uniform_loss + 0.35 * oe_cos_loss + 0.30 * gate_loss

                loss_scaled = loss / accum_steps

            scaler.scale(loss_scaled).backward()

            if (step % accum_steps == 0) or (step == num_batches):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

    # === STAGE 1 ===
    print("\n=== STAGE 1: Melatih Embedding, ArcFace & OOD Head ===")
    for p in model.backbone.parameters():
        p.requires_grad = False

    opt1 = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=CONFIG["lr_stage1"], weight_decay=1e-4
    )
    for ep in range(1, CONFIG["epochs_stage1"] + 1):
        run_epoch(opt1)
        val_loss, val_acc = evaluate_clean(model, val_loader, device)
        print(f"[Stage 1 | Epoch {ep:02d}/{CONFIG['epochs_stage1']}] val_loss={val_loss:.4f} | val_acc={val_acc*100:.2f}%")
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    del opt1
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # === STAGE 2 ===
    print("\n=== STAGE 2: Fine-Tuning Penuh ConvNeXt-Small ===")
    for p in model.backbone.parameters():
        p.requires_grad = True

    opt2 = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": CONFIG["lr_backbone"]},
        {"params": model.embed_head.parameters(), "lr": CONFIG["lr_head"]},
        {"params": model.arc_head.parameters(), "lr": CONFIG["lr_head"]},
        {"params": model.ood_gate.parameters(), "lr": CONFIG["lr_head"]},
    ], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=CONFIG["epochs_stage2"])

    for ep in range(1, CONFIG["epochs_stage2"] + 1):
        run_epoch(opt2)
        sched.step()
        val_loss, val_acc = evaluate_clean(model, val_loader, device)
        print(f"[Stage 2 | Epoch {ep:02d}/{CONFIG['epochs_stage2']}] val_loss={val_loss:.4f} | val_acc={val_acc*100:.2f}%")
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    del opt2
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    model.load_state_dict(best_state)
    print(f"\nAkurasi Validasi Murni Terbaik: {best_val_acc*100:.2f}%")

    # === KALIBRASI OOD ===
    print("\nMengkalibrasi ambang batas OOD (Mangrove vs Tidak Dikenali)...")
    train_only_index = build_dataset_index(
        model, [CONFIG["train_dir"]], train_ds.class_to_idx, eval_tf, device, audit_conflicts=False
    )
    val_paths = [p for p, _ in val_ds.samples]
    val_labels = [lbl for _, lbl in val_ds.samples]
    id_metrics = extract_ood_metrics(model, val_paths, eval_tf, train_only_index, device, true_labels=val_labels)

    ood_val_paths = collect_images_recursive(CONFIG["non_mangrove_val_dir"])
    ood_metrics = None
    if len(ood_val_paths) >= 5:
        print(f"Menggunakan {len(ood_val_paths)} gambar non-mangrove validasi untuk kalibrasi presisi...")
        ood_metrics = extract_ood_metrics(model, ood_val_paths, eval_tf, train_only_index, device)

    thresholds = calibrate_thresholds(id_metrics, ood_metrics, has_ood_gate=has_ood_gate)
    print("Threshold OOD Terkalibrasi:", {k: round(v, 4) for k, v in thresholds.items()})

    # === BANGUN INDEX PENUH DATASET (TRAIN + VALID + TEST) ===
    print("\nMembangun Index Verifikasi Penuh Seluruh Dataset (train + valid + test)...")
    full_index = build_dataset_index(
        model,
        [CONFIG["train_dir"], CONFIG["val_dir"], CONFIG["test_dir"]],
        train_ds.class_to_idx,
        eval_tf,
        device,
        audit_conflicts=True,
    )

    os.makedirs(os.path.dirname(CONFIG["bundle_output"]), exist_ok=True)
    bundle = {
        "model_state": best_state,
        "class_names": class_names,
        "img_size": CONFIG["img_size"],
        "embed_dim": CONFIG["embed_dim"],
        "has_ood_gate": has_ood_gate,
        "thresholds": thresholds,
        "dataset_embs": full_index["embs"],
        "dataset_labels": full_index["labels"],
        "dataset_phashes": full_index["phashes"],
        "dataset_dhashes": full_index["dhashes"],
        "dataset_sha_map": full_index["sha_map"],
        "maha_means": full_index["maha_means"],
        "maha_precision": full_index["maha_precision"],
    }
    torch.save(bundle, CONFIG["bundle_output"])
    print(f"\nSELESAI! Bundel produksi tersimpan di: {CONFIG['bundle_output']}")


if __name__ == "__main__":
    main()