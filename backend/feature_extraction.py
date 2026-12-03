import cv2
import numpy as np


FEATURE_NAMES_12 = [
    # 4 Fitur Bentuk
    "Area",
    "Perimeter",
    "Aspect_Ratio",
    "Circularity",
    # 5 Fitur Tekstur GLCM
    "Contrast",
    "Dissimilarity",
    "Homogeneity",
    "Energy",
    "Correlation",
    # 3 Fitur Warna HSV
    "Mean_H",
    "Mean_S",
    "Mean_V",
]


def _compute_glcm_5(gray_img, mask, levels=32):
    quantized = np.clip((gray_img.astype(np.int32) * levels) // 256, 0, levels - 1)
    valid = mask > 0
    offsets = [(0, 1), (-1, 1), (-1, 0), (-1, -1)]
    i_idx, j_idx = np.indices((levels, levels))

    vals = {k: [] for k in ("Contrast", "Dissimilarity", "Homogeneity", "Energy", "Correlation")}
    h, w = quantized.shape

    for dy, dx in offsets:
        y1s, y1e = max(0, -dy), min(h, h - dy)
        x1s, x1e = max(0, -dx), min(w, w - dx)
        y2s, y2e = y1s + dy, y1e + dy
        x2s, x2e = x1s + dx, x1e + dx

        p1 = quantized[y1s:y1e, x1s:x1e]
        p2 = quantized[y2s:y2e, x2s:x2e]
        pair_ok = valid[y1s:y1e, x1s:x1e] & valid[y2s:y2e, x2s:x2e]

        v1 = p1[pair_ok] if np.any(pair_ok) else p1.ravel()
        v2 = p2[pair_ok] if np.any(pair_ok) else p2.ravel()

        glcm = np.zeros((levels, levels), dtype=np.float64)
        np.add.at(glcm, (v1, v2), 1.0)
        glcm = glcm + glcm.T
        total = glcm.sum()
        if total <= 0:
            for k in vals:
                vals[k].append(0.0)
            continue

        P = glcm / total
        diff = i_idx - j_idx
        contrast = float(np.sum(P * (diff ** 2)))
        dissimilarity = float(np.sum(P * np.abs(diff)))
        homogeneity = float(np.sum(P / (1.0 + diff ** 2)))
        energy = float(np.sqrt(np.sum(P ** 2)))

        mu_i = np.sum(i_idx * P)
        mu_j = np.sum(j_idx * P)
        std_i = np.sqrt(np.sum(P * ((i_idx - mu_i) ** 2)))
        std_j = np.sqrt(np.sum(P * ((j_idx - mu_j) ** 2)))
        denom = std_i * std_j
        correlation = float(np.sum(P * (i_idx - mu_i) * (j_idx - mu_j)) / denom) if denom > 1e-10 else 0.0

        vals["Contrast"].append(contrast)
        vals["Dissimilarity"].append(dissimilarity)
        vals["Homogeneity"].append(homogeneity)
        vals["Energy"].append(energy)
        vals["Correlation"].append(correlation)

    return [float(np.mean(vals[k])) for k in ("Contrast", "Dissimilarity", "Homogeneity", "Energy", "Correlation")]


def extract_12_features(segmented_bgr, mask):
    """
    Mengekstrak 12 fitur utama daun mangrove + Indeks Kehijauan ExG.
    """
    # Normalisasi skala ukuran ke kanvas 256x256 agar Area & Perimeter konsisten
    seg_norm = cv2.resize(segmented_bgr, (256, 256), interpolation=cv2.INTER_AREA)
    mask_norm = cv2.resize(mask, (256, 256), interpolation=cv2.INTER_NEAREST)

    # 1. Fitur Bentuk (4)
    contours, _ = cv2.findContours(mask_norm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cnt = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(cnt))
        perimeter = float(cv2.arcLength(cnt, True))
        _, _, bw, bh = cv2.boundingRect(cnt)
        aspect_ratio = float(bw) / float(bh) if bh > 0 else 0.0
        circularity = (4.0 * np.pi * area / (perimeter ** 2)) if perimeter > 0 else 0.0
    else:
        area, perimeter, aspect_ratio, circularity = 0.0, 0.0, 0.0, 0.0

    # 2. Fitur Tekstur GLCM (5)
    gray = cv2.cvtColor(seg_norm, cv2.COLOR_BGR2GRAY)
    contrast, dissimilarity, homogeneity, energy, correlation = _compute_glcm_5(gray, mask_norm)

    # 3. Fitur Warna HSV (3) + Indeks Kehijauan ExG
    valid = mask_norm > 0
    if not np.any(valid):
        valid = np.ones(mask_norm.shape, dtype=bool)

    hsv = cv2.cvtColor(seg_norm, cv2.COLOR_BGR2HSV)
    hsv_pixels = hsv[valid].astype(np.float64)
    mean_h = float(hsv_pixels[:, 0].mean())
    mean_s = float(hsv_pixels[:, 1].mean())
    mean_v = float(hsv_pixels[:, 2].mean())

    rgb = cv2.cvtColor(seg_norm, cv2.COLOR_BGR2RGB).astype(np.float64)
    r_ch = rgb[:, :, 0][valid]
    g_ch = rgb[:, :, 1][valid]
    b_ch = rgb[:, :, 2][valid]
    exg = float(np.mean(2.0 * g_ch - r_ch - b_ch))
    exg_label = "Tinggi" if exg >= 35 else ("Sedang" if exg >= 10 else "Rendah")

    vec = np.array(
        [
            area,
            perimeter,
            aspect_ratio,
            circularity,
            contrast,
            dissimilarity,
            homogeneity,
            energy,
            correlation,
            mean_h,
            mean_s,
            mean_v,
        ],
        dtype=np.float64,
    )
    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)

    feat_dict = {name: round(float(v), 4) for name, v in zip(FEATURE_NAMES_12, vec)}
    return vec, feat_dict, round(exg, 2), exg_label