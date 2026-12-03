import base64
import cv2
import numpy as np


def decode_image(image_input):
    """Membaca gambar dari path file, bytes, atau numpy array BGR."""
    if isinstance(image_input, str):
        img = cv2.imread(image_input)
        if img is None:
            raise ValueError(f"Gambar tidak dapat dibaca: {image_input}")
        return img
    if isinstance(image_input, (bytes, bytearray)):
        arr = np.frombuffer(image_input, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Data gambar tidak valid.")
        return img
    if isinstance(image_input, np.ndarray):
        if image_input.ndim == 2:
            return cv2.cvtColor(image_input, cv2.COLOR_GRAY2BGR)
        return image_input.copy()
    raise ValueError("Format input citra tidak didukung.")


def segment_grabcut(bgr_img, bbox=None):
    """
    Memotong area bounding box (x, y, w, h) lalu menjalankan GrabCut
    untuk memisahkan daun dari latar belakang.
    """
    h_img, w_img = bgr_img.shape[:2]

    if bbox is not None:
        x, y, w, h = bbox
        x = max(0, min(int(x), w_img - 2))
        y = max(0, min(int(y), h_img - 2))
        w = max(8, min(int(w), w_img - x))
        h = max(8, min(int(h), h_img - y))
        roi = bgr_img[y : y + h, x : x + w].copy()
    else:
        roi = bgr_img.copy()

    # Batasi ukuran maksimum ROI agar GrabCut cepat (< 150 ms) namun tetap tajam
    max_dim = 360
    rh, rw = roi.shape[:2]
    scale = min(1.0, max_dim / float(max(rh, rw)))
    if scale < 1.0:
        roi_work = cv2.resize(
            roi,
            (max(16, int(rw * scale)), max(16, int(rh * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        roi_work = roi.copy()

    wh, ww = roi_work.shape[:2]
    mask = np.zeros((wh, ww), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    mx = max(2, int(ww * 0.05))
    my = max(2, int(wh * 0.05))
    rect = (mx, my, max(4, ww - 2 * mx), max(4, wh - 2 * my))

    try:
        cv2.grabCut(roi_work, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
        fg_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    except cv2.error:
        fg_mask = np.zeros((wh, ww), np.uint8)

    # Pembersihan kontur agar hanya menyisakan daun utama tanpa bintik noise
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    clean_mask = np.zeros_like(fg_mask)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(clean_mask, [largest], -1, 255, thickness=cv2.FILLED)

    ratio = float(np.count_nonzero(clean_mask)) / float(wh * ww)

    # Fallback jika GrabCut terlalu sempit atau terlalu penuh
    if ratio < 0.04 or ratio > 0.97:
        gray = cv2.cvtColor(roi_work, cv2.COLOR_BGR2GRAY)
        border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
        flag = cv2.THRESH_BINARY_INV if np.median(border) > 127 else cv2.THRESH_BINARY
        _, otsu_mask = cv2.threshold(gray, 0, 255, flag + cv2.THRESH_OTSU)
        otsu_mask = cv2.morphologyEx(otsu_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        cnts, _ = cv2.findContours(otsu_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            clean_mask = np.zeros_like(otsu_mask)
            cv2.drawContours(clean_mask, [max(cnts, key=cv2.contourArea)], -1, 255, thickness=cv2.FILLED)
            ratio = float(np.count_nonzero(clean_mask)) / float(wh * ww)

    if ratio < 0.03:
        clean_mask = np.full((wh, ww), 255, dtype=np.uint8)
        ratio = 1.0

    # Kembalikan mask ke resolusi ROI asli
    full_mask = cv2.resize(clean_mask, (rw, rh), interpolation=cv2.INTER_NEAREST)
    segmented = cv2.bitwise_and(roi, roi, mask=full_mask)

    return {
        "roi": roi,
        "mask": full_mask,
        "segmented": segmented,
        "ratio": round(ratio, 4),
    }


def encode_png_data_url(bgr_img):
    ok, buf = cv2.imencode(".png", bgr_img)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf).decode("utf-8")