import os
import io
import time
import random
import hashlib
import requests
from PIL import Image, ImageOps

BASE_DIR = "dataset"
TRAIN_OOD_DIR = os.path.join(BASE_DIR, "non_mangrove_train")
VAL_OOD_DIR = os.path.join(BASE_DIR, "non_mangrove_val")

VAL_RATIO = 0.20
MIN_SIZE = 180
SEED = 42

HEADERS = {
    "User-Agent": "MangroveOODDatasetBuilder/1.0 (Academic Research; Python Requests)"
}

FORBIDDEN_KEYWORDS = (
    "mangrove", "rhizophora", "bruguiera", "sonneratia", "avicennia",
    "ceriops", "xylocarpus", "lumnitzera", "nypa", "aegiceras",
    "map", "distribution", "diagram", "illustration", "drawing",
    "herbarium", "stamp", "logo", "icon", "coat of arms", "flag", "chart"
)

LEAF_CATEGORIES = [
    ("daun_mangga",         "Mangifera indica",         "Mangifera indica leaf",         12),
    ("daun_jambu_biji",     "Psidium guajava",          "Psidium guajava leaf",          12),
    ("daun_jambu_air",      "Syzygium aqueum",          "Syzygium aqueum leaf",          10),
    ("daun_nangka",         "Artocarpus heterophyllus", "Artocarpus heterophyllus leaf", 10),
    ("daun_alpukat",        "Persea americana",         "Persea americana leaf",         10),
    ("daun_beringin",       "Ficus benjamina",          "Ficus benjamina leaf",          10),
    ("daun_pisang",         "Musa acuminata",           "banana leaf green",             10),
    ("daun_singkong",       "Manihot esculenta",        "Manihot esculenta leaf",        10),
    ("daun_pepaya",         "Carica papaya",            "Carica papaya leaf",            8),
    ("daun_monstera",       "Monstera deliciosa",       "Monstera deliciosa leaf",       8),
    ("daun_keladi",         "Caladium bicolor",         "Caladium bicolor leaf",         8),
    ("daun_sirih_gading",   "Epipremnum aureum",        "Epipremnum aureum leaf",        8),
    ("daun_kembang_sepatu", "Hibiscus rosa-sinensis",   "Hibiscus leaf green",           8),
]

NON_LEAF_CATEGORIES = [
    ("objek_batu",       "natural rock stone texture", 5),
    ("objek_kayu",       "tree bark wood texture",     5),
    ("objek_bangunan",   "modern house building",      5),
    ("objek_jalan",      "asphalt road street",        5),
    ("objek_kendaraan",  "car motorcycle vehicle",     5),
    ("objek_hewan",      "domestic cat dog animal",    5),
    ("objek_makanan",    "rice plate food meal",       5),
    ("objek_air_langit", "blue sky ocean water",       5),
]


def is_clean_title(text: str) -> bool:
    low = (text or "").lower()
    return not any(bad in low for bad in FORBIDDEN_KEYWORDS)


def fetch_inaturalist_urls(taxon_name: str, limit: int = 35):
    url = "https://api.inaturalist.org/v1/observations"
    params = {
        "taxon_name": taxon_name,
        "photos": "true",
        "quality_grade": "research",
        "per_page": min(limit, 50),
        "order_by": "votes",
    }
    urls = []
    try:
        resp = requests.get(url, params=params, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        for obs in data.get("results", []):
            desc = f"{obs.get('species_guess', '')} {obs.get('description', '')}"
            if not is_clean_title(desc):
                continue
            for p in obs.get("photos", []):
                raw_url = p.get("url")
                if raw_url:
                    urls.append(raw_url.replace("/square.", "/medium."))
                    break
    except Exception as e:
        print(f"  [Info] iNaturalist gagal untuk '{taxon_name}': {e}")
    return urls


def fetch_wikimedia_urls(query: str, limit: int = 35):
    url = "https://commons.wikimedia.org/w/api.php"
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": f"{query} filetype:bitmap",
        "gsrnamespace": 6,
        "gsrlimit": min(limit, 50),
        "prop": "imageinfo",
        "iiprop": "url|mime|size",
        "iiurlwidth": 640,
    }
    urls = []
    try:
        resp = requests.get(url, params=params, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        pages = resp.json().get("query", {}).get("pages", {})
        for page in pages.values():
            title = page.get("title", "")
            if not is_clean_title(title):
                continue
            info_list = page.get("imageinfo", [])
            if not info_list:
                continue
            info = info_list[0]
            if info.get("mime", "") not in ("image/jpeg", "image/png", "image/webp"):
                continue
            img_url = info.get("thumburl") or info.get("url")
            if img_url:
                urls.append(img_url)
    except Exception as e:
        print(f"  [Info] Wikimedia gagal untuk '{query}': {e}")
    return urls


def download_and_validate(url: str, seen_hashes: set):
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        img = Image.open(io.BytesIO(resp.content))
        img = ImageOps.exif_transpose(img).convert("RGB")

        w, h = img.size
        if w < MIN_SIZE or h < MIN_SIZE:
            return None
        if max(w, h) / max(1, min(w, h)) > 2.8:
            return None

        img_hash = hashlib.sha256(img.resize((64, 64)).tobytes()).hexdigest()
        if img_hash in seen_hashes:
            return None
        seen_hashes.add(img_hash)
        return img
    except Exception:
        return None


def save_category_images(cat_name: str, urls: list, target_count: int, seen_hashes: set):
    collected = []
    for u in urls:
        if len(collected) >= target_count:
            break
        img = download_and_validate(u, seen_hashes)
        if img is not None:
            collected.append(img)
        time.sleep(0.15)

    if not collected:
        return 0, 0

    random.shuffle(collected)
    n_val = max(1, int(round(len(collected) * VAL_RATIO))) if len(collected) >= 3 else 0
    val_imgs = collected[:n_val]
    train_imgs = collected[n_val:]

    for idx, img in enumerate(train_imgs, start=1):
        img.save(os.path.join(TRAIN_OOD_DIR, f"{cat_name}_train_{idx:03d}.jpg"), format="JPEG", quality=92)

    for idx, img in enumerate(val_imgs, start=1):
        img.save(os.path.join(VAL_OOD_DIR, f"{cat_name}_val_{idx:03d}.jpg"), format="JPEG", quality=92)

    return len(train_imgs), len(val_imgs)


def main():
    random.seed(SEED)
    os.makedirs(TRAIN_OOD_DIR, exist_ok=True)
    os.makedirs(VAL_OOD_DIR, exist_ok=True)

    seen_hashes = set()
    total_train, total_val = 0, 0

    print("=== 1/2: Mengunduh Foto Daun Non-Mangrove ===")
    for cat_name, taxon, wiki_q, target in LEAF_CATEGORIES:
        print(f"-> Kategori '{cat_name}' (target {target} foto)...")
        urls = fetch_inaturalist_urls(taxon, limit=target * 3)
        if len(urls) < target * 2:
            urls.extend(fetch_wikimedia_urls(wiki_q, limit=target * 3))
        tr, va = save_category_images(cat_name, urls, target, seen_hashes)
        total_train += tr
        total_val += va
        print(f"   Tersimpan: train={tr}, val={va}")
        time.sleep(0.5)

    print("\n=== 2/2: Mengunduh Foto Objek Bukan Daun ===")
    for cat_name, wiki_q, target in NON_LEAF_CATEGORIES:
        print(f"-> Kategori '{cat_name}' (target {target} foto)...")
        urls = fetch_wikimedia_urls(wiki_q, limit=target * 4)
        tr, va = save_category_images(cat_name, urls, target, seen_hashes)
        total_train += tr
        total_val += va
        print(f"   Tersimpan: train={tr}, val={va}")
        time.sleep(0.5)

    print("\n====================================================")
    print("SELESAI MEMBANGUN DATASET NON-MANGROVE!")
    print(f"  Folder Train : {TRAIN_OOD_DIR} ({total_train} foto)")
    print(f"  Folder Val   : {VAL_OOD_DIR} ({total_val} foto)")
    print("====================================================")


if __name__ == "__main__":
    main()