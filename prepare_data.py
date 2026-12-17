import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

DATA_ROOT = Path("data")
OUT_DIR = Path("outputs")
OUT_DIR.mkdir(exist_ok=True)
SEED = 42

SELECTED_CLASSES = [
    "palm",
    "one",
    "peace",
    "like",
    "dislike",
    "ok",
    "call",
    "three",
    "four",
    "fist",
]

GESTURE_FEATURES = {
    "palm":       "Play / Pause (Space)",
    "one":        "Scroll Atas / Prev Video",
    "peace":      "Scroll Bawah / Next Video",
    "like":       "Volume Up (+)",
    "dislike":    "Volume Down (-)",
    "ok":         "Like Video",
    "call":       "Screenshot",
    "three":      "Brightness Up (+10%)",
    "four":       "Brightness Down (-10%)",
    "fist":       "Safety Lock (Aktif/Kunci)",
    "no_gesture": "Idle / Abaikan",
}


def find_ann_dir(root: Path) -> Path:
    matches = [p for p in root.rglob("ann_train_val") if p.is_dir()]
    if not matches:
        raise FileNotFoundError("Folder 'ann_train_val' tidak ditemukan di dalam 'data/'.")
    return matches[0]


def find_class_image_dir(root: Path, cls_name: str) -> Path:
    for pattern in (f"train_val_{cls_name}", cls_name):
        matches = [p for p in root.rglob(pattern) if p.is_dir() and any(p.glob("*.jpg"))]
        if matches:
            return matches[0]
    raise FileNotFoundError(f"Folder gambar untuk kelas '{cls_name}' tidak ditemukan di 'data/'.")


def crop_hand_square_rgb(img: Image.Image, bbox, expand: float = 1.35) -> Image.Image:
    """Potong area tangan berbentuk persegi berdasarkan normalized bbox [x, y, w, h]."""
    W, H = img.size
    x, y, w, h = bbox
    cx = (x + w / 2.0) * W
    cy = (y + h / 2.0) * H
    side = max(w * W, h * H) * expand

    x1 = int(round(cx - side / 2.0))
    y1 = int(round(cy - side / 2.0))
    x2 = int(round(cx + side / 2.0))
    y2 = int(round(cy + side / 2.0))

    x1_c, y1_c = max(0, x1), max(0, y1)
    x2_c, y2_c = min(W, x2), min(H, y2)
    crop = img.crop((x1_c, y1_c, x2_c, y2_c))

    cw, ch = crop.size
    s = max(cw, ch)
    square = Image.new("RGB", (s, s), (0, 0, 0))
    square.paste(crop, ((s - cw) // 2, (s - ch) // 2))
    return square


def main():
    ann_dir = find_ann_dir(DATA_ROOT)
    print(f"[OK] Folder anotasi ditemukan: {ann_dir}")

    gesture_records = []
    no_gesture_records = []

    for cls_name in SELECTED_CLASSES:
        ann_file = ann_dir / f"{cls_name}.json"
        if not ann_file.exists():
            raise FileNotFoundError(f"File anotasi tidak ditemukan: {ann_file}")
        cls_img_dir = find_class_image_dir(DATA_ROOT, cls_name)

        existing_imgs = {p.stem: p for p in cls_img_dir.glob("*.jpg")}
        with open(ann_file, "r", encoding="utf-8") as f:
            ann_data = json.load(f)

        for img_id, img_path in existing_imgs.items():
            entry = ann_data.get(img_id)
            if not entry:
                continue
            user_id = str(entry.get("user_id", img_id))
            for bbox, lbl in zip(entry.get("bboxes", []), entry.get("labels", [])):
                if lbl == cls_name:
                    gesture_records.append({
                        "filepath": str(img_path.as_posix()),
                        "user_id": user_id,
                        "class_name": cls_name,
                        "x": float(bbox[0]),
                        "y": float(bbox[1]),
                        "w": float(bbox[2]),
                        "h": float(bbox[3]),
                    })
                elif lbl == "no_gesture":
                    no_gesture_records.append({
                        "filepath": str(img_path.as_posix()),
                        "user_id": user_id,
                        "class_name": "no_gesture",
                        "x": float(bbox[0]),
                        "y": float(bbox[1]),
                        "w": float(bbox[2]),
                        "h": float(bbox[3]),
                    })

    rng = np.random.default_rng(SEED)
    target_idle = int(len(gesture_records) / len(SELECTED_CLASSES))
    if len(no_gesture_records) > target_idle:
        idxs = rng.choice(len(no_gesture_records), size=target_idle, replace=False)
        no_gesture_records = [no_gesture_records[i] for i in idxs]

    df = pd.DataFrame(gesture_records + no_gesture_records)
    class_names = SELECTED_CLASSES + (["no_gesture"] if len(no_gesture_records) > 0 else [])
    class_to_idx = {name: i for i, name in enumerate(class_names)}
    df["label"] = df["class_name"].map(class_to_idx)

    # Subject-based split berdasarkan user_id (80% train, 10% val, 10% test)
    unique_users = np.array(sorted(df["user_id"].unique()))
    rng.shuffle(unique_users)
    n_users = len(unique_users)
    n_train = int(0.8 * n_users)
    n_val = int(0.1 * n_users)

    train_u = set(unique_users[:n_train])
    val_u = set(unique_users[n_train : n_train + n_val])

    def assign_split(u):
        if u in train_u:
            return "train"
        if u in val_u:
            return "val"
        return "test"

    df["split"] = df["user_id"].map(assign_split)
    csv_path = OUT_DIR / "dataset_splits.csv"
    df.to_csv(csv_path, index=False)

    meta = {
        "dataset": "HaGRID Sample 30k 384p",
        "class_names": class_names,
        "class_to_idx": class_to_idx,
        "gesture_features": {k: GESTURE_FEATURES[k] for k in class_names},
    }
    with open(OUT_DIR / "class_mapping.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("\n=== RINGKASAN DATASET HAGRID 30K (RGB) ===")
    print(f"Total sampel tangan valid : {len(df)}")
    print(f"Total user_id unik        : {n_users}")
    print("\nDistribusi per Split (Bebas User Leakage):")
    print(df["split"].value_counts().reindex(["train", "val", "test"]))
    print("\nJumlah sampel per Kelas:")
    print(df["class_name"].value_counts().reindex(class_names))

    # Buat grid visualisasi hasil crop tangan RGB untuk slide presentasi
    cols = 4
    rows = int(np.ceil(len(class_names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(14, 3.5 * rows))
    axes = axes.flatten()
    fig.suptitle("Sampel Crop Tangan HaGRID 30k (RGB) & Mapping Kontrol PC", fontsize=14, fontweight="bold")

    for i, cname in enumerate(class_names):
        row = df[df["class_name"] == cname].iloc[0]
        img = Image.open(row["filepath"]).convert("RGB")
        cropped = crop_hand_square_rgb(img, [row["x"], row["y"], row["w"], row["h"]])
        axes[i].imshow(cropped)
        axes[i].set_title(f"{cname}\n-> {GESTURE_FEATURES[cname]}", fontsize=9.5, fontweight="bold")
        axes[i].axis("off")

    for j in range(len(class_names), len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    grid_path = OUT_DIR / "sample_gestures.png"
    plt.savefig(grid_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\n[OK] Split tersimpan di  : {csv_path}")
    print(f"[OK] Mapping tersimpan di: {OUT_DIR / 'class_mapping.json'}")
    print(f"[OK] Grid sampel slide   : {grid_path}")


if __name__ == "__main__":
    main()