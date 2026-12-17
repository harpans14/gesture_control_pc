from pathlib import Path
import sys

DATA_ROOT = Path("data")
TARGET_CLASSES = [
    "palm", "one", "peace", "like", "dislike",
    "ok", "call", "three", "four", "fist",
]


def main():
    print("=== 1. CEK PYTHON & LIBRARY ===")
    print("Python:", sys.version.split()[0])
    libs = [
        "torch", "torchvision", "cv2", "mediapipe",
        "pyautogui", "screen_brightness_control", "onnxruntime", "sklearn", "PIL",
    ]
    for pkg in libs:
        try:
            mod = __import__(pkg)
            print(f"  [OK] {pkg} ({getattr(mod, '__version__', 'OK')})")
        except Exception as e:
            print(f"  [GAGAL] {pkg} -> {e}")

    print("\n=== 2. CEK API MEDIAPIPE ===")
    try:
        import mediapipe as mp
        has_solutions = hasattr(mp, "solutions") and hasattr(mp.solutions, "hands")
        has_tasks = hasattr(mp, "tasks")
        print(f"  mp.solutions.hands : {'TERSEDIA' if has_solutions else 'TIDAK ADA'}")
        print(f"  mp.tasks           : {'TERSEDIA' if has_tasks else 'TIDAK ADA'}")
    except Exception as e:
        print(f"  [GAGAL] MediaPipe error: {e}")

    print("\n=== 3. CEK DATASET HAGRID 30K ===")
    if not DATA_ROOT.exists():
        print("  [GAGAL] Folder 'data/' belum ada. Ekstrak ZIP HaGRID ke folder 'data/' dulu.")
    else:
        ann_matches = [p for p in DATA_ROOT.rglob("ann_train_val") if p.is_dir()]
        img_matches = [p for p in DATA_ROOT.rglob("hagrid_30k") if p.is_dir()]
        if not ann_matches or not img_matches:
            print("  [GAGAL] Folder 'ann_train_val' atau 'hagrid_30k' belum ditemukan di dalam 'data/'.")
            print("  Isi folder data/:", [p.name for p in DATA_ROOT.iterdir()])
        else:
            ann_dir, img_dir = ann_matches[0], img_matches[0]
            print(f"  [OK] Anotasi : {ann_dir}")
            print(f"  [OK] Gambar  : {img_dir}")
            missing, total_jpg = [], 0
            for cls_name in TARGET_CLASSES:
                jfile = ann_dir / f"{cls_name}.json"
                cdir = img_dir / f"train_val_{cls_name}"
                if not jfile.exists() or not cdir.exists():
                    missing.append(cls_name)
                else:
                    total_jpg += len(list(cdir.glob("*.jpg")))
            if missing:
                print(f"  [PERINGATAN] Kelas belum lengkap: {missing}")
            else:
                print(f"  [OK] 10 kelas utama lengkap! Total gambar (.jpg): {total_jpg}")

    print("\n=== 4. CEK WEBCAM & BRIGHTNESS ===")
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        ok, frame = cap.read()
        cap.release()
        print(f"  [OK] Webcam aktif: {frame.shape[1]}x{frame.shape[0]}" if ok else "  [GAGAL] Webcam tidak terbaca.")
    except Exception as e:
        print(f"  [GAGAL] Webcam error: {e}")

    try:
        import screen_brightness_control as sbc
        print(f"  [OK] Brightness layar terbaca: {sbc.get_brightness()}%")
    except Exception as e:
        print(f"  [GAGAL] Brightness error: {e}")


if __name__ == "__main__":
    main()