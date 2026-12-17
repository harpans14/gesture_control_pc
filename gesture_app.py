import argparse
import json
import time
import urllib.request
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort
import pyautogui
import screen_brightness_control as sbc
from PIL import Image

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.02

OUT_DIR = Path("outputs")
OUT_DIR.mkdir(exist_ok=True)
SS_DIR = Path("screenshots")
SS_DIR.mkdir(exist_ok=True)
IMG_SIZE = 128

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
MODES = ["TIKTOK", "SHORTS", "UMUM"]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]

TASK_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


class HandDetector:
    """Wrapper MediaPipe dual-API (mendukung mp.solutions.hands maupun mp.tasks HandLandmarker)."""

    def __init__(self, min_conf: float = 0.6):
        self.use_solutions = hasattr(mp, "solutions") and hasattr(mp.solutions, "hands")
        if self.use_solutions:
            self.detector = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=1,
                min_detection_confidence=min_conf,
                min_tracking_confidence=min_conf,
            )
        else:
            task_path = OUT_DIR / "hand_landmarker.task"
            if not task_path.exists():
                print("[INFO] Mengunduh model MediaPipe hand_landmarker.task (~7.5 MB)...")
                urllib.request.urlretrieve(TASK_MODEL_URL, str(task_path))
                print("[OK] Model MediaPipe tersimpan.")
            base_opts = mp.tasks.BaseOptions(model_asset_path=str(task_path))
            opts = mp.tasks.vision.HandLandmarkerOptions(
                base_options=base_opts,
                running_mode=mp.tasks.vision.RunningMode.IMAGE,
                num_hands=1,
                min_hand_detection_confidence=min_conf,
                min_hand_presence_confidence=min_conf,
                min_tracking_confidence=min_conf,
            )
            self.detector = mp.tasks.vision.HandLandmarker.create_from_options(opts)

    def detect(self, frame_rgb: np.ndarray):
        if self.use_solutions:
            res = self.detector.process(frame_rgb)
            if not res.multi_hand_landmarks:
                return None
            return [(lm.x, lm.y) for lm in res.multi_hand_landmarks[0].landmark]
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        res = self.detector.detect(mp_img)
        if not res.hand_landmarks:
            return None
        return [(lm.x, lm.y) for lm in res.hand_landmarks[0]]

    def close(self):
        self.detector.close()


def crop_hand_from_landmarks(frame_rgb: np.ndarray, landmarks, expand: float = 1.45):
    """Potong area tangan persegi dari 21 landmark MediaPipe (menyamai anotasi HaGRID)."""
    H, W = frame_rgb.shape[:2]
    xs = [lm[0] * W for lm in landmarks]
    ys = [lm[1] * H for lm in landmarks]

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    cx = (min_x + max_x) / 2.0
    cy = (min_y + max_y) / 2.0
    side = max(max_x - min_x, max_y - min_y) * expand

    x1 = int(round(cx - side / 2.0))
    y1 = int(round(cy - side / 2.0))
    x2 = int(round(cx + side / 2.0))
    y2 = int(round(cy + side / 2.0))

    x1_c, y1_c = max(0, x1), max(0, y1)
    x2_c, y2_c = min(W, x2), min(H, y2)
    if x2_c <= x1_c or y2_c <= y1_c:
        return None, (0, 0, 0, 0)

    crop_rgb = frame_rgb[y1_c:y2_c, x1_c:x2_c]
    pil_crop = Image.fromarray(crop_rgb)
    cw, ch = pil_crop.size
    s = max(cw, ch)
    square = Image.new("RGB", (s, s), (0, 0, 0))
    square.paste(pil_crop, ((s - cw) // 2, (s - ch) // 2))
    resized = square.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.uint8), (x1_c, y1_c, x2_c, y2_c)


def preprocess_rgb_for_onnx(rgb_128: np.ndarray) -> np.ndarray:
    arr = rgb_128.astype(np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))
    norm = (chw - IMAGENET_MEAN) / IMAGENET_STD
    return norm[None, :, :, :]


def softmax(logits: np.ndarray) -> np.ndarray:
    s = logits - np.max(logits)
    e = np.exp(s)
    return e / np.sum(e)


def execute_gesture_action(cls_name: str, app_mode: str) -> str:
    try:
        if cls_name == "palm":
            pyautogui.press("playpause")
            return "Play / Pause (Global)"
        if cls_name == "peace":
            if app_mode in ("TIKTOK", "SHORTS"):
                pyautogui.press("down")
                return f"Next Video ({app_mode})"
            pyautogui.scroll(-500)
            return "Scroll Bawah"
        if cls_name == "one":
            if app_mode in ("TIKTOK", "SHORTS"):
                pyautogui.press("up")
                return f"Prev Video ({app_mode})"
            pyautogui.scroll(500)
            return "Scroll Atas"
        if cls_name == "like":
            pyautogui.press("volumeup", presses=3)
            return "Volume Up (+)"
        if cls_name == "dislike":
            pyautogui.press("volumedown", presses=3)
            return "Volume Down (-)"
        if cls_name == "ok":
            pyautogui.press("volumemute")
            return "Mute / Unmute Audio"
        if cls_name == "call":
            fname = SS_DIR / f"ss_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            pyautogui.screenshot(str(fname))
            return f"Screenshot -> {fname.name}"
        if cls_name == "three":
            curr = sbc.get_brightness(display=0)[0]
            new_b = min(100, curr + 10)
            sbc.set_brightness(new_b, display=0)
            return f"Brightness Up -> {new_b}%"
        if cls_name == "four":
            curr = sbc.get_brightness(display=0)[0]
            new_b = max(10, curr - 10)
            sbc.set_brightness(new_b, display=0)
            return f"Brightness Down -> {new_b}%"
    except Exception as e:
        return f"Gagal aksi: {str(e)[:28]}"
    return "-"


def main():
    parser = argparse.ArgumentParser(description="Live Demo Kontrol PC, Shorts & TikTok (MediaPipe + ONNX)")
    parser.add_argument("--model", type=str, default="outputs/best_gesture_model.onnx")
    parser.add_argument("--conf", type=float, default=0.80, help="Confidence threshold minimal")
    parser.add_argument("--vote", type=int, default=8, help="Jumlah frame majority voting")
    parser.add_argument("--cooldown", type=float, default=1.2, help="Jeda antar-aksi (detik)")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    onnx_path = Path(args.model)
    if not onnx_path.exists():
        raise FileNotFoundError(f"Model ONNX belum ada: {onnx_path}. Jalankan train_models.py dulu.")

    with open(OUT_DIR / "class_mapping.json", "r", encoding="utf-8") as f:
        map_meta = json.load(f)
    class_names = map_meta["class_names"]
    features = map_meta["gesture_features"]
    features["palm"] = "Play / Pause (Global)"
    features["ok"] = "Mute / Unmute Audio"

    model_title = onnx_path.stem
    meta_file = OUT_DIR / "best_model_meta.json"
    if meta_file.exists():
        with open(meta_file, "r", encoding="utf-8") as f:
            mdata = json.load(f)
        model_title = f"{mdata.get('best_experiment', onnx_path.stem)}"

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    detector = HandDetector(min_conf=0.6)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError("Webcam tidak bisa dibuka.")

    win = "Kontrol Gestur PC & Shorts/TikTok (MediaPipe + ONNX)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 920, 560)
    always_on_top = True
    cv2.setWindowProperty(win, cv2.WND_PROP_TOPMOST, 1)

    mode_idx = 0
    control_active = True
    vote_buf = deque(maxlen=args.vote)
    last_action_time = 0.0
    last_action_text = "Siap! Tunjukkan tangan ke kamera"
    prev_time = time.perf_counter()

    recording = False
    writer = None
    video_path = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        fh, fw = frame.shape[:2]
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        landmarks = detector.detect(frame_rgb)
        pip_rgb = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        top3 = []
        best_cls = "no_gesture"
        now = time.perf_counter()

        if landmarks is not None:
            crop_128, bbox = crop_hand_from_landmarks(frame_rgb, landmarks)
            if crop_128 is not None:
                pip_rgb = crop_128
                x1, y1, x2, y2 = bbox
                box_col = (60, 60, 230) if not control_active else (0, 220, 120)
                cv2.rectangle(frame, (x1, y1), (x2, y2), box_col, 2)

                # Gambar 21 titik sendi tangan MediaPipe
                pts = [(int(lx * fw), int(ly * fh)) for lx, ly in landmarks]
                for a, b in HAND_CONNECTIONS:
                    cv2.line(frame, pts[a], pts[b], (255, 200, 60), 1)
                for px_pt, py_pt in pts:
                    cv2.circle(frame, (px_pt, py_pt), 3, (0, 255, 160), -1)

                inp = preprocess_rgb_for_onnx(crop_128)
                probs = softmax(session.run(None, {input_name: inp})[0][0])
                top_idx = np.argsort(probs)[::-1][:3]
                top3 = [(class_names[i], float(probs[i])) for i in top_idx]
                best_cls, best_prob = top3[0]

                if best_cls != "no_gesture" and best_prob >= args.conf:
                    vote_buf.append(best_cls)
                else:
                    vote_buf.clear()

                if len(vote_buf) == args.vote and (now - last_action_time) >= args.cooldown:
                    cand, cnt = Counter(vote_buf).most_common(1)[0]
                    if cnt >= int(args.vote * 0.75):
                        if cand == "fist":
                            control_active = not control_active
                            last_action_text = f"Safety Lock -> {'AKTIF' if control_active else 'LOCKED'}"
                            last_action_time = now
                            vote_buf.clear()
                        elif control_active:
                            last_action_text = execute_gesture_action(cand, MODES[mode_idx])
                            last_action_time = now
                            vote_buf.clear()
        else:
            vote_buf.clear()

        # Render HUD
        hud = np.zeros((fh, fw + 260, 3), dtype=np.uint8)
        hud[:, :fw] = frame
        hud[:, fw:] = (24, 24, 30)

        cv2.rectangle(hud, (0, 0), (fw, 52), (18, 18, 24), -1)
        fps = 1.0 / max(1e-5, now - prev_time)
        prev_time = now
        cv2.putText(hud, f"Model: {model_title}", (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 235, 235), 1)
        cv2.putText(hud, f"Mode: {MODES[mode_idx]} | FPS: {fps:.1f}", (12, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 210, 255), 1)
        cv2.putText(
            hud,
            "AKTIF" if control_active else "LOCKED",
            (fw - 112, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 220, 120) if control_active else (60, 60, 240),
            2,
        )

        if recording:
            cv2.circle(hud, (fw - 138, 26), 8, (0, 0, 255), -1)
            cv2.putText(hud, "REC", (fw - 182, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

        cv2.rectangle(hud, (0, fh - 42), (fw, fh), (18, 18, 24), -1)
        cv2.putText(hud, f"Aksi: {last_action_text}", (12, fh - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (100, 255, 180), 1)

        px = fw + 16
        cv2.putText(hud, "MediaPipe Crop (128x128)", (px, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1)
        hud[38 : 38 + IMG_SIZE, px + 50 : px + 50 + IMG_SIZE] = cv2.cvtColor(pip_rgb, cv2.COLOR_RGB2BGR)
        cv2.rectangle(hud, (px + 50, 38), (px + 50 + IMG_SIZE, 38 + IMG_SIZE), (100, 100, 120), 1)

        cv2.putText(hud, "Top-3 Prediksi:", (px, 195), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)
        for i, (cname, prob) in enumerate(top3):
            by = 215 + i * 44
            cv2.putText(hud, f"{cname} ({prob*100:.0f}%)", (px, by), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1)
            cv2.putText(hud, features.get(cname, ""), (px, by + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (160, 190, 220), 1)
            col = (120, 120, 130) if cname == "no_gesture" else ((0, 210, 110) if prob >= args.conf else (70, 150, 230))
            cv2.rectangle(hud, (px, by + 20), (px + 220, by + 28), (55, 55, 65), -1)
            cv2.rectangle(hud, (px, by + 20), (px + int(220 * prob), by + 28), col, -1)

        cd_ratio = min(1.0, (now - last_action_time) / args.cooldown)
        cv2.putText(hud, "Cooldown Siap" if cd_ratio >= 1.0 else "Cooldown...", (px, 368), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        cv2.rectangle(hud, (px, 376), (px + 220, 386), (55, 55, 65), -1)
        cv2.rectangle(hud, (px, 376), (px + int(220 * cd_ratio), 386), (0, 220, 180), -1)

        hints = ["[M] Ganti Mode    [T] TopMost", "[R] Rekam Video   [S] Snap HUD", "[Q] Keluar"]
        for i, htxt in enumerate(hints):
            cv2.putText(hud, htxt, (px, 415 + i * 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (170, 175, 185), 1)

        if recording and writer is not None:
            writer.write(hud)

        cv2.imshow(win, hud)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("m"):
            mode_idx = (mode_idx + 1) % len(MODES)
            last_action_text = f"Mode -> {MODES[mode_idx]}"
        elif key == ord("t"):
            always_on_top = not always_on_top
            cv2.setWindowProperty(win, cv2.WND_PROP_TOPMOST, 1 if always_on_top else 0)
        elif key == ord("s"):
            snap = OUT_DIR / f"hud_snapshot_{datetime.now().strftime('%H%M%S')}.png"
            cv2.imwrite(str(snap), hud)
            last_action_text = f"HUD disimpan -> {snap.name}"
        elif key == ord("r"):
            if not recording:
                video_path = OUT_DIR / f"demo_hagrid_{datetime.now().strftime('%H%M%S')}.mp4"
                writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (hud.shape[1], hud.shape[0]))
                recording = True
                last_action_text = f"Merekam -> {video_path.name}"
            else:
                recording = False
                if writer is not None:
                    writer.release()
                    writer = None
                last_action_text = f"Video tersimpan -> {video_path.name}"

    if writer is not None:
        writer.release()
    detector.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()