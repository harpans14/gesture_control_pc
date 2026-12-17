<div align="center">

# Gesture Control PC

**Kontrol YouTube Shorts, TikTok, dan Sistem Operasi Windows Berbasis Pengenalan Gestur Tangan *Real-Time* di CPU**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU%20Inference-005CED?logo=onnx&logoColor=white)](https://github.com/microsoft/onnxruntime)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Hand%20Landmarker-0097A7)](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![Dataset](https://img.shields.io/badge/Dataset-HaGRID%2030k-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/innominate817/hagrid-sample-30k-384p)

[Demo](#preview--demo) • [Arsitektur](#arsitektur-sistem) • [Pemetaan Gestur](#pemetaan-gestur--mode-operasi) • [Eksperimen](#desain-eksperimen--hyperparameter) • [Hasil](#hasil-evaluasi--benchmark) • [Instalasi](#instalasi--persiapan)

</div>

---

## Daftar Isi

1. [Tentang Proyek](#tentang-proyek)
2. [Preview & Demo](#preview--demo)
3. [Latar Belakang, Tantangan & Solusi](#latar-belakang-tantangan--solusi)
4. [Fitur Utama](#fitur-utama)
5. [Arsitektur Sistem](#arsitektur-sistem)
6. [Pemetaan Gestur & Mode Operasi](#pemetaan-gestur--mode-operasi)
7. [Mekanisme Stabilitas & Safety Lock](#mekanisme-stabilitas--safety-lock)
8. [Dataset & Strategi Split](#dataset--strategi-split)
9. [Desain Eksperimen & Hyperparameter](#desain-eksperimen--hyperparameter)
10. [Hasil Evaluasi & Benchmark](#hasil-evaluasi--benchmark)
11. [Struktur Direktori](#struktur-direktori)
12. [Instalasi & Persiapan](#instalasi--persiapan)
13. [Cara Menjalankan & Referensi CLI](#cara-menjalankan--referensi-cli)
14. [Kontrol Keyboard Live Demo](#kontrol-keyboard-live-demo)
15. [Keterbatasan & Roadmap Pengembangan](#keterbatasan--roadmap-pengembangan)
16. [Troubleshooting Umum](#troubleshooting-umum)
17. [Referensi, Sitasi & Lisensi](#referensi-sitasi--lisensi)

---

## Tentang Proyek

**Gesture Control PC** adalah sistem pengenalan gestur tangan *real-time* berbasis *Convolutional Neural Network* (CNN) yang dioptimalkan agar berjalan ringan di **CPU laptop standar tanpa GPU diskrit**. Sistem ini menggunakan webcam RGB biasa untuk mengendalikan navigasi **YouTube Shorts**, **TikTok**, serta fungsi dasar sistem operasi Windows (volume, *mute*, kecerahan layar, *play/pause* global, dan *screenshot*) tanpa menyentuh keyboard atau mouse.

---

## Preview & Demo

> *Tambahkan tangkapan layar HUD (`outputs/hud_snapshot_*.png`) atau GIF demo (`outputs/demo_hagrid_*.mp4` yang dikonversi ke GIF) setelah sesi demo selesai.*

```markdown
![Live Demo HUD](outputs/hud_snapshot_demo.png)
```

---

## Latar Belakang, Tantangan & Solusi

Sistem pengenalan gestur tangan berbasis kamera kerap menghadapi tiga masalah utama saat diterapkan ke penggunaan harian:

| Tantangan | Dampak di Lapangan | Solusi pada Proyek Ini |
| :--- | :--- | :--- |
| **Domain Shift (Lab/IR ke RGB)** | Model dari data terkontrol/inframerah gagal saat terkena pencahayaan & *background* ruangan nyata | Menggunakan dataset RGB dunia nyata **HaGRID Sample 30k 384p** dengan variasi subjek dan pencahayaan |
| **Gangguan Latar Belakang & Posisi Tangan** | Model penuh (*full-frame*) terdistraksi oleh wajah, pakaian, atau benda di belakang tangan | Melokalisasi tangan secara otomatis memakai **MediaPipe Hand Landmarker** (21 *landmark*) lalu melakukan *auto-crop* persegi |
| **Beban Komputasi & *False Trigger*** | Model berat lag di CPU; gerakan tangan biasa memicu perintah secara tidak sengaja | Menggunakan arsitektur CNN ringan + ekspor **ONNX Runtime CPU**, kelas negatif `no_gesture`, *majority voting*, *cooldown*, dan **Safety Lock (`fist`)** |

---

## Fitur Utama

* **Deteksi Tangan Otomatis (Dual-API MediaPipe):** Mendukung `mp.solutions.hands` (API lama) maupun `mp.tasks.vision.HandLandmarker` (API terbaru) dengan pengunduhan otomatis file model `hand_landmarker.task`.
* **Klasifikasi 11 Kelas RGB:** 10 gestur perintah aktif + 1 kelas `no_gesture` untuk mengabaikan posisi tangan santai.
* **Paritas *Preprocessing* Train–Inferensi:** Sama-sama memakai *square crop* berlatar *padding* hitam, *resize* `128×128` RGB, dan normalisasi ImageNet.
* **Inferensi CPU Cepat (ONNX Runtime):** Model PyTorch terbaik dipilih berdasarkan **Test Macro F1** tertinggi dan diekspor otomatis ke `outputs/best_gesture_model.onnx` (`opset 17`).
* **3 Mode Operasi (`TIKTOK`, `SHORTS`, `UMUM`):** Menyesuaikan perilaku gestur navigasi atas/bawah antara pindah video pendek (`Up`/`Down`) dan *scroll* halaman umum.
* **HUD Informatif & Dokumentasi Demo:** Menampilkan *crop* tangan `128×128`, grafik probabilitas *Top-3*, status `AKTIF`/`LOCKED`, *cooldown bar*, mode *Always-on-Top*, rekam video `.mp4`, dan *snapshot* HUD `.png`.

---

## Arsitektur Sistem

Diagram alur *end-to-end* pada setiap frame webcam di `gesture_app.py`:

```mermaid
flowchart LR
    A[Webcam RGB] --> B[Flip Horizontal<br/>Mode Cermin]
    B --> C[MediaPipe Hand Landmarker<br/>21 Landmark]
    C --> D[Square Auto-Crop<br/>expand 1.45 + Pad Hitam]
    D --> E[Resize 128x128 RGB<br/>Normalisasi ImageNet]
    E --> F[ONNX Runtime CPU<br/>11 Kelas + Softmax]
    F --> G[Filter Stabilitas<br/>no_gesture, Conf >= 0.80<br/>Voting 8 Frame, Cooldown 1.2s]
    G --> H{Safety Lock<br/>fist}
    H -- LOCKED --> I[Abaikan Aksi]
    H -- AKTIF --> J[PyAutoGUI &<br/>Screen Brightness Control]
```

### Detail *Preprocessing* (Train vs Live Demo)

| Tahap | Training (`train_models.py`) | Live Demo (`gesture_app.py`) |
| :--- | :--- | :--- |
| Sumber *bounding box* | Anotasi resmi `ann_train_val/*.json` | *Bounding box* dari 21 *landmark* MediaPipe |
| Faktor ekspansi *crop* | `1.35` | `1.45` |
| *Padding* aspek rasio | Persegi (*black padding*) | Persegi (*black padding*) |
| Resolusi input | `128 × 128` RGB | `128 × 128` RGB (`BILINEAR`) |
| Normalisasi | `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]` | Identik |

---

## Pemetaan Gestur & Mode Operasi

| No | Kelas HaGRID | Bentuk Tangan | Mode `TIKTOK` | Mode `SHORTS` | Mode `UMUM` |
| :---: | :--- | :--- | :--- | :--- | :--- |
| 1 | `palm` | Telapak tangan terbuka | Play / Pause Global (`playpause`) | Play / Pause Global (`playpause`) | Play / Pause Global (`playpause`) |
| 2 | `one` | 1 jari telunjuk ke atas | Video Sebelumnya (`up`) | Video Sebelumnya (`up`) | Scroll Atas (`+500`) |
| 3 | `peace` | 2 jari (simbol V) | Video Berikutnya (`down`) | Video Berikutnya (`down`) | Scroll Bawah (`-500`) |
| 4 | `like` | Jempol ke atas | Volume Up (`volumeup` ×3) | Volume Up (`volumeup` ×3) | Volume Up (`volumeup` ×3) |
| 5 | `dislike` | Jempol ke bawah | Volume Down (`volumedown` ×3) | Volume Down (`volumedown` ×3) | Volume Down (`volumedown` ×3) |
| 6 | `ok` | Lingkaran telunjuk & jempol | Mute / Unmute Audio (`volumemute`) | Mute / Unmute Audio (`volumemute`) | Mute / Unmute Audio (`volumemute`) |
| 7 | `call` | Jempol + kelingking | Screenshot (`screenshots/`) | Screenshot (`screenshots/`) | Screenshot (`screenshots/`) |
| 8 | `three` | 3 jari terangkat | Brightness `+10%` (maks `100%`) | Brightness `+10%` (maks `100%`) | Brightness `+10%` (maks `100%`) |
| 9 | `four` | 4 jari terangkat | Brightness `-10%` (min `10%`) | Brightness `-10%` (min `10%`) | Brightness `-10%` (min `10%`) |
| 10 | `fist` | Tangan mengepal | Safety Lock (toggle `AKTIF`/`LOCKED`) | Safety Lock (toggle `AKTIF`/`LOCKED`) | Safety Lock (toggle `AKTIF`/`LOCKED`) |
| 11 | `no_gesture` | Tangan santai / netral | Idle / Abaikan | Idle / Abaikan | Idle / Abaikan |

> **Catatan:** Gestur `palm` menggunakan tombol multimedia global Windows (`playpause`) dan `ok` menggunakan `volumemute` agar tetap berfungsi meski fokus kursor sedang tidak berada di area *player* browser.

---

## Mekanisme Stabilitas & Safety Lock

Agar sistem nyaman dipakai tanpa memicu perintah secara liar, setiap prediksi melalui 5 lapis pengamanan:

1. **Filter Kelas Negatif:** Prediksi `no_gesture` langsung mengosongkan *buffer* voting.
2. **Confidence Threshold:** Hanya prediksi dengan probabilitas `>= 0.80` (`--conf`) yang masuk ke *buffer*.
3. **Majority Voting:** *Buffer* menyimpan 8 frame berturut-turut (`--vote 8`); aksi baru dieksekusi jika satu kelas mendominasi minimal `75%` (`6 dari 8` frame).
4. **Cooldown Timer:** Jeda minimal `1.2 detik` (`--cooldown`) antar-eksekusi untuk mencegah *double trigger*.
5. **Safety Lock (`fist`) & Failsafe:** Gestur mengepal mengalihkan status `AKTIF` ↔ `LOCKED` (ditandai warna kotak tangan hijau ↔ merah). Selain itu, `pyautogui.FAILSAFE = True` memungkinkan penghentian darurat dengan menggeser kursor ke pojok kiri atas layar.

---

## Dataset & Strategi Split

Proyek ini menggunakan subset dari **HaGRID Sample 30k 384p** (Kaggle), yaitu versi resolusi 384p berisi 31.833 gambar dari dataset asli **HaGRID (*HAnd Gesture Recognition Image Dataset*)** yang memiliki 552.992 gambar FullHD RGB.

* **Sumber Dataset:** [HaGRID Sample 30k 384p (Kaggle)](https://www.kaggle.com/datasets/innominate817/hagrid-sample-30k-384p) • [HaGRID Resmi (GitHub)](https://github.com/hukenovs/hagrid)
* **Jumlah Kelas Digunakan:** 11 kelas (10 gestur kontrol + `no_gesture`)
* **Metode Split:** *Subject-Based Split* berdasarkan `user_id` agar satu orang tidak muncul di data latih dan data uji secara bersamaan (*bebas data leakage*).

| Split | Tujuan | Jumlah Sampel |
| :--- | :--- | :---: |
| **Train** | Pelatihan bobot model (`--stride 1` penuh / `--stride 2` default) | *[Isi dari `outputs/dataset_splits.csv`]* |
| **Validation** | Pemilihan checkpoint terbaik per eksperimen (*Val Macro F1*) | *[Isi dari `outputs/dataset_splits.csv`]* |
| **Test (*Unseen Users*)** | Evaluasi akhir generalisasi ke pengguna baru | *[Isi dari `outputs/dataset_splits.csv`]* |
| **Total Sampel Valid** | 11 kelas seimbang (`5.000+` subjek unik) | *[Isi dari `outputs/dataset_splits.csv`]* |

*(Cek angka pasti kapan saja dengan: `python -c "import pandas as pd; df=pd.read_csv('outputs/dataset_splits.csv'); print(df['split'].value_counts(), 'Total:', len(df))"`)*

![Sampel Gestur HaGRID](outputs/sample_gestures.png)

---

## Desain Eksperimen & Hyperparameter

Keempat skenario dirancang untuk menjawab tiga pertanyaan penelitian: **(1)** *From Scratch* vs *Transfer Learning* (`exp1` vs `exp2`/`exp4`), **(2)** perbandingan dua arsitektur CNN ringan (`exp2` vs `exp4`), dan **(3)** studi ablasi augmentasi + *label smoothing* (`exp3` vs `exp4`).

| Eksperimen | Arsitektur | Pretrained ImageNet | Augmentasi | Label Smoothing | Learning Rate | Epoch |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `exp1_custom_cnn` | Custom CNN 4 Blok (RGB) | Tidak | Ya | `0.0` | `1e-3` | `10` |
| `exp2_shufflenetv2` | ShuffleNetV2 ×1.0 | Ya | Ya | `0.1` | `4e-4` | `10` |
| `exp3_mobilenetv3_noaug` | MobileNetV3-Small | Ya | Tidak | `0.0` | `4e-4` | `10` |
| `exp4_mobilenetv3_aug` | MobileNetV3-Small | Ya | Ya | `0.1` | `4e-4` | `10` |

### Rincian Konfigurasi Pelatihan (`train_models.py`)

* **Arsitektur `CustomCNN`:** 4 blok konvolusi (`3 → 32 → 64 → 128 → 256` kanal, kernel `3×3`, `BatchNorm2d`, `ReLU`, `bias=False`), `MaxPool2d(2)` pada 3 blok pertama, `AdaptiveAvgPool2d(1)`, `Dropout(0.3)`, dan `Linear(256, 11)`.
* **Klasifikator Transfer Learning:** Mengganti kepala klasifikasi `ShuffleNetV2` (`fc`) dan `MobileNetV3-Small` (`classifier[2..3]`) dengan `Dropout(0.3)` + `Linear(in_features, 11)`, dilatih dengan *full fine-tuning*.
* **Optimizer & Scheduler:** `AdamW` (`weight_decay=1e-4`), `CosineAnnealingLR(T_max=total_epochs)`, `batch_size=64`, `seed=42`.
* **Pipeline Augmentasi Data (saat `augment=True`):**
  * `RandomHorizontalFlip(p=0.5)` *(mendukung tangan kanan & kiri)*
  * `RandomRotation(20, fill=0)`
  * `RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.88, 1.12), fill=0)`
  * `ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2)`
* **Ekspor & Benchmark:** `torch.onnx.export(..., opset_version=17)` diuji pada `CPUExecutionProvider` (PyTorch: 80 run, ONNX: 100 run, setelah 10 run *warm-up*).

---

## Hasil Evaluasi & Benchmark

### Hasil Training Penuh (Test Set *Unseen Users*)

> *Salin angka akhir dari `outputs/experiment_results.csv` dan `outputs/best_model_meta.json` setelah training penuh selesai.*

| Eksperimen | Test Acc (%) | Test Precision (%) | Test Recall (%) | Test Macro F1 (%) | Params (M) | Size (MB) | PyTorch CPU (ms / FPS) | Train (mnt) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp1_custom_cnn` | `-` | `-` | `-` | `-` | `-` | `-` | `-` | `-` |
| `exp2_shufflenetv2` | `-` | `-` | `-` | `-` | `-` | `-` | `-` | `-` |
| `exp3_mobilenetv3_noaug` | `-` | `-` | `-` | `-` | `-` | `-` | `-` | `-` |
| `exp4_mobilenetv3_aug` | `-` | `-` | `-` | `-` | `-` | `-` | `-` | `-` |

* **Model Terpilih:** `*[isi dari outputs/best_model_meta.json]*` → `outputs/best_gesture_model.onnx`
* **Benchmark ONNX Runtime CPU:** `*[isi ms]* ms/frame (*[isi FPS]* FPS)`

<details>
<summary><b>Klik untuk melihat hasil uji cepat alur kode (<code>--quick-test</code>: 2 epoch, 330 train / 165 val / 165 test)</b></summary>

Pengujian ini hanya untuk memvalidasi pipeline kode dan kecepatan inferensi di CPU 8-thread (bukan akurasi final):

| Eksperimen | Test Acc (%) | Test Macro F1 (%) | Size (MB) | PyTorch CPU (ms) | PyTorch CPU (FPS) | Train (mnt) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp1_custom_cnn` | `13.33` | `5.62` | `1.51` | `5.9` | `169.9` | `0.28` |
| `exp2_shufflenetv2` | `31.52` | `27.64` | `4.99` | `12.0` | `83.2` | `0.19` |
| `exp3_mobilenetv3_noaug` | `28.48` | `25.92` | `5.96` | `8.4` | `118.5` | `0.14` |
| `exp4_mobilenetv3_aug` | `26.06` | `23.25` | `5.96` | `10.5` | `95.2` | `0.16` |

* **Benchmark ONNX Runtime CPU (`exp2_shufflenetv2`):** **`1.48 ms/frame (675.6 FPS)`** — percepatan sekitar **`8,1×`** dibanding PyTorch CPU (`12.0 ms / 83.2 FPS`).

</details>

### Visualisasi Evaluasi

| Kurva Pelatihan (*Val Acc & Loss*) | Perbandingan 4 Eksperimen |
| :---: | :---: |
| ![Training Curves](outputs/plot_training_curves.png) | ![Model Comparison](outputs/plot_model_comparison.png) |

**Confusion Matrix Model Terbaik:**

![Confusion Matrix](outputs/confusion_matrix_best.png)

*(Laporan metrik per kelas lengkap tersimpan di `outputs/classification_report_best.txt`.)*

---

## Struktur Direktori

Folder dataset (`data/`), virtual environment (`venv/`), tangkapan layar pribadi (`screenshots/`), serta file model biner berat (`*.pth`, `*.onnx`, `*.task`, `*.mp4`) dikecualikan melalui `.gitignore`.

```text
gesture_control_pc/
├── data/                           # [Lokal / di-ignore] Dataset HaGRID Sample 30k 384p
│   └── hagrid-sample-30k-384p/
│       ├── ann_train_val/          # File anotasi JSON bounding box & user_id per kelas
│       └── hagrid_30k/             # Gambar JPG RGB per kelas
├── outputs/
│   ├── dataset_splits.csv          # Metadata split train/val/test berbasis user_id
│   ├── class_mapping.json          # Pemetaan indeks <-> nama kelas & label aksi HUD
│   ├── experiment_results.csv      # Ringkasan metrik 4 eksperimen
│   ├── history_*.json              # Log loss, acc, & F1 per epoch tiap eksperimen
│   ├── best_model_meta.json        # Metadata & benchmark ONNX model terbaik
│   ├── classification_report_best.txt  # Precision, Recall, & F1 per kelas
│   ├── sample_gestures.png         # Grid visual sampel crop dataset
│   ├── plot_training_curves.png    # Kurva validasi per epoch
│   ├── plot_model_comparison.png   # Grafik batang perbandingan 4 model
│   ├── confusion_matrix_best.png   # Confusion matrix test set model terbaik
│   ├── model_*.pth                 # [Lokal / di-ignore] Checkpoint PyTorch
│   ├── best_gesture_model.onnx     # [Lokal / di-ignore] Model inferensi ONNX Runtime
│   ├── hand_landmarker.task