# Gesture Control PC — Kontrol YouTube Shorts, TikTok & Sistem Berbasis Gestur Tangan Real-Time

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?logo=pytorch&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU%20Inference-005CED?logo=onnx&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Hand%20Landmarker-0097A7)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white)

Sistem pengenalan gestur tangan *real-time* berbasis *Convolutional Neural Network* (CNN) yang dirancang untuk berjalan mulus di **CPU laptop standar** tanpa GPU diskrit. Aplikasi ini memungkinkan kontrol *hands-free* untuk **YouTube Shorts**, **TikTok**, serta fungsi dasar sistem operasi Windows (volume, kecerahan layar, *mute*, dan *screenshot*) hanya dengan webcam RGB biasa.

---

## Daftar Isi
1. [Latar Belakang & Solusi](#latar-belakang--solusi)
2. [Fitur Utama](#fitur-utama)
3. [Arsitektur Sistem](#arsitektur-sistem)
4. [Pemetaan Gestur ke Aksi Kontrol](#pemetaan-gestur-ke-aksi-kontrol)
5. [Dataset & Strategi Pembagian Data](#dataset--strategi-pembagian-data)
6. [Desain Eksperimen & Hasil Evaluasi](#desain-eksperimen--hasil-evaluasi)
7. [Struktur Direktori](#struktur-direktori)
8. [Instalasi & Persiapan](#instalasi--persiapan)
9. [Cara Menjalankan & Opsi CLI](#cara-menjalankan--opsi-cli)
10. [Kontrol Keyboard Live Demo](#kontrol-keyboard-live-demo)
11. [Troubleshooting Umum](#troubleshooting-umum)
12. [Pengembangan Selanjutnya](#pengembangan-selanjutnya)

---

## Latar Belakang & Solusi

Pengenalan gestur berbasis kamera sering mengalami penurunan akurasi saat berpindah dari lingkungan laboratorium/inframerah (*domain shift*) ke webcam RGB dengan latar belakang dan pencahayaan ruangan nyata. Selain itu, model *deep learning* yang besar kerap terlalu berat untuk dijalankan secara *real-time* di CPU.

Proyek ini menyelesaikan kedua tantangan tersebut melalui tiga pendekatan utama:
* **Dataset RGB Dunia Nyata (HaGRID 30k):** Melatih model pada ribuan kondisi pencahayaan dan latar belakang asli.
* **Lokalisasi Tangan Otomatis (MediaPipe):** Memotong area tangan secara dinamis berdasarkan 21 *landmark* sendi tangan sehingga model klasifikasi fokus penuh pada bentuk tangan tanpa terganggu *background*.
* **Optimasi Inferensi (ONNX Runtime):** Mengekspor model PyTorch terbaik ke format `.onnx` untuk memangkas latensi inferensi CPU hingga beberapa kali lipat.

---

## Fitur Utama

* **Deteksi Tangan Otomatis (Dual-API MediaPipe):** Kompatibel dengan `mp.solutions.hands` maupun `mp.tasks.vision.HandLandmarker` (MediaPipe terbaru) dengan unduhan model otomatis.
* **Klasifikasi 11 Kelas RGB:** 10 gestur kontrol aktif + 1 kelas `no_gesture` untuk mengabaikan posisi tangan santai.
* **Filter Stabilitas Berlapis:** Menggabungkan *confidence threshold* (`0.80`), *majority voting* (`8 frame`, ambang `75%`), dan jeda *cooldown* (`1.2 detik`) agar tidak terjadi *double trigger*.
* **Safety Lock (`fist`):** Mengepalkan tangan akan mengunci/membuka seluruh eksekusi perintah, aman digunakan saat berbicara atau menggerakkan tangan secara normal.
* **3 Mode Operasi (`TIKTOK`, `SHORTS`, `UMUM`):** Menyesuaikan perilaku navigasi atas/bawah antara perpindahan video pendek (`Up`/`Down`) dan *scrolling* halaman umum.
* **HUD Informatif & Dokumentasi Demo:** Menampilkan *crop* tangan `128×128`, grafik *Top-3* probabilitas, indikator *cooldown*, fitur *Always-on-Top*, rekam video demo (`.mp4`), dan *snapshot* HUD (`.png`).

---

## Arsitektur Sistem

Alur pemrosesan *end-to-end* pada setiap frame webcam:

```text
Webcam RGB (640x480)
  └── Flip Horizontal (Mode Cermin)
        └── MediaPipe Hand Landmarker (Deteksi 21 Titik Sendi)
              └── Auto-Crop Persegi (expand 1.45) + Resize 128x128 + Normalisasi ImageNet
                    └── ONNX Runtime CPU (Klasifikasi 11 Kelas)
                          └── Filter Stabilitas (no_gesture + Conf >= 0.80 + Voting 8 Frame + Cooldown 1.2s)
                                └── Eksekutor Sistem (PyAutoGUI & Screen Brightness Control)