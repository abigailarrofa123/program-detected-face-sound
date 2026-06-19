# 🧠 AI Deteksi Wajah, Umur & Gestur Suara

Program real-time yang menggabungkan **deteksi wajah + estimasi umur** dengan **pengenalan gestur jari** untuk memicu audio ikonik!

## 🎯 Fitur

| Komponen | Teknologi | Fungsi |
|----------|-----------|--------|
| 📷 Video Capture | OpenCV | Menangkap frame webcam real-time |
| 👤 Face Detection | OpenCV DNN (TensorFlow) | Mendeteksi posisi wajah |
| 🎂 Age Estimation | OpenCV DNN (Caffe) | Memprediksi rentang umur |
| 🖐️ Hand Tracking | MediaPipe Hands | Memetakan 21 titik sendi tangan |
| 🔊 Audio Playback | Pygame Mixer | Memutar audio berdasarkan gestur |

## 🎮 Kontrol Gestur

| Gestur | Audio |
|--------|-------|
| ☝️ 1 Jari | "Saya akan lawan Jokowi!" |
| ✌️ 2 Jari | "Antek asing Prabowo!" |
| 🤟 3 Jari | "Kicau Mania!" |
| ⌨️ Q / ESC | Keluar dari program |

## 🚀 Cara Menjalankan

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Download Model AI
```bash
python download_models.py
```

### 3. Generate File Audio
```bash
python generate_audio.py
```

### 4. Jalankan Program!
```bash
python main.py
```

## 📁 Struktur Proyek

```
kripto 2/
├── main.py                 # Program utama
├── download_models.py      # Script download model AI
├── generate_audio.py       # Script generate file audio (TTS)
├── requirements.txt        # Daftar library Python
├── README.md               # Dokumentasi ini
├── models/                 # Folder model AI (auto-download)
│   ├── age_deploy.prototxt
│   ├── age_net.caffemodel
│   ├── opencv_face_detector.pbtxt
│   └── opencv_face_detector_uint8.pb
└── audio/                  # Folder file audio (auto-generate)
    ├── saya_akan_lawan_jokowi.mp3
    ├── antek_asing_prabowo.mp3
    └── kicau_mania.mp3
```

## 🔄 App Flow

```
┌──────────────────────┐
│  TAHAP 1: INISIALISASI │
│  Load Models + Audio  │
│  Buka Webcam          │
└────────┬─────────────┘
         │
         ▼
┌──────────────────────┐
│  TAHAP 2: BACA FRAME │◄──────┐
│  Konversi BGR → RGB   │       │
└────────┬─────────────┘       │
         │                      │
    ┌────┴────┐                 │
    ▼         ▼                 │
┌────────┐ ┌────────┐          │
│ TAHAP 3│ │ TAHAP 4│          │
│ Wajah  │ │ Tangan │          │
│ + Umur │ │ + Jari │          │
└───┬────┘ └───┬────┘          │
    │          │                │
    └────┬─────┘                │
         ▼                      │
┌──────────────────────┐       │
│  TAHAP 5: AUDIO      │       │
│  IF 1 jari → sound_1 │       │
│  IF 2 jari → sound_2 │       │
│  IF 3 jari → sound_3 │       │
└────────┬─────────────┘       │
         ▼                      │
┌──────────────────────┐       │
│  TAHAP 6: RENDER     │       │
│  HUD + Tampilan      │───────┘
│  Cek Q/ESC → EXIT    │
└──────────────────────┘
```

## 💡 Tips

- **Ganti audio**: Cukup timpa file `.mp3` di folder `audio/` dengan audio pilihanmu
- **Pencahayaan**: Pastikan ruangan cukup terang untuk deteksi optimal
- **Jarak**: Jarak ideal ke webcam: 50-100 cm
