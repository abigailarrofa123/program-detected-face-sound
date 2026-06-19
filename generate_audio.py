"""
============================================================
  GENERATE AUDIO - Buat file suara untuk gestur jari
============================================================
Menggunakan gTTS (Google Text-to-Speech) dengan fallback offline pyttsx3
untuk menghasilkan file audio dari teks Bahasa Indonesia.

Jalankan script ini sekali saja untuk membuat 3 file suara.
"""

import os

# Coba import gTTS
try:
    from gtts import gTTS
    GTTS_AVAILABLE = True
except ImportError:
    GTTS_AVAILABLE = False

# Coba import pyttsx3 (offline TTS)
try:
    import pyttsx3
    PYTTSX3_AVAILABLE = True
except ImportError:
    PYTTSX3_AVAILABLE = False

if not GTTS_AVAILABLE and not PYTTSX3_AVAILABLE:
    print("❌ Tidak ada library TTS yang tersedia.")
    print("   Install dengan: pip install gTTS pyttsx3")
    exit(1)

# ── Direktori penyimpanan audio ──────────────────────────────
AUDIO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audio")

# ── Definisi audio: (nama_file, teks_yang_diucapkan) ─────────
AUDIO_FILES = [
    (
        "saya_akan_lawan_jokowi.mp3",
        "Saya akan lawan Jokowi! Saya akan lawan Jokowi!"
    ),
    (
        "antek_asing_prabowo.mp3",
        "Hei antek antek asing! Prabowo antek asing!"
    ),
    (
        "kicau_mania.mp3",
        "Kicau kicau mania! Kicau kicau mania! Cuit cuit cuit!"
    ),
]


def generate_audio_gtts(text: str, filepath: str) -> bool:
    """Generate audio menggunakan gTTS (online)."""
    try:
        tts = gTTS(text=text, lang="id", slow=False)
        tts.save(filepath)
        return True
    except Exception as e:
        print(f"  ⚠️ gTTS gagal: {e}")
        return False


def generate_audio_offline(text: str, filepath: str) -> bool:
    """Generate audio menggunakan pyttsx3 (offline)."""
    try:
        engine = pyttsx3.init()
        engine.setProperty('rate', 150)
        # Cari voice Indonesia (jika ada)
        voices = engine.getProperty('voices')
        indo_voice = None
        for v in voices:
            if 'indonesian' in v.name.lower() or 'id' in v.id.lower():
                indo_voice = v.id
                break
        if indo_voice:
            engine.setProperty('voice', indo_voice)
        # Simpan ke file
        engine.save_to_file(text, filepath)
        engine.runAndWait()
        return True
    except Exception as e:
        print(f"  ⚠️ pyttsx3 gagal: {e}")
        return False


def main():
    print("=" * 60)
    print("  GENERATE AUDIO - Text to Speech (Bahasa Indonesia)")
    print("  (Versi 2.0 - dengan fallback offline)")
    print("=" * 60)

    os.makedirs(AUDIO_DIR, exist_ok=True)
    print(f"\n📁 Direktori audio: {AUDIO_DIR}\n")

    for filename, text in AUDIO_FILES:
        filepath = os.path.join(AUDIO_DIR, filename)

        if os.path.exists(filepath):
            print(f"  ✓ Sudah ada: {filename}")
            continue

        print(f"  🎤 Membuat: {filename} ...")
        success = False

        # Coba gTTS dulu (online, suara lebih natural)
        if GTTS_AVAILABLE:
            success = generate_audio_gtts(text, filepath)
            if success:
                print(f"  ✓ Selesai (gTTS): {filename}")

        # Jika gagal, coba offline TTS
        if not success and PYTTSX3_AVAILABLE:
            print(f"  📢 Mencoba offline TTS...")
            success = generate_audio_offline(text, filepath)
            if success:
                print(f"  ✓ Selesai (offline): {filename}")

        if not success:
            print(f"  ✗ Gagal membuat {filename} dengan semua metode.")
            print(f"    Silakan buat file suara sendiri atau install 'espeak' untuk pyttsx3.")

    print("\n" + "=" * 60)
    if all(os.path.exists(os.path.join(AUDIO_DIR, f[0])) for f in AUDIO_FILES):
        print("  ✅ Semua file audio berhasil dibuat!")
    else:
        print("  ⚠️ Beberapa file audio gagal dibuat. Periksa koneksi internet atau install 'pyttsx3'.")
    print("  💡 Kamu bisa mengganti file .mp3 di folder 'audio/'")
    print("     dengan audio asli pilihanmu.")
    print("=" * 60)


if __name__ == "__main__":
    main()