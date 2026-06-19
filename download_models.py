"""
============================================================
  DOWNLOAD MODELS - AI Deteksi Wajah, Umur & Gestur Suara
============================================================
Script ini mengunduh model pre-trained yang dibutuhkan:
  1. age_deploy.prototxt       - Arsitektur jaringan deteksi umur
  2. age_net.caffemodel         - Bobot model deteksi umur
  3. opencv_face_detector.pbtxt - Konfigurasi detektor wajah
  4. opencv_face_detector_uint8.pb - Bobot detektor wajah

Update: URL diperbarui ke mirror Hugging Face yang lebih stabil.
"""

import os
import urllib.request
import sys

# -- Direktori penyimpanan model --
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

# -- URL model dengan fallback (dicoba berurutan sampai berhasil) --
MODELS = {
    "age_deploy.prototxt": [
        "https://raw.githubusercontent.com/spmallick/learnopencv/master/AgeGender/age_deploy.prototxt",
        "https://raw.githubusercontent.com/smahesh29/Gender-and-Age-Detection/master/age_deploy.prototxt",
        "https://raw.githubusercontent.com/Alialmanea/age-gender-detection-using-opencv-with-python/master/age_deploy.prototxt",
    ],
    "age_net.caffemodel": [
        "https://huggingface.co/spaces/Jamin252/age_detection/resolve/3ca44912feab4899a651bb54a1e766d3dc78ae1d/age_net.caffemodel",
        "https://huggingface.co/AjaySharma/genderDetection/resolve/5cde30ccaa3ebff2e3d06876bf6412f19be183c3/age_net.caffemodel",
        "https://github.com/GilLevi/AgeGenderDeepLearning/raw/master/models/age_net.caffemodel",
    ],
    "opencv_face_detector.pbtxt": [
        "https://raw.githubusercontent.com/spmallick/learnopencv/master/AgeGender/opencv_face_detector.pbtxt",
        "https://raw.githubusercontent.com/smahesh29/Gender-and-Age-Detection/master/opencv_face_detector.pbtxt",
        "https://raw.githubusercontent.com/Alialmanea/age-gender-detection-using-opencv-with-python/master/opencv_face_detector.pbtxt",
    ],
    "opencv_face_detector_uint8.pb": [
        "https://huggingface.co/ethonmax/facescore/resolve/main/opencv_face_detector_uint8.pb",
        "https://github.com/smahesh29/Gender-and-Age-Detection/raw/master/opencv_face_detector_uint8.pb",
        "https://github.com/Alialmanea/age-gender-detection-using-opencv-with-python/raw/master/opencv_face_detector_uint8.pb",
        "https://github.com/habom2310/People-tracking-with-Age-and-Gender-detection/raw/master/age_gender_models/opencv_face_detector_uint8.pb",
    ],
}


def download_file(url: str, dest: str) -> bool:
    """Mengunduh file dari URL ke path tujuan dengan progress bar dan timeout. Returns True jika berhasil."""
    print(f"    URL: {url[:80]}...")

    def _progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            pct = min(downloaded / total_size * 100, 100)
            bar = "#" * int(pct // 2) + "-" * (50 - int(pct // 2))
            sys.stdout.write(f"\r    [{bar}] {pct:.1f}%")
            sys.stdout.flush()
        else:
            sys.stdout.write(f"\r    Mengunduh... {downloaded / 1024:.0f} KB")
            sys.stdout.flush()

    try:
        # Cek HEAD request untuk memastikan URL valid dan bukan redirect ke halaman error
        req = urllib.request.Request(url, method='HEAD')
        with urllib.request.urlopen(req, timeout=10) as resp:
            if resp.status != 200:
                print(f"\n    [!!] HTTP {resp.status} - URL mungkin tidak valid.")
                return False

        # Download dengan timeout
        urllib.request.urlretrieve(url, dest, reporthook=_progress, timeout=30)
        print()  # newline setelah progress bar

        # Validasi file tidak kosong dan bukan halaman HTML error
        if os.path.getsize(dest) < 1024:
            with open(dest, 'rb') as f:
                header = f.read(200).lower()
                if b'<html' in header or b'<!doctype' in header or b'error' in header:
                    print(f"    [!!] File terlalu kecil dan terdeteksi sebagai halaman error HTML.")
                    os.remove(dest)
                    return False
        return True
    except Exception as e:
        print(f"\n    [!!] Gagal: {e}")
        if os.path.exists(dest):
            os.remove(dest)
        return False


def download_with_fallback(filename: str, urls: list) -> bool:
    """Coba unduh dari beberapa URL secara berurutan sampai berhasil."""
    dest_path = os.path.join(MODEL_DIR, filename)

    if os.path.exists(dest_path):
        size_kb = os.path.getsize(dest_path) / 1024
        print(f"  [OK] Sudah ada: {filename} ({size_kb:.0f} KB)")
        return True

    print(f"\n  [>>] Mengunduh: {filename}")
    for i, url in enumerate(urls, 1):
        print(f"  Mencoba sumber {i}/{len(urls)}...")
        if download_file(url, dest_path):
            size_kb = os.path.getsize(dest_path) / 1024
            print(f"  [OK] Berhasil: {filename} ({size_kb:.0f} KB)")
            return True

    print(f"  [!!] GAGAL: Semua sumber untuk {filename} tidak bisa diunduh!")
    print(f"       Download manual dan taruh di: {dest_path}")
    return False


def print_manual_download_guide():
    """Tampilkan panduan download manual jika otomatis gagal."""
    print("\n" + "=" * 60)
    print("  PANDUAN DOWNLOAD MANUAL")
    print("=" * 60)
    print("""
  Jika download otomatis gagal, download manual dari link ini:

  1. age_deploy.prototxt (kecil ~2KB):
     https://raw.githubusercontent.com/smahesh29/Gender-and-Age-Detection/master/age_deploy.prototxt

  2. age_net.caffemodel (~22MB):
     https://github.com/GilLevi/AgeGenderDeepLearning/raw/master/models/age_net.caffemodel
     ATAU cari "age_net.caffemodel" di Hugging Face

  3. opencv_face_detector.pbtxt (kecil ~36KB):
     https://raw.githubusercontent.com/smahesh29/Gender-and-Age-Detection/master/opencv_face_detector.pbtxt

  4. opencv_face_detector_uint8.pb (~2.7MB):
     https://github.com/smahesh29/Gender-and-Age-Detection/raw/master/opencv_face_detector_uint8.pb

  Taruh semua file ke folder: models\\
""")


def main():
    print("=" * 60)
    print("  DOWNLOAD MODEL AI - Deteksi Wajah & Umur")
    print("  (Versi 2.1 - dengan timeout & validasi)")
    print("=" * 60)

    os.makedirs(MODEL_DIR, exist_ok=True)
    print(f"\n  Direktori model: {MODEL_DIR}\n")

    failed = []
    for filename, urls in MODELS.items():
        success = download_with_fallback(filename, urls)
        if not success:
            failed.append(filename)

    print("\n" + "=" * 60)
    if not failed:
        print("  Semua model berhasil diunduh!")
        print("  Sekarang jalankan: python generate_audio.py")
    else:
        print(f"  {len(failed)} file GAGAL diunduh:")
        for f in failed:
            print(f"    - {f}")
        print_manual_download_guide()
    print("=" * 60)


if __name__ == "__main__":
    main()