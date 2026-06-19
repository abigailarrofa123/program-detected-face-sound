"""
AI DETEKSI WAJAH, UMUR & GESTUR SUARA
Versi stabil - MediaPipe Tasks + OpenCV DNN
"""

import os
import sys
import time
import cv2
import numpy as np
import pygame

# MediaPipe Tasks - cara import yang benar
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import mediapipe as mp

# ========== KONFIGURASI PATH ==========
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
AUDIO_DIR = os.path.join(BASE_DIR, "audio")
HAND_MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")

FACE_PROTO = os.path.join(MODEL_DIR, "opencv_face_detector.pbtxt")
FACE_MODEL = os.path.join(MODEL_DIR, "opencv_face_detector_uint8.pb")
AGE_PROTO = os.path.join(MODEL_DIR, "age_deploy.prototxt")
AGE_MODEL = os.path.join(MODEL_DIR, "age_net.caffemodel")

SOUND_FILES = {
    1: os.path.join(AUDIO_DIR, "saya_akan_lawan_jokowi.mp3"),
    2: os.path.join(AUDIO_DIR, "antek_asing_prabowo.mp3"),
    3: os.path.join(AUDIO_DIR, "kicau_mania.mp3"),
}

AGE_LABELS = ["(0-2)", "(4-6)", "(8-12)", "(15-20)",
              "(25-32)", "(38-43)", "(48-53)", "(60-100)"]

MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)
FACE_CONFIDENCE_THRESHOLD = 0.7
PADDING = 20

# Warna
COLOR_RED = (0, 0, 255)
COLOR_GREEN = (0, 255, 0)
COLOR_CYAN = (255, 255, 0)
COLOR_YELLOW = (0, 255, 255)
COLOR_WHITE = (255, 255, 255)
COLOR_DARK_BG = (30, 30, 30)
COLOR_ACCENT_1 = (86, 233, 255)
COLOR_ACCENT_2 = (120, 100, 255)
COLOR_ACCENT_3 = (80, 255, 120)


def check_files():
    missing = []
    for path in [FACE_PROTO, FACE_MODEL, AGE_PROTO, AGE_MODEL, HAND_MODEL_PATH]:
        if not os.path.exists(path):
            missing.append(path)
    for path in SOUND_FILES.values():
        if not os.path.exists(path):
            missing.append(path)
    if missing:
        print("\n" + "="*60)
        print("⚠️ FILE TIDAK DITEMUKAN:")
        for f in missing:
            print(f"   - {f}")
        print("\nSolusi:")
        print("   python download_models.py")
        print("   python generate_audio.py")
        print("   Download hand_landmarker.task dari:")
        print("   https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
        print("   Letakkan di folder yang sama dengan main.py")
        print("="*60)
        return False
    return True


def load_face_age_models():
    print("  🧠 Loading Face Detection Model ...")
    face_net = cv2.dnn.readNetFromTensorflow(FACE_MODEL, FACE_PROTO)
    print("  🧠 Loading Age Estimation Model ...")
    age_net = cv2.dnn.readNetFromCaffe(AGE_PROTO, AGE_MODEL)
    return face_net, age_net


def init_hand_landmarker():
    print("  🖐️ Initializing MediaPipe Hand Landmarker ...")
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=HAND_MODEL_PATH),
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        running_mode=vision.RunningMode.VIDEO
    )
    return vision.HandLandmarker.create_from_options(options)


def init_audio():
    print("  🔊 Initializing Pygame Audio Mixer ...")
    pygame.mixer.init(frequency=22050, size=-16, channels=2, buffer=4096)
    sounds = {idx: path for idx, path in SOUND_FILES.items()}
    for idx, path in sounds.items():
        print(f"    sound_{idx} = {os.path.basename(path)}")
    return sounds


def init_webcam():
    print("  📷 Membuka Webcam ...")
    cap = None
    # Coba index 0-2 dengan DirectShow
    for i in range(3):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            print(f"  ✅ Webcam index {i} berhasil dibuka (DirectShow)")
            break
        cap.release()
    if not cap or not cap.isOpened():
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            print("  ✅ Webcam berhasil dibuka (default)")
        else:
            print("  ❌ Gagal membuka webcam!")
            sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap


def detect_faces(frame, face_net):
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), MODEL_MEAN_VALUES, swapRB=False, crop=False)
    face_net.setInput(blob)
    detections = face_net.forward()
    boxes = []
    for i in range(detections.shape[2]):
        conf = detections[0, 0, i, 2]
        if conf > FACE_CONFIDENCE_THRESHOLD:
            x1 = int(detections[0, 0, i, 3] * w)
            y1 = int(detections[0, 0, i, 4] * h)
            x2 = int(detections[0, 0, i, 5] * w)
            y2 = int(detections[0, 0, i, 6] * h)
            boxes.append((x1, y1, x2, y2))
    return boxes


def predict_age(frame, box, age_net):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    x1 = max(0, x1 - PADDING)
    y1 = max(0, y1 - PADDING)
    x2 = min(w, x2 + PADDING)
    y2 = min(h, y2 + PADDING)
    face = frame[y1:y2, x1:x2]
    if face.size == 0:
        return "N/A"
    blob = cv2.dnn.blobFromImage(face, 1.0, (227, 227), MODEL_MEAN_VALUES, swapRB=False)
    age_net.setInput(blob)
    preds = age_net.forward()
    return AGE_LABELS[preds[0].argmax()]


def annotate_face(frame, box, age_label):
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_RED, 2)
    label = f"Umur: {age_label}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(label, font, 0.7, 2)
    label_y = y1 - 10 if y1 - 10 > th else y2 + th + 10
    cv2.rectangle(frame, (x1, label_y - th - 5), (x1 + tw + 10, label_y + 5), COLOR_DARK_BG, -1)
    cv2.putText(frame, label, (x1 + 5, label_y), font, 0.7, COLOR_YELLOW, 2)


def count_fingers(landmarks, handedness):
    is_right = (handedness == "Right")
    thumb_tip = landmarks[4]
    thumb_mcp = landmarks[2]
    thumb_up = (thumb_tip.x > thumb_mcp.x) if is_right else (thumb_tip.x < thumb_mcp.x)
    count = 1 if thumb_up else 0
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]
    for tip, pip in zip(tips, pips):
        if landmarks[tip].y < landmarks[pip].y:
            count += 1
    return count


def draw_hand_landmarks(frame, landmarks, handedness):
    h, w = frame.shape[:2]
    for lm in landmarks:
        x, y = int(lm.x * w), int(lm.y * h)
        cv2.circle(frame, (x, y), 4, COLOR_GREEN, -1)
    wrist = landmarks[0]
    wx, wy = int(wrist.x * w), int(wrist.y * h)
    cv2.putText(frame, handedness, (wx - 20, wy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_CYAN, 1)


def draw_finger_indicator(frame, finger_count, is_playing):
    h, w = frame.shape[:2]
    panel_w, panel_h = 280, 120
    panel_x, panel_y = w - panel_w - 15, 15
    overlay = frame.copy()
    cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), COLOR_DARK_BG, -1)
    cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
    cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), COLOR_CYAN, 2)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, "GESTUR JARI", (panel_x + 10, panel_y + 25), font, 0.6, COLOR_WHITE, 1)
    color = COLOR_WHITE
    if finger_count == 1:
        color = COLOR_ACCENT_1
    elif finger_count == 2:
        color = COLOR_ACCENT_2
    elif finger_count == 3:
        color = COLOR_ACCENT_3
    cv2.putText(frame, str(finger_count), (panel_x + 20, panel_y + 80), font, 2.0, color, 3)
    cv2.putText(frame, "jari", (panel_x + 70, panel_y + 75), font, 0.7, COLOR_WHITE, 1)
    status = "PLAYING..." if is_playing else "READY"
    status_color = COLOR_GREEN if is_playing else COLOR_CYAN
    cv2.putText(frame, f"Audio: {status}", (panel_x + 10, panel_y + 105), font, 0.5, status_color, 1)


def draw_hud(frame, fps):
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 45), COLOR_DARK_BG, -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    cv2.putText(frame, "AI DETEKSI WAJAH, UMUR & GESTUR SUARA", (15, 30), font, 0.7, COLOR_CYAN, 2)
    cv2.putText(frame, f"FPS: {fps:.0f}", (w - 120, 30), font, 0.6, COLOR_GREEN, 1)
    overlay2 = frame.copy()
    cv2.rectangle(overlay2, (0, h - 35), (w, h), COLOR_DARK_BG, -1)
    cv2.addWeighted(overlay2, 0.7, frame, 0.3, 0, frame)
    cv2.putText(frame, "1 Jari=Lawan | 2 Jari=Antek | 3 Jari=Kicau | Q/ESC=Keluar",
                (15, h - 12), font, 0.5, COLOR_WHITE, 1)


def handle_audio_trigger(finger_count, sounds):
    if pygame.mixer.music.get_busy():
        return
    if finger_count in sounds:
        try:
            pygame.mixer.music.load(sounds[finger_count])
            pygame.mixer.music.play()
            print(f"  🔊 [{finger_count} jari] → Memutar audio")
        except Exception as e:
            print(f"  ⚠️ Gagal memutar audio: {e}")


def main():
    print("╔══════════════════════════════════════════════════════════╗")
    print("║  AI DETEKSI WAJAH, UMUR & GESTUR SUARA                 ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()

    if not check_files():
        sys.exit(1)

    print("━━━ INISIALISASI ━━━")
    face_net, age_net = load_face_age_models()
    hand_landmarker = init_hand_landmarker()
    sounds = init_audio()
    cap = init_webcam()

    print("\n━━━ LOOPING VIDEO ━━━")
    print("  Tekan Q atau ESC untuk keluar.\n")

    prev_time = time.time()
    frame_counter = 0
    PROCESS_EVERY_N_FRAMES = 2
    last_face_boxes = []
    last_finger_count = 0
    last_audio_time = 0
    AUDIO_COOLDOWN = 1.5

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("  ⚠️ Gagal membaca frame.")
                break

            frame = cv2.flip(frame, 1)
            frame_counter += 1
            process_this_frame = (frame_counter % PROCESS_EVERY_N_FRAMES == 0)

            curr_time = time.time()
            fps = 1.0 / (curr_time - prev_time + 1e-6)
            prev_time = curr_time
            timestamp_ms = int(curr_time * 1000)

            if process_this_frame:
                # Deteksi wajah & umur
                last_face_boxes = detect_faces(frame, face_net)
                for box in last_face_boxes:
                    age = predict_age(frame, box, age_net)
                    annotate_face(frame, box, age)

                # Deteksi tangan - konversi numpy ke MediaPipe Image
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                # PERBAIKAN: Gunakan constructor langsung, bukan create_from_array
                try:
                    # Coba dengan ImageFormat.SRGB
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                except AttributeError:
                    # Fallback menggunakan integer 1 untuk SRGB
                    mp_image = mp.Image(image_format=1, data=rgb_frame)
                
                result = hand_landmarker.detect_for_video(mp_image, timestamp_ms)
                if result and result.hand_landmarks:
                    for idx, hand_lm in enumerate(result.hand_landmarks):
                        handedness = result.handedness[idx][0].category_name
                        last_finger_count = count_fingers(hand_lm, handedness)
                        draw_hand_landmarks(frame, hand_lm, handedness)
                else:
                    last_finger_count = 0
            else:
                # Gambar ulang kotak wajah tanpa label
                for box in last_face_boxes:
                    cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), COLOR_RED, 2)

            # Audio trigger
            is_playing = pygame.mixer.music.get_busy()
            if (last_finger_count in [1,2,3] and not is_playing and
                (curr_time - last_audio_time) > AUDIO_COOLDOWN):
                handle_audio_trigger(last_finger_count, sounds)
                last_audio_time = curr_time

            draw_finger_indicator(frame, last_finger_count, is_playing)
            draw_hud(frame, fps)

            cv2.imshow("AI Deteksi Wajah, Umur & Gestur Suara", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == ord('Q') or key == 27:
                print("\n  🛑 Keluar...")
                break

    except KeyboardInterrupt:
        print("\n  🛑 Program dihentikan.")
    except Exception as e:
        print(f"\n  ❌ Terjadi error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("\n━━━ CLEANUP ━━━")
        cap.release()
        cv2.destroyAllWindows()
        pygame.mixer.quit()
        hand_landmarker.close()
        print("  ✅ Selesai.")


if __name__ == "__main__":
    main()