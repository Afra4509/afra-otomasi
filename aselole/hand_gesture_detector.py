import cv2
import mediapipe as mp
import numpy as np
import time
import os
import threading
import pygame

class HandGestureDetector:
    def __init__(self):
        """
        Inisialisasi MediaPipe Hands dan pengaturan utama
        """
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.8,  # Tingkatkan akurasi
            min_tracking_confidence=0.7
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        # Inisialisasi pygame mixer untuk audio yang lebih reliable
        pygame.mixer.pre_init(frequency=22050, size=-16, channels=2, buffer=512)
        pygame.mixer.init()
        
        # Path untuk file audio
        self.sounds_path = r"C:\Users\FeraGaming\Downloads\aselole\sounds"
        
        # Variabel untuk kontrol output suara
        self.last_gesture = ""
        self.last_sound_time = 0
        self.sound_delay = 1.5  # Kurangi delay untuk responsivitas
        self.gesture_stable_count = 0
        self.required_stable_frames = 8  # Butuh 8 frame stabil untuk trigger
        
        # Dictionary mapping gesture ke output
        self.gesture_output = {
            "open_hand": {"text": "HALO SEMUA", "sound": "halo.wav"},
            "fist": {"text": "NAMA SAYA", "sound": "nama.wav"},
            "one": {"text": "Afra", "sound": "afra.wav"},
            "two": {"text": "Fadhma", "sound": "fadhma.wav"},
            "three": {"text": "Dinata", "sound": "dinata.wav"},
            "ok": {"text": "Terimakasih", "sound": "terimakasih.wav"}
        }
        
        # Load semua sound files ke memory
        self.loaded_sounds = {}
        self.check_and_load_audio_files()

    def check_and_load_audio_files(self):
        """
        Mengecek dan memuat semua file audio ke memory untuk performa optimal
        """
        print("=> Memuat file audio ke memory...")
        missing_files = []
        
        for gesture, data in self.gesture_output.items():
            audio_file = os.path.join(self.sounds_path, data["sound"])
            if os.path.exists(audio_file):
                try:
                    # Load sound menggunakan pygame
                    sound = pygame.mixer.Sound(audio_file)
                    self.loaded_sounds[gesture] = sound
                    print(f"   [LOADED] {data['sound']} - berhasil dimuat")
                except Exception as e:
                    print(f"   [ERROR] {data['sound']} - gagal dimuat: {e}")
                    missing_files.append(data["sound"])
            else:
                print(f"   [MISSING] {data['sound']} - file tidak ditemukan")
                missing_files.append(data["sound"])
        
        if missing_files:
            print(f">> PERINGATAN: {len(missing_files)} file audio bermasalah!")
        else:
            print("=> Semua file audio berhasil dimuat!")

    def count_extended_fingers(self, landmarks):
        """
        Menghitung jumlah jari yang terbuka - DIPERBAIKI untuk akurasi lebih baik
        """
        finger_tips = [4, 8, 12, 16, 20]
        finger_pips = [3, 6, 10, 14, 18]
        finger_mcp = [2, 5, 9, 13, 17]  # Tambahan untuk validasi
        
        extended_fingers = []
        
        # Ibu jari - perbaiki deteksi
        thumb_tip = landmarks[finger_tips[0]]
        thumb_pip = landmarks[finger_pips[0]]
        thumb_mcp = landmarks[finger_mcp[0]]
        
        # Cek orientasi ibu jari berdasarkan posisi relatif
        if abs(thumb_tip.x - thumb_mcp.x) > abs(thumb_tip.y - thumb_mcp.y):
            # Horizontal orientation
            extended_fingers.append(1 if thumb_tip.x > thumb_pip.x else 0)
        else:
            # Vertical orientation  
            extended_fingers.append(1 if thumb_tip.y < thumb_pip.y else 0)
        
        # Jari lainnya - tambah threshold untuk akurasi
        for i in range(1, 5):
            tip_y = landmarks[finger_tips[i]].y
            pip_y = landmarks[finger_pips[i]].y
            mcp_y = landmarks[finger_mcp[i]].y
            
            # Jari dianggap terbuka jika tip lebih tinggi dari pip dengan margin
            finger_length = abs(mcp_y - pip_y)
            threshold = pip_y - (finger_length * 0.3)  # 30% dari panjang jari
            
            extended_fingers.append(1 if tip_y < threshold else 0)
        
        return extended_fingers

    def detect_gesture(self, landmarks):
        """
        Mendeteksi gesture dengan algoritma yang diperbaiki
        """
        extended_fingers = self.count_extended_fingers(landmarks)
        
        # Debug info
        finger_count = sum(extended_fingers)
        
        # Open Hand - semua jari terbuka
        if finger_count >= 4 and extended_fingers[1:] == [1, 1, 1, 1]:
            return "open_hand"
        
        # Fist - semua jari tertutup
        if finger_count == 0:
            return "fist"
        
        # OK Sign - deteksi yang lebih akurat
        thumb_tip = landmarks[4]
        index_tip = landmarks[8]
        distance = np.sqrt((thumb_tip.x - index_tip.x)**2 + (thumb_tip.y - index_tip.y)**2)
        
        if (distance < 0.08 and extended_fingers[2:] == [1, 1, 1]):
            return "ok"
        
        # Counting gestures - hanya hitung jari selain ibu jari
        other_fingers = extended_fingers[1:]
        other_count = sum(other_fingers)
        
        if other_count == 1 and other_fingers[0] == 1:  # Hanya telunjuk
            return "one"
        elif other_count == 2 and other_fingers[:2] == [1, 1]:  # Telunjuk + tengah
            return "two"
        elif other_count == 3 and other_fingers[:3] == [1, 1, 1]:  # Telunjuk + tengah + manis
            return "three"
        
        return "unknown"

    def play_sound_threaded(self, gesture):
        """
        Memutar suara di thread terpisah untuk menghindari blocking
        """
        def play_audio():
            try:
                if gesture in self.loaded_sounds:
                    sound = self.loaded_sounds[gesture]
                    sound.play()
                    print(f"PLAYING: {self.gesture_output[gesture]['sound']}")
                else:
                    print(f"Sound not loaded for gesture: {gesture}")
            except Exception as e:
                print(f"Error playing sound: {e}")
        
        # Jalankan di thread terpisah
        thread = threading.Thread(target=play_audio)
        thread.daemon = True
        thread.start()

    def run(self):
        """
        Fungsi utama - diperbaiki untuk deteksi yang lebih stabil
        """
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        if not cap.isOpened():
            print("Error: Tidak dapat membuka webcam")
            return
        
        print("=> Hand Gesture Detection dimulai!")
        print("== Gestures yang tersedia:")
        for gesture, output in self.gesture_output.items():
            print(f"   - {gesture}: {output['text']}")
        print(">> Tekan 'q' untuk keluar")
        print(">> Tahan gesture selama beberapa detik untuk trigger sound")
        
        current_detected_gesture = ""
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            h, w, c = frame.shape
            
            # Convert dan proses
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb_frame)
            
            detected_gesture = "unknown"
            display_text = "Tidak terdeteksi"
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Gambar landmarks dengan style yang lebih baik
                    self.mp_draw.draw_landmarks(
                        frame, 
                        hand_landmarks, 
                        self.mp_hands.HAND_CONNECTIONS,
                        self.mp_draw.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2),
                        self.mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2)
                    )
                    
                    detected_gesture = self.detect_gesture(hand_landmarks.landmark)
                    
                    if detected_gesture in self.gesture_output:
                        display_text = self.gesture_output[detected_gesture]["text"]
            
            # Stabilitas gesture - hanya trigger jika gesture stabil
            if detected_gesture == current_detected_gesture and detected_gesture != "unknown":
                self.gesture_stable_count += 1
            else:
                self.gesture_stable_count = 0
                current_detected_gesture = detected_gesture
            
            # Trigger sound jika gesture stabil dan berbeda dari sebelumnya
            current_time = time.time()
            if (self.gesture_stable_count >= self.required_stable_frames and 
                detected_gesture != self.last_gesture and 
                detected_gesture in self.gesture_output and
                current_time - self.last_sound_time > self.sound_delay):
                
                self.play_sound_threaded(detected_gesture)
                self.last_gesture = detected_gesture
                self.last_sound_time = current_time
                self.gesture_stable_count = 0  # Reset counter
            
            # UI yang diperbaiki
            self._draw_ui(frame, display_text, detected_gesture, self.gesture_stable_count)
            
            cv2.imshow('Hand Gesture Detection - Afra Fadhma Dinata', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        pygame.mixer.quit()
        print(">> Program selesai!")

    def _draw_ui(self, frame, gesture_text, raw_gesture, stability_count):
        """
        UI yang diperbaiki dengan informasi debug
        """
        h, w = frame.shape[:2]
        
        # Background utama
        cv2.rectangle(frame, (10, 10), (w-10, 150), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, 10), (w-10, 150), (255, 255, 255), 2)
        
        # Judul
        cv2.putText(frame, "Hand Gesture Detection", 
                   (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        # Gesture terdeteksi
        color = (0, 255, 0) if gesture_text != "Tidak terdeteksi" else (0, 0, 255)
        cv2.putText(frame, f"Gesture: {gesture_text}", 
                   (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
        
        # Info stabilitas
        stability_color = (0, 255, 0) if stability_count >= self.required_stable_frames else (255, 255, 0)
        cv2.putText(frame, f"Stability: {stability_count}/{self.required_stable_frames}", 
                   (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, stability_color, 2)
        
        # Raw detection
        cv2.putText(frame, f"Raw: {raw_gesture}", 
                   (20, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Instruksi
        cv2.putText(frame, "Tahan gesture 2-3 detik | Tekan 'q' keluar", 
                   (20, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        # Status bar
        cv2.rectangle(frame, (0, h-25), (w, h), (50, 50, 50), -1)
        cv2.putText(frame, f"Audio: {'Ready' if self.loaded_sounds else 'Error'} | Sounds: {len(self.loaded_sounds)}/6", 
                   (10, h-8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

def main():
    """
    Fungsi utama dengan error handling yang lebih baik
    """
    try:
        detector = HandGestureDetector()
        detector.run()
    except ImportError as e:
        print(f"ERROR: Missing dependency - {e}")
        print("INSTALL: pip install opencv-python mediapipe pygame")
    except Exception as e:
        print(f"ERROR: {e}")
        print("TIPS: Pastikan webcam terhubung dan folder sounds ada")
        print("      Path sounds: C:\\Users\\FeraGaming\\Downloads\\aselole\\sounds")

if __name__ == "__main__":
    main()