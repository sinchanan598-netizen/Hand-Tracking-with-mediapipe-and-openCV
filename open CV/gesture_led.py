import os
import time
import urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ============================================================
# 1. SETUP MEDIAPIPE HAND LANDMARKER
# ============================================================
MODEL_FILE = "hand_landmarker.task"
if not os.path.exists(MODEL_FILE):
    print("Downloading hand tracking model bundle...")
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    urllib.request.urlretrieve(url, MODEL_FILE)

base_options = python.BaseOptions(model_asset_path=MODEL_FILE)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,
    running_mode=vision.RunningMode.VIDEO,
    min_hand_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

FINGER_TIPS = [4, 8, 12, 16, 20]
FINGER_PIPS = [3, 6, 10, 14, 18]  # joint just below each tip, used for "open hand" check

# ============================================================
# 2. THEMES  (Base Color BGR, Glow Color BGR)
#    Matches the 7-button menu bar: Sorcerer / Time Stone /
#    Rainbow / Cyberpunk / Lava / Ocean / Galaxy
# ============================================================
THEMES = {
    "Sorcerer":   ((0, 140, 255),  (0, 60, 180)),    # Doctor Strange orange
    "Time Stone": ((0, 220, 0),    (0, 140, 0)),     # Green time-stone glow
    "Rainbow":    ((0, 255, 0),    (0, 255, 255)),   # Cycled per-frame below
    "Cyberpunk":  ((255, 0, 180),  (255, 255, 0)),   # Neon pink / cyan
    "Lava":       ((20, 140, 255), (0, 50, 255)),    # Bright magic orange
    "Ocean":      ((255, 200, 0),  (255, 50, 0)),    # Deep neon blue / aqua
    "Galaxy":     ((180, 0, 255),  (50, 0, 100)),    # Electric purple
}
theme_keys = list(THEMES.keys())
current_theme = "Sorcerer"


def rainbow_color(t):
    """Cycle hue over time for the Rainbow theme -> returns BGR tuple."""
    hue = int((t * 40) % 180)
    hsv = np.uint8([[[hue, 255, 255]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


# ============================================================
# 3. DRAWING HELPERS
# ============================================================
def draw_glowing_poly(img, points, color, glow_color, thick):
    points = np.array(points, dtype=np.int32)
    cv2.polylines(img, [points], True, glow_color, thick + 4, cv2.LINE_AA)
    cv2.polylines(img, [points], True, color, thick, cv2.LINE_AA)


def draw_glowing_circle(img, center, radius, color, glow_color, thick):
    cv2.circle(img, center, radius, glow_color, thick + 4, cv2.LINE_AA)
    cv2.circle(img, center, radius, color, thick, cv2.LINE_AA)


def draw_single_shield(img, center, radius, rotation_angle, color, glow_color):
    """Draws the layered Sorcerer Supreme style spinning mandala shield."""
    if radius < 15:
        return

    # inner + outer glowing rings
    draw_glowing_circle(img, center, int(radius * 0.35), color, glow_color, 1)
    draw_glowing_circle(img, center, int(radius * 0.65), color, glow_color, 1)
    draw_glowing_circle(img, center, int(radius * 0.95), color, glow_color, 2)

    # two counter-rotating squares (classic mandala look)
    sq1, sq2 = [], []
    for i in range(4):
        a1 = np.deg2rad(i * 90 + rotation_angle)
        a2 = np.deg2rad(i * 90 + 45 - rotation_angle)
        sq1.append((int(center[0] + radius * np.cos(a1)), int(center[1] + radius * np.sin(a1))))
        sq2.append((int(center[0] + radius * np.cos(a2)), int(center[1] + radius * np.sin(a2))))
    draw_glowing_poly(img, sq1, color, glow_color, 1)
    draw_glowing_poly(img, sq2, color, glow_color, 1)

    # small orbiting spark dots
    for i in range(8):
        a = np.deg2rad(i * 45 + rotation_angle * 1.5)
        px = int(center[0] + radius * 0.95 * np.cos(a))
        py = int(center[1] + radius * 0.95 * np.sin(a))
        cv2.circle(img, (px, py), 3, color, -1, cv2.LINE_AA)


def is_hand_open(hand_landmarks):
    """Rough open-hand percentage: counts fingers whose tip is above (y-wise)
    its pip joint -> extended. Returns 0-100."""
    extended = 0
    for tip_idx, pip_idx in zip(FINGER_TIPS, FINGER_PIPS):
        if hand_landmarks[tip_idx][1] < hand_landmarks[pip_idx][1]:
            extended += 1
    return int((extended / 5) * 100)


# ============================================================
# 4. MAIN LOOP
# ============================================================
cap = cv2.VideoCapture(0)
timestamp_counter = 0
rotation_angle = 0

with vision.HandLandmarker.create_from_options(options) as detector:
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_counter += 1
        rotation_angle += 3

        overlay = frame.copy()

        # --- BOTTOM THEME-SELECT MENU BAR ---
        menu_y = h - 50
        btn_width = w // len(theme_keys)
        for idx, name in enumerate(theme_keys):
            x1 = idx * btn_width
            x2 = (idx + 1) * btn_width
            if name == current_theme:
                cv2.rectangle(overlay, (x1 + 5, menu_y), (x2 - 5, menu_y + 35), (200, 200, 200), -1, cv2.LINE_AA)
                text_color = (0, 0, 0)
            else:
                cv2.rectangle(overlay, (x1 + 5, menu_y), (x2 - 5, menu_y + 35), (40, 40, 40), -1, cv2.LINE_AA)
                text_color = (255, 255, 255)
            cv2.putText(overlay, name, (x1 + 8, menu_y + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, text_color, 1, cv2.LINE_AA)

        # active theme colors (Rainbow cycles automatically)
        if current_theme == "Rainbow":
            color = rainbow_color(time.time())
            glow_color = rainbow_color(time.time() + 0.5)
        else:
            color, glow_color = THEMES[current_theme]

        detected_count = 0
        open_hand_pct = 0

        try:
            result = detector.detect_for_video(mp_image, timestamp_counter)

            if result.hand_landmarks:
                all_hands = []
                for hand_landmarks in result.hand_landmarks:
                    landmarks = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]
                    all_hands.append(landmarks)

                detected_count = len(all_hands)
                open_hand_pct = max(is_hand_open(hand) for hand in all_hands)

                # hover-to-select theme with index fingertip
                for hand in all_hands:
                    index_tip = hand[8]
                    if menu_y < index_tip[1] < menu_y + 35:
                        btn_idx = index_tip[0] // btn_width
                        if 0 <= btn_idx < len(theme_keys):
                            current_theme = theme_keys[btn_idx]

                # draw spinning shield on each palm
                for hand in all_hands:
                    palm_center = hand[9]
                    wrist = hand[0]
                    shield_radius = int(np.linalg.norm(np.array(palm_center) - np.array(wrist)) * 1.3)
                    draw_single_shield(overlay, palm_center, shield_radius, rotation_angle, color, glow_color)

                # energy beam links between two hands' fingertips
                if len(all_hands) == 2:
                    hand1, hand2 = all_hands[0], all_hands[1]
                    for tip in FINGER_TIPS:
                        cv2.line(overlay, hand1[tip], hand2[tip], glow_color, 4, cv2.LINE_AA)
                        cv2.line(overlay, hand1[tip], hand2[tip], color, 1, cv2.LINE_AA)
                        cv2.circle(overlay, hand1[tip], 5, (255, 255, 255), -1, cv2.LINE_AA)
                        cv2.circle(overlay, hand2[tip], 5, (255, 255, 255), -1, cv2.LINE_AA)

        except Exception:
            pass

        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

        # --- TOP-LEFT DETECTION HUD (matches "Detected / Open Hand" readout) ---
        cv2.putText(frame, f"Detected: {detected_count}", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(frame, "Open Hand", (20, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, f"{open_hand_pct}%", (20, 78),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA)

        # --- TOP-RIGHT MODE LABEL ---
        cv2.putText(frame, f"MODE: {current_theme.upper()}", (w - 260, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

        cv2.imshow("Interactive Sorcerer Supreme Filter", frame)
        if cv2.waitKey(6) & 0xFF == ord('q'):
            break
        
cap.release()
cv2.destroyAllWindows()