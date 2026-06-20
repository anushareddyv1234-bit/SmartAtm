"""
SmartVision ATM - Improved Version

Real-time webcam: count people; if 2+ people, run threat (weapon) detection.

Welcome screen: Insert card button to start transaction
Detection screen: Live feed with threat detection; Cancel button to exit

Practical UI improvements:
- Cleaner button layout
- Better status information
- Simplified gesture controls
- More responsive design

Uses YOLOv8n (COCO) for persons and Subh775/Threat-Detection-YOLOv8n for
Gun / Knife / Explosive / Grenade.
"""

from __future__ import annotations

import argparse
import math
import queue
import subprocess
import sys
import urllib.request
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

# COCO class id for "person"
PERSON_CLASS_ID = 0

WEAPON_REPO = "Subh775/Threat-Detection-YOLOv8n"
WEAPON_WEIGHTS = "weights/best.pt"

WINDOW_NAME = "SmartVision ATM"

# Improved Color Scheme (BGR)
COLOR_BG = (240, 240, 240)  # Light gray background
COLOR_PANEL = (255, 255, 255)  # White panels
COLOR_DARK = (40, 40, 40)  # Dark text
COLOR_ACCENT = (0, 120, 215)  # Blue accent
COLOR_SUCCESS = (34, 177, 76)  # Green for normal state
COLOR_WARNING = (255, 193, 7)  # Yellow for caution
COLOR_ALERT = (30, 136, 229)  # Red for threats
COLOR_BORDER = (200, 200, 200)  # Light border

# Button styling
BTN_COLOR_PRIMARY = COLOR_ACCENT
BTN_COLOR_SECONDARY = (150, 150, 150)
BTN_TEXT_COLOR = (255, 255, 255)
BTN_BORDER = 3

# UI Layout constants
BUTTON_HEIGHT_RATIO = 0.08  # Buttons are 8% of screen height
BUTTON_WIDTH_RATIO = 0.18   # Buttons are 18% of screen width

# Welcome screen settings
WELCOME_PERSON_DWELL_SEC = 2.0
WELCOME_CLEAR_REARM_SEC = 2.0
WELCOME_SPEECH = "Good day! Please insert your card to begin your transaction"

# Threat detection
WEAPON_THREAT_DWELL_SEC = 1.5
THREAT_FLASH_TOGGLES_PER_SEC = 3.0
THREAT_FLASH_COLOR_BGR = (30, 136, 229)
THREAT_FLASH_BLEND_DIM = 0.15
THREAT_FLASH_BLEND_BRIGHT = 0.55
THREAT_BEEP_HZ = 1000
THREAT_BEEP_DURATION_MS = 200
THREAT_BEEP_GAP_SEC = 0.4
THREAT_TTS_LINE = "Threat detected. Lockdown initiated. Security personnel notified."

# Gesture controls - simplified
HAND_LM_THUMB_TIP = 4
HAND_LM_POINTER_TIP = 12
GESTURE_PINCH_MAX_NORM = 0.13
GESTURE_PINCH_HOLD_SEC = 0.25
GESTURE_DWELL_CLICK_SEC = 1.0
GESTURE_CLICK_COOLDOWN_SEC = 0.6
GESTURE_CURSOR_RADIUS = 10
GESTURE_AFTER_SCREEN_CHANGE_BLOCK_SEC = 0.8

# MediaPipe hand detection
HAND_LANDMARKER_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/"
    "latest/hand_landmarker.task"
)
HAND_LANDMARKER_TASK_MIN_BYTES = 1_000_000

# TTS queue
_speech_queue: queue.Queue = queue.Queue()
_speech_worker_started = False
_speech_worker_lock = threading.Lock()
THREAT_PLAYING_STATE_HOLDER: dict[str, Optional[dict]] = {"ref": None}


@dataclass
class _SpeechJob:
    text: str
    clear_threat_playing_after: bool = False


def _speak_blocking(text: str) -> None:
    """Cross-platform text-to-speech."""
    if sys.platform == "win32":
        kw: dict = {}
        if hasattr(subprocess, "CREATE_NO_WINDOW"):
            kw["creationflags"] = subprocess.CREATE_NO_WINDOW
        ps_text = text.replace("'", "''")
        subprocess.run(
            [
                r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                f"$s.Speak('{ps_text}')",
            ],
            capture_output=True,
            timeout=120,
            check=False,
            **kw,
        )
    elif sys.platform == "darwin":
        subprocess.run(["say", text], capture_output=True, timeout=120, check=False)
    else:
        for exe in ("espeak", "espeak-ng"):
            try:
                subprocess.run([exe, text], capture_output=True, timeout=120, check=False)
                break
            except FileNotFoundError:
                continue


def _speech_worker_loop() -> None:
    """Background thread for TTS."""
    while True:
        job = _speech_queue.get()
        if job is None:
            break
        try:
            _speak_blocking(job.text)
        except Exception as exc:
            print(f"TTS failed: {exc}", file=sys.stderr)
        finally:
            if job.clear_threat_playing_after:
                ref = THREAT_PLAYING_STATE_HOLDER.get("ref")
                if ref is not None:
                    ref["playing"] = False


def _ensure_speech_worker() -> None:
    """Start background TTS worker."""
    global _speech_worker_started
    with _speech_worker_lock:
        if not _speech_worker_started:
            threading.Thread(target=_speech_worker_loop, daemon=True).start()
            _speech_worker_started = True


def _enqueue_speech(text: str, *, clear_threat_playing_after: bool = False) -> None:
    """Queue text for TTS."""
    _ensure_speech_worker()
    _speech_queue.put(_SpeechJob(text, clear_threat_playing_after))


def ensure_weapon_weights() -> Path:
    """Download weapon detection model."""
    path = hf_hub_download(repo_id=WEAPON_REPO, filename=WEAPON_WEIGHTS)
    return Path(path)


def ensure_hand_landmarker_task(project_dir: Path) -> Path:
    """Download MediaPipe Hand Landmarker task."""
    cache = project_dir / ".mediapipe_cache"
    cache.mkdir(parents=True, exist_ok=True)
    task_path = cache / "hand_landmarker.task"
    if task_path.is_file() and task_path.stat().st_size >= HAND_LANDMARKER_TASK_MIN_BYTES:
        return task_path
    print("Downloading MediaPipe hand_landmarker.task (one-time, ~10 MiB)...", flush=True)
    req = urllib.request.Request(
        HAND_LANDMARKER_TASK_URL,
        headers={"User-Agent": "SmartVisionATM/2.0"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        task_path.write_bytes(resp.read())
    return task_path


def count_persons(person_model: YOLO, frame: np.ndarray, conf: float) -> tuple[int, object]:
    """Count people in frame."""
    results = person_model.predict(frame, conf=conf, verbose=False, classes=[PERSON_CLASS_ID])
    r = results[0]
    n = len(r.boxes) if r.boxes is not None else 0
    return n, r


def select_customer_index(person_result, frame_w: int, frame_h: int) -> Optional[int]:
    """Select primary customer (center + largest)."""
    if person_result.boxes is None or len(person_result.boxes) == 0:
        return None
    n = len(person_result.boxes)
    if n == 1:
        return 0
    cx = frame_w * 0.5
    cy = frame_h * 0.5
    best_i = 0
    best_score = -1.0
    for i in range(n):
        coords = person_result.boxes.xyxy[i].cpu().numpy().ravel()
        x1, y1, x2, y2 = (float(coords[j]) for j in range(4))
        area = max(0.0, (x2 - x1) * (y2 - y1))
        bx = (x1 + x2) * 0.5
        by = (y1 + y2) * 0.5
        dist = math.hypot(bx - cx, by - cy)
        center_weight = 1.0 / (1.0 + dist * dist * 2.5)
        score = area * center_weight
        if score > best_score:
            best_score = score
            best_i = i
    return best_i


def run_weapon_model(weapon_model: YOLO, frame: np.ndarray, conf: float):
    """Run weapon detection."""
    return weapon_model.predict(frame, conf=conf, verbose=False)[0]


def draw_person_boxes(frame: np.ndarray, person_result, customer_index: Optional[int] = None) -> np.ndarray:
    """Draw person detection boxes."""
    out = frame.copy()
    if person_result.boxes is None or len(person_result.boxes) == 0:
        return out
    for i, box in enumerate(person_result.boxes):
        xyxy = box.xyxy[0].cpu().numpy().astype(int)
        x1, y1, x2, y2 = xyxy
        if i == customer_index:
            color = (0, 220, 0)  # Green for customer
            label = "Customer"
        else:
            color = (200, 100, 0)  # Orange for others
            label = "Other"
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, label, (x1, max(0, y1 - 6)),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return out


def draw_weapon_boxes(frame: np.ndarray, weapon_result, names: dict) -> np.ndarray:
    """Draw threat detection boxes."""
    out = frame
    if weapon_result.boxes is None or len(weapon_result.boxes) == 0:
        return out
    for box in weapon_result.boxes:
        xyxy = box.xyxy[0].cpu().numpy().astype(int)
        cls_id = int(box.cls[0])
        label = names.get(cls_id, str(cls_id))
        conf = float(box.conf[0])
        x1, y1, x2, y2 = xyxy
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.putText(out, f"{label} {conf:.2f}", (x1, max(0, y1 - 8)),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
    return out


def get_screen_size() -> tuple[int, int]:
    """Get display resolution."""
    try:
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        w, h = root.winfo_screenwidth(), root.winfo_screenheight()
        root.destroy()
        return int(w), int(h)
    except Exception:
        return 1920, 1080


def rect_contains(rect: tuple[int, int, int, int], x: int, y: int) -> bool:
    """Check if point is inside rectangle."""
    x1, y1, x2, y2 = rect
    return x1 <= x <= x2 and y1 <= y <= y2


def map_camera_point_to_canvas(
    fx: float, fy: float,
    frame_w: int, frame_h: int,
    canvas_w: int, canvas_h: int,
    *, mirror_x: bool = True,
) -> tuple[int, int]:
    """Map camera coords to canvas."""
    if frame_w <= 0 or frame_h <= 0:
        return 0, 0
    nx = max(0.0, min(1.0, fx / frame_w))
    ny = max(0.0, min(1.0, fy / frame_h))
    if mirror_x:
        nx = 1.0 - nx
    cx = int(nx * (canvas_w - 1))
    cy = int(ny * (canvas_h - 1))
    return cx, cy


class HandLandmarkerTracker:
    """MediaPipe Hand Landmarker (v0.10.31+)."""
    
    def __init__(self, task_path: Path) -> None:
        import mediapipe as mp
        self._mp = mp
        opts = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(task_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(opts)
        self._video_ts_ms = 0

    def close(self) -> None:
        self._landmarker.close()

    def fingertip_pinch(self, frame_bgr: np.ndarray) -> Optional[tuple[int, int, float]]:
        """Get hand position and pinch metric."""
        if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim != 3:
            return None
        fh, fw = frame_bgr.shape[:2]
        if fw < 2 or fh < 2:
            return None
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr[:, :, :3], cv2.COLOR_BGR2RGB))
        self._video_ts_ms += 1
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        res = self._landmarker.detect_for_video(mp_image, self._video_ts_ms)
        if not res.hand_landmarks:
            return None
        lms = res.hand_landmarks[0]
        t = lms[HAND_LM_THUMB_TIP]
        ptr = lms[HAND_LM_POINTER_TIP]
        pinch = math.hypot(ptr.x - t.x, ptr.y - t.y)
        return int(ptr.x * fw), int(ptr.y * fh), pinch


class LegacyMediaPipeHands:
    """Legacy MediaPipe Hands (v<0.10.31)."""
    
    def __init__(self) -> None:
        import mediapipe as mp
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def close(self) -> None:
        self._hands.close()

    def fingertip_pinch(self, frame_bgr: np.ndarray) -> Optional[tuple[int, int, float]]:
        if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim != 3:
            return None
        fh, fw = frame_bgr.shape[:2]
        if fw < 2 or fh < 2:
            return None
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr[:, :, :3], cv2.COLOR_BGR2RGB))
        res = self._hands.process(rgb)
        if not res.multi_hand_landmarks:
            return None
        lm = res.multi_hand_landmarks[0].landmark
        t = lm[HAND_LM_THUMB_TIP]
        ptr = lm[HAND_LM_POINTER_TIP]
        pinch = math.hypot(ptr.x - t.x, ptr.y - t.y)
        return int(ptr.x * fw), int(ptr.y * fh), pinch


def gesture_ui_click_tick(
    *, now: float,
    canvas_x: int, canvas_y: int,
    pinch_metric: float,
    target_rect: tuple[int, int, int, int],
    state: dict,
) -> bool:
    """Check for gesture click (pinch or dwell)."""
    inside = rect_contains(target_rect, canvas_x, canvas_y)
    
    if not inside:
        state["pinching"] = False
        state["pinch_since"] = None
        state["dwell_since"] = None
        state["need_leave_rect"] = False
        state["armed"] = True
        return False

    if state["need_leave_rect"] or (now - state["last_click"]) < GESTURE_CLICK_COOLDOWN_SEC or not state["armed"]:
        return False

    is_pinch = pinch_metric <= GESTURE_PINCH_MAX_NORM

    if is_pinch:
        state["dwell_since"] = None
        if not state["pinching"]:
            state["pinching"] = True
            state["pinch_since"] = now
        if state["pinch_since"] is not None and (now - state["pinch_since"]) >= GESTURE_PINCH_HOLD_SEC:
            state["last_click"] = now
            state["armed"] = False
            state["need_leave_rect"] = True
            state["pinching"] = False
            state["pinch_since"] = None
            return True
    else:
        state["pinching"] = False
        state["pinch_since"] = None
        if state["dwell_since"] is None:
            state["dwell_since"] = now
        if state["dwell_since"] is not None and (now - state["dwell_since"]) >= GESTURE_DWELL_CLICK_SEC:
            state["last_click"] = now
            state["armed"] = False
            state["need_leave_rect"] = True
            state["dwell_since"] = None
            return True

    return False


def gesture_on_hand_lost(state: dict) -> None:
    """Reset when hand is lost."""
    state["pinching"] = False
    state["pinch_since"] = None
    state["dwell_since"] = None
    state["need_leave_rect"] = False
    state["armed"] = True


def reset_gesture_click_state(state: dict) -> None:
    """Clear gesture state on screen change."""
    state["pinching"] = False
    state["pinch_since"] = None
    state["dwell_since"] = None
    state["need_leave_rect"] = False
    state["armed"] = True
    state["last_click"] = 0.0


def gesture_clear_click_timers(state: dict) -> None:
    """Stop accumulation without resetting hand detection."""
    state["pinching"] = False
    state["pinch_since"] = None
    state["dwell_since"] = None


def draw_gesture_cursor(canvas: np.ndarray, cx: int, cy: int) -> None:
    """Draw hand cursor."""
    r = GESTURE_CURSOR_RADIUS
    cv2.circle(canvas, (cx, cy), r + 2, (100, 100, 100), 2, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), r, (200, 200, 255), 2, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), 3, (0, 200, 255), -1, cv2.LINE_AA)


def draw_button(
    canvas: np.ndarray,
    rect: tuple[int, int, int, int],
    label: str,
    bg_color: tuple[int, int, int] = BTN_COLOR_PRIMARY,
    text_color: tuple[int, int, int] = BTN_TEXT_COLOR,
    border_color: tuple[int, int, int] = COLOR_DARK,
) -> None:
    """Draw modern button."""
    x1, y1, x2, y2 = rect
    # Shadow
    cv2.rectangle(canvas, (x1 + 2, y1 + 2), (x2 + 2, y2 + 2), (200, 200, 200), -1)
    # Main button
    cv2.rectangle(canvas, (x1, y1), (x2, y2), bg_color, -1)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), border_color, BTN_BORDER)
    # Text
    tw, th = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
    tx = x1 + (x2 - x1 - tw) // 2
    ty = y1 + (y2 - y1 + th) // 2
    cv2.putText(canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2, cv2.LINE_AA)


def pronounce_welcome() -> None:
    """Queue welcome greeting."""
    _enqueue_speech(WELCOME_SPEECH)


def pronounce_threat_alert(playing_state: dict) -> None:
    """Queue threat alert."""
    playing_state["playing"] = True
    _enqueue_speech(THREAT_TTS_LINE, clear_threat_playing_after=True)


def apply_threat_flash(canvas: np.ndarray) -> None:
    """Apply pulsing threat alert overlay."""
    h, w = canvas.shape[:2]
    phase = int(time.perf_counter() * THREAT_FLASH_TOGGLES_PER_SEC * 2) & 1
    a = THREAT_FLASH_BLEND_BRIGHT if phase else THREAT_FLASH_BLEND_DIM
    layer = np.full((h, w, 3), THREAT_FLASH_COLOR_BGR, dtype=np.uint8)
    blended = cv2.addWeighted(canvas, 1.0 - a, layer, a, 0)
    canvas[:] = blended


def play_threat_beep() -> None:
    """Play threat warning beep."""
    try:
        if sys.platform == "win32":
            import winsound
            winsound.Beep(THREAT_BEEP_HZ, THREAT_BEEP_DURATION_MS)
        elif sys.platform == "darwin":
            subprocess.run(
                ["afplay", "-t", "0.22", "/System/Library/Sounds/Sosumi.aiff"],
                capture_output=True, timeout=3, check=False,
            )
        else:
            print("\a", end="", flush=True)
    except Exception:
        pass


def draw_status_bar(canvas: np.ndarray, status_text: str, fps: float, threat_active: bool) -> None:
    """Draw top status bar."""
    h, w = canvas.shape[:2]
    bg_color = COLOR_ALERT if threat_active else COLOR_SUCCESS
    cv2.rectangle(canvas, (0, 0), (w, 50), bg_color, -1)
    
    text = f"{status_text}  |  FPS: {fps:.0f}"
    cv2.putText(canvas, text, (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 
               (255, 255, 255), 1, cv2.LINE_AA)


def main() -> int:
    parser = argparse.ArgumentParser(description="SmartVision ATM - Improved")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    parser.add_argument("--person-conf", type=float, default=0.35, help="Person confidence")
    parser.add_argument("--weapon-conf", type=float, default=0.30, help="Weapon confidence")
    parser.add_argument("--person-model", type=str, default="yolov8n.pt", help="Person model")
    parser.add_argument("--weapon-weights", type=str, default="", help="Weapon model path")
    parser.add_argument("--weapon-dwell", type=float, default=WEAPON_THREAT_DWELL_SEC,
                       help="Weapon dwell time")
    parser.add_argument("--no-gestures", action="store_true", help="Disable hand gestures")
    parser.add_argument("--gesture-no-mirror", action="store_true", help="Disable X mirror")
    args = parser.parse_args()

    print("Loading person model...", flush=True)
    person_model = YOLO(args.person_model)

    weapon_path = Path(args.weapon_weights) if args.weapon_weights else None
    if not weapon_path or not weapon_path.is_file():
        print(f"Downloading weapon model...", flush=True)
        weapon_path = ensure_weapon_weights()
    print(f"Loading weapon model: {weapon_path}", flush=True)
    weapon_model = YOLO(str(weapon_path))
    weapon_names = weapon_model.names if isinstance(weapon_model.names, dict) else dict(enumerate(weapon_model.names))

    # Hand gesture setup
    gestures_enabled = not args.no_gestures
    hands_detector: Optional[object] = None
    if gestures_enabled:
        try:
            import mediapipe as mp
            project_dir = Path(__file__).resolve().parent
            if hasattr(mp, "tasks") and hasattr(mp.tasks, "vision"):
                task_path = ensure_hand_landmarker_task(project_dir)
                hands_detector = HandLandmarkerTracker(task_path)
            else:
                hands_detector = LegacyMediaPipeHands()
            print("Hand gestures: ENABLED", flush=True)
        except ImportError:
            print("Warning: mediapipe not installed; gestures disabled", file=sys.stderr)
            gestures_enabled = False
        except Exception as exc:
            print(f"Warning: MediaPipe failed ({exc}); gestures disabled", file=sys.stderr)
            gestures_enabled = False

    sw, sh = get_screen_size()
    margin = max(20, min(sw, sh) // 50)
    btn_w = max(240, int(sw * BUTTON_WIDTH_RATIO))
    btn_h = max(60, int(sh * BUTTON_HEIGHT_RATIO))

    ui: dict = {
        "mode": "welcome",
        "insert_btn": (0, 0, 0, 0),
        "cancel_btn": (0, 0, 0, 0),
        "pending_start": False,
        "pending_cancel": False,
    }
    gesture_ui_state: dict = {
        "pinching": False,
        "pinch_since": None,
        "armed": True,
        "last_click": 0.0,
        "dwell_since": None,
        "need_leave_rect": False,
    }
    gesture_mirror_x = not args.gesture_no_mirror
    gesture_block_until: Optional[float] = None

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: Optional[object]) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if ui["mode"] == "welcome" and rect_contains(ui["insert_btn"], x, y):
            ui["pending_start"] = True
        elif ui["mode"] == "detecting" and rect_contains(ui["cancel_btn"], x, y):
            ui["pending_cancel"] = True

    cap: Optional[cv2.VideoCapture] = None

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse)

    fps_t0 = time.perf_counter()
    fps_frames = 0
    fps_display = 0.0

    welcome_person_since: Optional[float] = None
    welcome_absent_since: Optional[float] = None
    welcome_announced = False
    welcome_cam_error_logged = False

    threat_tts_spoken_this_streak = False
    threat_tts_playing_state: dict = {"playing": False}
    THREAT_PLAYING_STATE_HOLDER["ref"] = threat_tts_playing_state
    weapon_raw_since: Optional[float] = None

    threat_alarm: dict = {"active": False, "shutdown": False}

    def threat_alarm_worker() -> None:
        while not threat_alarm["shutdown"]:
            if threat_alarm["active"]:
                play_threat_beep()
                time.sleep(THREAT_BEEP_GAP_SEC)
            else:
                time.sleep(0.05)

    threading.Thread(target=threat_alarm_worker, daemon=True).start()

    print(f"Display: {sw}x{sh} | Gestures: {'ON' if gestures_enabled else 'OFF'}")
    print("Welcome: Insert card to start. Q/ESC to quit.", flush=True)

    while True:
        threat_alarm["active"] = False

        # Handle pending actions
        if ui["pending_start"]:
            ui["pending_start"] = False
            reset_gesture_click_state(gesture_ui_state)
            gesture_block_until = time.perf_counter() + GESTURE_AFTER_SCREEN_CHANGE_BLOCK_SEC
            welcome_person_since = None
            welcome_absent_since = None
            welcome_announced = False
            threat_tts_spoken_this_streak = False
            weapon_raw_since = None
            
            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                cap = cv2.VideoCapture(args.camera)
                if not cap.isOpened():
                    cap = None
                    print(f"Could not open camera {args.camera}", file=sys.stderr)
                    continue
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                print(f"Camera opened: {w}x{h}", flush=True)
            ui["mode"] = "detecting"

        if ui["pending_cancel"]:
            ui["pending_cancel"] = False
            reset_gesture_click_state(gesture_ui_state)
            gesture_block_until = time.perf_counter() + GESTURE_AFTER_SCREEN_CHANGE_BLOCK_SEC
            if cap is not None:
                cap.release()
                cap = None
            ui["mode"] = "welcome"
            welcome_person_since = None
            welcome_absent_since = None
            welcome_announced = False
            welcome_cam_error_logged = False
            threat_tts_spoken_this_streak = False
            weapon_raw_since = None

        # ========== WELCOME SCREEN ==========
        if ui["mode"] == "welcome":
            now_welcome = time.perf_counter()
            welcome_gesture_bgr: Optional[np.ndarray] = None

            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                cap = cv2.VideoCapture(args.camera)
                if not cap.isOpened():
                    cap = None
                    if not welcome_cam_error_logged:
                        print(f"Camera error (welcome screen)", file=sys.stderr)
                        welcome_cam_error_logged = True

            if cap is not None and cap.isOpened():
                ok, wframe = cap.read()
                if ok:
                    welcome_gesture_bgr = wframe
                    n_welcome, _ = count_persons(person_model, wframe, args.person_conf)
                    now = time.perf_counter()
                    
                    if n_welcome >= 1:
                        welcome_absent_since = None
                        if welcome_person_since is None:
                            welcome_person_since = now
                        elif not welcome_announced and (now - welcome_person_since) >= WELCOME_PERSON_DWELL_SEC:
                            pronounce_welcome()
                            welcome_announced = True
                    else:
                        welcome_person_since = None
                        if welcome_absent_since is None:
                            welcome_absent_since = now
                        elif (now - welcome_absent_since) >= WELCOME_CLEAR_REARM_SEC:
                            welcome_announced = False
                            welcome_absent_since = None

            # Draw welcome screen
            canvas = np.full((sh, sw, 3), COLOR_BG, dtype=np.uint8)
            
            # Title
            title = "SmartVision ATM"
            cv2.putText(canvas, title, (margin, int(sh * 0.15)), 
                       cv2.FONT_HERSHEY_DUPLEX, 2.0, COLOR_DARK, 2, cv2.LINE_AA)
            
            # Subtitle
            subtitle = "Insert your card to begin transaction"
            cv2.putText(canvas, subtitle, (margin, int(sh * 0.25)), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (100, 100, 100), 1, cv2.LINE_AA)

            # Insert button (center-right)
            btn_x = sw - btn_w - margin
            btn_y = int(sh * 0.6)
            ui["insert_btn"] = (btn_x, btn_y, btn_x + btn_w, btn_y + btn_h)
            draw_button(canvas, ui["insert_btn"], "Insert Card", bg_color=COLOR_ACCENT)

            # Hand gesture
            if gestures_enabled and hands_detector is not None and welcome_gesture_bgr is not None:
                gh, gw = welcome_gesture_bgr.shape[:2]
                hp = hands_detector.fingertip_pinch(welcome_gesture_bgr)
                now_g = time.perf_counter()
                if hp is not None:
                    ix, iy, pinch_dbg = hp
                    cvx, cvy = map_camera_point_to_canvas(
                        float(ix), float(iy), gw, gh, sw, sh, mirror_x=gesture_mirror_x
                    )
                    draw_gesture_cursor(canvas, cvx, cvy)
                    
                    locked = gesture_block_until is not None and now_g < gesture_block_until
                    if not locked and gesture_ui_click_tick(
                        now=now_g,
                        canvas_x=cvx,
                        canvas_y=cvy,
                        pinch_metric=pinch_dbg,
                        target_rect=ui["insert_btn"],
                        state=gesture_ui_state,
                    ):
                        ui["pending_start"] = True
                    elif locked:
                        gesture_clear_click_timers(gesture_ui_state)
                else:
                    gesture_on_hand_lost(gesture_ui_state)

            cv2.imshow(WINDOW_NAME, canvas)

        # ========== DETECTION SCREEN ==========
        else:
            if cap is None or not cap.isOpened():
                ui["mode"] = "welcome"
                continue
                
            ok, frame = cap.read()
            if not ok:
                if cap is not None:
                    cap.release()
                    cap = None
                ui["mode"] = "welcome"
                continue

            # Detection
            n_person, person_result = count_persons(person_model, frame, args.person_conf)
            fh, fw = frame.shape[0], frame.shape[1]
            cust_idx = select_customer_index(person_result, fw, fh) if n_person else None
            display = draw_person_boxes(frame, person_result, cust_idx)

            # Threat detection
            raw_threat_hits: list[str] = []
            w_result = None
            if n_person > 1:
                w_result = run_weapon_model(weapon_model, frame, args.weapon_conf)
                if w_result.boxes is not None and len(w_result.boxes) > 0:
                    for box in w_result.boxes:
                        cid = int(box.cls[0])
                        raw_threat_hits.append(weapon_names.get(cid, str(cid)))

            # Threat timeline
            now_det = time.perf_counter()
            raw_weapon_visible = n_person > 1 and len(raw_threat_hits) > 0
            if n_person <= 1:
                weapon_raw_since = None
            elif raw_weapon_visible:
                if weapon_raw_since is None:
                    weapon_raw_since = now_det
            else:
                weapon_raw_since = None

            threat_confirmed = (
                weapon_raw_since is not None
                and (now_det - weapon_raw_since) >= args.weapon_dwell
            )
            threat_hits = list(raw_threat_hits) if threat_confirmed else []

            if n_person > 1 and w_result is not None and threat_confirmed:
                display = draw_weapon_boxes(display, w_result, weapon_names)

            # Build status string
            status = f"People: {n_person}"
            if n_person > 1 and cust_idx is not None:
                status += f" | Customer + {n_person - 1} other(s)"
            elif n_person == 1:
                status += " | Customer"
            
            if threat_hits:
                status += f" | THREAT: {', '.join(sorted(set(threat_hits)))}"
                if not threat_tts_spoken_this_streak and not threat_tts_playing_state["playing"]:
                    pronounce_threat_alert(threat_tts_playing_state)
                    threat_tts_spoken_this_streak = True
            else:
                if not threat_tts_playing_state["playing"]:
                    threat_tts_spoken_this_streak = False

            # FPS calculation
            fps_frames += 1
            if fps_frames >= 30:
                fps_display = fps_frames / (time.perf_counter() - fps_t0)
                fps_t0 = time.perf_counter()
                fps_frames = 0

            # Scale video for display
            max_vw = int(sw * 0.75)
            max_vh = int(sh * 0.75)
            scale = min(max_vw / fw, max_vh / fh, 1.0)
            vw, vh = max(1, int(fw * scale)), max(1, int(fh * scale))
            video_small = cv2.resize(display, (vw, vh), interpolation=cv2.INTER_AREA)

            # Create canvas
            canvas = np.full((sh, sw, 3), COLOR_BG, dtype=np.uint8)
            
            # Draw video centered
            vx1 = (sw - vw) // 2
            vy1 = margin + 50
            cv2.rectangle(canvas, (vx1 - 5, vy1 - 5), (vx1 + vw + 5, vy1 + vh + 5),
                         COLOR_BORDER, 2)
            canvas[vy1:vy1 + vh, vx1:vx1 + vw] = video_small

            # Status bar
            draw_status_bar(canvas, status, fps_display, bool(threat_hits))

            # Balance info (always visible, simplified)
            balance_text = "Balance: $1,000,000,000"
            if n_person > 1:  # Mask balance if multiple people
                balance_text = "Balance: " + "*" * 13
            cv2.putText(canvas, balance_text, (margin, sh - margin - btn_h - 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_DARK, 1, cv2.LINE_AA)

            # Cancel button (bottom-left)
            btn_x = margin
            btn_y = sh - btn_h - margin
            ui["cancel_btn"] = (btn_x, btn_y, btn_x + btn_w, btn_y + btn_h)
            draw_button(canvas, ui["cancel_btn"], "Cancel", bg_color=(150, 150, 150))

            # Hand gesture
            if gestures_enabled and hands_detector is not None:
                hp = hands_detector.fingertip_pinch(frame)
                now_g = time.perf_counter()
                if hp is not None:
                    ix, iy, pinch_dbg = hp
                    cvx, cvy = map_camera_point_to_canvas(
                        float(ix), float(iy), fw, fh, sw, sh, mirror_x=gesture_mirror_x
                    )
                    draw_gesture_cursor(canvas, cvx, cvy)
                    
                    locked = gesture_block_until is not None and now_g < gesture_block_until
                    if not locked and gesture_ui_click_tick(
                        now=now_g,
                        canvas_x=cvx,
                        canvas_y=cvy,
                        pinch_metric=pinch_dbg,
                        target_rect=ui["cancel_btn"],
                        state=gesture_ui_state,
                    ):
                        ui["pending_cancel"] = True
                    elif locked:
                        gesture_clear_click_timers(gesture_ui_state)
                else:
                    gesture_on_hand_lost(gesture_ui_state)

            # Threat flash
            threat_alarm["active"] = bool(threat_hits)
            if threat_hits:
                apply_threat_flash(canvas)

            cv2.imshow(WINDOW_NAME, canvas)

        # Key handling
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break

    # Cleanup
    threat_alarm["shutdown"] = True
    if hands_detector is not None:
        hands_detector.close()
    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
