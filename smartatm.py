"""
SmartVision ATM

Real-time webcam: count people; if 2+ people, run threat (weapon) detection.

Welcome screen runs the same camera in the background; after ~2s with a person
in frame, the app speaks a short greeting (Windows SAPI / simple fallbacks).
After Cancel, a short scan looks for a left-behind backpack (COCO) and may speak
one short reminder (TTS).

Uses YOLOv8n (COCO) for persons and Subh775/Threat-Detection-YOLOv8n for
Gun / Knife / Explosive / Grenade. Models are imperfect — not for life-safety
or law enforcement without validation and human review.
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

# COCO class id for "person" in ultralytics default yolov8n.pt
PERSON_CLASS_ID = 0

WEAPON_REPO = "Subh775/Threat-Detection-YOLOv8n"
WEAPON_WEIGHTS = "weights/best.pt"

WINDOW_NAME = "SmartVision ATM"

# ATM-style UI (BGR): chassis + light “LCD” so dark logos and text stay readable
ATM_CHASSIS_BGR = (82, 86, 96)
ATM_LCD_FILL_BGR = (252, 248, 238)
ATM_LCD_BEZEL_BGR = (36, 38, 46)
ATM_LCD_HIGHLIGHT_BGR = (255, 253, 248)
ATM_STRIP_BGR = (48, 52, 60)
ATM_TITLE_TEXT_BGR = (34, 38, 52)
ATM_SUBTITLE_BGR = (70, 75, 92)
ATM_BTN_INSERT_BGR = (52, 158, 88)
ATM_BTN_INSERT_EDGE = (240, 245, 255)
ATM_BTN_CANCEL_BGR = (68, 68, 188)
ATM_LOGO_BRIGHTEN_MUL = 1.28
ATM_LOGO_BRIGHTEN_ADD = 22.0
# Shown on the detection screen (left panel). Amount is masked with '*' (same length as amount only).
BALANCE_LINE_PREFIX = "Your account balance is "
BALANCE_AMOUNT_TEXT = "$ 1,000,000,000"
DISPLAY_BALANCE_LINE = BALANCE_LINE_PREFIX + BALANCE_AMOUNT_TEXT
# Welcome screen: speak after a person is visible this long (continuous)
WELCOME_PERSON_DWELL_SEC = 2.0
# After greeting, require this long with nobody in frame before the next greeting (same visit / flicker)
WELCOME_CLEAR_REARM_SEC = 2.0
WELCOME_SPEECH = "Good day! Please insert your card to begin your transaction"


# After Cancel → welcome: scan camera for a left-behind backpack only (COCO / same YOLO model).
BELONGINGS_SCAN_SEC = 1.00
# After backpack reminder TTS, wait this long before the welcome greeting can play again
WELCOME_PAUSE_AFTER_BELONGINGS_SEC = 10.0
BELONGINGS_COCO_NAMES = ("backpack",)
BELONGINGS_BACKPACK_SPEECH = "Don't forget your backpack."

# Detection screen: full-canvas red pulse when weapon detections fire (with 2+ people)
# Require weapon visible this long (with 2+ people) before alerts / drawing weapon boxes
WEAPON_THREAT_DWELL_SEC = 1.0
THREAT_FLASH_TOGGLES_PER_SEC = 2.5
THREAT_FLASH_COLOR_BGR = (45, 45, 200)
THREAT_FLASH_BLEND_DIM = 0.20
THREAT_FLASH_BLEND_BRIGHT = 0.48
# Repeating warning beep while weapon detections are active (Windows: winsound)
THREAT_BEEP_HZ = 1000
THREAT_BEEP_DURATION_MS = 180
THREAT_BEEP_GAP_SEC = 0.32
THREAT_TTS_LINE = "Threat detected, report to security for inspection"

# Hand gesture UI: middle-fingertip cursor + pinch/dwell (MediaPipe Hands)
HAND_LM_THUMB_TIP = 4
HAND_LM_POINTER_TIP = 12  # middle finger tip (natural for pressing; index often sits above same UI zone)
# Pinch = Euclidean distance between normalized tip coords (x,y are 0–1; ~0.06–0.14 when touching)
GESTURE_PINCH_MAX_NORM = 0.13
GESTURE_PINCH_HOLD_SEC = 0.22
# Hold pointer tip on button this long without pinching (backup if pinch is finicky)
GESTURE_DWELL_CLICK_SEC = 0.95
GESTURE_CLICK_COOLDOWN_SEC = 0.55
GESTURE_CURSOR_RADIUS = 11
# Insert (welcome) and Cancel used to share the same corner; block gestures briefly after a screen change
GESTURE_AFTER_SCREEN_CHANGE_BLOCK_SEC = 1.35

# MediaPipe 0.10.31+ removed mp.solutions; Tasks API needs this bundle (cached under project dir).
HAND_LANDMARKER_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/"
    "latest/hand_landmarker.task"
)
HAND_LANDMARKER_TASK_MIN_BYTES = 1_000_000

# One global TTS queue so welcome / belongings / threat never overlap.
_speech_queue: queue.Queue = queue.Queue()
_speech_worker_started = False
_speech_worker_lock = threading.Lock()
# Set in main() to the same dict passed to pronounce_threat_alert (cleared when threat job finishes).
THREAT_PLAYING_STATE_HOLDER: dict[str, Optional[dict]] = {"ref": None}


@dataclass
class _SpeechJob:
    text: str
    clear_threat_playing_after: bool = False


def _speak_blocking(text: str) -> None:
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
    global _speech_worker_started
    with _speech_worker_lock:
        if not _speech_worker_started:
            threading.Thread(target=_speech_worker_loop, daemon=True).start()
            _speech_worker_started = True


def _enqueue_speech(text: str, *, clear_threat_playing_after: bool = False) -> None:
    _ensure_speech_worker()
    _speech_queue.put(_SpeechJob(text, clear_threat_playing_after))


def ensure_weapon_weights() -> Path:
    path = hf_hub_download(repo_id=WEAPON_REPO, filename=WEAPON_WEIGHTS)
    return Path(path)


def ensure_hand_landmarker_task(project_dir: Path) -> Path:
    """Download MediaPipe Hand Landmarker task bundle once (required for mediapipe>=0.10.31)."""
    cache = project_dir / ".mediapipe_cache"
    cache.mkdir(parents=True, exist_ok=True)
    task_path = cache / "hand_landmarker.task"
    if task_path.is_file() and task_path.stat().st_size >= HAND_LANDMARKER_TASK_MIN_BYTES:
        return task_path
    print("Downloading MediaPipe hand_landmarker.task (one-time, ~10 MiB)...", flush=True)
    req = urllib.request.Request(
        HAND_LANDMARKER_TASK_URL,
        headers={"User-Agent": "SmartVisionATM/1.0"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        task_path.write_bytes(resp.read())
    return task_path


def belongings_class_ids(person_model: YOLO) -> list[int]:
    names = person_model.names
    if isinstance(names, dict):
        name_to_id = {str(v).lower(): int(k) for k, v in names.items()}
    else:
        name_to_id = {str(v).lower(): i for i, v in enumerate(names)}
    return [name_to_id[n] for n in BELONGINGS_COCO_NAMES if n in name_to_id]


def collect_belonging_keys_in_frame(
    person_model: YOLO, frame: np.ndarray, conf: float, class_ids: list[int]
) -> set[str]:
    """Return COCO keys (e.g. backpack) seen in frame; empty if none."""
    if not class_ids:
        return set()
    r = person_model.predict(frame, conf=conf, verbose=False, classes=class_ids)[0]
    if r.boxes is None or len(r.boxes) == 0:
        return set()
    names = person_model.names if isinstance(person_model.names, dict) else dict(enumerate(person_model.names))
    keys: set[str] = set()
    for box in r.boxes:
        cid = int(box.cls[0])
        raw = str(names.get(cid, "")).lower()
        if raw in BELONGINGS_COCO_NAMES:
            keys.add(raw)
    return keys


def pronounce_belongings_backpack_reminder() -> None:
    """Queue short backpack-only reminder TTS (serialized with all other speech)."""
    _enqueue_speech(BELONGINGS_BACKPACK_SPEECH)


def count_persons(person_model: YOLO, frame: np.ndarray, conf: float) -> tuple[int, object]:
    results = person_model.predict(frame, conf=conf, verbose=False, classes=[PERSON_CLASS_ID])
    r = results[0]
    n = len(r.boxes) if r.boxes is not None else 0
    return n, r


def select_customer_index(person_result, frame_w: int, frame_h: int) -> Optional[int]:
    """
    Pick the likely ATM customer: prefers the largest person box that is also near the
    frame center (others tend to be smaller / off-center). Single detection is the customer.
    """
    if person_result.boxes is None or len(person_result.boxes) == 0:
        return None
    n = len(person_result.boxes)
    if n == 1:
        return 0
    cx = frame_w * 0.5
    cy = frame_h * 0.5
    half_w = max(frame_w * 0.5, 1.0)
    half_h = max(frame_h * 0.5, 1.0)
    best_i = 0
    best_score = -1.0
    for i in range(n):
        coords = person_result.boxes.xyxy[i].cpu().numpy().ravel()
        x1, y1, x2, y2 = (float(coords[j]) for j in range(4))
        area = max(0.0, (x2 - x1) * (y2 - y1))
        bx = (x1 + x2) * 0.5
        by = (y1 + y2) * 0.5
        nx = (bx - cx) / half_w
        ny = (by - cy) / half_h
        dist = float(np.hypot(nx, ny))
        # Stronger weight on centrality so “in the middle” beats slightly larger side figures
        center_weight = 1.0 / (1.0 + dist * dist * 2.5)
        score = area * center_weight
        if score > best_score:
            best_score = score
            best_i = i
    return best_i


def run_weapon_model(weapon_model: YOLO, frame: np.ndarray, conf: float):
    return weapon_model.predict(frame, conf=conf, verbose=False)[0]


def draw_person_annotated(
    frame: np.ndarray,
    person_result,
    customer_index: Optional[int] = None,
) -> np.ndarray:
    out = frame.copy()
    if person_result.boxes is None or len(person_result.boxes) == 0:
        return out
    n = len(person_result.boxes)
    for i, box in enumerate(person_result.boxes):
        xyxy = box.xyxy[0].cpu().numpy().astype(int)
        x1, y1, x2, y2 = xyxy
        if customer_index is not None and i == customer_index:
            label = "customer"
            color = (0, 220, 255)  # bright cyan (BGR)
        elif customer_index is not None and n > 1:
            label = "other"
            color = (80, 80, 200)  # muted, off-center / secondary
        else:
            label = "person"
            color = (0, 200, 0)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            out,
            label,
            (x1, max(0, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
    return out


def draw_weapon_boxes(frame: np.ndarray, weapon_result, names: dict) -> np.ndarray:
    out = frame
    if weapon_result.boxes is None or len(weapon_result.boxes) == 0:
        return out
    for box in weapon_result.boxes:
        xyxy = box.xyxy[0].cpu().numpy().astype(int)
        cls_id = int(box.cls[0])
        label = names.get(cls_id, str(cls_id))
        conf = float(box.conf[0])
        x1, y1, x2, y2 = xyxy
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(
            out,
            f"{label} {conf:.2f}",
            (x1, max(0, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )
    return out


def get_screen_size() -> tuple[int, int]:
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
    x1, y1, x2, y2 = rect
    return x1 <= x <= x2 and y1 <= y <= y2


def map_camera_point_to_canvas(
    fx: float,
    fy: float,
    frame_w: int,
    frame_h: int,
    canvas_w: int,
    canvas_h: int,
    *,
    mirror_x: bool = True,
) -> tuple[int, int]:
    """Map normalized or pixel camera coords to fullscreen canvas (ATM UI)."""
    if frame_w <= 0 or frame_h <= 0:
        return 0, 0
    nx = fx / frame_w
    ny = fy / frame_h
    nx = max(0.0, min(1.0, nx))
    ny = max(0.0, min(1.0, ny))
    if mirror_x:
        nx = 1.0 - nx
    cx = int(nx * (canvas_w - 1))
    cy = int(ny * (canvas_h - 1))
    return cx, cy


class HandLandmarkerTracker:
    """MediaPipe Tasks HandLandmarker (mediapipe 0.10.31+ where mp.solutions was removed)."""

    def __init__(self, task_path: Path) -> None:
        import mediapipe as mp

        self._mp = mp
        opts = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(task_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.45,
            min_hand_presence_confidence=0.40,
            min_tracking_confidence=0.40,
        )
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(opts)
        self._video_ts_ms = 0

    def close(self) -> None:
        self._landmarker.close()

    def fingertip_pinch(self, frame_bgr: np.ndarray) -> Optional[tuple[int, int, float]]:
        """
        First detected hand: middle fingertip in pixels; pinch_metric = thumb–middle tip distance in
        normalized landmark space (lower = pinching).
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return None
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] < 3:
            return None
        fh, fw = frame_bgr.shape[:2]
        if fw < 2 or fh < 2:
            return None
        bgr3 = frame_bgr[:, :, :3]
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr3, cv2.COLOR_BGR2RGB))
        self._video_ts_ms += 1
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        res = self._landmarker.detect_for_video(mp_image, self._video_ts_ms)
        if not res.hand_landmarks:
            return None
        lms = res.hand_landmarks[0]
        t = lms[HAND_LM_THUMB_TIP]
        ptr = lms[HAND_LM_POINTER_TIP]
        pinch = math.hypot(ptr.x - t.x, ptr.y - t.y)
        ix = int(ptr.x * fw)
        iy = int(ptr.y * fh)
        return ix, iy, pinch


class LegacyMediaPipeHands:
    """Legacy mp.solutions.hands (mediapipe < 0.10.31)."""

    def __init__(self) -> None:
        import mediapipe as mp

        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=1,
            min_detection_confidence=0.45,
            min_tracking_confidence=0.40,
        )

    def close(self) -> None:
        self._hands.close()

    def fingertip_pinch(self, frame_bgr: np.ndarray) -> Optional[tuple[int, int, float]]:
        if frame_bgr is None or frame_bgr.size == 0:
            return None
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] < 3:
            return None
        fh, fw = frame_bgr.shape[:2]
        if fw < 2 or fh < 2:
            return None
        bgr3 = frame_bgr[:, :, :3]
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr3, cv2.COLOR_BGR2RGB))
        res = self._hands.process(rgb)
        if not res.multi_hand_landmarks:
            return None
        lm = res.multi_hand_landmarks[0].landmark
        t = lm[HAND_LM_THUMB_TIP]
        ptr = lm[HAND_LM_POINTER_TIP]
        pinch = math.hypot(ptr.x - t.x, ptr.y - t.y)
        ix = int(ptr.x * fw)
        iy = int(ptr.y * fh)
        return ix, iy, pinch


def gesture_ui_click_tick(
    *,
    now: float,
    canvas_x: int,
    canvas_y: int,
    pinch_metric: float,
    target_rect: tuple[int, int, int, int],
    state: dict,
) -> bool:
    """
    Activate when (1) pinch held over button, or (2) pointer tip dwells on button ~GESTURE_DWELL_CLICK_SEC.
    After a click, fingertip must leave the button before another click (need_leave_rect).
    state: pinching, pinch_since, armed, last_click, dwell_since, need_leave_rect
    """
    inside = rect_contains(target_rect, canvas_x, canvas_y)
    if not inside:
        state["pinching"] = False
        state["pinch_since"] = None
        state["dwell_since"] = None
        state["need_leave_rect"] = False
        state["armed"] = True
        return False

    if state["need_leave_rect"]:
        return False

    if (now - state["last_click"]) < GESTURE_CLICK_COOLDOWN_SEC:
        return False

    if not state["armed"]:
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
    """Reset timers when MediaPipe loses the hand (avoid stuck dwell / pinch state)."""
    state["pinching"] = False
    state["pinch_since"] = None
    state["dwell_since"] = None
    state["need_leave_rect"] = False
    state["armed"] = True


def reset_gesture_click_state(state: dict) -> None:
    """Clear gesture UI state when switching welcome ↔ transaction (fresh button targeting)."""
    state["pinching"] = False
    state["pinch_since"] = None
    state["dwell_since"] = None
    state["need_leave_rect"] = False
    state["armed"] = True
    state["last_click"] = 0.0


def gesture_clear_click_timers(state: dict) -> None:
    """Stop dwell/pinch accumulation without treating the hand as lost (e.g. post-screen-change lock)."""
    state["pinching"] = False
    state["pinch_since"] = None
    state["dwell_since"] = None


def draw_gesture_cursor(canvas: np.ndarray, cx: int, cy: int) -> None:
    r = GESTURE_CURSOR_RADIUS
    cv2.circle(canvas, (cx, cy), r + 2, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), r, (255, 220, 60), 2, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), 3, (40, 200, 255), -1, cv2.LINE_AA)


def draw_gesture_debug_hud(
    canvas: np.ndarray,
    *,
    has_hand: bool,
    pinch_metric: Optional[float],
    target_rect: tuple[int, int, int, int],
    canvas_x: int,
    canvas_y: int,
    now: float,
    state: dict,
    block_remaining_sec: Optional[float] = None,
) -> None:
    sh = canvas.shape[0]
    fg = (230, 255, 230)
    edge = (20, 40, 20)
    y = sh - 12
    lines: list[str] = []
    if not has_hand:
        lines.append("Gesture: NO HAND — light on face/hands, step back slightly")
    else:
        pv = pinch_metric if pinch_metric is not None else -1.0
        lines.append(f"Gesture: pinch metric {pv:.3f} (pinch if <= {GESTURE_PINCH_MAX_NORM})")
        on_btn = rect_contains(target_rect, canvas_x, canvas_y)
        lines.append(f"Tip on button: {'YES' if on_btn else 'no'}")
        ds = state.get("dwell_since")
        if ds is not None and on_btn:
            lines.append(f"Dwell: {now - float(ds):.2f}s / {GESTURE_DWELL_CLICK_SEC}s to click")
        if state.get("need_leave_rect"):
            lines.append("Lift finger off button to arm next click")
    if block_remaining_sec is not None and block_remaining_sec > 0:
        lines.append(f"Screen-change lock: {block_remaining_sec:.1f}s (clicks ignored)")
    for line in reversed(lines):
        cv2.putText(canvas, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, edge, 3, cv2.LINE_AA)
        cv2.putText(canvas, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, fg, 1, cv2.LINE_AA)
        y -= 24


def fill_atm_chassis(canvas: np.ndarray) -> None:
    canvas[:] = ATM_CHASSIS_BGR


def draw_atm_lcd_panel(
    canvas: np.ndarray,
    *,
    bottom_reserve_frac: float = 0.26,
    side_margin_frac: float = 0.05,
    top_margin_frac: float = 0.04,
    bezel: int = 6,
) -> tuple[int, int, int, int]:
    """Draw framed LCD; return inner content rectangle (x1, y1, x2, y2)."""
    sh, sw = canvas.shape[:2]
    bx1 = int(sw * side_margin_frac)
    by1 = int(sh * top_margin_frac)
    bx2 = sw - bx1
    by2 = int(sh * (1.0 - bottom_reserve_frac))
    cv2.rectangle(canvas, (bx1, by1), (bx2, by2), ATM_LCD_BEZEL_BGR, -1)
    ix1 = bx1 + bezel
    iy1 = by1 + bezel
    ix2 = bx2 - bezel
    iy2 = by2 - bezel
    cv2.rectangle(canvas, (ix1, iy1), (ix2, iy2), ATM_LCD_FILL_BGR, -1)
    cv2.line(canvas, (ix1 + 2, iy1 + 2), (ix2 - 2, iy1 + 2), ATM_LCD_HIGHLIGHT_BGR, 1, cv2.LINE_AA)
    return (ix1, iy1, ix2, iy2)


def draw_atm_card_slot_strip(canvas: np.ndarray, y_top: int, margin: int) -> None:
    h, w = canvas.shape[:2]
    y2 = min(h - margin, y_top + max(28, h // 28))
    cv2.rectangle(canvas, (margin * 2, y_top), (w - margin * 2, y2), ATM_STRIP_BGR, -1)
    slot_y = (y_top + y2) // 2
    cv2.line(
        canvas,
        (margin * 4, slot_y),
        (w - margin * 4, slot_y),
        (140, 145, 160),
        2,
        cv2.LINE_AA,
    )


def load_welcome_logo(
    logo_path: Path,
    screen_w: int,
    screen_h: int,
) -> Optional[np.ndarray]:
    """Load PNG with alpha (BGRA). Grayscale becomes BGR (opaque); BGR-only gets full opacity."""
    if not logo_path.is_file():
        return None
    img = cv2.imread(str(logo_path), cv2.IMREAD_UNCHANGED)
    if img is None or img.size == 0:
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        img[:, :, 3] = 255
    h0, w0 = img.shape[:2]
    max_w = max(160, int(screen_w * 0.52))
    max_h = max(100, int(screen_h * 0.34))
    scale = min(max_w / w0, max_h / h0, 1.0)
    nw, nh = max(1, int(w0 * scale)), max(1, int(h0 * scale))
    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)


def blend_logo_on_welcome_canvas(
    canvas: np.ndarray,
    logo: np.ndarray,
    screen_margin: int,
    *,
    overall_opacity: float = 1.0,
    lcd_inner: Optional[tuple[int, int, int, int]] = None,
    brighten_mul: float = ATM_LOGO_BRIGHTEN_MUL,
    brighten_add: float = ATM_LOGO_BRIGHTEN_ADD,
) -> int:
    """
    Composite logo with PNG alpha. Optional lcd_inner (x1,y1,x2,y2) keeps the logo on the LCD.
    Brightens dark artwork slightly so it reads on the light panel.
    """
    sh, sw = canvas.shape[:2]
    lh, lw = logo.shape[:2]
    if lcd_inner is not None:
        ix1, iy1, ix2, iy2 = lcd_inner
        cw, ch = ix2 - ix1, iy2 - iy1
        x1 = ix1 + max(0, (cw - lw) // 2)
        pad_top = max(48, int(ch * 0.1))
        y1 = iy1 + pad_top
        if y1 + lh > iy2 - screen_margin:
            y1 = max(iy1 + pad_top // 2, iy2 - lh - 8)
        if x1 + lw > ix2:
            x1 = max(ix1, ix2 - lw)
    else:
        x1 = (sw - lw) // 2
        y1 = max(screen_margin, int(sh * 0.05))
        if x1 < screen_margin:
            x1 = screen_margin
        if x1 + lw > sw - screen_margin:
            x1 = max(screen_margin, sw - screen_margin - lw)
        y2 = y1 + lh
        reserve_bottom = max(screen_margin * 6, int(sh * 0.28))
        if y2 > sh - reserve_bottom:
            y1 = max(screen_margin, sh - reserve_bottom - lh)
    y2 = y1 + lh
    roi = canvas[y1:y2, x1 : x1 + lw]
    if roi.shape[:2] != (lh, lw):
        logo = cv2.resize(logo, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_AREA)
        lh, lw = logo.shape[:2]
        y2 = y1 + lh
        roi = canvas[y1:y2, x1 : x1 + lw]

    if logo.shape[2] == 4:
        bgr = logo[:, :, :3].astype(np.float32)
        a = logo[:, :, 3].astype(np.float32) / 255.0
    else:
        bgr = logo[:, :, :3].astype(np.float32)
        a = np.ones((lh, lw), dtype=np.float32)

    bgr = np.clip(bgr * brighten_mul + brighten_add, 0.0, 255.0)

    a = np.clip(a * overall_opacity, 0.0, 1.0)
    a3 = a[:, :, np.newaxis]
    roi_f = roi.astype(np.float32)
    out = bgr * a3 + roi_f * (1.0 - a3)
    canvas[y1:y2, x1 : x1 + lw] = np.clip(out, 0, 255).astype(np.uint8)
    return y2


def resize_for_welcome_predict(frame: np.ndarray, max_side: int = 480) -> np.ndarray:
    h, w = frame.shape[:2]
    m = max(h, w)
    if m <= max_side:
        return frame
    s = max_side / m
    return cv2.resize(frame, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)


def pronounce_welcome() -> None:
    """Queue welcome TTS (serialized with belongings and threat)."""
    _enqueue_speech(WELCOME_SPEECH)


def pronounce_threat_alert(playing_state: dict) -> None:
    """
    Reserve threat TTS and queue it. playing_state["playing"] stays True until this job
    finishes in the global speech worker (after any prior queued speech).
    """
    playing_state["playing"] = True
    _enqueue_speech(THREAT_TTS_LINE, clear_threat_playing_after=True)


def apply_weapon_threat_flash(canvas: np.ndarray) -> None:
    """Full-screen reddish tint, alternating strength (in-place)."""
    h, w = canvas.shape[:2]
    phase = int(time.perf_counter() * THREAT_FLASH_TOGGLES_PER_SEC * 2) & 1
    a = THREAT_FLASH_BLEND_BRIGHT if phase else THREAT_FLASH_BLEND_DIM
    layer = np.full((h, w, 3), THREAT_FLASH_COLOR_BGR, dtype=np.uint8)
    blended = cv2.addWeighted(canvas, 1.0 - a, layer, a, 0)
    canvas[:] = blended


def play_threat_warning_beep() -> None:
    try:
        if sys.platform == "win32":
            import winsound

            winsound.Beep(THREAT_BEEP_HZ, THREAT_BEEP_DURATION_MS)
        elif sys.platform == "darwin":
            subprocess.run(
                ["afplay", "-t", "0.22", "/System/Library/Sounds/Sosumi.aiff"],
                capture_output=True,
                timeout=3,
                check=False,
            )
        else:
            print("\a", end="", flush=True)
    except Exception:
        pass


def draw_text_button(
    canvas: np.ndarray,
    rect: tuple[int, int, int, int],
    label: str,
    bg: tuple[int, int, int] = (60, 120, 200),
    fg: tuple[int, int, int] = (255, 255, 255),
    edge: tuple[int, int, int] = (255, 255, 255),
) -> None:
    x1, y1, x2, y2 = rect
    cv2.rectangle(canvas, (x1, y1), (x2, y2), bg, -1)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), edge, 2)
    tw, th = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)[0]
    tx = x1 + (x2 - x1 - tw) // 2
    ty = y1 + (y2 - y1 + th) // 2
    cv2.putText(canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.9, fg, 2, cv2.LINE_AA)


def main() -> int:
    parser = argparse.ArgumentParser(description="Webcam: 2+ people → weapon/threat detection")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default 0)")
    parser.add_argument("--person-conf", type=float, default=0.35, help="Confidence for person boxes")
    parser.add_argument("--weapon-conf", type=float, default=0.30, help="Confidence for threat boxes")
    parser.add_argument(
        "--person-model",
        type=str,
        default="yolov8n.pt",
        help="Ultralytics person detector (COCO)",
    )
    parser.add_argument(
        "--weapon-weights",
        type=str,
        default="",
        help="Path to threat YOLO .pt; if empty, download from Hugging Face",
    )
    parser.add_argument(
        "--belongings-conf",
        type=float,
        default=0.28,
        help="Confidence for post-Cancel backpack scan (COCO)",
    )
    parser.add_argument(
        "--weapon-dwell",
        type=float,
        default=WEAPON_THREAT_DWELL_SEC,
        help="Seconds weapon must be seen (with 2+ people) before threat alerts",
    )
    parser.add_argument(
        "--no-gestures",
        action="store_true",
        help="Disable MediaPipe hand cursor and pinch-to-tap on Insert / Cancel",
    )
    parser.add_argument(
        "--gesture-no-mirror",
        action="store_true",
        help="Map hand X without mirroring (use if the cursor moves opposite to your hand)",
    )
    parser.add_argument(
        "--gesture-debug",
        action="store_true",
        help="Overlay pinch/dwell diagnostics on screen (troubleshooting)",
    )
    args = parser.parse_args()

    print("Loading person model (first run may download yolov8n.pt)...")
    person_model = YOLO(args.person_model)
    belongings_cls_ids = belongings_class_ids(person_model)

    weapon_path = Path(args.weapon_weights) if args.weapon_weights else None
    if not weapon_path or not weapon_path.is_file():
        print(f"Downloading weapon model from {WEAPON_REPO} (one-time)...")
        weapon_path = ensure_weapon_weights()
    print(f"Loading weapon model: {weapon_path}")
    weapon_model = YOLO(str(weapon_path))
    weapon_names = weapon_model.names if isinstance(weapon_model.names, dict) else dict(weapon_model.names)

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
        except ImportError:
            print(
                "Warning: mediapipe not installed; hand gestures disabled. pip install mediapipe",
                file=sys.stderr,
            )
            gestures_enabled = False
        except Exception as exc:
            print(f"Warning: MediaPipe Hands failed to start ({exc}); gestures disabled.", file=sys.stderr)
            gestures_enabled = False
            hands_detector = None

    sw, sh = get_screen_size()
    margin = max(24, min(sw, sh) // 48)
    btn_w, btn_h = max(280, sw // 5), max(56, sh // 18)

    logo_path = Path(__file__).resolve().parent / WELCOME_LOGO_FILENAME
    welcome_logo = load_welcome_logo(logo_path, sw, sh)
    if logo_path.is_file() and welcome_logo is None:
        print(f"Warning: could not load image {logo_path}", file=sys.stderr)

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

    belongings_scan_until: Optional[float] = None
    belongings_seen_keys: set[str] = set()
    belongings_reminder_sent = False
    welcome_greeting_blocked_until: Optional[float] = None
    threat_tts_spoken_this_streak = False
    threat_tts_playing_state: dict = {"playing": False}
    THREAT_PLAYING_STATE_HOLDER["ref"] = threat_tts_playing_state
    weapon_raw_since: Optional[float] = None

    threat_alarm: dict = {"active": False, "shutdown": False}

    def threat_alarm_worker() -> None:
        while not threat_alarm["shutdown"]:
            if threat_alarm["active"]:
                play_threat_warning_beep()
                time.sleep(THREAT_BEEP_GAP_SEC)
            else:
                time.sleep(0.05)

    threading.Thread(target=threat_alarm_worker, daemon=True).start()

    if gestures_enabled and hands_detector is not None:
        print(
            f"Hand gestures: ON — hold middle fingertip on button ~{GESTURE_DWELL_CLICK_SEC:.1f}s, "
            "or pinch thumb+middle; Cancel is lower-left on the next screen. "
            "--gesture-debug for overlay; --gesture-no-mirror if reversed.",
            flush=True,
        )
    elif args.no_gestures:
        print("Hand gestures: disabled (--no-gestures).", flush=True)
    else:
        print("Hand gestures: OFF (install mediapipe).", flush=True)

    gtxt = (
        " Hand: ~1s point on button or pinch; mouse also works."
        if gestures_enabled
        else " Click with the mouse."
    )
    print(
        f"Display {sw}x{sh} fullscreen. Welcome: 'Insert your card'.{gtxt} "
        "Background: person present 2s → greeting once until they leave view. Q/ESC quits.",
        flush=True,
    )

    while True:
        threat_alarm["active"] = False

        if ui["pending_start"]:
            ui["pending_start"] = False
            reset_gesture_click_state(gesture_ui_state)
            gesture_block_until = time.perf_counter() + GESTURE_AFTER_SCREEN_CHANGE_BLOCK_SEC
            welcome_person_since = None
            welcome_absent_since = None
            welcome_announced = False
            belongings_scan_until = None
            belongings_seen_keys = set()
            belongings_reminder_sent = False
            welcome_greeting_blocked_until = None
            threat_tts_spoken_this_streak = False
            weapon_raw_since = None
            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                cap = cv2.VideoCapture(args.camera)
                if not cap.isOpened():
                    if cap is not None:
                        cap.release()
                    cap = None
                    print(f"Could not open camera index {args.camera}", file=sys.stderr)
                    continue
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                print(f"Camera {args.camera}: {w}x{h}.")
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
            belongings_scan_until = time.perf_counter() + BELONGINGS_SCAN_SEC
            belongings_seen_keys = set()
            belongings_reminder_sent = False
            welcome_greeting_blocked_until = None
            threat_tts_spoken_this_streak = False
            weapon_raw_since = None
            fps_t0 = time.perf_counter()
            fps_frames = 0
            fps_display = 0.0

        if ui["mode"] == "welcome":
            now_welcome = time.perf_counter()
            welcome_gesture_bgr: Optional[np.ndarray] = None
            if welcome_greeting_blocked_until is not None and now_welcome >= welcome_greeting_blocked_until:
                welcome_greeting_blocked_until = None

            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                cap = cv2.VideoCapture(args.camera)
                if not cap.isOpened():
                    if cap is not None:
                        cap.release()
                    cap = None
                    if not welcome_cam_error_logged:
                        print(
                            f"Could not open camera for welcome detection (index {args.camera})",
                            file=sys.stderr,
                        )
                        welcome_cam_error_logged = True
                else:
                    welcome_cam_error_logged = False
                    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    print(f"Camera {args.camera}: {w}x{h} (background on welcome).", flush=True)

            if cap is not None and cap.isOpened():
                ok, wframe = cap.read()
                if ok:
                    welcome_gesture_bgr = wframe
                    small = resize_for_welcome_predict(wframe)
                    n_welcome, _ = count_persons(person_model, small, args.person_conf)
                    now = time.perf_counter()
                    belongings_notify_active = (
                        belongings_scan_until is not None and not belongings_reminder_sent
                    )
                    greeting_suppressed = belongings_notify_active or (
                        welcome_greeting_blocked_until is not None
                        and now < welcome_greeting_blocked_until
                    )
                    if n_welcome >= 1:
                        welcome_absent_since = None
                        if greeting_suppressed:
                            welcome_person_since = None
                        elif welcome_person_since is None:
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

                    if (
                        belongings_scan_until is not None
                        and not belongings_reminder_sent
                        and belongings_cls_ids
                    ):
                        belongings_seen_keys.update(
                            collect_belonging_keys_in_frame(
                                person_model,
                                wframe,
                                args.belongings_conf,
                                belongings_cls_ids,
                            )
                        )

            if belongings_scan_until is not None and not belongings_reminder_sent:
                if time.perf_counter() >= belongings_scan_until:
                    if "backpack" in belongings_seen_keys:
                        pronounce_belongings_backpack_reminder()
                        welcome_greeting_blocked_until = (
                            time.perf_counter() + WELCOME_PAUSE_AFTER_BELONGINGS_SEC
                        )
                    welcome_person_since = None
                    welcome_announced = False
                    belongings_reminder_sent = True
                    belongings_scan_until = None
                    belongings_seen_keys.clear()

            canvas = np.full((sh, sw, 3), ATM_CHASSIS_BGR, dtype=np.uint8)
            lcd_inner = draw_atm_lcd_panel(canvas, bottom_reserve_frac=0.24)
            lix1, liy1, lix2, liy2 = lcd_inner
            cv2.putText(
                canvas,
                "SmartVision ATM",
                (lix1 + 14, liy1 + 30),
                cv2.FONT_HERSHEY_DUPLEX,
                0.62,
                ATM_SUBTITLE_BGR,
                1,
                cv2.LINE_AA,
            )

            title = " SmartVision ATM"
            title_font = cv2.FONT_HERSHEY_DUPLEX
            title_scale = 1.55
            title_th = 2
            ts, _ = cv2.getTextSize(title, title_font, title_scale, title_th)
            if welcome_logo is not None:
                y_below_logo = blend_logo_on_welcome_canvas(
                    canvas, welcome_logo, margin, lcd_inner=lcd_inner
                )
                gap = max(12, int(sh * 0.022))
                title_y = min(y_below_logo + gap + ts[1], liy2 - 12)
            else:
                title_y = min((liy1 + liy2 + ts[1]) // 2, liy2 - 16)
            cv2.putText(
                canvas,
                title,
                ((sw - ts[0]) // 2, title_y),
                title_font,
                title_scale,
                ATM_TITLE_TEXT_BGR,
                title_th,
                cv2.LINE_AA,
            )

            strip_y = sh - margin - btn_h - max(44, sh // 22)
            draw_atm_card_slot_strip(canvas, strip_y - max(20, sh // 50), margin)

            ix2, iy2 = sw - margin, sh - margin
            ix1, iy1 = ix2 - btn_w, iy2 - btn_h
            ui["insert_btn"] = (ix1, iy1, ix2, iy2)
            draw_text_button(
                canvas,
                ui["insert_btn"],
                "Insert your card",
                bg=ATM_BTN_INSERT_BGR,
                fg=(255, 255, 255),
                edge=ATM_BTN_INSERT_EDGE,
            )
            if gestures_enabled and hands_detector is not None and welcome_gesture_bgr is not None:
                gh, gw = welcome_gesture_bgr.shape[:2]
                hp = hands_detector.fingertip_pinch(welcome_gesture_bgr)
                now_g = time.perf_counter()
                pinch_dbg: Optional[float] = None
                cvx, cvy = 0, 0
                if hp is None:
                    gesture_on_hand_lost(gesture_ui_state)
                else:
                    ix, iy, pinch_dbg = hp
                    cvx, cvy = map_camera_point_to_canvas(
                        float(ix), float(iy), gw, gh, sw, sh, mirror_x=gesture_mirror_x
                    )
                    draw_gesture_cursor(canvas, cvx, cvy)
                    locked = gesture_block_until is not None and now_g < gesture_block_until
                    if locked:
                        gesture_clear_click_timers(gesture_ui_state)
                    elif gesture_ui_click_tick(
                        now=now_g,
                        canvas_x=cvx,
                        canvas_y=cvy,
                        pinch_metric=pinch_dbg,
                        target_rect=ui["insert_btn"],
                        state=gesture_ui_state,
                    ):
                        ui["pending_start"] = True
                if args.gesture_debug:
                    lock_left = (
                        (gesture_block_until - now_g)
                        if gesture_block_until is not None and now_g < gesture_block_until
                        else None
                    )
                    draw_gesture_debug_hud(
                        canvas,
                        has_hand=hp is not None,
                        pinch_metric=pinch_dbg,
                        target_rect=ui["insert_btn"],
                        canvas_x=cvx,
                        canvas_y=cvy,
                        now=now_g,
                        state=gesture_ui_state,
                        block_remaining_sec=lock_left,
                    )
            cv2.imshow(WINDOW_NAME, canvas)
        else:
            if cap is None or not cap.isOpened():
                threat_tts_spoken_this_streak = False
                weapon_raw_since = None
                ui["mode"] = "welcome"
                continue
            ok, frame = cap.read()
            if not ok:
                if cap is not None:
                    cap.release()
                    cap = None
                threat_tts_spoken_this_streak = False
                weapon_raw_since = None
                ui["mode"] = "welcome"
                continue

            n_person, person_result = count_persons(person_model, frame, args.person_conf)
            fh, fw = frame.shape[0], frame.shape[1]
            cust_idx = select_customer_index(person_result, fw, fh) if n_person else None
            display = draw_person_annotated(frame, person_result, cust_idx)

            status = f"People: {n_person}"
            if n_person > 1 and cust_idx is not None:
                status += f" | 1 customer, {n_person - 1} other"
            elif n_person == 1:
                status += " | customer"
            raw_threat_hits: list[str] = []
            w_result = None
            if n_person > 1:
                w_result = run_weapon_model(weapon_model, frame, args.weapon_conf)
                if w_result.boxes is not None and len(w_result.boxes) > 0:
                    for box in w_result.boxes:
                        cid = int(box.cls[0])
                        raw_threat_hits.append(weapon_names.get(cid, str(cid)))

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

            if n_person > 1:
                status += " | scanning threats"
                if raw_weapon_visible and not threat_confirmed and weapon_raw_since is not None:
                    status += f" | threat hold {now_det - weapon_raw_since:.1f}s/{args.weapon_dwell:.1f}s"
            if threat_hits:
                status += " | ALERT: " + ", ".join(sorted(set(threat_hits)))
                if (
                    not threat_tts_spoken_this_streak
                    and not threat_tts_playing_state["playing"]
                ):
                    pronounce_threat_alert(threat_tts_playing_state)
                    threat_tts_spoken_this_streak = True
            else:
                if not threat_tts_playing_state["playing"]:
                    threat_tts_spoken_this_streak = False

            fps_frames += 1
            if fps_frames >= 30:
                fps_display = fps_frames / (time.perf_counter() - fps_t0)
                fps_t0 = time.perf_counter()
                fps_frames = 0

            bar_color = (0, 0, 220) if threat_hits else (40, 40, 40)
            cv2.rectangle(display, (0, 0), (display.shape[1], 36), bar_color, -1)
            cv2.putText(
                display,
                f"{status}  |  ~{fps_display:.0f} FPS",
                (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            fh, fw = display.shape[0], display.shape[1]
            max_vw = int(sw * 0.42)
            max_vh = int(sh * 0.42)
            scale = min(max_vw / fw, max_vh / fh, 1.0)
            vw, vh = max(1, int(fw * scale)), max(1, int(fh * scale))
            video_small = cv2.resize(display, (vw, vh), interpolation=cv2.INTER_AREA)

            canvas = np.full((sh, sw, 3), ATM_CHASSIS_BGR, dtype=np.uint8)
            vx1 = sw - vw - margin
            vy1 = margin
            cv2.rectangle(
                canvas,
                (vx1 - 7, vy1 - 7),
                (vx1 + vw + 7, vy1 + vh + 7),
                ATM_LCD_BEZEL_BGR,
                -1,
            )
            cv2.rectangle(
                canvas,
                (vx1 - 3, vy1 - 3),
                (vx1 + vw + 3, vy1 + vh + 3),
                ATM_LCD_FILL_BGR,
                2,
            )
            canvas[vy1 : vy1 + vh, vx1 : vx1 + vw] = video_small
            cv2.rectangle(
                canvas,
                (vx1 - 2, vy1 - 2),
                (vx1 + vw + 2, vy1 + vh + 2),
                ATM_LCD_BEZEL_BGR,
                2,
            )

            bal_font = cv2.FONT_HERSHEY_SIMPLEX
            # Hide balance if anyone besides the lone customer is in frame
            mask_balance = n_person > 1
            if mask_balance:
                bal_string = BALANCE_LINE_PREFIX + ("*" * len(BALANCE_AMOUNT_TEXT))
            else:
                bal_string = DISPLAY_BALANCE_LINE
            # Keep balance entirely to the left of the video (never overlaps detection)
            video_gap = max(margin, 20)
            panel_right = max(margin + 100, vx1 - video_gap)
            max_box_w = panel_right - margin
            bal_pad = max(16, min(26, max_box_w // 14))
            max_text_w = max(80, max_box_w - 2 * bal_pad)
            bal_scale = min(2.8, max(0.85, max_text_w / 420))
            bal_th = max(2, min(4, max_text_w // 220))
            for _ in range(28):
                (bal_tw, bal_th_px), bal_bl = cv2.getTextSize(bal_string, bal_font, bal_scale, bal_th)
                if bal_tw <= max_text_w:
                    break
                bal_scale *= 0.88
            (bal_tw, bal_th_px), bal_bl = cv2.getTextSize(bal_string, bal_font, bal_scale, bal_th)
            box_w = bal_tw + 2 * bal_pad
            box_h = bal_th_px + bal_bl + 2 * bal_pad
            # Centered in the left band; vertically “middle” of screen
            cx = (margin + panel_right) // 2
            cy = int(sh * 0.44)
            bal_x1 = max(margin, min(cx - box_w // 2, panel_right - box_w))
            bal_y1 = max(margin, cy - box_h // 2)
            bal_x2 = bal_x1 + box_w
            bal_y2 = bal_y1 + box_h
            if mask_balance:
                fill_col = (218, 214, 208)
                border_col = (88, 90, 100)
                text_col = (58, 56, 52)
            else:
                fill_col = ATM_LCD_FILL_BGR
                border_col = (72, 130, 78)
                text_col = ATM_TITLE_TEXT_BGR
            cv2.rectangle(canvas, (bal_x1, bal_y1), (bal_x2, bal_y2), fill_col, -1)
            border_t = max(2, bal_th // 2)
            cv2.rectangle(canvas, (bal_x1, bal_y1), (bal_x2, bal_y2), border_col, border_t)
            text_x = bal_x1 + (box_w - bal_tw) // 2
            text_y = bal_y1 + bal_pad + bal_th_px
            cv2.putText(
                canvas,
                bal_string,
                (text_x, text_y),
                bal_font,
                bal_scale,
                text_col,
                bal_th,
                cv2.LINE_AA,
            )

            # Lower-left: avoids same hotspot as welcome "Insert your card" (lower-right)
            cx1, cy1 = margin, sh - margin - btn_h
            cx2, cy2 = margin + btn_w, sh - margin
            ui["cancel_btn"] = (cx1, cy1, cx2, cy2)
            draw_text_button(
                canvas,
                ui["cancel_btn"],
                "Cancel",
                bg=ATM_BTN_CANCEL_BGR,
                fg=(255, 255, 255),
                edge=ATM_BTN_INSERT_EDGE,
            )

            if gestures_enabled and hands_detector is not None:
                ch, cw = frame.shape[:2]
                hp = hands_detector.fingertip_pinch(frame)
                now_g = time.perf_counter()
                pinch_dbg: Optional[float] = None
                cvx, cvy = 0, 0
                if hp is None:
                    gesture_on_hand_lost(gesture_ui_state)
                else:
                    ix, iy, pinch_dbg = hp
                    cvx, cvy = map_camera_point_to_canvas(
                        float(ix), float(iy), cw, ch, sw, sh, mirror_x=gesture_mirror_x
                    )
                    draw_gesture_cursor(canvas, cvx, cvy)
                    locked = gesture_block_until is not None and now_g < gesture_block_until
                    if locked:
                        gesture_clear_click_timers(gesture_ui_state)
                    elif gesture_ui_click_tick(
                        now=now_g,
                        canvas_x=cvx,
                        canvas_y=cvy,
                        pinch_metric=pinch_dbg,
                        target_rect=ui["cancel_btn"],
                        state=gesture_ui_state,
                    ):
                        ui["pending_cancel"] = True
                if args.gesture_debug:
                    lock_left = (
                        (gesture_block_until - now_g)
                        if gesture_block_until is not None and now_g < gesture_block_until
                        else None
                    )
                    draw_gesture_debug_hud(
                        canvas,
                        has_hand=hp is not None,
                        pinch_metric=pinch_dbg,
                        target_rect=ui["cancel_btn"],
                        canvas_x=cvx,
                        canvas_y=cvy,
                        now=now_g,
                        state=gesture_ui_state,
                        block_remaining_sec=lock_left,
                    )

            threat_alarm["active"] = bool(threat_hits)
            if threat_hits:
                apply_weapon_threat_flash(canvas)

            cv2.imshow(WINDOW_NAME, canvas)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break

    threat_alarm["shutdown"] = True

    if hands_detector is not None:
        hands_detector.close()

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())