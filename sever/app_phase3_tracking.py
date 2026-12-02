import os
import json
import time
import ssl
import secrets
import threading
from datetime import datetime
from collections import deque

import firebase_admin
from firebase_admin import credentials, db

import paho.mqtt.client as mqtt
import requests
import cv2
import numpy as np
from ultralytics import YOLO

from flask import (
    Flask, render_template, jsonify, redirect, url_for,
    Response, flash, request,
)
from flask_login import (
    LoginManager,
    UserMixin,
    login_user,
    login_required,
    logout_user,
    current_user,
)
from flask_wtf import CSRFProtect
from werkzeug.security import generate_password_hash, check_password_hash

try:
    from flask_limiter import Limiter
    from flask_limiter.util import get_remote_address
    LIMITER_AVAILABLE = True
except ImportError:
    LIMITER_AVAILABLE = False


# =========================================================
# LOAD .ENV ĐƠN GIẢN
# =========================================================
# Luôn tìm .env cùng thư mục với app.py, không phụ thuộc thư mục đang mở
# trong Terminal/VS Code. Với project local này, giá trị trong .env được
# ưu tiên để tránh Windows/VS Code giữ biến môi trường cũ.

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_FILE = os.path.join(BASE_DIR, ".env")

def load_env_file(path=ENV_FILE, override=True):
    if not os.path.exists(path):
        print(f"[WARN] Không tìm thấy file .env tại: {path}")
        return

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line or line.startswith("#") or "=" not in line:
                continue

            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")

            if override or key not in os.environ:
                os.environ[key] = value


load_env_file()


# =========================================================
# CONFIG
# =========================================================

HOST = "0.0.0.0"
WEB_PORT = int(os.getenv("PORT", "5000"))

IS_PRODUCTION = os.getenv("FLASK_ENV", "development") == "production"

# --- SECRET_KEY -------------------------------------------------
# Bắt buộc set SECRET_KEY thật trong .env ở production.
# Nếu thiếu, ở dev sẽ tự sinh key tạm (mất session mỗi lần restart)
# nhưng ở production sẽ raise lỗi để tránh chạy nhầm với key yếu.
SECRET_KEY = os.getenv("SECRET_KEY", "").strip()
if not SECRET_KEY:
    if IS_PRODUCTION:
        raise RuntimeError(
            "SECRET_KEY chưa được set trong .env. "
            "Không được chạy production với secret key rỗng/mặc định."
        )
    SECRET_KEY = secrets.token_hex(32)
    print("[WARN] SECRET_KEY chưa set trong .env — dùng key tạm cho dev, "
          "session sẽ mất khi restart app.")

# --- Mật khẩu (đã hash) ------------------------------------------
# Không lưu password dạng plaintext trong code/.env nữa.
# Set ADMIN_PASSWORD_HASH / USER_PASSWORD_HASH trong .env bằng cách chạy:
#   python -c "from werkzeug.security import generate_password_hash as g; print(g('yourpassword'))"
ADMIN_PASSWORD_HASH = os.getenv("ADMIN_PASSWORD_HASH", "").strip()
USER_PASSWORD_HASH = os.getenv("USER_PASSWORD_HASH", "").strip()

if not ADMIN_PASSWORD_HASH:
    if IS_PRODUCTION:
        raise RuntimeError("ADMIN_PASSWORD_HASH chưa được set trong .env.")
    # Dev fallback: admin/admin123 — CHỈ dùng để test local
    ADMIN_PASSWORD_HASH = generate_password_hash("admin123")
    print("[WARN] ADMIN_PASSWORD_HASH chưa set — dev fallback: admin / admin123")

if not USER_PASSWORD_HASH:
    if IS_PRODUCTION:
        raise RuntimeError("USER_PASSWORD_HASH chưa được set trong .env.")
    USER_PASSWORD_HASH = generate_password_hash("user123")
    print("[WARN] USER_PASSWORD_HASH chưa set — dev fallback: user / user123")

# Hash giả để vẫn chạy check_password_hash khi username không tồn tại.
# Không dùng cho tài khoản thật.
DUMMY_PASSWORD_HASH = generate_password_hash(secrets.token_urlsafe(32))

# =========================================================
# FIREBASE
# =========================================================

FIREBASE_DATABASE_URL = os.getenv(
    "FIREBASE_DATABASE_URL",
    "https://myiot-84981-default-rtdb.firebaseio.com/",
)

# .env của bạn đang để FIREBASE_KEY_PATH=firebase_key.json.
# Nếu là đường dẫn tương đối, luôn nối với BASE_DIR (thư mục chứa app_phase1.py)
# để không phụ thuộc thư mục đang mở trong Terminal/VS Code.
firebase_path_env = os.getenv(
    "FIREBASE_KEY_PATH",
    "firebase_key.json",
).strip()

if not os.path.isabs(firebase_path_env):
    FIREBASE_KEY_PATH = os.path.join(BASE_DIR, firebase_path_env)
else:
    FIREBASE_KEY_PATH = firebase_path_env

FIREBASE_CREDENTIAL_JSON = os.getenv(
    "FIREBASE_CREDENTIAL_JSON",
    "",
).strip()

# MQTT
MQTT_HOST = os.getenv("MQTT_HOST", "").strip()
MQTT_PORT = int(os.getenv("MQTT_PORT", "8883"))
MQTT_USERNAME = os.getenv("MQTT_USERNAME", "").strip()
MQTT_PASSWORD = os.getenv("MQTT_PASSWORD", "").strip()
MQTT_TLS = os.getenv("MQTT_TLS", "true").lower() == "true"

TOPIC_SENSOR = os.getenv("TOPIC_SENSOR", "smartroom/sensor")
TOPIC_ALARM_SET = os.getenv("TOPIC_ALARM_SET", "smartroom/alarm/set")
TOPIC_STATUS = os.getenv("TOPIC_STATUS", "smartroom/status")

# Legacy threshold remains for older code; Phase 3 uses FIRE_GAS_THRESHOLD.
GAS_THRESHOLD = int(os.getenv("GAS_THRESHOLD", "1000"))
# MQ-135 RAW ADC requires calibration: 0 disables gas confirmation by default.
# NEVER treat MQ-135 as a certified smoke/fire alarm sensor.
FIRE_GAS_THRESHOLD = int(os.getenv("FIRE_GAS_THRESHOLD", "0"))
INTRUSION_ENABLED = os.getenv("INTRUSION_ENABLED", "false").lower() == "true"
# Keep hardware siren OFF for development/demo unless explicitly enabled.
AUTO_ALARM_ENABLED = os.getenv("AUTO_ALARM_ENABLED", "false").lower() == "true"

# Cửa sổ thời gian cho Dual-Verification. Hai nguồn cảm biến/AI được xem là
# cùng một sự kiện nếu timestamp cách nhau không quá giá trị này.
FUSION_WINDOW_SECONDS = float(os.getenv("FUSION_WINDOW_SECONDS", "3.0"))

# Nếu quá lâu không nhận được dữ liệu cảm biến -> coi như thiết bị OFFLINE
OFFLINE_TIMEOUT_SECONDS = int(os.getenv("OFFLINE_TIMEOUT_SECONDS", "30"))

# Camera source: webcam, esp32 MJPEG, or local video file.
# Leave CAMERA_STREAM_URL in .env so switching back needs no rewiring/code edits.
CAMERA_SOURCE = os.getenv("CAMERA_SOURCE", "esp32").strip().lower()
CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", "0"))
VIDEO_FILE = os.getenv("VIDEO_FILE", "smoke_test.mp4").strip()
VIDEO_LOOP = os.getenv("VIDEO_LOOP", "true").strip().lower() == "true"
CAMERA_STREAM_URL = os.getenv("CAMERA_STREAM_URL", "").strip()
if CAMERA_SOURCE not in ("webcam", "esp32", "video"):
    raise ValueError("CAMERA_SOURCE must be webcam, esp32 or video")

# YOLOv8 Person Detection
PERSON_ENABLED = os.getenv("PERSON_ENABLED", "true").strip().lower() == "true"
YOLO_MODEL_PATH = os.getenv("YOLO_MODEL_PATH", "yolov8n.pt").strip()
YOLO_CONFIDENCE = float(os.getenv("YOLO_CONFIDENCE", "0.50"))
YOLO_IMG_SIZE = int(os.getenv("YOLO_IMG_SIZE", "640"))
AI_FRAME_SKIP = max(1, int(os.getenv("AI_FRAME_SKIP", "1")))
AI_RECONNECT_SECONDS = float(os.getenv("AI_RECONNECT_SECONDS", "3.0"))
AI_STALE_SECONDS = float(os.getenv("AI_STALE_SECONDS", "6.0"))

# Independent camera-only security demo. Does not drive MQTT alarm hardware.
SMART_SECURITY_ENABLED = os.getenv("SMART_SECURITY_ENABLED", "true").lower() == "true"
TRACKER_CONFIG = os.getenv("TRACKER_CONFIG", "bytetrack.yaml").strip()
SECURITY_DWELL_SECONDS = max(0.5, float(os.getenv("SECURITY_DWELL_SECONDS", "3.0")))
TRACK_LOST_RESET_SECONDS = max(0.1, float(os.getenv("TRACK_LOST_RESET_SECONDS", "1.5")))
# Minimum fraction of a person bounding-box area overlapping the security ROI.
# Useful for a webcam where feet are outside the camera frame.
SECURITY_ZONE_MIN_OVERLAP = min(1.0, max(0.05, float(os.getenv("SECURITY_ZONE_MIN_OVERLAP", "0.25"))))
SECURITY_ZONE_PATH = os.path.join(BASE_DIR, "security_zone.json")

# Fire/smoke model MUST be trained specifically for these classes. COCO yolov8n.pt
# is NOT a fire/smoke detector. Blank path disables fire inference safely.
FIRE_MODEL_PATH = os.getenv("FIRE_MODEL_PATH", "").strip()
FIRE_CONFIDENCE = float(os.getenv("FIRE_CONFIDENCE", "0.55"))
FIRE_IMG_SIZE = int(os.getenv("FIRE_IMG_SIZE", "512"))
FIRE_INFERENCE_EVERY = max(1, int(os.getenv("FIRE_INFERENCE_EVERY", "2")))
# Independent thresholds; inference uses the lower threshold, then filters each class.
SMOKE_CONFIDENCE = float(os.getenv("SMOKE_CONFIDENCE", "0.30"))
FIRE_VOTE_WINDOW = max(1, int(os.getenv("FIRE_VOTE_WINDOW", "5")))
FIRE_VOTE_MIN = max(1, int(os.getenv("FIRE_VOTE_MIN", "3")))
if FIRE_VOTE_MIN > FIRE_VOTE_WINDOW:
    raise ValueError("FIRE_VOTE_MIN must be <= FIRE_VOTE_WINDOW")
# FIRE_CONFIRM_FRAMES is deprecated; voting above is now used.
FIRE_CONFIRM_FRAMES = max(1, int(os.getenv("FIRE_CONFIRM_FRAMES", "2")))
# Optional integer IDs for models with non-standard class names, e.g. "0" / "1".
FIRE_CLASS_FIRE_IDS = os.getenv("FIRE_CLASS_FIRE_IDS", "").strip()
FIRE_CLASS_SMOKE_IDS = os.getenv("FIRE_CLASS_SMOKE_IDS", "").strip()


# =========================================================
# FLASK
# =========================================================

app = Flask(__name__)
app.secret_key = SECRET_KEY

# Cookie session. Không buộc SESSION_COOKIE_SECURE theo FLASK_ENV vì bạn có thể
# chạy cấu hình production trên localhost HTTP. Khi deploy thật bằng HTTPS, đặt
# SESSION_COOKIE_SECURE=true trong biến môi trường/.env của server.
SESSION_COOKIE_SECURE = os.getenv("SESSION_COOKIE_SECURE", "false").lower() == "true"

app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=SESSION_COOKIE_SECURE,
)

if IS_PRODUCTION and not SESSION_COOKIE_SECURE:
    print("[WARN] Production nhưng SESSION_COOKIE_SECURE=false. "
          "Local HTTP thì bình thường; deploy HTTPS nên đặt true.")

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "login"

# CSRF protection cho toàn bộ form/POST route
csrf = CSRFProtect(app)

# Rate limit chống brute-force (nếu có cài flask-limiter)
if LIMITER_AVAILABLE:
    limiter = Limiter(get_remote_address, app=app, default_limits=[])
else:
    limiter = None
    print("[WARN] flask-limiter chưa cài (pip install flask-limiter). "
          "Route /login sẽ không có rate limit.")


# =========================================================
# GLOBAL STATE - AIoT PHASE 1
# =========================================================

mqtt_client = None
firebase_enabled = False

# Một lock duy nhất bảo vệ toàn bộ state dùng chung giữa MQTT thread,
# watchdog, AI worker (sẽ thêm ở Phase 2) và Flask request threads.
data_lock = threading.Lock()

# Frame đã được YOLO vẽ bounding box. Tách lock riêng để việc encode/stream
# hình không chặn MQTT/Sensor Fusion.
frame_lock = threading.Lock()
latest_ai_jpeg = None
yolo_model = None
fire_model = None

# Dữ liệu Edge Node. Hiện ESP32/PIR cũ vẫn dùng được; khi LD2410 về chỉ cần
# gửi thêm các field presence/moving_target/stationary_target/... mà không phải
# đổi kiến trúc server.
sensor_state = {
    "temperature": 0.0,
    "humidity": 0.0,
    "gas": 0,
    "gas_raw": 0,
    "presence": False,
    "moving_target": False,
    "stationary_target": False,
    "moving_distance_cm": 0,
    "stationary_distance_cm": 0,
    "moving_energy": 0,
    "stationary_energy": 0,
    "radar_connected": False,
    "last_update": None,
    "last_update_ts": 0.0,
}

# Kết quả AI. Phase 1 chỉ chuẩn bị state; Phase 2 sẽ cho YOLO worker cập nhật.
ai_state = {
    "person_detected": False,
    "person_confidence": 0.0,
    "fire_detected": False,
    "fire_confidence": 0.0,
    "smoke_detected": False,
    "smoke_confidence": 0.0,
    "fire_last_update_ts": 0.0,
    "fps": 0.0,
    "inference_ms": 0.0,
    "last_update": None,
    "last_update_ts": 0.0,
}

# Kết quả Sensor Fusion. Không bật còi chỉ vì một nguồn đơn lẻ.
fusion_state = {
    "intrusion_state": "NORMAL",   # NORMAL | SUSPECTED | CONFIRMED
    "fire_state": "NORMAL",        # NORMAL | SUSPECTED | CONFIRMED
    "intrusion_confirmed": False,
    "fire_confirmed": False,
    "overall_state": "NORMAL",     # NORMAL | SUSPECTED | CONFIRMED | OFFLINE
    "last_evaluation": None,
}

system_state = {
    "manual_off": False,
    "mqtt_connected": False,
    "mqtt_error": "MQTT chưa kết nối",
    "firebase_enabled": False,
    "camera_connected": False,
    "ai_enabled": False,
    "ai_error": "YOLO chưa khởi động",
    "fire_model_enabled": False,
    "fire_model_error": "FIRE_MODEL_PATH chưa cấu hình",
    "intrusion_enabled": INTRUSION_ENABLED,
    "auto_alarm_enabled": AUTO_ALARM_ENABLED,
    "fire_gas_threshold": FIRE_GAS_THRESHOLD,
}



# Phase 3+ camera security is separate from existing radar+AI Sensor Fusion.
# Unarmed after each server start, saved ROI is reused; no hardware siren is triggered.
security_state = {
    "enabled": SMART_SECURITY_ENABLED,
    "armed": False,
    "zone": None,
    "status": "DISARMED" if SMART_SECURITY_ENABLED else "DISABLED",
    # Internal track IDs are used only for dwell timing, not human identity.
    "tracked_ids": [],
    "inside_ids": [],
    "people_count": 0,         # YOLO persons in the CURRENT processed frame
    "tracked_count": 0,        # persons currently assigned a ByteTrack ID
    "inside_count": 0,         # tracked persons with enough bbox overlap with ROI
    "dwell_seconds": 0.0,
    "dwell_threshold": SECURITY_DWELL_SECONDS,
    "zone_min_overlap": SECURITY_ZONE_MIN_OVERLAP,
    "last_update_ts": 0.0,
}
# Active ID -> (first seen in ROI, most recent seen in ROI); guarded by data_lock.
security_entries = {}


def validate_security_zone(zone):
    """Normalized x1,y1,x2,y2 rectangle (minimum width and height = 5%)."""
    if not isinstance(zone, (list, tuple)) or len(zone) != 4:
        raise ValueError("Zone must be an array of 4 numbers")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in zone):
        raise ValueError("Zone coordinates must be numbers")
    import math
    vals = [float(v) for v in zone]
    x1, y1, x2, y2 = vals
    if not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in vals):
        raise ValueError("Zone coordinates must be between 0 and 1")
    if x2-x1 < 0.05 or y2-y1 < 0.05:
        raise ValueError("Zone size is too small")
    return [round(v, 5) for v in vals]


def load_saved_security_zone():
    if not os.path.isfile(SECURITY_ZONE_PATH):
        return
    try:
        with open(SECURITY_ZONE_PATH, "r", encoding="utf-8") as file:
            zone = validate_security_zone(json.load(file).get("zone"))
        with data_lock:
            security_state["zone"] = zone
        print("[SECURITY] Saved ROI loaded")
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        print(f"[SECURITY] Ignoring invalid ROI file: {exc}")


def save_security_zone(zone):
    """Persist only normalized ROI, never credentials or armed state."""
    temp = SECURITY_ZONE_PATH + ".tmp"
    try:
        with open(temp, "w", encoding="utf-8") as file:
            json.dump({"zone": zone}, file)
        os.replace(temp, SECURITY_ZONE_PATH)
    finally:
        if os.path.exists(temp):
            os.remove(temp)


def reset_security_tracking(offline=False):
    with data_lock:
        security_entries.clear()
        security_state.update({
            "tracked_ids": [], "inside_ids": [],
            "people_count": 0, "tracked_count": 0, "inside_count": 0,
            "dwell_seconds": 0.0,
            "last_update_ts": 0.0 if offline else security_state["last_update_ts"],
            "status": ("OFFLINE" if offline and security_state["armed"]
                       else "DISARMED" if not security_state["armed"]
                       else "NO_ZONE" if security_state["zone"] is None
                       else "CLEAR"),
        })


def security_zone_overlap_ratio(box, zone, frame_shape):
    """Return intersection area / person bounding-box area (range 0..1).

    Both the model bbox and drawn ROI are expressed in ORIGINAL camera-frame
    coordinates (ROI is stored normalized to 0..1). This method works even if
    the person's feet are clipped below the webcam image; unlike foot-point
    inclusion it uses all of the visible person box.
    """
    if zone is None or box is None or len(box) != 4:
        return 0.0
    height, width = frame_shape[:2]
    if width <= 0 or height <= 0:
        return 0.0
    bx1, by1, bx2, by2 = (float(v) for v in box)
    if bx2 <= bx1 or by2 <= by1:
        return 0.0
    zx1, zy1, zx2, zy2 = (
        float(zone[0]) * width, float(zone[1]) * height,
        float(zone[2]) * width, float(zone[3]) * height,
    )
    inter_w = max(0.0, min(bx2, zx2) - max(bx1, zx1))
    inter_h = max(0.0, min(by2, zy2) - max(by1, zy1))
    return max(0.0, min(1.0, inter_w * inter_h / ((bx2 - bx1) * (by2 - by1))))


def security_person_inside(box, zone, frame_shape):
    """Single geometry rule shared by intrusion state and bbox overlay."""
    return zone is not None and security_zone_overlap_ratio(box, zone, frame_shape) >= SECURITY_ZONE_MIN_OVERLAP


def update_security_tracking(tracks, frame_shape, now=None, detected_count=None):
    """Camera ROI demo; uses bounding-box overlap, not facial identity.

    tracks: list of {id:int, box:[x1,y1,x2,y2]}. The optional detected_count
    includes YOLO persons without a stable tracking ID. Neither count is a
    cumulative unique-person count. Missing track IDs never trigger an alert.
    Time calculations use monotonic time.
    """
    current = time.monotonic() if now is None else now
    with data_lock:
        security_state["last_update_ts"] = time.time()
        zone = security_state["zone"]
        armed = security_state["armed"]
        ids = set()
        inside = set()
        for item in tracks:
            track_id = item.get("id")
            if track_id is None:
                continue
            track_id = int(track_id)
            ids.add(track_id)
            box = item["box"]
            if security_person_inside(box, zone, frame_shape):
                inside.add(track_id)
                if track_id in security_entries and current - security_entries[track_id][1] <= TRACK_LOST_RESET_SECONDS:
                    security_entries[track_id] = (security_entries[track_id][0], current)
                else:
                    security_entries[track_id] = (current, current)
        for track_id, (_, last_seen) in list(security_entries.items()):
            # A person visibly outside the ROI loses their dwell immediately.
            # Brief missed detections retain dwell only for TRACK_LOST_RESET_SECONDS.
            if (track_id in ids and track_id not in inside) or current - last_seen > TRACK_LOST_RESET_SECONDS:
                del security_entries[track_id]
        # When disarmed/no-zone, tracking is shown but dwell is not accumulated.
        if not armed or zone is None:
            security_entries.clear()
        dwell = max((current-security_entries[i][0] for i in inside if i in security_entries), default=0.0)
        if not SMART_SECURITY_ENABLED:
            status = "DISABLED"
        elif not armed:
            status = "DISARMED"
        elif zone is None:
            status = "NO_ZONE"
        elif dwell >= SECURITY_DWELL_SECONDS:
            status = "INTRUSION_ALERT"
        elif inside:
            status = "OBSERVING"
        else:
            status = "CLEAR"
        security_state.update({
            "status": status, "tracked_ids": sorted(ids), "inside_ids": sorted(inside),
            "people_count": max(len(ids), int(detected_count)) if detected_count is not None else len(ids),
            "tracked_count": len(ids), "inside_count": len(inside),
            "dwell_seconds": round(max(0.0, dwell), 2),
        })
        return dict(security_state)


def draw_security_overlay(frame, security):
    """Draw ROI onto the actual camera frame so browser aspect-ratio stays correct."""
    h, w = frame.shape[:2]
    zone = security.get("zone")
    if zone:
        x1, y1, x2, y2 = (int(zone[0]*w), int(zone[1]*h), int(zone[2]*w), int(zone[3]*h))
        alarm = security.get("status") == "INTRUSION_ALERT"
        color = (30, 35, 245) if alarm else (235, 190, 25)
        cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
        cv2.putText(frame, "SECURITY ZONE", (x1+4, max(18,y1+20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    status = security.get("status", "DISARMED")
    color = (30,35,245) if status == "INTRUSION_ALERT" else (40,215,215)
    label = f"SECURITY: {status.replace('_', ' ')} | IN ZONE: {security.get('inside_count', 0)}"
    cv2.putText(frame, label, (20, max(145,h-20)), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, color, 2, cv2.LINE_AA)
    return frame


load_saved_security_zone()

def calculate_risk_score(gas, presence):
    """Điểm cũ để dashboard hiện tại vẫn chạy; KHÔNG dùng để xác nhận alarm."""
    gas_score = min(70, int(gas / 20))
    presence_score = 30 if presence else 0
    return min(100, gas_score + presence_score)


def get_sensor_data_snapshot():
    """Snapshot vừa tương thích dashboard cũ vừa cung cấp schema AIoT mới."""
    with data_lock:
        sensor = dict(sensor_state)
        ai = dict(ai_state)
        fusion = dict(fusion_state)
        system = dict(system_state)
        # The browser sees only aggregates; ByteTrack IDs remain server-side.
        security = {key: value for key, value in security_state.items()
                    if key not in ("tracked_ids", "inside_ids")}

    # Các key top-level này giữ nguyên để dashboard.html hiện tại không bị vỡ.
    # Compatibility for older dashboards; detailed levels remain in fusion.
    legacy_status = {
        "NORMAL": "NORMAL",
        "WARNING": "WARNING",
        "SUSPECTED": "WARNING",
        "ALERT": "DANGER",
        "CONFIRMED": "DANGER",
        "OFFLINE": "OFFLINE",
    }.get(fusion["overall_state"], "OFFLINE")

    return {
        "temp": sensor["temperature"],
        "humidity": sensor["humidity"],
        "gas": sensor["gas"],
        "motion": 1 if sensor["presence"] else 0,
        "risk_score": calculate_risk_score(sensor["gas"], sensor["presence"]),
        "fire_detected": ai["fire_detected"],
        "smoke_detected": ai["smoke_detected"],
        "fire_state": fusion["fire_state"],
        "status": legacy_status,
        "manual_off": system["manual_off"],
        "last_update": sensor["last_update"],
        "last_update_ts": sensor["last_update_ts"],
        "mqtt_connected": system["mqtt_connected"],
        "mqtt_error": system["mqtt_error"],
        "firebase_enabled": system["firebase_enabled"],
        "sensor": sensor,
        "ai": ai,
        "fusion": fusion,
        "system": system,
        "security": security,
    }

# =========================================================
# FIREBASE
# =========================================================

def init_firebase():
    global firebase_enabled

    try:
        if firebase_admin._apps:
            firebase_enabled = True
            with data_lock:
                system_state["firebase_enabled"] = True
            return

        if FIREBASE_CREDENTIAL_JSON:
            cred_dict = json.loads(FIREBASE_CREDENTIAL_JSON)
            cred = credentials.Certificate(cred_dict)
        else:
            if not os.path.exists(FIREBASE_KEY_PATH):
                raise FileNotFoundError(
                    f"Không tìm thấy firebase_key.json tại: {FIREBASE_KEY_PATH}"
                )
            cred = credentials.Certificate(FIREBASE_KEY_PATH)

        firebase_admin.initialize_app(
            cred,
            {"databaseURL": FIREBASE_DATABASE_URL},
        )

        firebase_enabled = True
        with data_lock:
            system_state["firebase_enabled"] = True
        print("Firebase OK")

    except Exception as e:
        firebase_enabled = False
        with data_lock:
            system_state["firebase_enabled"] = False
        print("Firebase disabled:", e)


def save_latest_to_firebase():
    """Lưu snapshot mới; event/evidence riêng sẽ thêm ở Phase Telegram/Event."""
    if not firebase_enabled:
        return

    try:
        snap = get_sensor_data_snapshot()
        db.reference("sensor_data/latest").set(
            {
                "temperature": snap["sensor"]["temperature"],
                "humidity": snap["sensor"]["humidity"],
                "air_quality": snap["sensor"]["gas"],
                "presence": snap["sensor"]["presence"],
                "moving_target": snap["sensor"]["moving_target"],
                "stationary_target": snap["sensor"]["stationary_target"],
                "person_detected": snap["ai"]["person_detected"],
                "fire_detected": snap["ai"]["fire_detected"],
                "fire_confidence": snap["ai"]["fire_confidence"],
                "smoke_detected": snap["ai"]["smoke_detected"],
                "smoke_confidence": snap["ai"]["smoke_confidence"],
                "fire_model_enabled": snap["system"]["fire_model_enabled"],
                "intrusion_state": snap["fusion"]["intrusion_state"],
                "fire_state": snap["fusion"]["fire_state"],
                "status": snap["status"],
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
        )
    except Exception as e:
        print("Firebase save error:", e)

# =========================================================
# SENSOR + AI + SENSOR FUSION LOGIC
# =========================================================

def publish_alarm(value):
    """Publish lệnh còi xuống ESP32 qua MQTT."""
    global mqtt_client

    if mqtt_client is None:
        print("MQTT publish skipped: client is None")
        return False

    with data_lock:
        mqtt_connected = system_state["mqtt_connected"]

    if not mqtt_connected:
        print("MQTT publish skipped: not connected")
        return False

    payload = {
        "alarm": value,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    try:
        result = mqtt_client.publish(TOPIC_ALARM_SET, json.dumps(payload), qos=1)
        return result.rc == mqtt.MQTT_ERR_SUCCESS
    except Exception as e:
        print("MQTT publish error:", e)
        return False


def evaluate_fusion():
    """Multi-level prototype warning: independent early warning, fusion raises evidence.

    ALERT: stable visual fire (no MQ-135 prerequisite).
    WARNING: stable visual smoke OR calibrated gas threshold.
    CONFIRMED: independent visual and gas evidence in same time window.
    Missing sensors must never conceal a visual warning.
    No certified fire alarm function is provided by this prototype.
    """
    now_ts = time.time()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with data_lock:
        sensor_ts = sensor_state["last_update_ts"]
        ai_ts = ai_state["last_update_ts"]
        fire_ai_ts = ai_state["fire_last_update_ts"]
        camera_ready = bool(system_state["camera_connected"])
        fire_model_ready = bool(system_state["fire_model_enabled"])

        sensor_fresh = sensor_ts > 0 and 0 <= now_ts - sensor_ts <= OFFLINE_TIMEOUT_SECONDS
        ai_fresh = camera_ready and ai_ts > 0 and 0 <= now_ts - ai_ts <= AI_STALE_SECONDS
        fire_ai_fresh = (
            camera_ready and fire_model_ready and fire_ai_ts > 0
            and 0 <= now_ts - fire_ai_ts <= AI_STALE_SECONDS
        )
        presence = sensor_fresh and bool(sensor_state["presence"])
        gas_high = (
            sensor_fresh and FIRE_GAS_THRESHOLD > 0
            and int(sensor_state["gas"]) >= FIRE_GAS_THRESHOLD
        )
        person = ai_fresh and PERSON_ENABLED and bool(ai_state["person_detected"])
        visual_fire = fire_ai_fresh and bool(ai_state["fire_detected"])
        visual_smoke = fire_ai_fresh and bool(ai_state["smoke_detected"])
        same_event_window = (sensor_fresh and fire_ai_fresh and
                             abs(sensor_ts - fire_ai_ts) <= FUSION_WINDOW_SECONDS)

        intrusion_confirmed = (
            INTRUSION_ENABLED and presence and person
            and abs(sensor_ts - ai_ts) <= FUSION_WINDOW_SECONDS
        )
        fire_confirmed = bool(gas_high and (visual_fire or visual_smoke) and same_event_window)

        if not INTRUSION_ENABLED:
            intrusion_state = "DISABLED"
        elif intrusion_confirmed:
            intrusion_state = "CONFIRMED"
        elif presence or person:
            intrusion_state = "SUSPECTED"
        else:
            intrusion_state = "NORMAL"

        if fire_confirmed:
            fire_state = "CONFIRMED"
        elif visual_fire:
            fire_state = "ALERT"
        elif visual_smoke or gas_high:
            fire_state = "WARNING"
        elif not fire_ai_fresh or not sensor_fresh:
            fire_state = "UNAVAILABLE"
        else:
            fire_state = "NORMAL"

        # Overall severity must not pretend independent sources have confirmed fire.
        # In particular, visual fire without MQ-135 remains ALERT, not CONFIRMED.
        if fire_state == "CONFIRMED" or intrusion_confirmed:
            overall_state = "CONFIRMED"
        elif fire_state == "ALERT":
            overall_state = "ALERT"
        elif fire_state == "WARNING" or intrusion_state == "SUSPECTED":
            overall_state = "WARNING"
        elif not sensor_fresh or not fire_ai_fresh:
            overall_state = "OFFLINE"
        else:
            overall_state = "NORMAL"

        previous_overall = fusion_state["overall_state"]
        fusion_state.update({
            "intrusion_state": intrusion_state,
            "fire_state": fire_state,
            "intrusion_confirmed": intrusion_confirmed,
            "fire_confirmed": fire_confirmed,
            "overall_state": overall_state,
            "last_evaluation": now_str,
            "sensor_fresh": sensor_fresh,
            "person_ai_fresh": ai_fresh,
            "fire_ai_fresh": fire_ai_fresh,
            "visual_fire_warning": visual_fire,
            "visual_smoke_warning": visual_smoke,
            "gas_warning": gas_high,
            "fusion_evidence": fire_confirmed,
        })
        if overall_state not in ("ALERT", "CONFIRMED"):
            system_state["manual_off"] = False
        manual_off = system_state["manual_off"]

    if previous_overall != overall_state:
        print(f"[FUSION] intrusion={intrusion_state} | fire={fire_state} | overall={overall_state}")
        # Recorded videos must never trigger hardware. Default AUTO_ALARM_ENABLED=false.
        # Only ALERT / CONFIRMED are eligible for an optional siren, not WARNING.
        if AUTO_ALARM_ENABLED and CAMERA_SOURCE != "video":
            was_alarm = previous_overall in ("ALERT", "CONFIRMED")
            is_alarm = overall_state in ("ALERT", "CONFIRMED")
            if is_alarm and not was_alarm:
                publish_alarm("off" if manual_off else "on")
            elif was_alarm and not is_alarm:
                publish_alarm("off")


def update_ai_state(
    *,
    person_detected=False,
    person_confidence=0.0,
    fire_detected=False,
    fire_confidence=0.0,
    smoke_detected=False,
    smoke_confidence=0.0,
    fire_last_update_ts=0.0,
    fps=0.0,
    inference_ms=0.0,
):
    """Worker writes only observations; fusion decides alerts."""
    now_ts = time.time()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with data_lock:
        ai_state.update({
            "person_detected": bool(person_detected),
            "person_confidence": float(person_confidence),
            "fire_detected": bool(fire_detected),
            "fire_confidence": float(fire_confidence),
            "smoke_detected": bool(smoke_detected),
            "smoke_confidence": float(smoke_confidence),
            "fire_last_update_ts": float(fire_last_update_ts),
            "fps": float(fps),
            "inference_ms": float(inference_ms),
            "last_update": now_str,
            "last_update_ts": now_ts,
        })

    evaluate_fusion()


def handle_sensor_payload(payload):
    """
    Hỗ trợ cả ESP32/PIR cũ và schema LD2410 mới.

    Cũ:
      {"temp": 30, "gas": 850, "motion": 1}

    Mới:
      {
        "temperature": 30.2, "humidity": 70,
        "gas_filtered": 850, "presence": true,
        "moving_target": true, ...
      }
    """
    try:
        with data_lock:
            current_humidity = sensor_state["humidity"]

        temp = float(payload.get("temperature", payload.get("temp", 0)))
        humidity = float(payload.get("humidity", current_humidity))
        gas = int(payload.get("gas_filtered", payload.get("gas", 0)))
        gas_raw = int(payload.get("gas_raw", gas))
        presence = bool(payload.get("presence", payload.get("motion", 0)))

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        now_ts = time.time()

        with data_lock:
            sensor_state["temperature"] = temp
            sensor_state["humidity"] = humidity
            sensor_state["gas"] = gas
            sensor_state["gas_raw"] = gas_raw
            sensor_state["presence"] = presence
            sensor_state["moving_target"] = bool(payload.get("moving_target", False))
            sensor_state["stationary_target"] = bool(payload.get("stationary_target", False))
            sensor_state["moving_distance_cm"] = int(payload.get("moving_distance_cm", 0))
            sensor_state["stationary_distance_cm"] = int(payload.get("stationary_distance_cm", 0))
            sensor_state["moving_energy"] = int(payload.get("moving_energy", 0))
            sensor_state["stationary_energy"] = int(payload.get("stationary_energy", 0))
            sensor_state["radar_connected"] = bool(payload.get("radar_connected", False))
            sensor_state["last_update"] = now_str
            sensor_state["last_update_ts"] = now_ts

        evaluate_fusion()
        save_latest_to_firebase()

    except (TypeError, ValueError) as e:
        print("Handle sensor payload invalid:", e, payload)
    except Exception as e:
        print("Handle sensor error:", e)


def watchdog_thread():
    """Re-evaluate freshness without overwriting an active AI fire warning.

    If the Edge Node goes offline, active fire/smoke evidence can still produce
    ALERT/WARNING. This also clears stale AI detections when the camera stops.
    """
    while True:
        time.sleep(5)
        evaluate_fusion()

# =========================================================
# MQTT
# =========================================================

def is_valid_mqtt_host(host):
    if not host:
        return False

    if host in ["your-broker-host", "localhost"]:
        return False

    if host.startswith("http://") or host.startswith("https://") or host.startswith("mqtt://"):
        return False

    return True


def on_connect(client, userdata, flags, reason_code, properties=None):
    try:
        code = int(reason_code)
    except Exception:
        code = 0 if str(reason_code).lower() == "success" else -1

    if code == 0:
        print("MQTT connected")
        with data_lock:
            system_state["mqtt_connected"] = True
            system_state["mqtt_error"] = ""

        client.subscribe(TOPIC_SENSOR, qos=1)

        client.publish(
            TOPIC_STATUS,
            json.dumps(
                {
                    "device": "flask_dashboard",
                    "status": "online",
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                }
            ),
            qos=1,
            retain=True,
        )

        print("Subscribed:", TOPIC_SENSOR)

    else:
        error_message = f"MQTT connect failed: {reason_code}"
        with data_lock:
            system_state["mqtt_connected"] = False
            system_state["mqtt_error"] = error_message
        print(error_message)


def on_disconnect(client, userdata, *args):
    with data_lock:
        system_state["mqtt_connected"] = False
        system_state["mqtt_error"] = "MQTT disconnected"
    print("MQTT disconnected")


def on_message(client, userdata, msg):
    try:
        payload_text = msg.payload.decode("utf-8")
        payload = json.loads(payload_text)

        if msg.topic == TOPIC_SENSOR:
            handle_sensor_payload(payload)

    except Exception as e:
        print("MQTT message error:", e)


def create_mqtt_client():
    """
    Dùng Callback API version 2 nếu có để tránh warning deprecated.
    Nếu máy đang dùng paho-mqtt bản cũ thì fallback về cách cũ.
    """
    try:
        client = mqtt.Client(
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
            client_id="flask-dashboard",
        )
    except Exception:
        client = mqtt.Client(client_id="flask-dashboard")

    if MQTT_USERNAME and MQTT_PASSWORD:
        client.username_pw_set(MQTT_USERNAME, MQTT_PASSWORD)

    if MQTT_TLS:
        client.tls_set(cert_reqs=ssl.CERT_REQUIRED, tls_version=ssl.PROTOCOL_TLS_CLIENT)

    client.on_connect = on_connect
    client.on_disconnect = on_disconnect
    client.on_message = on_message

    return client


def mqtt_thread():
    global mqtt_client

    if not is_valid_mqtt_host(MQTT_HOST):
        msg = (
            "MQTT chưa cấu hình đúng. Hãy set MQTT_HOST trong file .env. "
            "Ví dụ: xxxxxxxx.s1.eu.hivemq.cloud. "
            "Không thêm https:// hoặc mqtt://"
        )
        with data_lock:
            system_state["mqtt_error"] = msg
        print(msg)
        return

    mqtt_client = create_mqtt_client()

    while True:
        try:
            print(f"Connecting MQTT: {MQTT_HOST}:{MQTT_PORT}")
            mqtt_client.connect(MQTT_HOST, MQTT_PORT, 60)
            mqtt_client.loop_forever()

        except Exception as e:
            with data_lock:
                system_state["mqtt_connected"] = False
                system_state["mqtt_error"] = str(e)
            print("MQTT connection error:", e)
            time.sleep(5)


# =========================================================
# CAMERA + YOLOv8 PERSON DETECTION - AIoT PHASE 2
# =========================================================

def camera_placeholder_svg():
    svg = """
    <svg xmlns="http://www.w3.org/2000/svg" width="960" height="540" viewBox="0 0 960 540">
        <rect width="960" height="540" fill="#111827"/>
        <circle cx="480" cy="220" r="72" fill="#374151"/>
        <rect x="385" y="305" width="190" height="30" rx="15" fill="#4b5563"/>
        <text x="480" y="385" fill="#ffffff" font-family="Arial" font-size="28" text-anchor="middle">NO CAMERA STREAM</text>
        <text x="480" y="425" fill="#cbd5e1" font-family="Arial" font-size="18" text-anchor="middle">Set CAMERA_STREAM_URL in .env</text>
    </svg>
    """
    return svg.strip()


def make_waiting_frame(message="WAITING FOR CAMERA / YOLO"):
    """Tạo JPEG placeholder để route MJPEG luôn giữ kết nối."""
    frame = np.zeros((540, 960, 3), dtype=np.uint8)
    frame[:] = (17, 24, 39)
    cv2.putText(
        frame,
        message,
        (120, 270),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return encoded.tobytes() if ok else None


def set_latest_ai_frame(frame):
    """Encode một frame đã annotate thành JPEG để dashboard stream lại."""
    global latest_ai_jpeg

    ok, encoded = cv2.imencode(
        ".jpg",
        frame,
        [int(cv2.IMWRITE_JPEG_QUALITY), 80],
    )
    if not ok:
        return

    with frame_lock:
        latest_ai_jpeg = encoded.tobytes()


def parse_class_ids(raw):
    """Parse optional comma-separated numeric YOLO class IDs."""
    if not raw:
        return set()
    return {int(part.strip()) for part in raw.split(",") if part.strip()}


def identify_fire_smoke_classes(names):
    """Resolve fire/smoke labels from weights; fail closed if none match.

    A model trained on COCO classes is not a fire/smoke model. Numeric class
    names require explicitly specified FIRE_CLASS_FIRE_IDS / SMOKE_IDS.
    """
    if isinstance(names, (list, tuple)):
        names = dict(enumerate(names))
    names = {int(k): str(v) for k, v in names.items()}

    def normalize(label):
        return label.lower().replace("_", " ").replace("-", " ").split()

    fire_ids = {
        cls_id for cls_id, label in names.items()
        if any(token in ("fire", "flame", "flames") for token in normalize(label))
    }
    smoke_ids = {
        cls_id for cls_id, label in names.items()
        if "smoke" in normalize(label)
    }
    if FIRE_CLASS_FIRE_IDS:
        fire_ids = parse_class_ids(FIRE_CLASS_FIRE_IDS)
    if FIRE_CLASS_SMOKE_IDS:
        smoke_ids = parse_class_ids(FIRE_CLASS_SMOKE_IDS)

    valid = set(names)
    if (fire_ids | smoke_ids) - valid:
        raise ValueError(f"Class IDs do not exist in model: {sorted((fire_ids | smoke_ids) - valid)}")
    if fire_ids & smoke_ids:
        raise ValueError("Fire and smoke class IDs must not overlap")
    if not (fire_ids or smoke_ids):
        raise ValueError(
            f"No fire/smoke labels in model classes: {names}. "
            "Set FIRE_CLASS_FIRE_IDS / FIRE_CLASS_SMOKE_IDS if appropriate."
        )
    return fire_ids, smoke_ids


def extract_fire_smoke_predictions(result, fire_ids, smoke_ids):
    """Return per-frame detections and bounding boxes, no guessed positives."""
    fire_confidence = 0.0
    smoke_confidence = 0.0
    detections = []
    if result is None or result.boxes is None:
        return fire_confidence, smoke_confidence, detections

    for box in result.boxes:
        cls_id = int(box.cls[0].item())
        confidence = float(box.conf[0].item())
        if cls_id in fire_ids:
            kind = "FIRE"
            fire_confidence = max(fire_confidence, confidence)
        elif cls_id in smoke_ids:
            kind = "SMOKE"
            smoke_confidence = max(smoke_confidence, confidence)
        else:
            continue
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        detections.append((kind, confidence, (x1, y1, x2, y2)))
    return fire_confidence, smoke_confidence, detections


def temporal_vote(history, min_votes):
    """Vote only after a complete window; return (detected, confidence).

    The confidence is the highest positive observation in the current window,
    not the probability of a fire or smoke incident.
    """
    if len(history) < history.maxlen:
        return False, 0.0
    values = [float(value) for value in history if value > 0]
    if len(values) < min_votes:
        return False, 0.0
    return True, max(values)


def yolo_worker():
    """One camera capture, independent person and fire/smoke YOLO inference."""
    global yolo_model, fire_model, latest_ai_jpeg

    if PERSON_ENABLED:
        print(f"[AI] Loading person YOLO: {YOLO_MODEL_PATH}")
        try:
            yolo_model = YOLO(YOLO_MODEL_PATH)
            with data_lock:
                system_state["ai_enabled"] = True
                system_state["ai_error"] = ""
            print("[AI] Person YOLO ready")
        except Exception as e:
            with data_lock:
                system_state["ai_enabled"] = False
                system_state["ai_error"] = f"Person YOLO load error: {e}"
            print("[AI] Person YOLO load error:", e)
            return
    else:
        yolo_model = None
        with data_lock:
            system_state["ai_enabled"] = False
            system_state["ai_error"] = "Person YOLO disabled for fire/smoke evaluation"
        print("[AI] Person YOLO disabled; fire/smoke mode only")

    fire_ids, smoke_ids = set(), set()
    if not FIRE_MODEL_PATH:
        print("[FIRE] Disabled: set FIRE_MODEL_PATH to a trained fire/smoke .pt")
    else:
        model_path = (
            FIRE_MODEL_PATH if os.path.isabs(FIRE_MODEL_PATH)
            else os.path.join(BASE_DIR, FIRE_MODEL_PATH)
        )
        try:
            if not os.path.isfile(model_path):
                raise FileNotFoundError(f"Model not found: {model_path}")
            candidate = YOLO(model_path)
            fire_ids, smoke_ids = identify_fire_smoke_classes(candidate.names)
            fire_model = candidate
            with data_lock:
                system_state["fire_model_enabled"] = True
                system_state["fire_model_error"] = ""
            print(f"[FIRE] Ready: fire classes={sorted(fire_ids)}, smoke classes={sorted(smoke_ids)}")
        except Exception as e:
            fire_model = None
            with data_lock:
                system_state["fire_model_enabled"] = False
                system_state["fire_model_error"] = str(e)
            print("[FIRE] Detector disabled:", e)

    waiting_jpeg = make_waiting_frame()
    if waiting_jpeg:
        with frame_lock:
            latest_ai_jpeg = waiting_jpeg

    frame_index = 0
    processed_frames = 0
    while True:
        if CAMERA_SOURCE == "esp32" and not CAMERA_STREAM_URL:
            with data_lock:
                system_state["camera_connected"] = False
                system_state["ai_error"] = "CAMERA_STREAM_URL chưa cấu hình"
            evaluate_fusion()
            reset_security_tracking(offline=True)
            time.sleep(2)
            continue

        if CAMERA_SOURCE == "webcam":
            print(f"[CAMERA] Connecting to laptop webcam index {CAMERA_INDEX}")
            # DirectShow on Windows is often faster; fall back to default backend.
            cap = (
                cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
                if os.name == "nt" else cv2.VideoCapture(CAMERA_INDEX)
            )
            if not cap.isOpened() and os.name == "nt":
                cap.release()
                cap = cv2.VideoCapture(CAMERA_INDEX)
        elif CAMERA_SOURCE == "video":
            video_path = VIDEO_FILE if os.path.isabs(VIDEO_FILE) else os.path.join(BASE_DIR, VIDEO_FILE)
            print(f"[VIDEO] Opening: {video_path}")
            cap = cv2.VideoCapture(video_path)
        else:
            print(f"[CAMERA] Connecting to ESP32-CAM: {CAMERA_STREAM_URL}")
            cap = cv2.VideoCapture(CAMERA_STREAM_URL)

        if not cap.isOpened():
            with data_lock:
                system_state["camera_connected"] = False
                system_state["ai_error"] = "Không mở được camera stream"
            evaluate_fusion()
            reset_security_tracking(offline=True)
            print("[CAMERA] Cannot open stream; retrying...")
            cap.release()
            time.sleep(AI_RECONNECT_SECONDS)
            continue

        if CAMERA_SOURCE != "video":
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        # Pacing is required: reading .mp4 as fast as possible would distort
        # the displayed FPS and compress the detection timeline.
        video_fps = cap.get(cv2.CAP_PROP_FPS) if CAMERA_SOURCE == "video" else 0.0
        if not (1.0 <= video_fps <= 120.0):
            video_fps = 25.0
        video_interval = 1.0 / video_fps if CAMERA_SOURCE == "video" else 0.0
        next_video_frame_time = time.perf_counter()
        with data_lock:
            system_state["camera_connected"] = True
            system_state["ai_error"] = ""
        print("[CAMERA] Connected")

        # Reset cached observations after any camera reconnect.
        reset_security_tracking()
        # Some Ultralytics builds cache tracker state across reconnects.
        try:
            for tracker in getattr(getattr(yolo_model, "predictor", None), "trackers", []):
                tracker.reset()
        except Exception:
            pass
        fire_history = deque(maxlen=FIRE_VOTE_WINDOW)
        smoke_history = deque(maxlen=FIRE_VOTE_WINDOW)
        fire_cached = False
        smoke_cached = False
        fire_conf_cached = 0.0
        smoke_conf_cached = 0.0
        fire_last_ts = 0.0
        last_loop_time = time.perf_counter()

        while True:
            if CAMERA_SOURCE == "video":
                wait = next_video_frame_time - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
                next_video_frame_time = max(next_video_frame_time + video_interval, time.perf_counter())
            ok, frame = cap.read()
            if (not ok or frame is None) and CAMERA_SOURCE == "video" and VIDEO_LOOP:
                # End-of-file: rewind without tearing down the camera worker.
                if cap.set(cv2.CAP_PROP_POS_FRAMES, 0):
                    ok, frame = cap.read()
                    next_video_frame_time = time.perf_counter()
                    fire_history.clear()
                    smoke_history.clear()
                    fire_cached = smoke_cached = False
                    fire_conf_cached = smoke_conf_cached = 0.0
                    fire_last_ts = 0.0
                    reset_security_tracking()
            if not ok or frame is None:
                print("[VIDEO] Video ended/unreadable; retrying..." if CAMERA_SOURCE == "video" else "[CAMERA] Frame read failed; reconnecting...")
                with data_lock:
                    system_state["camera_connected"] = False
                    system_state["ai_error"] = "Camera frame read failed"
                evaluate_fusion()
                reset_security_tracking(offline=True)
                cap.release()
                time.sleep(AI_RECONNECT_SECONDS)
                break

            frame_index += 1
            if frame_index % AI_FRAME_SKIP != 0:
                continue
            processed_frames += 1

            infer_start = time.perf_counter()
            try:
                person_detected = False
                person_confidence = 0.0
                annotated = frame.copy()
                tracks = []
                person_boxes = []
                if PERSON_ENABLED and yolo_model is not None:
                    # COCO person = class 0. persist=True maintains object tracks
                    # between consecutive frames; tracker ID is NOT personal identity.
                    if SMART_SECURITY_ENABLED:
                        person_results = yolo_model.track(
                            source=frame, conf=YOLO_CONFIDENCE,
                            imgsz=YOLO_IMG_SIZE, classes=[0], verbose=False,
                            persist=True, tracker=TRACKER_CONFIG,
                        )
                    else:
                        person_results = yolo_model.predict(
                            source=frame, conf=YOLO_CONFIDENCE,
                            imgsz=YOLO_IMG_SIZE, classes=[0], verbose=False,
                        )
                    if person_results:
                        person_result = person_results[0]
                        if person_result.boxes is not None:
                            for box in person_result.boxes:
                                if int(box.cls[0].item()) != 0:
                                    continue
                                person_detected = True
                                person_confidence = max(person_confidence, float(box.conf[0].item()))
                                track_id = int(box.id[0].item()) if box.id is not None else None
                                xyxy = [float(v) for v in box.xyxy[0].tolist()]
                                person_boxes.append({"box": xyxy, "confidence": float(box.conf[0].item())})
                                if track_id is not None:
                                    tracks.append({"id": track_id, "box": xyxy})
                        # Intentionally do not use person_result.plot(): Ultralytics
                        # includes ever-increasing tracker IDs in its default labels.
                security_snapshot = update_security_tracking(
                    tracks, frame.shape, detected_count=len(person_boxes)
                )
                # Draw simple person labels; tracking IDs remain available internally.
                zone = security_snapshot.get("zone")
                armed = security_snapshot.get("armed", False)
                for item in person_boxes:
                    x1, y1, x2, y2 = (int(v) for v in item["box"])
                    in_zone = security_person_inside(item["box"], zone, frame.shape)
                    color = (65, 105, 245) if armed and in_zone else (255, 190, 45)
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                    label = f"PERSON {item['confidence']:.0%}"
                    cv2.putText(annotated, label, (x1, max(18, y1 - 7)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.56, color, 2, cv2.LINE_AA)

                fire_boxes = []
                # Run second model less frequently on low-FPS ESP32-CAM.
                if fire_model is not None and (
                    processed_frames % FIRE_INFERENCE_EVERY == 0 or fire_last_ts == 0.0
                ):
                    try:
                        fire_results = fire_model.predict(
                            source=frame, conf=min(FIRE_CONFIDENCE, SMOKE_CONFIDENCE),
                            imgsz=FIRE_IMG_SIZE,
                            classes=sorted(fire_ids | smoke_ids), verbose=False,
                        )
                        fire_conf_raw, smoke_conf_raw, fire_boxes = (
                            extract_fire_smoke_predictions(
                                fire_results[0] if fire_results else None,
                                fire_ids, smoke_ids,
                            )
                        )
                        # Keep thresholds independent and discard under-threshold boxes.
                        fire_raw_ok = fire_conf_raw if fire_conf_raw >= FIRE_CONFIDENCE else 0.0
                        smoke_raw_ok = smoke_conf_raw if smoke_conf_raw >= SMOKE_CONFIDENCE else 0.0
                        fire_boxes = [
                            box for box in fire_boxes
                            if (box[0] == "FIRE" and box[1] >= FIRE_CONFIDENCE)
                            or (box[0] == "SMOKE" and box[1] >= SMOKE_CONFIDENCE)
                        ]
                        fire_history.append(fire_raw_ok)
                        smoke_history.append(smoke_raw_ok)
                        fire_cached, fire_conf_cached = temporal_vote(fire_history, FIRE_VOTE_MIN)
                        smoke_cached, smoke_conf_cached = temporal_vote(smoke_history, FIRE_VOTE_MIN)
                        fire_last_ts = time.time()
                    except Exception as e:
                        # Never fabricate detections after a model failure.
                        print("[FIRE] Inference disabled after error:", e)
                        fire_model = None
                        fire_cached = smoke_cached = False
                        fire_history.clear()
                        smoke_history.clear()
                        fire_conf_cached = smoke_conf_cached = 0.0
                        fire_last_ts = 0.0
                        with data_lock:
                            system_state["fire_model_enabled"] = False
                            system_state["fire_model_error"] = str(e)

                for kind, conf, (x1, y1, x2, y2) in fire_boxes:
                    color = (0, 0, 255) if kind == "FIRE" else (0, 180, 255)
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(
                        annotated, f"{kind} {conf:.2f}", (x1, max(18, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA,
                    )

                now_loop = time.perf_counter()
                elapsed = now_loop - last_loop_time
                fps = 1.0 / elapsed if elapsed > 0 else 0.0
                last_loop_time = now_loop
                inference_ms = (now_loop - infer_start) * 1000.0

                update_ai_state(
                    person_detected=person_detected,
                    person_confidence=person_confidence,
                    fire_detected=fire_cached,
                    fire_confidence=fire_conf_cached,
                    smoke_detected=smoke_cached,
                    smoke_confidence=smoke_conf_cached,
                    fire_last_update_ts=fire_last_ts,
                    fps=fps,
                    inference_ms=inference_ms,
                )
                cv2.putText(
                    annotated,
                    ("PERSON: OFF (TEST)" if not PERSON_ENABLED else
                     f"PERSONS: {security_snapshot['people_count']}" if person_detected else
                     "PERSONS: 0"),
                    (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 0) if person_detected else (200, 200, 200),
                    2, cv2.LINE_AA,
                )
                if fire_model is None:
                    fire_label = "FIRE MODEL: NOT AVAILABLE"
                else:
                    fire_label = (
                        f"FIRE: {'YES' if fire_cached else 'NO'} | "
                        f"SMOKE: {'YES' if smoke_cached else 'NO'}"
                    )
                cv2.putText(
                    annotated, fire_label, (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (0, 0, 255) if fire_cached or smoke_cached else (220, 220, 220),
                    2, cv2.LINE_AA,
                )
                cv2.putText(
                    annotated, f"FPS: {fps:.1f} | AI: {inference_ms:.0f} ms",
                    (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (255, 255, 255), 2, cv2.LINE_AA,
                )
                draw_security_overlay(annotated, security_snapshot)
                set_latest_ai_frame(annotated)
            except Exception as e:
                with data_lock:
                    system_state["ai_error"] = str(e)
                print("[AI] Inference error:", e)
                time.sleep(0.2)


@app.route("/video_feed")
@login_required
def video_feed():
    """Stream frame YOLO đã annotate, không chạy inference trong request."""
    if CAMERA_SOURCE == "esp32" and not CAMERA_STREAM_URL:
        return Response(camera_placeholder_svg(), mimetype="image/svg+xml")

    def generate():
        waiting_jpeg = make_waiting_frame()

        while True:
            with frame_lock:
                frame_bytes = latest_ai_jpeg

            if frame_bytes is None:
                frame_bytes = waiting_jpeg

            if frame_bytes:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" +
                    frame_bytes +
                    b"\r\n"
                )

            time.sleep(0.05)

    return Response(
        generate(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


# =========================================================
# ROUTES
# =========================================================

@app.route("/")
@login_required
def index():
    return render_template("dashboard.html")


@app.route("/sensor_data")
@login_required
def sensor_data():
    return jsonify(get_sensor_data_snapshot())


@app.route("/sensor_stream")
@login_required
def sensor_stream():
    def stream():
        while True:
            yield f"data:{json.dumps(get_sensor_data_snapshot())}\n\n"
            time.sleep(0.5)

    return Response(stream(), mimetype="text/event-stream")



@app.route("/security/zone", methods=["POST"])
@login_required
def set_security_zone():
    if current_user.role != "admin":
        return jsonify({"success": False, "message": "Admin only"}), 403
    if not SMART_SECURITY_ENABLED:
        return jsonify({"success": False, "message": "Smart Security is disabled"}), 409
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"success": False, "message": "JSON body required"}), 400
    try:
        zone = None if payload.get("zone") is None else validate_security_zone(payload["zone"])
    except (ValueError, TypeError) as exc:
        return jsonify({"success": False, "message": str(exc)}), 400
    with data_lock:
        if security_state["armed"]:
            return jsonify({"success": False, "message": "DISARM before editing ROI"}), 409
    try:
        save_security_zone(zone)
    except OSError:
        return jsonify({"success": False, "message": "Failed to save ROI"}), 500
    with data_lock:
        security_state["zone"] = zone
    reset_security_tracking()
    return jsonify({"success": True, "zone": zone})


@app.route("/security/arm", methods=["POST"])
@login_required
def set_security_arm():
    if current_user.role != "admin":
        return jsonify({"success": False, "message": "Admin only"}), 403
    if not SMART_SECURITY_ENABLED:
        return jsonify({"success": False, "message": "Smart Security is disabled"}), 409
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or type(payload.get("armed")) is not bool:
        return jsonify({"success": False, "message": "armed must be a boolean"}), 400
    with data_lock:
        if payload["armed"] and security_state["zone"] is None:
            return jsonify({"success": False, "message": "Draw a security zone first"}), 400
        security_state["armed"] = payload["armed"]
    reset_security_tracking()
    return jsonify({"success": True, "armed": payload["armed"]})


@app.route("/toggle_alarm", methods=["POST"])
@login_required
def toggle_alarm():
    if current_user.role != "admin":
        return jsonify({"success": False, "message": "Bạn không có quyền điều khiển còi."}), 403

    if not AUTO_ALARM_ENABLED or CAMERA_SOURCE == "video":
        return jsonify({"success": False, "message": "Còi phần cứng đã khóa trong chế độ thử nghiệm."}), 403

    with data_lock:
        system_state["manual_off"] = not system_state["manual_off"]
        manual_off = system_state["manual_off"]
        hazard_active = fusion_state["overall_state"] in ("ALERT", "CONFIRMED")

    if manual_off:
        publish_alarm("off")
    else:
        publish_alarm("on" if hazard_active else "off")

    return jsonify({"success": True, "manual_off": manual_off})


# =========================================================
# LOGIN
# =========================================================

LOCAL_USERS = {
    "admin": {
        "password_hash": ADMIN_PASSWORD_HASH,
        "role": "admin",
        "display_name": "Admin",
    },
    "user": {
        "password_hash": USER_PASSWORD_HASH,
        "role": "user",
        "display_name": "User",
    },
}


class User(UserMixin):
    def __init__(self, uid, role, name):
        self.id = uid
        self.role = role
        self.display_name = name


@login_manager.user_loader
def load_user(uid):
    user_data = LOCAL_USERS.get(uid)

    if user_data:
        return User(uid, user_data["role"], user_data["display_name"])

    return None


def _login_handler():
    # Nếu đã đăng nhập mà mở lại /login thì đưa về dashboard.
    if current_user.is_authenticated:
        return redirect(url_for("index"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        user_data = LOCAL_USERS.get(username)
        password_hash = (
            user_data["password_hash"] if user_data else DUMMY_PASSWORD_HASH
        )

        # Luôn chạy check_password_hash, kể cả username không tồn tại.
        password_ok = check_password_hash(password_hash, password)

        if user_data and password_ok:
            login_user(User(username, user_data["role"], user_data["display_name"]))
            return redirect(url_for("index"))

        time.sleep(1)  # làm chậm brute-force cơ bản
        flash("Sai tên đăng nhập hoặc mật khẩu")

    return render_template("login.html")


if limiter is not None:
    @app.route("/login", methods=["GET", "POST"])
    @limiter.limit("10 per minute")
    def login():
        return _login_handler()
else:
    @app.route("/login", methods=["GET", "POST"])
    def login():
        return _login_handler()


@app.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect(url_for("login"))


# =========================================================
# START APP
# =========================================================

init_firebase()
threading.Thread(target=mqtt_thread, daemon=True).start()
threading.Thread(target=watchdog_thread, daemon=True).start()
threading.Thread(target=yolo_worker, daemon=True).start()


if __name__ == "__main__":
    print(f"ENV file: {ENV_FILE}")
    print(f"FLASK_ENV: {'production' if IS_PRODUCTION else 'development'}")
    print(f"SESSION_COOKIE_SECURE: {SESSION_COOKIE_SECURE}")
    print(f"FUSION_WINDOW_SECONDS: {FUSION_WINDOW_SECONDS}")
    print(f"AIoT Phase 3: Person YOLO ({YOLO_MODEL_PATH}) + Fire/Smoke YOLO ({FIRE_MODEL_PATH or 'disabled'})")
    print(f"[FIRE] Detection threshold={FIRE_CONFIDENCE}, smoke threshold={SMOKE_CONFIDENCE}")
    print(f"[FIRE] Voting: {FIRE_VOTE_MIN}/{FIRE_VOTE_WINDOW} analyzed frames")
    print(f"[PERF] PERSON_ENABLED={PERSON_ENABLED}; FIRE_IMG_SIZE={FIRE_IMG_SIZE}")
    print(f"FIRE_GAS_THRESHOLD: {FIRE_GAS_THRESHOLD} (0 = disabled, calibrate MQ-135)")
    print(f"INTRUSION_ENABLED: {INTRUSION_ENABLED} | AUTO_ALARM_ENABLED: {AUTO_ALARM_ENABLED}")
    print(f"CAMERA_SOURCE: {CAMERA_SOURCE}")
    if CAMERA_SOURCE == "webcam":
        print(f"CAMERA_INDEX: {CAMERA_INDEX}")
    elif CAMERA_SOURCE == "video":
        print(f"VIDEO_FILE: {VIDEO_FILE} | VIDEO_LOOP: {VIDEO_LOOP}")
    else:
        print(f"CAMERA_STREAM_URL: {CAMERA_STREAM_URL or '<not set>'}")
    print(f"YOLO_CONFIDENCE: {YOLO_CONFIDENCE}")
    print(f"Running http://127.0.0.1:{WEB_PORT}")
    app.run(host=HOST, port=WEB_PORT, debug=False, threaded=True)