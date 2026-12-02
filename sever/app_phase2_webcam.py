import os
import json
import time
import ssl
import secrets
import threading
from datetime import datetime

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

GAS_THRESHOLD = int(os.getenv("GAS_THRESHOLD", "1000"))

# Cửa sổ thời gian cho Dual-Verification. Hai nguồn cảm biến/AI được xem là
# cùng một sự kiện nếu timestamp cách nhau không quá giá trị này.
FUSION_WINDOW_SECONDS = float(os.getenv("FUSION_WINDOW_SECONDS", "3.0"))

# Nếu quá lâu không nhận được dữ liệu cảm biến -> coi như thiết bị OFFLINE
OFFLINE_TIMEOUT_SECONDS = int(os.getenv("OFFLINE_TIMEOUT_SECONDS", "30"))

# Camera source:
#   webcam -> dùng webcam laptop để test khi chưa có ESP32-CAM
#   esp32  -> dùng MJPEG stream từ ESP32-CAM
CAMERA_SOURCE = os.getenv("CAMERA_SOURCE", "esp32").strip().lower()
WEBCAM_INDEX = int(os.getenv("WEBCAM_INDEX", "0"))
CAMERA_STREAM_URL = os.getenv("CAMERA_STREAM_URL", "").strip()

if CAMERA_SOURCE not in {"webcam", "esp32"}:
    print(f"[WARN] CAMERA_SOURCE={CAMERA_SOURCE!r} không hợp lệ; fallback về 'esp32'")
    CAMERA_SOURCE = "esp32"

# YOLOv8 Person Detection
YOLO_MODEL_PATH = os.getenv("YOLO_MODEL_PATH", "yolov8n.pt").strip()
YOLO_CONFIDENCE = float(os.getenv("YOLO_CONFIDENCE", "0.50"))
YOLO_IMG_SIZE = int(os.getenv("YOLO_IMG_SIZE", "640"))
AI_FRAME_SKIP = max(1, int(os.getenv("AI_FRAME_SKIP", "1")))
AI_RECONNECT_SECONDS = float(os.getenv("AI_RECONNECT_SECONDS", "3.0"))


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
# GLOBAL STATE - AIoT PHASE 2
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

# Kết quả AI. Phase 2: YOLO worker cập nhật person detection theo thời gian thực.
ai_state = {
    "person_detected": False,
    "person_confidence": 0.0,
    "fire_detected": False,
    "fire_confidence": 0.0,
    "smoke_detected": False,
    "smoke_confidence": 0.0,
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
}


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

    # Các key top-level này giữ nguyên để dashboard.html hiện tại không bị vỡ.
    legacy_status = {
        "NORMAL": "NORMAL",
        "SUSPECTED": "NORMAL",
        "CONFIRMED": "DANGER",
        "OFFLINE": "OFFLINE",
    }.get(fusion["overall_state"], "NORMAL")

    return {
        "temp": sensor["temperature"],
        "humidity": sensor["humidity"],
        "gas": sensor["gas"],
        "motion": 1 if sensor["presence"] else 0,
        "risk_score": calculate_risk_score(sensor["gas"], sensor["presence"]),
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
                "smoke_detected": snap["ai"]["smoke_detected"],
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
    """
    Dual-Verification:
      Intrusion = Presence + AI Person trong FUSION_WINDOW_SECONDS.
      Fire      = Gas high + AI Fire/Smoke trong FUSION_WINDOW_SECONDS.

    Chỉ trạng thái CONFIRMED mới tự động bật alarm.
    """
    now_ts = time.time()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with data_lock:
        sensor_ts = sensor_state["last_update_ts"]
        ai_ts = ai_state["last_update_ts"]

        # Nếu Edge Node đã từng gửi dữ liệu nhưng quá timeout, giữ trạng thái OFFLINE
        # để AI worker không vô tình ghi đè về NORMAL/SUSPECTED.
        sensor_offline = (
            sensor_ts > 0
            and (now_ts - sensor_ts) > OFFLINE_TIMEOUT_SECONDS
        )

        presence = bool(sensor_state["presence"])
        gas_high = int(sensor_state["gas"]) > GAS_THRESHOLD

        person = bool(ai_state["person_detected"])
        fire_or_smoke = bool(ai_state["fire_detected"] or ai_state["smoke_detected"])

        same_event_window = (
            sensor_ts > 0
            and ai_ts > 0
            and abs(sensor_ts - ai_ts) <= FUSION_WINDOW_SECONDS
        )

        intrusion_confirmed = presence and person and same_event_window
        fire_confirmed = gas_high and fire_or_smoke and same_event_window

        if intrusion_confirmed:
            intrusion_state = "CONFIRMED"
        elif presence or person:
            intrusion_state = "SUSPECTED"
        else:
            intrusion_state = "NORMAL"

        if fire_confirmed:
            fire_state = "CONFIRMED"
        elif gas_high or fire_or_smoke:
            fire_state = "SUSPECTED"
        else:
            fire_state = "NORMAL"

        if sensor_offline:
            overall_state = "OFFLINE"
        elif intrusion_confirmed or fire_confirmed:
            overall_state = "CONFIRMED"
        elif intrusion_state == "SUSPECTED" or fire_state == "SUSPECTED":
            overall_state = "SUSPECTED"
        else:
            overall_state = "NORMAL"

        previous_overall = fusion_state["overall_state"]

        fusion_state["intrusion_state"] = intrusion_state
        fusion_state["fire_state"] = fire_state
        fusion_state["intrusion_confirmed"] = intrusion_confirmed
        fusion_state["fire_confirmed"] = fire_confirmed
        fusion_state["overall_state"] = overall_state
        fusion_state["last_evaluation"] = now_str

        if overall_state != "CONFIRMED":
            system_state["manual_off"] = False

        manual_off = system_state["manual_off"]

    if previous_overall != overall_state:
        print(
            f"[FUSION] intrusion={intrusion_state} | fire={fire_state} "
            f"| overall={overall_state}"
        )

        if overall_state == "CONFIRMED":
            publish_alarm("off" if manual_off else "on")
        elif previous_overall == "CONFIRMED":
            publish_alarm("off")

def update_ai_state(
    *,
    person_detected=False,
    person_confidence=0.0,
    fire_detected=False,
    fire_confidence=0.0,
    smoke_detected=False,
    smoke_confidence=0.0,
    fps=0.0,
    inference_ms=0.0,
):
    """API nội bộ cho YOLO worker ở Phase 2."""
    now_ts = time.time()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with data_lock:
        ai_state["person_detected"] = bool(person_detected)
        ai_state["person_confidence"] = float(person_confidence)
        ai_state["fire_detected"] = bool(fire_detected)
        ai_state["fire_confidence"] = float(fire_confidence)
        ai_state["smoke_detected"] = bool(smoke_detected)
        ai_state["smoke_confidence"] = float(smoke_confidence)
        ai_state["fps"] = float(fps)
        ai_state["inference_ms"] = float(inference_ms)
        ai_state["last_update"] = now_str
        ai_state["last_update_ts"] = now_ts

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
    """Đánh dấu Edge Node OFFLINE nếu quá lâu không nhận dữ liệu."""
    while True:
        time.sleep(5)
        should_turn_alarm_off = False

        with data_lock:
            last_ts = sensor_state.get("last_update_ts", 0)
            if last_ts == 0:
                continue

            is_stale = (time.time() - last_ts) > OFFLINE_TIMEOUT_SECONDS
            currently_offline = fusion_state["overall_state"] == "OFFLINE"

            if is_stale and not currently_offline:
                fusion_state["overall_state"] = "OFFLINE"
                system_state["manual_off"] = False
                should_turn_alarm_off = True
                print("[WARN] Mất tín hiệu Edge Node — đánh dấu OFFLINE")

        if should_turn_alarm_off:
            publish_alarm("off")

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
        <text x="480" y="425" fill="#cbd5e1" font-family="Arial" font-size="18" text-anchor="middle">Configure CAMERA_SOURCE in .env</text>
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


def open_camera_capture():
    """Mở đúng nguồn camera theo .env và trả về cv2.VideoCapture."""
    if CAMERA_SOURCE == "webcam":
        print(f"[CAMERA] Opening laptop webcam index={WEBCAM_INDEX}")

        # Trên Windows, DirectShow thường mở webcam nhanh và ổn định hơn.
        # Nếu backend này không mở được thì fallback về backend mặc định.
        if os.name == "nt":
            cap = cv2.VideoCapture(WEBCAM_INDEX, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(WEBCAM_INDEX)
        else:
            cap = cv2.VideoCapture(WEBCAM_INDEX)

        if cap.isOpened():
            # Các lệnh set chỉ là yêu cầu; webcam có thể chọn mode gần nhất.
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        return cap

    # ESP32-CAM
    if not CAMERA_STREAM_URL:
        return None

    print(f"[CAMERA] Connecting ESP32-CAM: {CAMERA_STREAM_URL}")
    cap = cv2.VideoCapture(CAMERA_STREAM_URL)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def yolo_worker():
    """
    Một worker duy nhất:
      Webcam laptop hoặc ESP32-CAM -> OpenCV -> YOLOv8 -> ai_state -> Sensor Fusion.

    Dashboard chỉ đọc latest_ai_jpeg nên nhiều browser không làm YOLO chạy lặp lại.
    Phase 2 chỉ dùng COCO class 0 = person. Fire/Smoke sẽ thêm ở phase sau.
    """
    global yolo_model

    print(f"[AI] Loading YOLO model: {YOLO_MODEL_PATH}")

    try:
        yolo_model = YOLO(YOLO_MODEL_PATH)
        with data_lock:
            system_state["ai_enabled"] = True
            system_state["ai_error"] = ""
        print("[AI] YOLO model loaded")
    except Exception as e:
        with data_lock:
            system_state["ai_enabled"] = False
            system_state["ai_error"] = f"YOLO load error: {e}"
        print("[AI] YOLO load error:", e)
        return

    waiting_jpeg = make_waiting_frame()
    if waiting_jpeg:
        with frame_lock:
            global latest_ai_jpeg
            latest_ai_jpeg = waiting_jpeg

    frame_index = 0

    while True:
        if CAMERA_SOURCE == "esp32" and not CAMERA_STREAM_URL:
            with data_lock:
                system_state["camera_connected"] = False
                system_state["ai_error"] = "CAMERA_STREAM_URL chưa cấu hình"
            time.sleep(2)
            continue

        cap = open_camera_capture()

        if cap is None or not cap.isOpened():
            with data_lock:
                system_state["camera_connected"] = False
                if CAMERA_SOURCE == "webcam":
                    system_state["ai_error"] = f"Không mở được webcam index {WEBCAM_INDEX}"
                else:
                    system_state["ai_error"] = "Không mở được ESP32-CAM stream"

            if cap is not None:
                cap.release()

            print("[CAMERA] Cannot open camera; retrying...")
            time.sleep(AI_RECONNECT_SECONDS)
            continue

        with data_lock:
            system_state["camera_connected"] = True
            system_state["ai_error"] = ""

        print(f"[CAMERA] Connected ({CAMERA_SOURCE})")
        last_loop_time = time.perf_counter()

        while True:
            ok, frame = cap.read()

            if not ok or frame is None:
                print("[CAMERA] Frame read failed; reconnecting...")
                with data_lock:
                    system_state["camera_connected"] = False
                    system_state["ai_error"] = "Camera frame read failed"
                cap.release()
                time.sleep(AI_RECONNECT_SECONDS)
                break

            frame_index += 1
            if frame_index % AI_FRAME_SKIP != 0:
                continue

            infer_start = time.perf_counter()

            try:
                # COCO class 0 = person. Chỉ infer class này trong Phase 2.
                results = yolo_model.predict(
                    source=frame,
                    conf=YOLO_CONFIDENCE,
                    imgsz=YOLO_IMG_SIZE,
                    classes=[0],
                    verbose=False,
                )

                inference_ms = (time.perf_counter() - infer_start) * 1000.0

                person_detected = False
                person_confidence = 0.0

                if results:
                    result = results[0]

                    if result.boxes is not None and len(result.boxes) > 0:
                        for box in result.boxes:
                            cls_id = int(box.cls[0].item())
                            conf = float(box.conf[0].item())

                            if cls_id == 0:
                                person_detected = True
                                person_confidence = max(person_confidence, conf)

                    annotated = result.plot()
                else:
                    annotated = frame

                now_loop = time.perf_counter()
                elapsed = now_loop - last_loop_time
                fps = 1.0 / elapsed if elapsed > 0 else 0.0
                last_loop_time = now_loop

                update_ai_state(
                    person_detected=person_detected,
                    person_confidence=person_confidence,
                    fire_detected=False,
                    fire_confidence=0.0,
                    smoke_detected=False,
                    smoke_confidence=0.0,
                    fps=fps,
                    inference_ms=inference_ms,
                )

                # Thêm trạng thái AI lên frame để demo dễ quan sát.
                label = (
                    f"PERSON: YES {person_confidence:.2f}"
                    if person_detected
                    else "PERSON: NO"
                )
                cv2.putText(
                    annotated,
                    label,
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0) if person_detected else (200, 200, 200),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    annotated,
                    f"FPS: {fps:.1f} | AI: {inference_ms:.0f} ms",
                    (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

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


@app.route("/toggle_alarm", methods=["POST"])
@login_required
def toggle_alarm():
    if current_user.role != "admin":
        return jsonify({"success": False, "message": "Bạn không có quyền điều khiển còi."}), 403

    with data_lock:
        system_state["manual_off"] = not system_state["manual_off"]
        manual_off = system_state["manual_off"]
        confirmed = fusion_state["overall_state"] == "CONFIRMED"

    if manual_off:
        publish_alarm("off")
    else:
        publish_alarm("on" if confirmed else "off")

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
    print(f"AIoT Phase 2: YOLOv8 Person Detection enabled ({YOLO_MODEL_PATH})")
    print(f"CAMERA_SOURCE: {CAMERA_SOURCE}")
    if CAMERA_SOURCE == "webcam":
        print(f"WEBCAM_INDEX: {WEBCAM_INDEX}")
    else:
        print(f"CAMERA_STREAM_URL: {CAMERA_STREAM_URL or '<not set>'}")
    print(f"YOLO_CONFIDENCE: {YOLO_CONFIDENCE}")
    print(f"Running http://127.0.0.1:{WEB_PORT}")
    app.run(host=HOST, port=WEB_PORT, debug=False, threaded=True)