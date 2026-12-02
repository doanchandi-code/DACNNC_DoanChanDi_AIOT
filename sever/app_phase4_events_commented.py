# #####################################################################
# FILE CHÚ THÍCH TIẾNG VIỆT (BẢN SAO) CỦA app_phase4_events.py
# Chỉ THÊM comment; không đổi logic/cú pháp so với file gốc.
#
# TỔNG QUAN HỆ THỐNG (AIoT giám sát phòng: cháy + đột nhập):
#   1. ESP32 gửi dữ liệu cảm biến (nhiệt độ, độ ẩm, khí gas MQ-135, radar
#      hiện diện) qua MQTT (TLS, HiveMQ Cloud) -> hàm handle_sensor_payload.
#   2. Camera (ESP32-CAM / webcam / file video) được đọc bằng luồng chống trễ
#      LatestFrameCapture, rồi YOLOv8 (người + ByteTrack, lửa/khói) suy luận
#      trong luồng yolo_worker.
#   3. evaluate_fusion() hợp nhất (Sensor Fusion) cảm biến + AI để ra trạng thái
#      NORMAL / WARNING / ALERT / CONFIRMED / OFFLINE, rồi điều khiển còi (MQTT).
#   4. EventManager (module event_alerts) ghi sự kiện, đẩy Firebase và gửi
#      Telegram BẤT ĐỒNG BỘ qua hàng đợi (jobs) + luồng nền để không chặn AI.
#   5. Flask cung cấp dashboard, video MJPEG, SSE, API; bảo mật bằng
#      đăng nhập băm mật khẩu, CSRF, rate limit, phân quyền admin/user.
#
# Luồng chạy nền (daemon threads): mqtt_thread, watchdog_thread, yolo_worker,
# và worker của EventManager. Dữ liệu dùng chung được bảo vệ bằng data_lock
# (trạng thái) và frame_lock (ảnh JPEG mới nhất).
# #####################################################################
# ---- Thư viện chuẩn: đọc biến môi trường, JSON, thời gian, SSL/TLS, sinh khóa ngẫu nhiên, đa luồng ----
import os
import json
import time
import ssl
import secrets
import threading
# datetime: tạo chuỗi thời gian; deque: hàng đợi có độ dài tối đa (dùng cho bỏ phiếu lửa/khói)
from datetime import datetime
from collections import deque

# Firebase Admin SDK: ghi dữ liệu realtime lên Firebase Realtime Database
import firebase_admin
from firebase_admin import credentials, db

# paho-mqtt: client MQTT giao tiếp với ESP32 qua broker; requests: HTTP (dự phòng)
import paho.mqtt.client as mqtt
import requests
# cv2 (OpenCV): đọc camera + vẽ overlay; numpy: tạo ảnh; YOLO (ultralytics): nhận diện đối tượng
import cv2
import numpy as np
from ultralytics import YOLO
# EventManager: module riêng ghi log sự kiện, upload Firebase, gửi Telegram (bất đồng bộ)
from event_alerts import EventManager

# Flask và các hàm web: render trang, trả JSON, redirect, stream Response, flash thông báo...
from flask import (
    Flask, render_template, jsonify, redirect, url_for,
    Response, flash, request, send_file, abort,
)
# Flask-Login: quản lý phiên đăng nhập / phân quyền theo user
from flask_login import (
    LoginManager,
    UserMixin,
    login_user,
    login_required,
    logout_user,
    current_user,
)
# CSRFProtect: chống tấn công CSRF cho mọi form/POST; werkzeug.security: băm & kiểm tra mật khẩu
from flask_wtf import CSRFProtect
from werkzeug.security import generate_password_hash, check_password_hash

# flask_limiter là thư viện tùy chọn (giới hạn tần suất request). Nếu chưa cài thì
# đặt cờ LIMITER_AVAILABLE=False và hệ thống vẫn chạy (chỉ thiếu rate limit).
try:
    from flask_limiter import Limiter
    from flask_limiter.util import get_remote_address
    LIMITER_AVAILABLE = True
except ImportError:
    LIMITER_AVAILABLE = False


# Đoạn này tự viết bộ đọc file .env đơn giản (không cần python-dotenv).
# =========================================================
# LOAD .ENV ĐƠN GIẢN
# =========================================================

# BASE_DIR: thư mục chứa file này; ENV_FILE: đường dẫn file .env cùng thư mục.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_FILE = os.path.join(BASE_DIR, ".env")

# load_env_file: nạp các dòng KEY=VALUE từ file .env vào os.environ.
#   - path: đường dẫn file .env; override: True thì ghi đè biến môi trường đã có.
#   - Không trả về giá trị (None). Bỏ qua dòng trống, dòng comment (#) và dòng thiếu dấu '='.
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


# Gọi nạp .env NGAY khi import để các cấu hình bên dưới đọc được giá trị.
load_env_file()


# CẤU HÌNH HỆ THỐNG: hầu hết đọc từ biến môi trường (.env) kèm giá trị mặc định.
# =========================================================
# CONFIG
# =========================================================

# HOST 0.0.0.0: lắng nghe mọi card mạng; WEB_PORT: cổng web (mặc định 5000).
HOST = "0.0.0.0"
WEB_PORT = int(os.getenv("PORT", "5000"))

# IS_PRODUCTION: True khi FLASK_ENV=production -> áp dụng kiểm tra bảo mật nghiêm ngặt hơn.
IS_PRODUCTION = os.getenv("FLASK_ENV", "development") == "production"

# SECRET_KEY: khóa ký session cookie + CSRF token.
#   Production mà thiếu khóa -> dừng chương trình; dev -> sinh khóa tạm (session mất khi restart).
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

# Mật khẩu KHÔNG lưu dạng rõ: chỉ lưu hash (werkzeug, mặc định scrypt) trong .env.
# ADMIN_PASSWORD_HASH / USER_PASSWORD_HASH: hash mật khẩu của 2 tài khoản.
ADMIN_PASSWORD_HASH = os.getenv("ADMIN_PASSWORD_HASH", "").strip()
USER_PASSWORD_HASH = os.getenv("USER_PASSWORD_HASH", "").strip()

# Thiếu hash: production -> báo lỗi; dev -> dùng mật khẩu mặc định (chỉ để thử nghiệm).
if not ADMIN_PASSWORD_HASH:
    if IS_PRODUCTION:
        raise RuntimeError("ADMIN_PASSWORD_HASH chưa được set trong .env.")
    ADMIN_PASSWORD_HASH = generate_password_hash("admin123")
    print("[WARN] ADMIN_PASSWORD_HASH chưa set — dev fallback: admin / admin123")

if not USER_PASSWORD_HASH:
    if IS_PRODUCTION:
        raise RuntimeError("USER_PASSWORD_HASH chưa được set trong .env.")
    USER_PASSWORD_HASH = generate_password_hash("user123")
    print("[WARN] USER_PASSWORD_HASH chưa set — dev fallback: user / user123")

# DUMMY_PASSWORD_HASH: hash giả để vẫn chạy check_password_hash khi username sai ->
# thời gian phản hồi giống nhau, chống dò tên đăng nhập (timing attack / user enumeration).
DUMMY_PASSWORD_HASH = generate_password_hash(secrets.token_urlsafe(32))

# Cấu hình Firebase Realtime Database + khóa dịch vụ (service account).
# =========================================================
# FIREBASE
# =========================================================

# FIREBASE_DATABASE_URL: địa chỉ Realtime Database.
FIREBASE_DATABASE_URL = os.getenv(
    "FIREBASE_DATABASE_URL",
    "https://myiot-84981-default-rtdb.firebaseio.com/",
)

# FIREBASE_KEY_PATH: file khóa JSON; đường dẫn tương đối sẽ nối với BASE_DIR.
firebase_path_env = os.getenv(
    "FIREBASE_KEY_PATH",
    "firebase_key.json",
).strip()

if not os.path.isabs(firebase_path_env):
    FIREBASE_KEY_PATH = os.path.join(BASE_DIR, firebase_path_env)
else:
    FIREBASE_KEY_PATH = firebase_path_env

# FIREBASE_CREDENTIAL_JSON: nội dung khóa dạng chuỗi JSON (tiện khi deploy cloud, ưu tiên hơn file).
FIREBASE_CREDENTIAL_JSON = os.getenv(
    "FIREBASE_CREDENTIAL_JSON",
    "",
).strip()

# --- Cấu hình MQTT (giao tiếp với ESP32) ---
# MQTT_HOST/PORT: broker (8883 = cổng MQTT over TLS); USERNAME/PASSWORD: tài khoản broker;
# MQTT_TLS: bật mã hóa TLS.
# MQTT
MQTT_HOST = os.getenv("MQTT_HOST", "").strip()
MQTT_PORT = int(os.getenv("MQTT_PORT", "8883"))
MQTT_USERNAME = os.getenv("MQTT_USERNAME", "").strip()
MQTT_PASSWORD = os.getenv("MQTT_PASSWORD", "").strip()
MQTT_TLS = os.getenv("MQTT_TLS", "true").lower() == "true"

# Các topic MQTT: SENSOR = ESP32 gửi dữ liệu lên; ALARM_SET = server gửi lệnh bật/tắt còi;
# STATUS = server báo online (retain).
TOPIC_SENSOR = os.getenv("TOPIC_SENSOR", "smartroom/sensor")
TOPIC_ALARM_SET = os.getenv("TOPIC_ALARM_SET", "smartroom/alarm/set")
TOPIC_STATUS = os.getenv("TOPIC_STATUS", "smartroom/status")

# GAS_THRESHOLD: ngưỡng gas (hiện chưa dùng trực tiếp trong logic fusion).
# FIRE_GAS_THRESHOLD: ngưỡng gas coi là "gas cao" khi hợp nhất với lửa/khói (0 = tắt).
# INTRUSION_ENABLED: bật chức năng xác nhận đột nhập (radar + camera).
# AUTO_ALARM_ENABLED: cho phép tự động bật/tắt còi phần cứng.
GAS_THRESHOLD = int(os.getenv("GAS_THRESHOLD", "1000"))
FIRE_GAS_THRESHOLD = int(os.getenv("FIRE_GAS_THRESHOLD", "0"))
INTRUSION_ENABLED = os.getenv("INTRUSION_ENABLED", "false").lower() == "true"
AUTO_ALARM_ENABLED = os.getenv("AUTO_ALARM_ENABLED", "false").lower() == "true"

# FUSION_WINDOW_SECONDS (3.0s): CỬA SỔ TƯƠNG QUAN - hai nguồn (cảm biến & AI) phải cập nhật
#   cách nhau tối đa 3.0 giây mới coi là cùng một sự kiện.
# OFFLINE_TIMEOUT_SECONDS: quá 30s không có dữ liệu cảm biến -> coi cảm biến offline.
FUSION_WINDOW_SECONDS = float(os.getenv("FUSION_WINDOW_SECONDS", "3.0"))
OFFLINE_TIMEOUT_SECONDS = int(os.getenv("OFFLINE_TIMEOUT_SECONDS", "30"))

# Nguồn camera: "esp32" (stream URL), "webcam" (laptop), hoặc "video" (file test).
# CAMERA_INDEX: số thứ tự webcam; VIDEO_FILE/VIDEO_LOOP: file video và có lặp lại không;
# CAMERA_STREAM_URL: URL stream của ESP32-CAM.
CAMERA_SOURCE = os.getenv("CAMERA_SOURCE", "esp32").strip().lower()
CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", "0"))
VIDEO_FILE = os.getenv("VIDEO_FILE", "smoke_test.mp4").strip()
VIDEO_LOOP = os.getenv("VIDEO_LOOP", "true").strip().lower() == "true"
CAMERA_STREAM_URL = os.getenv("CAMERA_STREAM_URL", "").strip()
# Kiểm tra giá trị hợp lệ ngay lúc khởi động để báo lỗi sớm.
if CAMERA_SOURCE not in ("webcam", "esp32", "video"):
    raise ValueError("CAMERA_SOURCE must be webcam, esp32 or video")

# --- YOLOv8 nhận diện người ---
# PERSON_ENABLED: bật/tắt; YOLO_MODEL_PATH: file trọng số; YOLO_CONFIDENCE: ngưỡng tin cậy;
# YOLO_IMG_SIZE: kích thước ảnh đưa vào mạng (nhỏ -> nhanh); AI_FRAME_SKIP: xử lý 1 trong N khung;
# AI_RECONNECT_SECONDS: chờ trước khi kết nối lại camera; AI_STALE_SECONDS: kết quả AI cũ hơn
# ngưỡng này (6s) bị coi là "hết hạn".
# YOLOv8 Person Detection
PERSON_ENABLED = os.getenv("PERSON_ENABLED", "true").strip().lower() == "true"
YOLO_MODEL_PATH = os.getenv("YOLO_MODEL_PATH", "yolov8n.pt").strip()
YOLO_CONFIDENCE = float(os.getenv("YOLO_CONFIDENCE", "0.50"))
YOLO_IMG_SIZE = int(os.getenv("YOLO_IMG_SIZE", "320"))
AI_FRAME_SKIP = max(1, int(os.getenv("AI_FRAME_SKIP", "1")))
AI_RECONNECT_SECONDS = float(os.getenv("AI_RECONNECT_SECONDS", "3.0"))
AI_STALE_SECONDS = float(os.getenv("AI_STALE_SECONDS", "6.0"))

# --- Smart Security (vùng ROI + ByteTrack) ---
# TRACKER_CONFIG: cấu hình bộ theo dõi (ByteTrack).
# SECURITY_DWELL_SECONDS (3.0s): người ở trong vùng ROI liên tục đủ thời gian này -> INTRUSION_ALERT.
# TRACK_LOST_RESET_SECONDS (1.5s): mất dấu track quá lâu thì reset bộ đếm dwell.
# SECURITY_ZONE_MIN_OVERLAP: tỷ lệ diện tích khung người nằm trong ROI tối thiểu để tính là "trong vùng".
# SECURITY_ZONE_PATH: file JSON lưu ROI.
SMART_SECURITY_ENABLED = os.getenv("SMART_SECURITY_ENABLED", "true").lower() == "true"
TRACKER_CONFIG = os.getenv("TRACKER_CONFIG", "bytetrack.yaml").strip()
SECURITY_DWELL_SECONDS = max(0.5, float(os.getenv("SECURITY_DWELL_SECONDS", "3.0")))
TRACK_LOST_RESET_SECONDS = max(0.1, float(os.getenv("TRACK_LOST_RESET_SECONDS", "1.5")))
SECURITY_ZONE_MIN_OVERLAP = min(1.0, max(0.05, float(os.getenv("SECURITY_ZONE_MIN_OVERLAP", "0.25"))))
SECURITY_ZONE_PATH = os.path.join(BASE_DIR, "security_zone.json")

# --- Mô hình lửa/khói ---
# FIRE_MODEL_PATH: file .pt (để trống = tắt); FIRE_CONFIDENCE / SMOKE_CONFIDENCE: ngưỡng tin cậy;
# FIRE_INFERENCE_EVERY: cứ N khung mới chạy 1 lần để tiết kiệm CPU.
FIRE_MODEL_PATH = os.getenv("FIRE_MODEL_PATH", "").strip()
FIRE_CONFIDENCE = float(os.getenv("FIRE_CONFIDENCE", "0.55"))
FIRE_IMG_SIZE = int(os.getenv("FIRE_IMG_SIZE", "320"))
FIRE_INFERENCE_EVERY = max(1, int(os.getenv("FIRE_INFERENCE_EVERY", "3")))
SMOKE_CONFIDENCE = float(os.getenv("SMOKE_CONFIDENCE", "0.30"))
# Bỏ phiếu theo thời gian (temporal voting): trong FIRE_VOTE_WINDOW lần phân tích gần nhất,
# cần ít nhất FIRE_VOTE_MIN lần phát hiện mới kết luận có lửa/khói -> giảm báo giả.
FIRE_VOTE_WINDOW = max(1, int(os.getenv("FIRE_VOTE_WINDOW", "5")))
FIRE_VOTE_MIN = max(1, int(os.getenv("FIRE_VOTE_MIN", "3")))
# FIRE_VOTE_MIN không thể lớn hơn cửa sổ bỏ phiếu.
if FIRE_VOTE_MIN > FIRE_VOTE_WINDOW:
    raise ValueError("FIRE_VOTE_MIN must be <= FIRE_VOTE_WINDOW")
# FIRE_CONFIRM_FRAMES: số khung xác nhận (khai báo cấu hình); FIRE_CLASS_*_IDS: ép ID class
# lửa/khói thủ công (nếu nhãn mô hình không chuẩn).
FIRE_CONFIRM_FRAMES = max(1, int(os.getenv("FIRE_CONFIRM_FRAMES", "2")))
FIRE_CLASS_FIRE_IDS = os.getenv("FIRE_CLASS_FIRE_IDS", "").strip()
FIRE_CLASS_SMOKE_IDS = os.getenv("FIRE_CLASS_SMOKE_IDS", "").strip()

# --- Sự kiện / Telegram / Firebase Storage ---
# EVENT_LOG_ENABLED: bật ghi log sự kiện; EVENT_TEST_ENABLED: cho phép endpoint test;
# EVENT_RECOVERY_SECONDS (12s): hết nguy hiểm liên tục đủ thời gian này -> sự kiện TỰ PHỤC HỒI (recovered);
# EVENT_LOCAL_DIR: thư mục lưu sự kiện/ảnh bằng chứng cục bộ.
EVENT_LOG_ENABLED = os.getenv("EVENT_LOG_ENABLED", "true").lower() == "true"
EVENT_TEST_ENABLED = os.getenv("EVENT_TEST_ENABLED", "false").lower() == "true"
EVENT_RECOVERY_SECONDS = max(2.0, float(os.getenv("EVENT_RECOVERY_SECONDS", "12")))
EVENT_LOCAL_DIR = os.path.join(BASE_DIR, "event_data")
# Telegram Bot: bật/tắt, token bot, chat id nhận tin, có cho gửi video không; bucket lưu ảnh bằng chứng.
TELEGRAM_ENABLED = os.getenv("TELEGRAM_ENABLED", "false").lower() == "true"
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
TELEGRAM_ALLOW_VIDEO = os.getenv("TELEGRAM_ALLOW_VIDEO", "false").lower() == "true"
FIREBASE_STORAGE_BUCKET = os.getenv("FIREBASE_STORAGE_BUCKET", "").strip()


# KHỞI TẠO FLASK + BẢO MẬT WEB
# =========================================================
# FLASK
# =========================================================

# Tạo ứng dụng Flask và gán secret_key để ký session.
app = Flask(__name__)
app.secret_key = SECRET_KEY

# Cờ cookie Secure: chỉ gửi cookie qua HTTPS (bật khi deploy HTTPS).
SESSION_COOKIE_SECURE = os.getenv("SESSION_COOKIE_SECURE", "false").lower() == "true"

# HTTPONLY: JavaScript không đọc được cookie; SAMESITE=Lax: giảm CSRF từ site khác.
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=SESSION_COOKIE_SECURE,
)

# Cảnh báo nếu production mà cookie chưa Secure.
if IS_PRODUCTION and not SESSION_COOKIE_SECURE:
    print("[WARN] Production nhưng SESSION_COOKIE_SECURE=false. "
          "Local HTTP thì bình thường; deploy HTTPS nên đặt true.")

# LoginManager: login_view='login' -> chưa đăng nhập sẽ bị chuyển tới route /login.
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "login"

# Bật bảo vệ CSRF toàn app: mọi request POST phải kèm CSRF token hợp lệ.
csrf = CSRFProtect(app)

# Rate limit theo IP (get_remote_address). Không đặt giới hạn mặc định; chỉ áp cho /login (xem bên dưới).
if LIMITER_AVAILABLE:
    limiter = Limiter(get_remote_address, app=app, default_limits=[])
else:
    limiter = None
    print("[WARN] flask-limiter chưa cài (pip install flask-limiter). "
          "Route /login sẽ không có rate limit.")


# TRẠNG THÁI TOÀN CỤC (dùng chung giữa nhiều luồng)
# =========================================================
# GLOBAL STATE - AIoT PHASE 1
# =========================================================

# mqtt_client: đối tượng MQTT; firebase_enabled: cờ Firebase đã sẵn sàng.
# data_lock: khóa bảo vệ các dict trạng thái; frame_lock: khóa bảo vệ ảnh JPEG mới nhất.
# latest_ai_jpeg: khung hình đã vẽ kết quả AI (dạng bytes JPEG) để stream ra web.
# yolo_model / fire_model: mô hình người / lửa-khói (nạp trong yolo_worker).
mqtt_client = None
firebase_enabled = False

data_lock = threading.Lock()
frame_lock = threading.Lock()
latest_ai_jpeg = None
yolo_model = None
fire_model = None

# sensor_state: dữ liệu cảm biến mới nhất (nhiệt độ, độ ẩm, gas lọc/thô, radar LD2410:
# presence, moving/stationary + khoảng cách + năng lượng, radar_connected, thời điểm cập nhật).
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

# ai_state: kết quả AI mới nhất (có người, lửa, khói + độ tin cậy, FPS, thời gian suy luận ms,
# thời điểm cập nhật của AI và riêng của mô hình lửa/khói).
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

# fusion_state: kết quả hợp nhất (sensor fusion). Các giá trị: NORMAL/WARNING/SUSPECTED/
# ALERT/CONFIRMED/OFFLINE/UNAVAILABLE/DISABLED.
fusion_state = {
    "intrusion_state": "NORMAL",
    "fire_state": "NORMAL",
    "intrusion_confirmed": False,
    "fire_confirmed": False,
    "overall_state": "NORMAL",
    "last_evaluation": None,
}

# system_state: trạng thái hệ thống/cờ cấu hình (manual_off = người dùng tắt còi tay,
# kết nối MQTT/Firebase/camera, AI có chạy không + thông báo lỗi tương ứng...).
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
    "event_log_enabled": EVENT_LOG_ENABLED,
    "event_test_enabled": EVENT_TEST_ENABLED,
    "telegram_enabled": TELEGRAM_ENABLED,
}

# security_state: trạng thái Smart Security (armed = đã bật giám sát, zone = ROI [x1,y1,x2,y2]
# chuẩn hóa 0..1, status = DISARMED/NO_ZONE/CLEAR/OBSERVING/INTRUSION_ALERT/OFFLINE/DISABLED,
# danh sách ID người đang theo dõi / trong vùng, dwell_seconds = thời gian lưu lại).
# security_entries: {track_id: (thời điểm vào vùng, lần cuối thấy)} dùng tính dwell time.
security_state = {
    "enabled": SMART_SECURITY_ENABLED,
    "armed": False,
    "zone": None,
    "status": "DISARMED" if SMART_SECURITY_ENABLED else "DISABLED",
    "tracked_ids": [],
    "inside_ids": [],
    "people_count": 0,
    "tracked_count": 0,
    "inside_count": 0,
    "dwell_seconds": 0.0,
    "dwell_threshold": SECURITY_DWELL_SECONDS,
    "zone_min_overlap": SECURITY_ZONE_MIN_OVERLAP,
    "last_update_ts": 0.0,
}
security_entries = {}


# validate_security_zone(zone): kiểm tra ROI hợp lệ.
#   zone: list/tuple 4 số [x1,y1,x2,y2] trong khoảng 0..1, cạnh tối thiểu 0.05.
#   Trả về: list 4 số đã làm tròn 5 chữ số; sai thì raise ValueError.
def validate_security_zone(zone):
    if not isinstance(zone, (list, tuple)) or len(zone) != 4:
        raise ValueError("Zone must be an array of 4 numbers")
    # Loại bool (vì bool là con của int trong Python) và mọi giá trị không phải số.
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in zone):
        raise ValueError("Zone coordinates must be numbers")
    import math
    vals = [float(v) for v in zone]
    x1, y1, x2, y2 = vals
    # isfinite loại NaN/Inf; tọa độ phải nằm trong [0,1].
    if not all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in vals):
        raise ValueError("Zone coordinates must be between 0 and 1")
    # ROI quá nhỏ (<5% mỗi chiều) bị từ chối.
    if x2 - x1 < 0.05 or y2 - y1 < 0.05:
        raise ValueError("Zone size is too small")
    return [round(v, 5) for v in vals]


# load_saved_security_zone(): đọc ROI đã lưu từ security_zone.json lúc khởi động.
#   Không tham số, không trả về; file lỗi thì bỏ qua và in cảnh báo.
def load_saved_security_zone():
    if not os.path.isfile(SECURITY_ZONE_PATH):
        return
    try:
        with open(SECURITY_ZONE_PATH, "r", encoding="utf-8") as file:
            zone = validate_security_zone(json.load(file).get("zone"))
        # Ghi ROI vào trạng thái chung dưới data_lock để an toàn đa luồng.
        with data_lock:
            security_state["zone"] = zone
        print("[SECURITY] Saved ROI loaded")
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        print(f"[SECURITY] Ignoring invalid ROI file: {exc}")


# save_security_zone(zone): lưu ROI ra file. Ghi vào file .tmp rồi os.replace (atomic)
#   -> tránh file hỏng nếu mất điện giữa chừng. zone: ROI (hoặc None). Không trả về.
def save_security_zone(zone):
    temp = SECURITY_ZONE_PATH + ".tmp"
    try:
        with open(temp, "w", encoding="utf-8") as file:
            json.dump({"zone": zone}, file)
        os.replace(temp, SECURITY_ZONE_PATH)
    # Luôn dọn file tạm nếu còn sót.
    finally:
        if os.path.exists(temp):
            os.remove(temp)


# reset_security_tracking(offline=False): xóa toàn bộ dữ liệu theo dõi/dwell và đặt lại status.
#   offline=True: camera mất kết nối -> status OFFLINE (nếu đang armed).
def reset_security_tracking(offline=False):
    with data_lock:
        security_entries.clear()
        # Đặt lại bộ đếm; status chọn theo thứ tự ưu tiên: OFFLINE > DISARMED > NO_ZONE > CLEAR.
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


# security_zone_overlap_ratio(box, zone, frame_shape): tỷ lệ diện tích khung người nằm trong ROI.
#   box: [x1,y1,x2,y2] (pixel); zone: ROI chuẩn hóa 0..1; frame_shape: shape ảnh (h,w,...).
#   Trả về: float 0..1 = diện tích giao / diện tích khung người.
def security_zone_overlap_ratio(box, zone, frame_shape):
    if zone is None or box is None or len(box) != 4:
        return 0.0
    height, width = frame_shape[:2]
    if width <= 0 or height <= 0:
        return 0.0
    bx1, by1, bx2, by2 = (float(v) for v in box)
    if bx2 <= bx1 or by2 <= by1:
        return 0.0
    # Đổi ROI từ tọa độ chuẩn hóa sang pixel theo kích thước khung hình.
    zx1, zy1, zx2, zy2 = (
        float(zone[0]) * width, float(zone[1]) * height,
        float(zone[2]) * width, float(zone[3]) * height,
    )
    # Tính chiều rộng/cao vùng giao nhau (giao của 2 hình chữ nhật), rồi chia cho diện tích box.
    inter_w = max(0.0, min(bx2, zx2) - max(bx1, zx1))
    inter_h = max(0.0, min(by2, zy2) - max(by1, zy1))
    return max(0.0, min(1.0, inter_w * inter_h / ((bx2 - bx1) * (by2 - by1))))


# security_person_inside(box, zone, frame_shape): True nếu người nằm trong ROI
#   (tỷ lệ chồng lấn >= SECURITY_ZONE_MIN_OVERLAP).
def security_person_inside(box, zone, frame_shape):
    return zone is not None and security_zone_overlap_ratio(box, zone, frame_shape) >= SECURITY_ZONE_MIN_OVERLAP


# update_security_tracking: THUẬT TOÁN DWELL TIME TRONG ROI.
#   tracks: list {"id","box"} từ ByteTrack; frame_shape: shape khung; now: thời gian monotonic
#   (mặc định lấy hiện tại); detected_count: tổng số người YOLO phát hiện (kể cả chưa có ID).
#   Trả về: bản sao dict security_state sau cập nhật.
#   Ý tưởng: mỗi track_id trong ROI có (thời điểm vào, lần cuối thấy). Nếu ở trong vùng đủ
#   SECURITY_DWELL_SECONDS (3.0s) -> INTRUSION_ALERT.
def update_security_tracking(tracks, frame_shape, now=None, detected_count=None):
    current = time.monotonic() if now is None else now
    with data_lock:
        security_state["last_update_ts"] = time.time()
        zone = security_state["zone"]
        armed = security_state["armed"]
        # ids: mọi ID đang được theo dõi; inside: các ID nằm trong ROI ở khung này.
        ids = set()
        inside = set()
        for item in tracks:
            # Bỏ qua box chưa có ID (tracker chưa gán).
            track_id = item.get("id")
            if track_id is None:
                continue
            track_id = int(track_id)
            ids.add(track_id)
            box = item["box"]
            # Nếu người ở trong ROI: ghi nhớ/gia hạn thời điểm.
            if security_person_inside(box, zone, frame_shape):
                inside.add(track_id)
                # Nếu vừa thấy gần đây (<= TRACK_LOST_RESET_SECONDS) thì GIỮ thời điểm vào, chỉ cập nhật lần cuối thấy;
                # ngược lại coi như vào vùng lần mới (bắt đầu đếm lại).
                if track_id in security_entries and current - security_entries[track_id][1] <= TRACK_LOST_RESET_SECONDS:
                    security_entries[track_id] = (security_entries[track_id][0], current)
                else:
                    security_entries[track_id] = (current, current)
        # Dọn track: đã ra khỏi vùng, hoặc mất dấu quá TRACK_LOST_RESET_SECONDS -> xóa để reset dwell.
        for track_id, (_, last_seen) in list(security_entries.items()):
            if (track_id in ids and track_id not in inside) or current - last_seen > TRACK_LOST_RESET_SECONDS:
                del security_entries[track_id]
        # Chưa armed hoặc chưa có ROI thì không đếm dwell.
        if not armed or zone is None:
            security_entries.clear()
        # dwell = thời gian ở trong vùng lâu nhất trong số những người đang ở trong ROI.
        dwell = max((current - security_entries[i][0] for i in inside if i in security_entries), default=0.0)
        # Xác định status theo thứ tự ưu tiên: DISABLED > DISARMED > NO_ZONE > INTRUSION_ALERT > OBSERVING > CLEAR.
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
        # Cập nhật security_state; people_count = max(số ID, số người YOLO phát hiện).
        security_state.update({
            "status": status, "tracked_ids": sorted(ids), "inside_ids": sorted(inside),
            "people_count": max(len(ids), int(detected_count)) if detected_count is not None else len(ids),
            "tracked_count": len(ids), "inside_count": len(inside),
            "dwell_seconds": round(max(0.0, dwell), 2),
        })
        return dict(security_state)


# draw_security_overlay(frame, security): vẽ khung ROI (đỏ khi báo động, xanh khi bình thường)
#   và dòng trạng thái SECURITY lên ảnh. Trả về chính frame đã vẽ.
def draw_security_overlay(frame, security):
    h, w = frame.shape[:2]
    zone = security.get("zone")
    if zone:
        x1, y1, x2, y2 = (int(zone[0] * w), int(zone[1] * h), int(zone[2] * w), int(zone[3] * h))
        alarm = security.get("status") == "INTRUSION_ALERT"
        color = (30, 35, 245) if alarm else (235, 190, 25)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, "SECURITY ZONE", (x1 + 4, max(18, y1 + 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    status = security.get("status", "DISARMED")
    color = (30, 35, 245) if status == "INTRUSION_ALERT" else (40, 215, 215)
    label = f"SECURITY: {status.replace('_', ' ')} | IN ZONE: {security.get('inside_count', 0)}"
    cv2.putText(frame, label, (20, max(145, h - 20)), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, color, 2, cv2.LINE_AA)
    return frame


# Nạp ROI đã lưu ngay khi module khởi động.
load_saved_security_zone()

# calculate_risk_score(gas, presence): điểm rủi ro 0..100 hiển thị trên dashboard.
#   Gas đóng góp tối đa 70 điểm (gas/20), có người +30 điểm. Trả về int.
def calculate_risk_score(gas, presence):
    gas_score = min(70, int(gas / 20))
    presence_score = 30 if presence else 0
    return min(100, gas_score + presence_score)


# get_sensor_data_snapshot(): chụp một bản sao nhất quán của toàn bộ trạng thái (sensor, ai,
#   fusion, system, security) dưới data_lock. Trả về dict dùng cho API /sensor_data, SSE, Firebase, sự kiện.
def get_sensor_data_snapshot():
    with data_lock:
        sensor = dict(sensor_state)
        ai = dict(ai_state)
        fusion = dict(fusion_state)
        system = dict(system_state)
        security = {key: value for key, value in security_state.items()
                    if key not in ("tracked_ids", "inside_ids")}

    # Ánh xạ trạng thái fusion sang nhãn "cũ" (legacy) cho giao diện: NORMAL/WARNING/DANGER/OFFLINE.
    legacy_status = {
        "NORMAL": "NORMAL",
        "WARNING": "WARNING",
        "SUSPECTED": "WARNING",
        "ALERT": "DANGER",
        "CONFIRMED": "DANGER",
        "OFFLINE": "OFFLINE",
    }.get(fusion["overall_state"], "OFFLINE")

    # Gói dữ liệu trả về: các trường phẳng (tương thích cũ) + các khối chi tiết sensor/ai/fusion/system/security.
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

# FIREBASE
# =========================================================
# FIREBASE
# =========================================================

# init_firebase(): khởi tạo Firebase Admin SDK một lần, đặt cờ firebase_enabled.
#   Ưu tiên khóa JSON trong biến môi trường, sau đó tới file. Lỗi thì tắt Firebase nhưng app vẫn chạy.
def init_firebase():
    global firebase_enabled

    try:
        # Nếu đã khởi tạo trước đó thì chỉ bật cờ rồi thoát.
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


# save_latest_to_firebase(): ghi trạng thái mới nhất lên sensor_data/latest (ghi đè).
#   Gọi mỗi lần nhận dữ liệu cảm biến; lỗi mạng chỉ in log, không làm sập luồng MQTT.
def save_latest_to_firebase():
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

# SENSOR + AI + SENSOR FUSION
# =========================================================
# SENSOR + AI + SENSOR FUSION LOGIC
# =========================================================

# publish_alarm(value): gửi lệnh còi ("on"/"off") qua MQTT topic TOPIC_ALARM_SET (QoS 1).
#   Trả về True nếu gửi thành công, False nếu chưa kết nối/lỗi.
def publish_alarm(value):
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


# evaluate_fusion(): TRÁI TIM CỦA SENSOR FUSION - hợp nhất cảm biến + AI để ra trạng thái.
#   Không tham số, không trả về; cập nhật fusion_state và tự động bật/tắt còi khi trạng thái đổi.
def evaluate_fusion():
    now_ts = time.time()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Lấy các mốc thời gian & cờ sẵn sàng dưới khóa để đọc nhất quán.
    with data_lock:
        sensor_ts = sensor_state["last_update_ts"]
        ai_ts = ai_state["last_update_ts"]
        fire_ai_ts = ai_state["fire_last_update_ts"]
        camera_ready = bool(system_state["camera_connected"])
        fire_model_ready = bool(system_state["fire_model_enabled"])

        # "Tươi" (fresh): dữ liệu còn mới. Cảm biến: trong OFFLINE_TIMEOUT_SECONDS; AI: camera đang nối và
        # kết quả trong AI_STALE_SECONDS. Dữ liệu cũ bị bỏ qua để tránh quyết định dựa trên thông tin lỗi thời.
        sensor_fresh = sensor_ts > 0 and 0 <= now_ts - sensor_ts <= OFFLINE_TIMEOUT_SECONDS
        ai_fresh = camera_ready and ai_ts > 0 and 0 <= now_ts - ai_ts <= AI_STALE_SECONDS
        fire_ai_fresh = (
            camera_ready and fire_model_ready and fire_ai_ts > 0
            and 0 <= now_ts - fire_ai_ts <= AI_STALE_SECONDS
        )
        # presence: radar thấy người (đã có giữ 60s); gas_high: gas vượt FIRE_GAS_THRESHOLD (nếu ngưỡng > 0).
        presence = sensor_fresh and bool(sensor_state["presence"])
        gas_high = (
            sensor_fresh and FIRE_GAS_THRESHOLD > 0
            and int(sensor_state["gas"]) >= FIRE_GAS_THRESHOLD
        )
        # person: AI thấy người; visual_fire/visual_smoke: AI thấy lửa/khói (chỉ khi mô hình lửa đang tươi).
        person = ai_fresh and PERSON_ENABLED and bool(ai_state["person_detected"])
        visual_fire = fire_ai_fresh and bool(ai_state["fire_detected"])
        visual_smoke = fire_ai_fresh and bool(ai_state["smoke_detected"])
        # same_event_window: thời điểm cập nhật cảm biến và AI lửa chênh nhau <= FUSION_WINDOW_SECONDS (3.0s)
        # -> cùng một sự kiện (tương quan thời gian).
        same_event_window = (sensor_fresh and fire_ai_fresh and
                             abs(sensor_ts - fire_ai_ts) <= FUSION_WINDOW_SECONDS)

        # Đột nhập xác nhận: radar có người VÀ camera thấy người, trong cửa sổ tương quan 3.0s.
        intrusion_confirmed = (
            INTRUSION_ENABLED and presence and person
            and abs(sensor_ts - ai_ts) <= FUSION_WINDOW_SECONDS
        )
        # Cháy xác nhận: gas cao VÀ (lửa hoặc khói nhìn thấy) VÀ cùng cửa sổ thời gian.
        fire_confirmed = bool(gas_high and (visual_fire or visual_smoke) and same_event_window)

        # Trạng thái đột nhập: DISABLED > CONFIRMED > SUSPECTED (chỉ một nguồn thấy) > NORMAL.
        if not INTRUSION_ENABLED:
            intrusion_state = "DISABLED"
        elif intrusion_confirmed:
            intrusion_state = "CONFIRMED"
        elif presence or person:
            intrusion_state = "SUSPECTED"
        else:
            intrusion_state = "NORMAL"

        # Trạng thái cháy: CONFIRMED > ALERT (chỉ thấy lửa) > WARNING (khói hoặc gas cao) > UNAVAILABLE > NORMAL.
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

        # Trạng thái tổng: CONFIRMED > ALERT > WARNING > OFFLINE > NORMAL (lấy mức nghiêm trọng nhất).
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

        # Lưu trạng thái cũ để phát hiện thay đổi, rồi ghi toàn bộ kết quả vào fusion_state.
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
        # Hết nguy hiểm thì tự xóa cờ tắt còi thủ công, để lần báo động sau còi kêu lại bình thường.
        if overall_state not in ("ALERT", "CONFIRMED"):
            system_state["manual_off"] = False
        manual_off = system_state["manual_off"]

    # Chỉ xử lý khi trạng thái tổng THAY ĐỔI (tránh gửi lệnh còi lặp lại).
    # Vào ALERT/CONFIRMED -> bật còi (trừ khi người dùng đã tắt tay); thoát -> tắt còi.
    # Chế độ video test không điều khiển còi thật.
    if previous_overall != overall_state:
        print(f"[FUSION] intrusion={intrusion_state} | fire={fire_state} | overall={overall_state}")
        if AUTO_ALARM_ENABLED and CAMERA_SOURCE != "video":
            was_alarm = previous_overall in ("ALERT", "CONFIRMED")
            is_alarm = overall_state in ("ALERT", "CONFIRMED")
            if is_alarm and not was_alarm:
                publish_alarm("off" if manual_off else "on")
            elif was_alarm and not is_alarm:
                publish_alarm("off")


# update_ai_state(...): cập nhật ai_state từ kết quả suy luận của yolo_worker rồi gọi evaluate_fusion().
#   Tham số (keyword-only): person_detected/confidence, fire_detected/confidence,
#   smoke_detected/confidence, fire_last_update_ts, fps, inference_ms. Không trả về.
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


# handle_sensor_payload(payload): xử lý bản tin MQTT từ ESP32.
#   payload: dict JSON (temperature/temp, humidity, gas_filtered/gas, gas_raw, presence/motion, radar...).
#   Chuẩn hóa kiểu dữ liệu, cập nhật sensor_state, chạy fusion và lưu Firebase.
def handle_sensor_payload(payload):
    try:
        with data_lock:
            current_humidity = sensor_state["humidity"]

        temp = float(payload.get("temperature", payload.get("temp", 0)))
        humidity = float(payload.get("humidity", current_humidity))
        gas = int(payload.get("gas_filtered", payload.get("gas", 0)))
        gas_raw = int(payload.get("gas_raw", gas))
        raw_presence = bool(payload.get("presence", payload.get("motion", 0)))

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        now_ts = time.time()

        # Giữ trạng thái hiện diện (presence hold): nhớ lần cuối radar thấy người, coi là còn người trong 60s.
        with data_lock:
            if raw_presence:
                sensor_state["presence_last_ts"] = now_ts
            HOLD_SECONDS = 60.0
            held_presence = (now_ts - sensor_state.get("presence_last_ts", 0)) <= HOLD_SECONDS

            # Ghi toàn bộ số liệu cảm biến vào sensor_state (dưới khóa).
            sensor_state["temperature"] = temp
            sensor_state["humidity"] = humidity
            sensor_state["gas"] = gas
            sensor_state["gas_raw"] = gas_raw
            sensor_state["presence"] = held_presence
            sensor_state["moving_target"] = bool(payload.get("moving_target", False))
            sensor_state["stationary_target"] = bool(payload.get("stationary_target", False))
            sensor_state["moving_distance_cm"] = int(payload.get("moving_distance_cm", 0))
            sensor_state["stationary_distance_cm"] = int(payload.get("stationary_distance_cm", 0))
            sensor_state["moving_energy"] = int(payload.get("moving_energy", 0))
            sensor_state["stationary_energy"] = int(payload.get("stationary_energy", 0))
            sensor_state["radar_connected"] = bool(payload.get("radar_connected", False))
            sensor_state["last_update"] = now_str
            sensor_state["last_update_ts"] = now_ts

        # Sau khi có dữ liệu mới: chạy fusion và đẩy bản mới nhất lên Firebase.
        evaluate_fusion()
        save_latest_to_firebase()

    # Payload sai kiểu -> in lỗi; lỗi khác cũng bắt để luồng MQTT không bị chết.
    except (TypeError, ValueError) as e:
        print("Handle sensor payload invalid:", e, payload)
    except Exception as e:
        print("Handle sensor error:", e)


# watchdog_thread(): luồng chó giữ nhà, mỗi 5 giây chạy evaluate_fusion() để phát hiện dữ liệu
#   quá hạn (cảm biến/camera mất kết nối) dù không có bản tin mới.
def watchdog_thread():
    while True:
        time.sleep(5)
        evaluate_fusion()

# MQTT (TLS)
# =========================================================
# MQTT
# =========================================================

# is_valid_mqtt_host(host): kiểm tra host hợp lệ (không rỗng, không là giá trị mẫu, không có tiền tố http/mqtt).
def is_valid_mqtt_host(host):
    if not host:
        return False

    if host in ["your-broker-host", "localhost"]:
        return False

    if host.startswith("http://") or host.startswith("https://") or host.startswith("mqtt://"):
        return False

    return True


# on_connect: callback khi kết nối broker. reason_code = 0 là thành công.
#   Thành công: đánh dấu connected, subscribe TOPIC_SENSOR (QoS 1) và publish trạng thái online (retain).
def on_connect(client, userdata, flags, reason_code, properties=None):
    try:
        # Chuẩn hóa reason_code (paho v1 trả int, v2 trả ReasonCode) về số nguyên.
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


# on_disconnect: mất kết nối broker -> cập nhật cờ để dashboard hiển thị.
def on_disconnect(client, userdata, *args):
    with data_lock:
        system_state["mqtt_connected"] = False
        system_state["mqtt_error"] = "MQTT disconnected"
    print("MQTT disconnected")


# on_message: callback khi nhận bản tin; giải mã UTF-8 -> JSON -> chuyển cho handle_sensor_payload
#   nếu đúng topic cảm biến. Mọi lỗi được bắt để không làm đứng vòng lặp MQTT.
def on_message(client, userdata, msg):
    try:
        payload_text = msg.payload.decode("utf-8")
        payload = json.loads(payload_text)

        if msg.topic == TOPIC_SENSOR:
            handle_sensor_payload(payload)

    except Exception as e:
        print("MQTT message error:", e)


# create_mqtt_client(): tạo client MQTT. Thử API callback v2, nếu paho cũ thì dùng cách cũ.
#   Cấu hình user/password, TLS (CERT_REQUIRED: bắt buộc xác thực chứng chỉ broker) và các callback.
#   Trả về client.
def create_mqtt_client():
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


# mqtt_thread(): luồng nền kết nối MQTT. loop_forever() tự xử lý nhận tin; nếu lỗi thì chờ 5s
#   rồi kết nối lại (vòng while True).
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


# CAMERA + YOLOv8
# =========================================================
# CAMERA + YOLOv8 PERSON DETECTION - AIoT PHASE 2
# =========================================================

# camera_placeholder_svg(): trả về ảnh SVG "NO CAMERA STREAM" khi chưa cấu hình camera.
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


# make_waiting_frame(message): tạo ảnh chờ 960x540 (JPEG bytes) có dòng chữ message; trả None nếu mã hóa lỗi.
def make_waiting_frame(message="WAITING FOR CAMERA / YOLO"):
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


# set_latest_ai_frame(frame): mã hóa khung đã vẽ AI thành JPEG (chất lượng 80) và lưu vào latest_ai_jpeg dưới frame_lock.
def set_latest_ai_frame(frame):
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


# LatestFrameCapture: ĐỌC CAMERA CHỐNG TRỄ.
#   Vấn đề: nếu AI xử lý chậm hơn tốc độ camera, buffer OpenCV tích lũy khung cũ -> hình bị trễ.
#   Giải pháp: một luồng riêng đọc liên tục (xả sạch buffer), chỉ giữ KHUNG MỚI NHẤT + frame_id;
#   luồng AI khi cần sẽ lấy khung mới nhất, bỏ qua các khung cũ.
#   cap: đối tượng cv2.VideoCapture đã mở.
class LatestFrameCapture:
    """Luồng đọc liên tục để xả sạch hàng đợi OpenCV, luôn lấy khung hình mới nhất."""
    # Khởi tạo: lock bảo vệ frame, frame_id tăng dần, ok = camera còn đọc được, stopped = cờ dừng; chạy luồng daemon _reader.
    def __init__(self, cap):
        self.cap = cap
        self.lock = threading.Lock()
        self.frame = None
        self.frame_id = 0
        self.ok = True
        self.stopped = False
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    # _reader (chạy trong luồng riêng): đọc liên tục; lỗi/hết stream -> ok=False và thoát; ngược lại ghi đè frame mới nhất.
    def _reader(self):
        while not self.stopped:
            ok, frame = self.cap.read()
            if not ok or frame is None:
                with self.lock:
                    self.ok = False
                break
            with self.lock:
                self.frame = frame
                self.frame_id += 1
                self.ok = True

    # read_latest(last_id, timeout): chờ khung MỚI HƠN last_id (frame_id khác).
    #   Trả về (ok, frame_copy, frame_id). Hết timeout/camera lỗi -> (False, None, last_id).
    #   Dùng copy() để luồng đọc không ghi đè khi AI đang xử lý.
    def read_latest(self, last_id, timeout=3.0):
        deadline = time.perf_counter() + timeout
        while not self.stopped:
            with self.lock:
                if not self.ok:
                    return False, None, last_id
                if self.frame is not None and self.frame_id != last_id:
                    return True, self.frame.copy(), self.frame_id
            if time.perf_counter() >= deadline:
                return False, None, last_id
            time.sleep(0.005)
        return False, None, last_id

    # release(): dừng luồng đọc và giải phóng camera (nuốt lỗi nếu có).
    def release(self):
        self.stopped = True
        try:
            self.cap.release()
        except Exception:
            pass


# parse_class_ids(raw): đổi chuỗi "0,1,2" thành set số nguyên; chuỗi rỗng -> set rỗng.
def parse_class_ids(raw):
    if not raw:
        return set()
    return {int(part.strip()) for part in raw.split(",") if part.strip()}


# identify_fire_smoke_classes(names): tìm ID class lửa/khói từ names của mô hình (dict hoặc list).
#   Tự nhận theo nhãn (fire/flame/flames, smoke) trừ khi bị ghi đè bởi FIRE_CLASS_*_IDS.
#   Trả về (fire_ids, smoke_ids); cấu hình sai (ID không tồn tại, trùng nhau, không có class) -> ValueError.
def identify_fire_smoke_classes(names):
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


# extract_fire_smoke_predictions(result, fire_ids, smoke_ids): đọc kết quả YOLO của mô hình lửa/khói.
#   Trả về (độ tin cậy lửa cao nhất, độ tin cậy khói cao nhất, danh sách (loại, conf, (x1,y1,x2,y2))).
def extract_fire_smoke_predictions(result, fire_ids, smoke_ids):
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


# temporal_vote(history, min_votes): BỎ PHIẾU THEO THỜI GIAN. history là deque các độ tin cậy gần nhất.
#   Chỉ kết luận khi cửa sổ đã đầy và có >= min_votes lần phát hiện (>0).
#   Trả về (đã xác nhận?, độ tin cậy lớn nhất).
def temporal_vote(history, min_votes):
    if len(history) < history.maxlen:
        return False, 0.0
    values = [float(value) for value in history if value > 0]
    if len(values) < min_votes:
        return False, 0.0
    return True, max(values)


# yolo_worker(): LUỒNG AI CHÍNH (chạy nền). Các bước:
#   1) nạp mô hình người YOLOv8 và mô hình lửa/khói; 2) mở camera (có tự kết nối lại);
#   3) vòng lặp: lấy khung mới nhất -> suy luận (người + ByteTrack, lửa/khói) -> vẽ overlay
#   -> cập nhật ai_state/fusion -> lưu ảnh JPEG để stream.
def yolo_worker():
    global yolo_model, fire_model, latest_ai_jpeg

    # Bước 1a: nạp mô hình YOLO nhận diện người; lỗi thì ghi trạng thái và dừng luồng.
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

    # Bước 1b: nạp mô hình lửa/khói (tùy chọn). Lỗi chỉ tắt tính năng này, hệ thống vẫn chạy.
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

    # Đặt ảnh "đang chờ" làm khung ban đầu cho trang web.
    waiting_jpeg = make_waiting_frame()
    if waiting_jpeg:
        with frame_lock:
            latest_ai_jpeg = waiting_jpeg

    # frame_index: đếm mọi khung đọc được; processed_frames: đếm khung thực sự chạy AI.
    frame_index = 0
    processed_frames = 0
    # VÒNG NGOÀI: mở/kết nối lại camera mỗi khi mất kết nối.
    while True:
        # ESP32 chưa có URL -> đánh dấu camera offline, chờ 2s rồi thử lại.
        if CAMERA_SOURCE == "esp32" and not CAMERA_STREAM_URL:
            with data_lock:
                system_state["camera_connected"] = False
                system_state["ai_error"] = "CAMERA_STREAM_URL chưa cấu hình"
            evaluate_fusion()
            reset_security_tracking(offline=True)
            time.sleep(2)
            continue

        # Chọn nguồn camera: webcam (Windows dùng DirectShow cho nhanh), file video, hoặc ESP32-CAM qua URL.
        if CAMERA_SOURCE == "webcam":
            print(f"[CAMERA] Connecting to laptop webcam index {CAMERA_INDEX}")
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

        # Không mở được camera: cập nhật trạng thái, reset theo dõi và thử lại sau AI_RECONNECT_SECONDS.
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

        # Nguồn trực tiếp (webcam/ESP32): đệm 1 khung + dùng LatestFrameCapture chống trễ. Video file thì đọc tuần tự.
        grabber = None
        if CAMERA_SOURCE != "video":
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            grabber = LatestFrameCapture(cap)

        # Với video: đọc FPS thật (hợp lệ 1-120, mặc định 25) để phát đúng tốc độ gốc.
        video_fps = cap.get(cv2.CAP_PROP_FPS) if CAMERA_SOURCE == "video" else 0.0
        if not (1.0 <= video_fps <= 120.0):
            video_fps = 25.0
        video_interval = 1.0 / video_fps if CAMERA_SOURCE == "video" else 0.0
        next_video_frame_time = time.perf_counter()
        with data_lock:
            system_state["camera_connected"] = True
            system_state["ai_error"] = ""
        print("[CAMERA] Connected")

        # Kết nối xong: reset theo dõi ROI và bộ tracker ByteTrack để không dính ID cũ.
        reset_security_tracking()
        try:
            for tracker in getattr(getattr(yolo_model, "predictor", None), "trackers", []):
                tracker.reset()
        except Exception:
            pass
        # Khởi tạo bộ nhớ đệm bỏ phiếu lửa/khói (deque độ dài FIRE_VOTE_WINDOW) và kết quả lưu tạm,
        # vì mô hình lửa không chạy mọi khung (FIRE_INFERENCE_EVERY).
        fire_history = deque(maxlen=FIRE_VOTE_WINDOW)
        smoke_history = deque(maxlen=FIRE_VOTE_WINDOW)
        fire_cached = False
        smoke_cached = False
        fire_conf_cached = 0.0
        smoke_conf_cached = 0.0
        fire_last_ts = 0.0
        last_loop_time = time.perf_counter()
        last_grabbed_id = 0

        # VÒNG TRONG: xử lý từng khung hình.
        while True:
            # Video: giữ nhịp theo FPS gốc; hết video và VIDEO_LOOP -> tua về đầu và reset bộ nhớ đệm.
            if CAMERA_SOURCE == "video":
                wait = next_video_frame_time - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
                next_video_frame_time = max(next_video_frame_time + video_interval, time.perf_counter())
                ok, frame = cap.read()
                if (not ok or frame is None) and VIDEO_LOOP:
                    if cap.set(cv2.CAP_PROP_POS_FRAMES, 0):
                        ok, frame = cap.read()
                        next_video_frame_time = time.perf_counter()
                        fire_history.clear()
                        smoke_history.clear()
                        fire_cached = smoke_cached = False
                        fire_conf_cached = smoke_conf_cached = 0.0
                        fire_last_ts = 0.0
                        reset_security_tracking()
            # Camera trực tiếp: lấy KHUNG MỚI NHẤT (chống trễ), chờ tối đa 3s.
            else:
                ok, frame, last_grabbed_id = grabber.read_latest(last_grabbed_id, timeout=3.0)

            # Không đọc được khung: đánh dấu offline, giải phóng camera, chờ rồi thoát vòng trong để kết nối lại.
            if not ok or frame is None:
                print("[VIDEO] Video ended/unreadable; retrying..." if CAMERA_SOURCE == "video" else "[CAMERA] Frame read failed; reconnecting...")
                with data_lock:
                    system_state["camera_connected"] = False
                    system_state["ai_error"] = "Camera frame read failed"
                evaluate_fusion()
                reset_security_tracking(offline=True)
                if grabber is not None:
                    grabber.release()
                else:
                    cap.release()
                time.sleep(AI_RECONNECT_SECONDS)
                break

            # Bỏ khung theo AI_FRAME_SKIP (chỉ xử lý 1 trong N khung).
            frame_index += 1
            if frame_index % AI_FRAME_SKIP != 0:
                continue
            processed_frames += 1

            # Chuẩn hóa khung hình về 640x480 (VGA) để đồng bộ cỡ chữ HUD,
            # bounding box và tọa độ Draw Zone giữa ESP32-CAM (320x240) và Webcam.
            if frame.shape[1] != 640 or frame.shape[0] != 480:
                frame = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_LINEAR)

            # Bắt đầu đo thời gian suy luận.
            infer_start = time.perf_counter()
            # annotated: bản sao khung để vẽ kết quả; tracks: người có ID cho ByteTrack; person_boxes: mọi người phát hiện.
            try:
                person_detected = False
                person_confidence = 0.0
                annotated = frame.copy()
                tracks = []
                person_boxes = []
                # SUY LUẬN NGƯỜI: bật Smart Security -> yolo_model.track (YOLOv8 + ByteTrack, persist=True giữ ID giữa
                # các khung); ngược lại chỉ predict. classes=[0] = chỉ lớp 'person'.
                if PERSON_ENABLED and yolo_model is not None:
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
                    # Duyệt các box: lấy độ tin cậy cao nhất, track ID (nếu có) và tọa độ xyxy.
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

                # Cập nhật dwell time trong ROI theo các track; trả về snapshot trạng thái bảo mật.
                security_snapshot = update_security_tracking(
                    tracks, frame.shape, detected_count=len(person_boxes)
                )
                zone = security_snapshot.get("zone")
                armed = security_snapshot.get("armed", False)
                # Vẽ khung người: màu cam khi đã armed và đang ở trong vùng ROI, màu xanh khi ở ngoài.
                for item in person_boxes:
                    x1, y1, x2, y2 = (int(v) for v in item["box"])
                    in_zone = security_person_inside(item["box"], zone, frame.shape)
                    color = (65, 105, 245) if armed and in_zone else (255, 190, 45)
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                    label = f"PERSON {item['confidence']:.0%}"
                    cv2.putText(annotated, label, (x1, max(18, y1 - 7)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.56, color, 2, cv2.LINE_AA)

                # SUY LUẬN LỬA/KHÓI: chỉ chạy mỗi FIRE_INFERENCE_EVERY khung (hoặc lần đầu) để tiết kiệm tài nguyên.
                fire_boxes = []
                if fire_model is not None and (
                    processed_frames % FIRE_INFERENCE_EVERY == 0 or fire_last_ts == 0.0
                ):
                    try:
                        fire_results = fire_model.predict(
                            source=frame, conf=min(FIRE_CONFIDENCE, SMOKE_CONFIDENCE),
                            imgsz=FIRE_IMG_SIZE,
                            classes=sorted(fire_ids | smoke_ids), verbose=False,
                        )
                        # Lọc theo ngưỡng riêng của lửa/khói rồi đưa vào deque bỏ phiếu; temporal_vote cho kết quả cuối (giảm báo giả).
                        fire_conf_raw, smoke_conf_raw, fire_boxes = (
                            extract_fire_smoke_predictions(
                                fire_results[0] if fire_results else None,
                                fire_ids, smoke_ids,
                            )
                        )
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
                    # Lỗi mô hình lửa: tự tắt tính năng, xóa bộ nhớ đệm và ghi lỗi vào system_state.
                    except Exception as e:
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

                # Vẽ khung lửa (đỏ) / khói (cam) lên ảnh.
                for kind, conf, (x1, y1, x2, y2) in fire_boxes:
                    color = (0, 0, 255) if kind == "FIRE" else (0, 180, 255)
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(
                        annotated, f"{kind} {conf:.2f}", (x1, max(18, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA,
                    )

                # Tính FPS và thời gian suy luận (ms) của vòng này.
                now_loop = time.perf_counter()
                elapsed = now_loop - last_loop_time
                fps = 1.0 / elapsed if elapsed > 0 else 0.0
                last_loop_time = now_loop
                inference_ms = (now_loop - infer_start) * 1000.0

                # Đẩy kết quả AI vào trạng thái chung (kích hoạt luôn evaluate_fusion).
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
                # Vẽ HUD: số người, trạng thái lửa/khói, FPS & thời gian AI.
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
                # Vẽ overlay bảo mật và lưu khung JPEG mới nhất cho /video_feed.
                draw_security_overlay(annotated, security_snapshot)
                set_latest_ai_frame(annotated)
            # Lỗi suy luận bất kỳ: ghi vào ai_error, nghỉ 0.2s rồi tiếp tục (không làm chết luồng).
            except Exception as e:
                with data_lock:
                    system_state["ai_error"] = str(e)
                print("[AI] Inference error:", e)
                time.sleep(0.2)


# PHASE 4: GHI SỰ KIỆN / FIREBASE / TELEGRAM
# =========================================================
# PHASE 4: EVENT LOGGING / FIREBASE / TELEGRAM
# =========================================================

# event_snapshot_supplier(snapshot): hàm cung cấp ẢNH BẰNG CHỨNG cho EventManager.
#   Trả về bytes JPEG mới nhất, hoặc None nếu camera offline/kết quả AI quá cũ.
def event_snapshot_supplier(snapshot):
    ai = snapshot.get("ai") or {}
    system = snapshot.get("system") or {}
    ts = float(ai.get("last_update_ts") or 0)
    if not system.get("camera_connected") or ts <= 0 or time.time() - ts > AI_STALE_SECONDS:
        return None
    with frame_lock:
        return bytes(latest_ai_jpeg) if latest_ai_jpeg else None


# firebase_event_writer(event): callback ghi metadata sự kiện lên Firebase (events/<id>).
#   Bỏ các trường trạng thái nội bộ (firebase_status, telegram_status). Ném lỗi nếu Firebase chưa nối
#   để EventManager biết và ghi nhận thất bại.
def firebase_event_writer(event):
    if not firebase_enabled:
        raise RuntimeError("Firebase not connected")
    db.reference("events").child(event["id"]).set({
        k: v for k, v in event.items()
        if k not in ("firebase_status", "telegram_status")
    })


# firebase_image_storage(event, image_path): upload ảnh bằng chứng lên Firebase Storage.
#   Trả về đường dẫn gs://..., hoặc None nếu chưa cấu hình bucket.
def firebase_image_storage(event, image_path):
    if not firebase_enabled or not FIREBASE_STORAGE_BUCKET:
        return None
    from firebase_admin import storage
    bucket = storage.bucket(name=FIREBASE_STORAGE_BUCKET)
    object_path = f"aiot-evidence/{event['id']}.jpg"
    blob = bucket.blob(object_path)
    blob.upload_from_filename(str(image_path), content_type="image/jpeg")
    return "gs://" + FIREBASE_STORAGE_BUCKET + "/" + object_path


# Tạo EventManager: truyền vào các callback (lấy trạng thái, lấy ảnh, ghi Firebase, upload ảnh)
# và cấu hình Telegram. EventManager chạy xử lý BẤT ĐỒNG BỘ bằng hàng đợi công việc (jobs) + luồng
# nền, nên việc ghi log/gửi Telegram/Firebase không làm chậm luồng AI hay luồng MQTT.
# recovery_seconds: thời gian tự phục hồi sự kiện (12s mặc định).
event_manager = EventManager(
    data_dir=EVENT_LOCAL_DIR,
    state_supplier=get_sensor_data_snapshot,
    frame_supplier=event_snapshot_supplier,
    firebase_writer=firebase_event_writer,
    storage_uploader=firebase_image_storage if FIREBASE_STORAGE_BUCKET else None,
    recovery_seconds=EVENT_RECOVERY_SECONDS,
    telegram_enabled=TELEGRAM_ENABLED,
    telegram_token=TELEGRAM_BOT_TOKEN,
    telegram_chat_id=TELEGRAM_CHAT_ID,
    telegram_allow_video=TELEGRAM_ALLOW_VIDEO,
    camera_source=CAMERA_SOURCE,
    enabled=EVENT_LOG_ENABLED,
)


# GET /events/recent: 20 sự kiện gần nhất (chỉ admin; Cache-Control no-store để không cache).
@app.route("/events/recent")
@login_required
def events_recent():
    if current_user.role != "admin":
        abort(403)
    response = jsonify({"enabled": EVENT_LOG_ENABLED, "events": event_manager.recent(20)})
    response.headers["Cache-Control"] = "no-store"
    return response


# POST /events/clear: xóa lịch sử sự kiện (admin). Cần body xác nhận {"confirm":"DELETE_EVENTS"}; từ chối nếu đang xử lý job.
@app.route("/events/clear", methods=["POST"])
@login_required
def clear_event_history():
    if current_user.role != "admin":
        return jsonify({"success": False, "message": "Admin only"}), 403
    payload = request.get_json(silent=True) or {}
    if payload.get("confirm") != "DELETE_EVENTS":
        return jsonify({"success": False, "message": "Confirmation required"}), 400
    if event_manager.jobs.unfinished_tasks:
        return jsonify({"success": False, "message": "Event processing busy; retry shortly"}), 409
    try:
        if firebase_enabled:
            db.reference("events").delete()
        result = event_manager.clear_history()
    except RuntimeError as exc:
        return jsonify({"success": False, "message": str(exc)}), 409
    except Exception:
        app.logger.exception("Clear event history failed")
        return jsonify({"success": False, "message": "Cleanup failed; check Flask logs"}), 502
    response = jsonify({"success": True, **result})
    response.headers["Cache-Control"] = "no-store"
    return response


# GET /events/image/<id>: trả ảnh bằng chứng (admin); không có -> 404.
@app.route("/events/image/<event_id>")
@login_required
def event_image(event_id):
    if current_user.role != "admin":
        abort(403)
    image_path = event_manager.image_file(event_id)
    if image_path is None:
        abort(404)
    return send_file(str(image_path), mimetype="image/jpeg", max_age=0)


# POST /events/test: tạo sự kiện thử để kiểm tra Telegram/Firebase (admin, cần EVENT_TEST_ENABLED).
@app.route("/events/test", methods=["POST"])
@login_required
def test_event_notification():
    if current_user.role != "admin":
        return jsonify({"success": False, "message": "Admin only"}), 403
    if not EVENT_LOG_ENABLED or not EVENT_TEST_ENABLED:
        return jsonify({"success": False, "message": "Enable EVENT_TEST_ENABLED in .env first"}), 403
    accepted = event_manager.emit(
        get_sensor_data_snapshot(), "SYSTEM", "WARNING", "SYSTEM_TEST", "Manual Admin Test"
    )
    return jsonify({"success": accepted}), 202 if accepted else 503


# GET /video_feed: stream MJPEG (multipart/x-mixed-replace) khung AI mới nhất, ~20 khung/s.
@app.route("/video_feed")
@login_required
def video_feed():
    if CAMERA_SOURCE == "esp32" and not CAMERA_STREAM_URL:
        return Response(camera_placeholder_svg(), mimetype="image/svg+xml")

    # generate(): generator vô hạn; mỗi vòng lấy latest_ai_jpeg dưới khóa, chưa có thì dùng ảnh chờ.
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


# ROUTES (CÁC ĐƯỜNG DẪN WEB)
# =========================================================
# ROUTES
# =========================================================

# Trang chủ: dashboard (yêu cầu đăng nhập).
@app.route("/")
@login_required
def index():
    return render_template("dashboard.html")


# API JSON: snapshot dữ liệu hiện tại.
@app.route("/sensor_data")
@login_required
def sensor_data():
    return jsonify(get_sensor_data_snapshot())


# SSE (Server-Sent Events): đẩy snapshot cho trình duyệt mỗi 0.5s, không cần polling.
@app.route("/sensor_stream")
@login_required
def sensor_stream():
    def stream():
        while True:
            yield f"data:{json.dumps(get_sensor_data_snapshot())}\n\n"
            time.sleep(0.5)

    return Response(stream(), mimetype="text/event-stream")


# POST /security/zone: đặt/xóa ROI (admin). Kiểm tra JSON + validate; không cho sửa khi đang armed;
# lưu file rồi cập nhật trạng thái và reset theo dõi.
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


# POST /security/arm: bật/tắt giám sát (admin). Cần ROI trước khi arm; 'armed' phải là bool thật.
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


# POST /toggle_alarm: admin bật/tắt còi thủ công (manual_off). Bị khóa khi chưa bật AUTO_ALARM hoặc
# đang ở chế độ video test. Tắt tay -> gửi 'off'; bỏ tắt -> bật lại nếu còn nguy hiểm.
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


# ĐĂNG NHẬP & PHÂN QUYỀN
# =========================================================
# LOGIN
# =========================================================

# LOCAL_USERS: 2 tài khoản cục bộ (admin, user) với hash mật khẩu và vai trò.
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


# User: đối tượng người dùng cho Flask-Login (id, role, tên hiển thị).
class User(UserMixin):
    def __init__(self, uid, role, name):
        self.id = uid
        self.role = role
        self.display_name = name


# load_user: Flask-Login gọi để dựng lại user từ id trong session; không tồn tại -> None.
@login_manager.user_loader
def load_user(uid):
    user_data = LOCAL_USERS.get(uid)

    if user_data:
        return User(uid, user_data["role"], user_data["display_name"])

    return None


# _login_handler(): xử lý trang đăng nhập. Đã đăng nhập -> về trang chủ.
#   POST: tra user; username sai vẫn băm với DUMMY hash (chống dò user); đúng -> login_user;
#   sai -> sleep 1s (làm chậm brute-force) và báo lỗi.
def _login_handler():
    if current_user.is_authenticated:
        return redirect(url_for("index"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        user_data = LOCAL_USERS.get(username)
        password_hash = (
            user_data["password_hash"] if user_data else DUMMY_PASSWORD_HASH
        )

        password_ok = check_password_hash(password_hash, password)

        if user_data and password_ok:
            login_user(User(username, user_data["role"], user_data["display_name"]))
            return redirect(url_for("index"))

        time.sleep(1)
        flash("Sai tên đăng nhập hoặc mật khẩu")

    return render_template("login.html")


# Nếu có flask-limiter: /login giới hạn 10 request/phút/IP (chống brute-force); không thì route thường.
if limiter is not None:
    @app.route("/login", methods=["GET", "POST"])
    @limiter.limit("10 per minute")
    def login():
        return _login_handler()
else:
    @app.route("/login", methods=["GET", "POST"])
    def login():
        return _login_handler()


# Đăng xuất rồi về trang đăng nhập.
@app.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect(url_for("login"))


# KHỞI ĐỘNG ỨNG DỤNG
# =========================================================
# START APP
# =========================================================

# Thứ tự khởi động: Firebase -> EventManager.start() (luồng xử lý sự kiện nền) -> luồng MQTT
# -> watchdog -> luồng AI. Tất cả là daemon thread, tự thoát khi tiến trình chính kết thúc.
init_firebase()
event_manager.start()
threading.Thread(target=mqtt_thread, daemon=True).start()
threading.Thread(target=watchdog_thread, daemon=True).start()
threading.Thread(target=yolo_worker, daemon=True).start()


# Chỉ khi chạy trực tiếp (python file): in cấu hình ra console rồi chạy Flask (threaded=True cho SSE/video).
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
    print(f"[EVENT] Log: {EVENT_LOG_ENABLED} | Recovery: {EVENT_RECOVERY_SECONDS}s")
    print(f"[EVENT] Firebase metadata: {firebase_enabled} | Firebase Storage: {bool(FIREBASE_STORAGE_BUCKET)}")
    print(f"[EVENT] Telegram enabled: {TELEGRAM_ENABLED} | Test endpoint: {EVENT_TEST_ENABLED}")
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