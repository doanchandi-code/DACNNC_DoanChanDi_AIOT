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

# Firebase
FIREBASE_DATABASE_URL = os.getenv(
    "FIREBASE_DATABASE_URL",
    "https://myiot-84981-default-rtdb.firebaseio.com/",
)
FIREBASE_KEY_PATH = os.getenv(
    "FIREBASE_KEY_PATH",
    os.path.join(BASE_DIR, "firebase_key.json"),
)
FIREBASE_CREDENTIAL_JSON = os.getenv("FIREBASE_CREDENTIAL_JSON", "").strip()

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

# Nếu quá lâu không nhận được dữ liệu cảm biến -> coi như thiết bị OFFLINE
OFFLINE_TIMEOUT_SECONDS = int(os.getenv("OFFLINE_TIMEOUT_SECONDS", "30"))

# Camera global:
# Nếu chưa có stream public thì để trống. Dashboard sẽ hiện placeholder.
CAMERA_STREAM_URL = os.getenv("CAMERA_STREAM_URL", "").strip()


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
# GLOBAL STATE
# =========================================================

mqtt_client = None
firebase_enabled = False

# Lock bảo vệ local_sensor_data khỏi race condition giữa MQTT thread
# và các Flask request thread (threaded=True / nhiều worker cùng đọc/ghi).
data_lock = threading.Lock()

local_sensor_data = {
    "temp": 0,
    "gas": 0,
    "motion": 0,
    "risk_score": 0,
    "status": "NORMAL",       # NORMAL | DANGER | OFFLINE
    "manual_off": False,
    "last_update": None,      # chuỗi hiển thị cho người dùng
    "last_update_ts": 0,      # epoch time, dùng để tính offline
    "mqtt_connected": False,
    "mqtt_error": "MQTT chưa kết nối",
    "firebase_enabled": False,
}


def get_sensor_data_snapshot():
    """Trả về bản copy an toàn của local_sensor_data để trả JSON / SSE."""
    with data_lock:
        return dict(local_sensor_data)


# =========================================================
# FIREBASE
# =========================================================

def init_firebase():
    global firebase_enabled

    try:
        if firebase_admin._apps:
            firebase_enabled = True
            with data_lock:
                local_sensor_data["firebase_enabled"] = True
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
            {
                "databaseURL": FIREBASE_DATABASE_URL,
            },
        )

        firebase_enabled = True
        with data_lock:
            local_sensor_data["firebase_enabled"] = True
        print("Firebase OK")

    except Exception as e:
        firebase_enabled = False
        with data_lock:
            local_sensor_data["firebase_enabled"] = False
        print("Firebase disabled:", e)


def save_to_firebase(temp, gas, motion, risk_score, status):
    if not firebase_enabled:
        return

    try:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        db.reference("sensor_data/latest").set(
            {
                "temp": temp,
                "air_quality": gas,
                "motion": motion,
                "risk_score": risk_score,
                "status": status,
                "timestamp": ts,
            }
        )

    except Exception as e:
        print("Firebase save error:", e)


# =========================================================
# SENSOR LOGIC
# =========================================================

def calculate_risk_score(gas, motion):
    gas_score = min(70, int(gas / 20))
    motion_score = 30 if motion == 1 else 0
    return min(100, gas_score + motion_score)


def publish_alarm(value):
    """
    value = "on" hoặc "off"

    Web publish lệnh xuống topic TOPIC_ALARM_SET.
    ESP32 cần subscribe topic này để bật/tắt còi.
    """
    global mqtt_client

    if mqtt_client is None:
        print("MQTT publish skipped: client is None")
        return False

    with data_lock:
        mqtt_connected = local_sensor_data["mqtt_connected"]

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


def handle_sensor_payload(payload):
    """
    ESP32 publish JSON mẫu lên TOPIC_SENSOR:

    {
      "temp": 30,
      "gas": 850,
      "motion": 0
    }
    """
    try:
        temp = float(payload.get("temp", 0))
        gas = int(payload.get("gas", 0))
        motion = int(payload.get("motion", 0))

        risk_score = calculate_risk_score(gas, motion)
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        now_ts = time.time()

        new_status = "DANGER" if (gas > GAS_THRESHOLD or motion == 1) else "NORMAL"

        with data_lock:
            local_sensor_data["temp"] = temp
            local_sensor_data["gas"] = gas
            local_sensor_data["motion"] = motion
            local_sensor_data["risk_score"] = risk_score
            local_sensor_data["last_update"] = now_str
            local_sensor_data["last_update_ts"] = now_ts

            status_changed = new_status != local_sensor_data["status"]
            local_sensor_data["status"] = new_status

            if new_status == "NORMAL":
                local_sensor_data["manual_off"] = False

            manual_off = local_sensor_data["manual_off"]

        # Chỉ publish lệnh còi khi trạng thái thực sự đổi, đỡ spam MQTT broker
        if status_changed:
            if new_status == "DANGER":
                publish_alarm("off" if manual_off else "on")
            else:
                publish_alarm("off")

        save_to_firebase(
            temp=temp,
            gas=gas,
            motion=motion,
            risk_score=risk_score,
            status=new_status,
        )

    except Exception as e:
        print("Handle sensor error:", e)


def watchdog_thread():
    """Đánh dấu thiết bị OFFLINE nếu quá lâu không có dữ liệu cảm biến mới."""
    while True:
        time.sleep(5)

        with data_lock:
            last_ts = local_sensor_data.get("last_update_ts", 0)
            currently_offline = local_sensor_data["status"] == "OFFLINE"

            if last_ts == 0:
                continue  # chưa từng nhận dữ liệu, bỏ qua

            is_stale = (time.time() - last_ts) > OFFLINE_TIMEOUT_SECONDS

            if is_stale and not currently_offline:
                local_sensor_data["status"] = "OFFLINE"
                print("[WARN] Mất tín hiệu ESP32 — đánh dấu OFFLINE")
            elif not is_stale and currently_offline:
                # Dữ liệu mới sẽ tự cập nhật status trong handle_sensor_payload,
                # nhánh này chỉ để log lại thời điểm phục hồi nếu cần.
                pass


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
            local_sensor_data["mqtt_connected"] = True
            local_sensor_data["mqtt_error"] = ""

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
            local_sensor_data["mqtt_connected"] = False
            local_sensor_data["mqtt_error"] = error_message
        print(error_message)


def on_disconnect(client, userdata, *args):
    with data_lock:
        local_sensor_data["mqtt_connected"] = False
        local_sensor_data["mqtt_error"] = "MQTT disconnected"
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
            local_sensor_data["mqtt_error"] = msg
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
                local_sensor_data["mqtt_connected"] = False
                local_sensor_data["mqtt_error"] = str(e)
            print("MQTT connection error:", e)
            time.sleep(5)


# =========================================================
# CAMERA
# =========================================================

def camera_placeholder_svg():
    svg = """
    <svg xmlns="http://www.w3.org/2000/svg" width="960" height="540" viewBox="0 0 960 540">
        <rect width="960" height="540" fill="#111827"/>
        <circle cx="480" cy="220" r="72" fill="#374151"/>
        <rect x="385" y="305" width="190" height="30" rx="15" fill="#4b5563"/>
        <text x="480" y="385" fill="#ffffff" font-family="Arial" font-size="28" text-anchor="middle">NO GLOBAL CAMERA</text>
        <text x="480" y="425" fill="#cbd5e1" font-family="Arial" font-size="18" text-anchor="middle">Set CAMERA_STREAM_URL nếu có link stream public</text>
    </svg>
    """
    return svg.strip()


@app.route("/video_feed")
@login_required
def video_feed():
    """
    Deploy global không gọi được IP LAN của ESP32-CAM.
    Nếu có ngrok/gateway/public stream thì set CAMERA_STREAM_URL trong .env.
    """
    if not CAMERA_STREAM_URL:
        return Response(camera_placeholder_svg(), mimetype="image/svg+xml")

    def proxy_stream():
        while True:
            try:
                with requests.get(CAMERA_STREAM_URL, stream=True, timeout=30) as r:
                    for chunk in r.iter_content(chunk_size=1024):
                        if chunk:
                            yield chunk
                # Stream đóng "êm" (không exception) -> vẫn phải nghỉ trước khi
                # reconnect, tránh vòng lặp busy-loop spam request liên tục.
                time.sleep(2)

            except Exception as e:
                print("Camera stream error:", e)
                time.sleep(2)

    return Response(
        proxy_stream(),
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
        local_sensor_data["manual_off"] = not local_sensor_data["manual_off"]
        manual_off = local_sensor_data["manual_off"]
        status = local_sensor_data["status"]

    if manual_off:
        publish_alarm("off")
    else:
        publish_alarm("on" if status == "DANGER" else "off")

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


if __name__ == "__main__":
    print(f"ENV file: {ENV_FILE}")
    print(f"FLASK_ENV: {'production' if IS_PRODUCTION else 'development'}")
    print(f"SESSION_COOKIE_SECURE: {SESSION_COOKIE_SECURE}")
    print(f"Running http://127.0.0.1:{WEB_PORT}")
    app.run(host=HOST, port=WEB_PORT, debug=False, threaded=True)