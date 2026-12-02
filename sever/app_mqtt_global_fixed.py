import os
import json
import time
import ssl
import threading
from datetime import datetime

import firebase_admin
from firebase_admin import credentials, db

import paho.mqtt.client as mqtt
import requests

from flask import Flask, render_template, jsonify, redirect, url_for, Response, flash
from flask_login import (
    LoginManager, 
    UserMixin,
    login_user,
    login_required,
    logout_user,
    current_user,
)


# =========================================================
# LOAD .ENV ĐƠN GIẢN
# =========================================================
# File .env không tự chạy trong Python. Đoạn này giúp app.py tự đọc .env
# mà không cần cài thêm python-dotenv.

def load_env_file(path=".env"):
    if not os.path.exists(path):
        return

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line or line.startswith("#") or "=" not in line:
                continue

            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")

            # Không ghi đè biến môi trường đã có sẵn
            os.environ.setdefault(key, value)


load_env_file()


# =========================================================
# CONFIG
# =========================================================

HOST = "0.0.0.0"
WEB_PORT = int(os.getenv("PORT", "5000"))

SECRET_KEY = os.getenv("SECRET_KEY", "iot_key_change_me")

ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "123")
USER_PASSWORD = os.getenv("USER_PASSWORD", "123")

# Firebase
FIREBASE_DATABASE_URL = os.getenv(
    "FIREBASE_DATABASE_URL",
    "https://myiot-84981-default-rtdb.firebaseio.com/",
)
FIREBASE_KEY_PATH = os.getenv(
    "FIREBASE_KEY_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "firebase_key.json"),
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

# Camera global:
# Nếu chưa có stream public thì để trống. Dashboard sẽ hiện placeholder.
CAMERA_STREAM_URL = os.getenv("CAMERA_STREAM_URL", "").strip()


# =========================================================
# FLASK
# =========================================================

app = Flask(__name__)
app.secret_key = SECRET_KEY

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "login"


# =========================================================
# GLOBAL STATE
# =========================================================

mqtt_client = None
firebase_enabled = False

local_sensor_data = {
    "temp": 0,
    "gas": 0,
    "motion": 0,
    "risk_score": 0,
    "status": "NORMAL",
    "manual_off": False,
    "last_update": None,
    "mqtt_connected": False,
    "mqtt_error": "MQTT chưa kết nối",
    "firebase_enabled": False,
}


# =========================================================
# FIREBASE
# =========================================================

def init_firebase():
    global firebase_enabled

    try:
        if firebase_admin._apps:
            firebase_enabled = True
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
        local_sensor_data["firebase_enabled"] = True
        print("Firebase OK")

    except Exception as e:
        firebase_enabled = False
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

    if not local_sensor_data["mqtt_connected"]:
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
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        local_sensor_data["temp"] = temp
        local_sensor_data["gas"] = gas
        local_sensor_data["motion"] = motion
        local_sensor_data["risk_score"] = risk_score
        local_sensor_data["last_update"] = now

        if gas > GAS_THRESHOLD or motion == 1:
            local_sensor_data["status"] = "DANGER"

            if local_sensor_data["manual_off"]:
                publish_alarm("off")
            else:
                publish_alarm("on")

        else:
            local_sensor_data["status"] = "NORMAL"
            local_sensor_data["manual_off"] = False
            publish_alarm("off")

        save_to_firebase(
            temp=temp,
            gas=gas,
            motion=motion,
            risk_score=risk_score,
            status=local_sensor_data["status"],
        )

    except Exception as e:
        print("Handle sensor error:", e)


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
        local_sensor_data["mqtt_connected"] = False
        local_sensor_data["mqtt_error"] = f"MQTT connect failed: {reason_code}"
        print(local_sensor_data["mqtt_error"])


def on_disconnect(client, userdata, *args):
    local_sensor_data["mqtt_connected"] = False
    local_sensor_data["mqtt_error"] = "MQTT disconnected"
    print("MQTT disconnected")


def on_message(client, userdata, msg):
    try:
        payload_text = msg.payload.decode("utf-8")
        payload = json.loads(payload_text)

        print("MQTT message:", msg.topic, payload)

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
        client.tls_set(cert_reqs=ssl.CERT_REQUIRED)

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
    return jsonify(local_sensor_data)


@app.route("/sensor_stream")
@login_required
def sensor_stream():
    def stream():
        while True:
            yield f"data:{json.dumps(local_sensor_data)}\n\n"
            time.sleep(0.5)

    return Response(stream(), mimetype="text/event-stream")


@app.route("/toggle_alarm", methods=["POST"])
@login_required
def toggle_alarm():
    if current_user.role != "admin":
        return jsonify({"success": False, "message": "Bạn không có quyền điều khiển còi."}), 403

    local_sensor_data["manual_off"] = not local_sensor_data["manual_off"]

    if local_sensor_data["manual_off"]:
        publish_alarm("off")
    else:
        if local_sensor_data["status"] == "DANGER":
            publish_alarm("on")
        else:
            publish_alarm("off")

    return jsonify(
        {
            "success": True,
            "manual_off": local_sensor_data["manual_off"],
        }
    )


# =========================================================
# LOGIN
# =========================================================

LOCAL_USERS = {
    "admin": {
        "password": ADMIN_PASSWORD,
        "role": "admin",
        "display_name": "Admin",
    },
    "user": {
        "password": USER_PASSWORD,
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


@app.route("/login", methods=["GET", "POST"])
def login():
    from flask import request

    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        user_data = LOCAL_USERS.get(username)

        if user_data and user_data["password"] == password:
            login_user(User(username, user_data["role"], user_data["display_name"]))
            return redirect(url_for("index"))

        flash("Sai login")

    return render_template("login.html")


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


if __name__ == "__main__":
    print(f"Running http://127.0.0.1:{WEB_PORT}")
    app.run(host=HOST, port=WEB_PORT, debug=False, threaded=True)
