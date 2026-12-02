# Smart Room MQTT Global

## Chạy local

```bash
pip install -r requirements.txt
python app.py
```

Mở:

```text
http://localhost:5000
```

Tài khoản mặc định:

```text
admin / 123
user / 123
```

Khi deploy thì đổi bằng biến môi trường `ADMIN_PASSWORD` và `USER_PASSWORD`.

## Deploy Render/Railway/VPS

Start command:

```bash
gunicorn app:app --workers 1 --threads 8 --timeout 120
```

Nên dùng 1 worker để tránh nhiều MQTT client subscribe trùng.

## MQTT topics

ESP32 publish sensor:

```text
smartroom/sensor
```

Payload:

```json
{
  "temp": 30,
  "gas": 850,
  "motion": 0
}
```

ESP32 subscribe command:

```text
smartroom/alarm/set
```

Payload từ web:

```json
{
  "alarm": "on"
}
```

hoặc:

```json
{
  "alarm": "off"
}
```

## Camera

Code này không pull IP LAN ESP32-CAM nữa vì deploy global không truy cập được IP `192.168.x.x`.

Nếu có stream public/ngrok/gateway, set:

```env
CAMERA_STREAM_URL=https://your-public-camera-stream-url
```
