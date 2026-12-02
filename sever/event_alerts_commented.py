# CHÚ THÍCH TIẾNG VIỆT cho event_alerts.py (chỉ thêm comment, không đổi logic).
# Module quản lý SỰ KIỆN: ghi lịch sử cục bộ (events.json + ảnh JPG bằng chứng), ghi metadata
# lên Firebase và gửi cảnh báo Telegram. Việc mạng chậm (Firebase/Telegram) chạy ở luồng nền
# qua hàng đợi, nên không làm chậm luồng AI/MQTT của app chính.
# Luồng: run_observer (0.5s/lần) -> observe (cổng chuyển trạng thái) -> emit (xếp hàng job)
#        -> run_worker (lưu ảnh, upload Storage, ghi Firebase, gửi Telegram, cập nhật trạng thái).
"""AIoT Smart Space: event evidence, Firebase metadata and Telegram alerts.

This module contains no credentials. Supply secrets through .env. Events are
triggered on the beginning of an episode and on severity escalation only;
long-running detections are not repeated every frame.
"""
# Cho phép dùng type hint kiểu mới; phải là import đầu tiên trong file.
from __future__ import annotations

# json: lưu/đọc lịch sử; os: thay thế file atomic; queue: hàng đợi job thread-safe; re: kiểm tra UUID;
# threading: luồng nền + khóa; uuid: sinh ID sự kiện; Path: thao tác đường dẫn; requests: gọi Telegram API.
import json
import os
import queue
import re
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import requests

# SEVERITY: mức nghiêm trọng -> số để so sánh (WARNING 1 < ALERT 2 < CONFIRMED 3).
# UUID_RE: ID sự kiện hợp lệ = 32 ký tự hex (chống path traversal khi đọc/xóa file ảnh).
SEVERITY = {"WARNING": 1, "ALERT": 2, "CONFIRMED": 3}
UUID_RE = re.compile(r"^[0-9a-f]{32}$")


# EventManager: quản lý vòng đời sự kiện.
#   data_dir: thư mục lưu dữ liệu; state_supplier: hàm trả snapshot trạng thái hệ thống;
#   frame_supplier: hàm trả ảnh JPEG bằng chứng; firebase_writer/storage_uploader: callback ghi Firebase / upload ảnh;
#   recovery_seconds: thời gian bình thường liên tục để tự phục hồi (tối thiểu 2s); telegram_*: cấu hình bot;
#   telegram_allow_video: có gửi khi nguồn là video test không; max_events: số sự kiện giữ tối đa (20..1000);
#   enabled: bật/tắt toàn bộ module.
class EventManager:
    def __init__(self, data_dir, state_supplier, frame_supplier, firebase_writer=None,
                 storage_uploader=None, recovery_seconds=12.0,
                 telegram_enabled=False, telegram_token="", telegram_chat_id="",
                 telegram_allow_video=False, camera_source="webcam",
                 max_events=200, enabled=True):
        self.enabled = bool(enabled)
        self.dir = Path(data_dir)
        self.images_dir = self.dir / "snapshots"
        self.history_file = self.dir / "events.json"
        self.state_supplier = state_supplier
        self.frame_supplier = frame_supplier
        self.firebase_writer = firebase_writer
        self.storage_uploader = storage_uploader
        self.recovery_seconds = max(2.0, float(recovery_seconds))
        self.telegram_enabled = bool(telegram_enabled)
        self.telegram_token = telegram_token.strip()
        self.telegram_chat_id = telegram_chat_id.strip()
        self.telegram_allow_video = bool(telegram_allow_video)
        self.camera_source = camera_source
        self.max_events = max(20, min(1000, int(max_events)))
        # RLock bảo vệ history/episodes (nhiều luồng cùng truy cập).
        self.lock = threading.RLock()
        # jobs: hàng đợi tối đa 64 job; đầy thì sự kiện bị bỏ (không để treo hệ thống).
        self.jobs = queue.Queue(maxsize=64)
        self.history = []
        # episodes: theo dõi từng đợt sự cố theo loại. peak = mức cao nhất đã báo; clear_since = thời điểm bắt đầu hết nguy hiểm.
        self.episodes = {
            "FIRE": {"peak": 0, "clear_since": None},
            "INTRUSION": {"peak": 0, "clear_since": None},
        }
        if self.enabled:
            self.images_dir.mkdir(parents=True, exist_ok=True)
            self._load()

    # _load(): đọc events.json lúc khởi động; chỉ nhận bản ghi dict có id UUID hợp lệ, giới hạn max_events. Lỗi file thì bỏ qua.
    def _load(self):
        if not self.history_file.exists():
            return
        try:
            records = json.loads(self.history_file.read_text(encoding="utf-8"))
            if isinstance(records, list):
                self.history = [x for x in records if isinstance(x, dict) and UUID_RE.fullmatch(str(x.get("id", "")))][:self.max_events]
        except (OSError, json.JSONDecodeError):
            print("[EVENT] Could not read local event history; new events remain available")

    # _persist_locked(): ghi history ra file (gọi khi đang giữ lock). Ghi file .tmp rồi os.replace để tránh hỏng file.
    def _persist_locked(self):
        temp = self.history_file.with_suffix(".json.tmp")
        try:
            temp.write_text(json.dumps(self.history, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(temp, self.history_file)
        except OSError as exc:
            print(f"[EVENT] Local history save failed: {type(exc).__name__}")

    # recent(limit): trả bản sao các sự kiện mới nhất (limit bị kẹp trong 1..50).
    def recent(self, limit=20):
        with self.lock:
            return [dict(x) for x in self.history[:max(1, min(int(limit), 50))]]

    # clear_history(): xóa lịch sử cục bộ và ảnh JPG hợp lệ. Trả dict {events_deleted, images_deleted}; ném RuntimeError nếu hàng đợi đang bận.
    def clear_history(self):
        """Clear only local events and their known JPG evidence files.

        Call while the event queue is idle; ongoing alerts are not rearmed.
        """
        with self.lock:
            if self.jobs.unfinished_tasks:
                raise RuntimeError("Event processing is busy. Retry in a few seconds.")
            count = len(self.history)
            self.history.clear()
            self._persist_locked()
            deleted_images = 0
            for image_path in self.images_dir.glob("*.jpg"):
                if not UUID_RE.fullmatch(image_path.stem):
                    continue
                try:
                    image_path.unlink()
                    deleted_images += 1
                except OSError as exc:
                    print(f"[EVENT] Could not delete evidence image: {type(exc).__name__}")
            return {"events_deleted": count, "images_deleted": deleted_images}

    # image_file(event_id): trả đường dẫn ảnh của sự kiện nếu ID hợp lệ, có trong lịch sử và file tồn tại; ngược lại None.
    def image_file(self, event_id):
        if not UUID_RE.fullmatch(str(event_id)):
            return None
        with self.lock:
            if not any(r.get("id") == event_id and r.get("has_image") for r in self.history):
                return None
        filename = self.images_dir / (event_id + ".jpg")
        return filename if filename.is_file() else None

    # _confidence(snapshot, category, level): độ tin cậy sự kiện. INTRUSION lấy độ tin cậy người; FIRE lấy max(lửa, khói). 0 -> None.
    @staticmethod
    def _confidence(snapshot, category, level):
        ai = snapshot.get("ai") or {}
        if category == "INTRUSION":
            return round(float(ai.get("person_confidence") or 0), 4) or None
        fire = float(ai.get("fire_confidence") or 0) if ai.get("fire_detected") else 0.0
        smoke = float(ai.get("smoke_confidence") or 0) if ai.get("smoke_detected") else 0.0
        return round(max(fire, smoke), 4) or None

    # _state_event(snapshot, category): suy ra (mức, loại sự kiện, nguồn dữ liệu) từ snapshot cho FIRE hoặc INTRUSION.
    #   FIRE: dùng fire_state của fusion; INTRUSION ưu tiên: CONFIRMED (radar+camera) > ALERT (người ở ROI đủ dwell) > WARNING (nghi ngờ) > NORMAL.
    @staticmethod
    def _state_event(snapshot, category):
        fusion = snapshot.get("fusion") or {}
        ai = snapshot.get("ai") or {}
        sensor = snapshot.get("sensor") or {}
        if category == "FIRE":
            level = fusion.get("fire_state", "UNAVAILABLE")
            # The existing fusion returns UNAVAILABLE when MQTT sensors are missing,
            # even if the Fire/Smoke AI camera is fresh and sees no anomaly.
            # Use that healthy visual evidence to close the previous episode.
            if (level == "UNAVAILABLE" and fusion.get("fire_ai_fresh")
                    and not ai.get("fire_detected") and not ai.get("smoke_detected")
                    and not fusion.get("gas_warning")):
                return "NORMAL", None, None
            if level not in SEVERITY:
                return level, None, None
            parts = []
            if ai.get("fire_detected"):
                parts.append("FIRE")
            if ai.get("smoke_detected"):
                parts.append("SMOKE")
            if fusion.get("gas_warning"):
                parts.append("GAS")
            return level, "+".join(parts) or "ENVIRONMENT", "YOLOv8 / MQ-135"
        if (fusion.get("intrusion_confirmed") is True and
                (snapshot.get("system") or {}).get("intrusion_enabled")):
            return "CONFIRMED", "RADAR+PERSON", "LD2410C / YOLOv8"
        security = snapshot.get("security") or {}
        if security.get("armed") and security.get("status") == "INTRUSION_ALERT":
            return "ALERT", "PERSON_IN_SECURITY_ZONE", "YOLOv8 / ByteTrack / ROI"
        if ((snapshot.get("system") or {}).get("intrusion_enabled") and
                fusion.get("intrusion_state") == "SUSPECTED"):
            return "WARNING", "PRESENCE_SUSPECTED", "LD2410C / YOLOv8"
        return "NORMAL", None, None

    # observe(snapshot, now): CỔNG CHUYỂN TRẠNG THÁI - chỉ phát sự kiện khi BẮT ĐẦU đợt sự cố hoặc LEO THANG mức độ
    # (new_severity > peak), không lặp lại mỗi khung. Hết nguy hiểm liên tục >= recovery_seconds -> peak=0 (tự phục hồi,
    # lần sau lại báo được). UNAVAILABLE/OFFLINE không làm reset đợt cháy đang diễn ra. Trả list sự kiện vừa tạo.
    def observe(self, snapshot, now=None):
        """Pure state transition gate; called periodically, never per video frame."""
        if not self.enabled:
            return []
        now = time.monotonic() if now is None else float(now)
        produced = []
        with self.lock:
            for category in ("FIRE", "INTRUSION"):
                level, event_type, source = self._state_event(snapshot, category)
                episode = self.episodes[category]
                new_severity = SEVERITY.get(level, 0)
                if new_severity:
                    episode["clear_since"] = None
                    if new_severity > episode["peak"]:
                        episode["peak"] = new_severity
                        produced.append((category, level, event_type, source))
                elif level in ("NORMAL", "DISARMED", "DISABLED", "CLEAR", "NO_ZONE"):
                    if episode["clear_since"] is None:
                        episode["clear_since"] = now
                    elif now - episode["clear_since"] >= self.recovery_seconds:
                        episode["peak"] = 0
                # UNAVAILABLE/OFFLINE must not rearm an active fire event.
        for category, level, event_type, source in produced:
            self.emit(snapshot, category, level, event_type, source)
        return produced

    # emit(...): tạo bản ghi sự kiện (ID uuid4), lấy ảnh bằng chứng (<= 6MB) rồi đưa vào hàng đợi jobs (put_nowait, không chặn).
    # Trả True nếu xếp hàng thành công, False nếu tắt/hàng đợi đầy.
    def emit(self, snapshot, category, level, event_type, source):
        """Queue a discrete event. Blocking network IO runs only in worker thread."""
        if not self.enabled:
            return False
        event_id = uuid.uuid4().hex
        sensor = snapshot.get("sensor") or {}
        record = {
            "id": event_id,
            "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
            "category": category,
            "level": level,
            "event_type": event_type,
            "source": source,
            "confidence": self._confidence(snapshot, category, level),
            "temperature": sensor.get("temperature") if sensor.get("last_update_ts") else None,
            "gas_raw": sensor.get("gas_raw") if sensor.get("last_update_ts") else None,
            "snapshot_url": f"/events/image/{event_id}",
            "has_image": False,
            "firebase_status": "QUEUED",
            "telegram_status": "QUEUED",
            "storage_uri": None,
        }
        try:
            image_data = self.frame_supplier(snapshot)
        except Exception:
            image_data = None
        if image_data and len(image_data) <= 6 * 1024 * 1024:
            record["has_image"] = True
        else:
            image_data = None
        try:
            self.jobs.put_nowait((record, image_data))
            print(f"[EVENT] New event: {category} {level} ({event_type})")
            return True
        except queue.Full:
            print("[EVENT] Queue is full, event dropped; check storage and Telegram connectivity")
            return False

    # _store(record, new): lưu bản ghi. new=True: chèn đầu danh sách và xóa ảnh của các sự kiện vượt max_events; new=False: cập nhật bản ghi cũ theo id. Sau đó ghi file.
    def _store(self, record, new=False):
        with self.lock:
            if new:
                self.history.insert(0, dict(record))
                removed = self.history[self.max_events:]
                del self.history[self.max_events:]
            else:
                removed = []
                for i, item in enumerate(self.history):
                    if item.get("id") == record["id"]:
                        self.history[i] = dict(record)
                        break
            self._persist_locked()
        for old in removed:
            path = self.images_dir / (old.get("id", "") + ".jpg")
            if UUID_RE.fullmatch(str(old.get("id", ""))):
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass

    # _telegram(record, image_path): gửi cảnh báo Telegram (ảnh sendPhoto nếu có, không thì sendMessage), timeout (4s kết nối, 12s đọc).
    # Trả mã trạng thái: DISABLED / SKIPPED_TEST_VIDEO / NOT_CONFIGURED / SENT / FAILED. Không in lỗi vì URL chứa token bot.
    def _telegram(self, record, image_path):
        if not self.telegram_enabled:
            return "DISABLED"
        if (self.camera_source == "video" and not self.telegram_allow_video
                and record.get("category") != "SYSTEM"):
            return "SKIPPED_TEST_VIDEO"
        if not self.telegram_token or not self.telegram_chat_id:
            return "NOT_CONFIGURED"
        caption = (f"AIoT Smart Space — {record['level']}\n"
                   f"Type: {record['event_type']}\n"
                   f"Time: {record['timestamp']}\n"
                   f"Confidence: {record['confidence']:.0%}" if record["confidence"] is not None else
                   f"AIoT Smart Space — {record['level']}\nType: {record['event_type']}\n"
                   f"Time: {record['timestamp']}\nConfidence: N/A")
        try:
            if image_path is not None and image_path.is_file():
                with image_path.open("rb") as photo:
                    response = requests.post(
                        f"https://api.telegram.org/bot{self.telegram_token}/sendPhoto",
                        data={"chat_id": self.telegram_chat_id, "caption": caption},
                        files={"photo": ("evidence.jpg", photo, "image/jpeg")}, timeout=(4, 12),
                    )
            else:
                response = requests.post(
                    f"https://api.telegram.org/bot{self.telegram_token}/sendMessage",
                    data={"chat_id": self.telegram_chat_id, "text": caption}, timeout=(4, 12),
                )
            return "SENT" if response.ok and response.json().get("ok") else "FAILED"
        except (requests.RequestException, ValueError):
            # Avoid printing exception: requests may include bot token in URLs.
            return "FAILED"

    # run_worker(): LUỒNG NỀN BẤT ĐỒNG BỘ xử lý job: lưu ảnh -> lưu lịch sử -> upload Firebase Storage -> ghi Firebase
    # -> gửi Telegram; mỗi bước cập nhật trạng thái (SAVED/FAILED/...) và lưu lại. Lỗi một bước không làm chết luồng; task_done luôn được gọi.
    def run_worker(self):
        while True:
            record, image_data = self.jobs.get()
            try:
                image_path = None
                if image_data:
                    try:
                        image_path = self.images_dir / (record["id"] + ".jpg")
                        image_path.write_bytes(image_data)
                    except OSError:
                        record["has_image"] = False
                        image_path = None
                self._store(record, new=True)
                if self.storage_uploader is not None and image_path is not None:
                    try:
                        record["storage_uri"] = self.storage_uploader(record, image_path)
                    except Exception as exc:
                        print(f"[EVENT] Storage upload failed: {type(exc).__name__}")
                if self.firebase_writer is None:
                    record["firebase_status"] = "UNAVAILABLE"
                else:
                    try:
                        self.firebase_writer(record)
                        record["firebase_status"] = "SAVED"
                    except Exception as exc:
                        record["firebase_status"] = "FAILED"
                        print(f"[EVENT] Firebase write failed: {type(exc).__name__}")
                self._store(record)
                record["telegram_status"] = self._telegram(record, image_path)
                self._store(record)
            except Exception as exc:
                print(f"[EVENT] Worker unexpected error: {type(exc).__name__}")
            finally:
                self.jobs.task_done()

    # run_observer(): luồng nền gọi observe(state_supplier()) mỗi 0.5 giây để phát hiện chuyển trạng thái.
    def run_observer(self):
        while True:
            try:
                self.observe(self.state_supplier())
            except Exception as exc:
                print(f"[EVENT] Observer error: {type(exc).__name__}")
            time.sleep(0.5)

    # start(): khởi động 2 luồng daemon (event-worker, event-observer) nếu module được bật.
    def start(self):
        if not self.enabled:
            return
        threading.Thread(target=self.run_worker, name="event-worker", daemon=True).start()
        threading.Thread(target=self.run_observer, name="event-observer", daemon=True).start()
