"""AIoT Smart Space: event evidence, Firebase metadata and Telegram alerts.

This module contains no credentials. Supply secrets through .env. Events are
triggered on the beginning of an episode and on severity escalation only;
long-running detections are not repeated every frame.
"""
from __future__ import annotations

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

SEVERITY = {"WARNING": 1, "ALERT": 2, "CONFIRMED": 3}
UUID_RE = re.compile(r"^[0-9a-f]{32}$")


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
        self.lock = threading.RLock()
        self.jobs = queue.Queue(maxsize=64)
        self.history = []
        self.episodes = {
            "FIRE": {"peak": 0, "clear_since": None},
            "INTRUSION": {"peak": 0, "clear_since": None},
        }
        if self.enabled:
            self.images_dir.mkdir(parents=True, exist_ok=True)
            self._load()

    def _load(self):
        if not self.history_file.exists():
            return
        try:
            records = json.loads(self.history_file.read_text(encoding="utf-8"))
            if isinstance(records, list):
                self.history = [x for x in records if isinstance(x, dict) and UUID_RE.fullmatch(str(x.get("id", "")))][:self.max_events]
        except (OSError, json.JSONDecodeError):
            print("[EVENT] Could not read local event history; new events remain available")

    def _persist_locked(self):
        temp = self.history_file.with_suffix(".json.tmp")
        try:
            temp.write_text(json.dumps(self.history, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(temp, self.history_file)
        except OSError as exc:
            print(f"[EVENT] Local history save failed: {type(exc).__name__}")

    def recent(self, limit=20):
        with self.lock:
            return [dict(x) for x in self.history[:max(1, min(int(limit), 50))]]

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

    def image_file(self, event_id):
        if not UUID_RE.fullmatch(str(event_id)):
            return None
        with self.lock:
            if not any(r.get("id") == event_id and r.get("has_image") for r in self.history):
                return None
        filename = self.images_dir / (event_id + ".jpg")
        return filename if filename.is_file() else None

    @staticmethod
    def _confidence(snapshot, category, level):
        ai = snapshot.get("ai") or {}
        if category == "INTRUSION":
            return round(float(ai.get("person_confidence") or 0), 4) or None
        fire = float(ai.get("fire_confidence") or 0) if ai.get("fire_detected") else 0.0
        smoke = float(ai.get("smoke_confidence") or 0) if ai.get("smoke_detected") else 0.0
        return round(max(fire, smoke), 4) or None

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

    def run_observer(self):
        while True:
            try:
                self.observe(self.state_supplier())
            except Exception as exc:
                print(f"[EVENT] Observer error: {type(exc).__name__}")
            time.sleep(0.5)

    def start(self):
        if not self.enabled:
            return
        threading.Thread(target=self.run_worker, name="event-worker", daemon=True).start()
        threading.Thread(target=self.run_observer, name="event-observer", daemon=True).start()
