#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <PubSubClient.h>
#include <ArduinoJson.h>
#include "DHT.h"

// =====================================================
// WIFI
// =====================================================
// WIFI_SSID, WIFI_PASSWORD, MQTT_HOST, MQTT_PORT, MQTT_USERNAME, MQTT_PASSWORD
// được định nghĩa trong secrets.h (không đưa lên Git)
#include "secrets.h"

// =====================================================
// MQTT TOPICS
// =====================================================
const char* TOPIC_SENSOR = "smartroom/sensor";
const char* TOPIC_ALARM_SET = "smartroom/alarm/set";
const char* TOPIC_STATUS = "smartroom/status";

// =====================================================
// PIN
// =====================================================
#define MQ135_PIN      32  // ADC1_CH4 (An toàn khi dùng chung Wi-Fi)
#define DHT_PIN        14
#define RADAR_OUT_PIN  26  // LD2410C dùng chân OUT tạm thời
#define BUZZER_PIN     19
#define LED_PIN        18
#define DHTTYPE DHT21

// =====================================================
// MQ-135 CALIBRATION CONFIG
// =====================================================
const float CLEAN_AIR_OFFSET = 200.0; // Mức hiển thị khi không khí sạch (có thể chỉnh 150 - 400)
const float GAS_GAIN = 2.0;           // Hệ số khuếch đại độ nhạy khi có khói

// =====================================================
// OBJECTS
// =====================================================
DHT dht(DHT_PIN, DHTTYPE);
WiFiClientSecure secureClient;
PubSubClient mqttClient(secureClient);

// =====================================================
// SENSOR DATA & CALIBRATION
// =====================================================
float temperature = 0.0;
float humidity = 0.0;

uint16_t gasRaw = 0;
float gasBaseline = 0.0;
float gasFiltered = CLEAN_AIR_OFFSET;

bool presence = true;

// Chế độ Radar:
// 0 = Ép KHÔNG có người (LOW)
// 1 = Ép LUÔN CÓ người (HIGH) -> Mặc định
// 2 = Đọc tín hiệu thực tế từ LD2410C
int radarMode = 1;

// =====================================================
// ALARM STATE
// =====================================================
bool alarmState = false;

// =====================================================
// TIMER
// =====================================================
unsigned long lastDHT = 0;
unsigned long lastSend = 0;
unsigned long lastPrint = 0;

const unsigned long DHT_INTERVAL = 2000;
const unsigned long SEND_INTERVAL = 1000;
const unsigned long PRINT_INTERVAL = 1000;

// =====================================================
// WIFI CONNECT
// =====================================================
void connectWiFi() {
  if (WiFi.status() == WL_CONNECTED) {
    return;
  }

  Serial.println();
  Serial.println("Connecting WiFi...");

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }

  Serial.println();
  Serial.println("WiFi connected");

  Serial.print("ESP32 IP: ");
  Serial.println(WiFi.localIP());

  WiFi.setSleep(false);
}

// =====================================================
// ALARM CONTROL
// =====================================================
void setAlarm(bool state) {
  alarmState = state;

  digitalWrite(BUZZER_PIN, state ? HIGH : LOW);
  digitalWrite(LED_PIN, state ? HIGH : LOW);

  if (state) {
    Serial.println(">>> ALARM ON");
  } else {
    Serial.println(">>> ALARM OFF");
  }
}

// =====================================================
// MQTT CALLBACK
// Nhận lệnh từ Flask
// =====================================================
void mqttCallback(char* topic, byte* payload, unsigned int length) {
  String message = "";

  for (unsigned int i = 0; i < length; i++) {
    message += (char)payload[i];
  }

  Serial.print("MQTT RX [");
  Serial.print(topic);
  Serial.print("] ");
  Serial.println(message);

  // LỆNH BẬT / TẮT ALARM
  if (String(topic) == TOPIC_ALARM_SET) {
    StaticJsonDocument<256> doc;

    DeserializationError error = deserializeJson(doc, message);

    if (error) {
      Serial.print("JSON parse error: ");
      Serial.println(error.c_str());
      return;
    }

    const char* alarm = doc["alarm"] | "off";

    if (strcmp(alarm, "on") == 0) {
      setAlarm(true);
    } else {
      setAlarm(false);
    }
  }
}

// =====================================================
// MQTT CONNECT
// =====================================================
void connectMQTT() {
  while (!mqttClient.connected()) {
    if (WiFi.status() != WL_CONNECTED) {
      connectWiFi();
    }

    Serial.print("Connecting MQTT...");

    String clientID = "ESP32-EDGE-";
    clientID += String((uint32_t)ESP.getEfuseMac(), HEX);

    bool connected = mqttClient.connect(
      clientID.c_str(),
      MQTT_USERNAME,
      MQTT_PASSWORD
    );

    if (connected) {
      Serial.println("OK");

      // Nhận lệnh còi từ Flask
      mqttClient.subscribe(TOPIC_ALARM_SET, 1);

      // Báo ESP32 online
      StaticJsonDocument<128> doc;
      doc["device"] = "esp32_edge_node";
      doc["status"] = "online";

      char payload[128];
      serializeJson(doc, payload);

      mqttClient.publish(TOPIC_STATUS, payload, true);

      Serial.print("Subscribed: ");
      Serial.println(TOPIC_ALARM_SET);
    } else {
      Serial.print("FAILED, rc=");
      Serial.println(mqttClient.state());

      Serial.println("Retry after 5 seconds...");
      delay(5000);
    }
  }
}

// =====================================================
// CALIBRATE MQ135 BASELINE
// Lấy mức nền không khí sạch để quy đổi về CLEAN_AIR_OFFSET
// =====================================================
void calibrateMQ135() {
  Serial.println("Calibrating MQ135 baseline (keep in clean air)...");

  long sum = 0;
  const int samples = 50;

  for (int i = 0; i < samples; i++) {
    sum += analogRead(MQ135_PIN);
    delay(20);
  }

  gasBaseline = (float)sum / samples;
  gasFiltered = CLEAN_AIR_OFFSET;

  Serial.printf(">>> MQ135 Baseline set to: %.1f (Mapped to %.0f)\n", gasBaseline, CLEAN_AIR_OFFSET);
}

// =====================================================
// SERIAL COMMANDS (TEST NHANH KỊCH BẢN)
// =====================================================
void handleSerialCommands() {
  while (Serial.available() > 0) {
    char cmd = Serial.read();

    if (cmd == '0') {
      radarMode = 0;
      Serial.println(">>> RADAR MODE: FORCE NO PRESENCE (LOW)");
    } else if (cmd == '1') {
      radarMode = 1;
      Serial.println(">>> RADAR MODE: FORCE PRESENCE (HIGH)");
    } else if (cmd == '2') {
      radarMode = 2;
      Serial.println(">>> RADAR MODE: REAL SENSOR (LD2410C)");
    } else if (cmd == 'c' || cmd == 'C') {
      calibrateMQ135();
    }
  }
}

// =====================================================
// READ DHT21
// =====================================================
void readDHT21() {
  float t = dht.readTemperature();
  float h = dht.readHumidity();

  if (!isnan(t)) {
    temperature = t;
  } else {
    Serial.println("DHT TEMP FAIL");
  }

  if (!isnan(h)) {
    humidity = h;
  } else {
    Serial.println("DHT HUM FAIL");
  }
}

// =====================================================
// READ MQ135 (QUY ĐỔI NỀN + KHUẾCH ĐẠI + LỌC EMA)
// =====================================================
void readMQ135() {
  gasRaw = analogRead(MQ135_PIN);

  // Tính độ chênh lệch so với nền và cộng mức không khí sạch
  float gasDelta = (float)gasRaw - gasBaseline;
  float gasMapped = CLEAN_AIR_OFFSET + (gasDelta * GAS_GAIN);

  // Giới hạn dải giá trị hợp lệ (không bị tụt về 0)
  if (gasMapped < 50.0) {
    gasMapped = 50.0;
  } else if (gasMapped > 4095.0) {
    gasMapped = 4095.0;
  }

  // Bộ lọc EMA để giá trị ổn định, mượt hơn
  const float alpha = 0.20;
  gasFiltered = alpha * gasMapped + (1.0 - alpha) * gasFiltered;
}

// =====================================================
// READ LD2410C OUT (CÓ HỖ TRỢ ÉP TRẠNG THÁI)
// =====================================================
void readRadar() {
  if (radarMode == 1) {
    presence = true;
  } else if (radarMode == 0) {
    presence = false;
  } else {
    int radarValue = digitalRead(RADAR_OUT_PIN);
    // HIGH = phát hiện hiện diện
    presence = (radarValue == HIGH);
  }
}

// =====================================================
// SEND SENSOR DATA
// =====================================================
void sendSensorData() {
  StaticJsonDocument<512> doc;

  // DEVICE
  doc["device"] = "edge_node_01";

  // FIELD CŨ
  // Giữ để Flask hiện tại vẫn tương thích
  doc["temp"] = temperature;
  doc["gas"] = (int)gasFiltered;

  // motion cũ giờ map sang radar presence
  doc["motion"] = presence ? 1 : 0;

  // FIELD MỚI CHO AIoT
  doc["temperature"] = temperature;
  doc["humidity"] = humidity;
  doc["gas_raw"] = gasRaw;
  doc["gas_baseline"] = (int)gasBaseline;
  doc["gas_filtered"] = (int)gasFiltered;
  doc["presence"] = presence;

  if (radarMode == 2) {
    doc["radar_mode"] = "digital_out";
  } else {
    doc["radar_mode"] = "simulated";
  }

  doc["uptime_ms"] = millis();

  // JSON
  char payload[512];
  size_t len = serializeJson(doc, payload);

  bool result = mqttClient.publish(
    TOPIC_SENSOR,
    (uint8_t*)payload,
    len,
    false
  );

  if (result) {
    Serial.print("MQTT TX -> ");
    Serial.println(payload);
  } else {
    Serial.println("MQTT publish failed");
  }
}

// =====================================================
// DEBUG
// =====================================================
void printDebug() {
  Serial.println();
  Serial.println("========================================");

  Serial.printf("TEMP       : %.1f C\n", temperature);
  Serial.printf("HUMIDITY   : %.1f %%\n", humidity);
  Serial.printf("MQ135 RAW  : %u\n", gasRaw);
  Serial.printf("MQ135 BASE : %.0f\n", gasBaseline);
  Serial.printf("MQ135 CAL  : %.0f\n", gasFiltered);

  Serial.print("LD2410C    : ");
  if (presence) {
    Serial.print("PRESENCE");
  } else {
    Serial.print("NO PRESENCE");
  }
  Serial.printf(" (mode=%d)\n", radarMode);

  Serial.print("ALARM      : ");
  Serial.println(alarmState ? "ON" : "OFF");

  Serial.println("========================================");
}

// =====================================================
// SETUP
// =====================================================
void setup() {
  Serial.begin(115200);
  delay(1000);

  Serial.println();
  Serial.println("==========================================");
  Serial.println(" AIoT SMART SPACE - ESP32 EDGE NODE");
  Serial.println(" LD2410C + MQ135 + DHT21 + MQTT");
  Serial.println("==========================================");

  // GPIO
  pinMode(MQ135_PIN, INPUT);
  pinMode(RADAR_OUT_PIN, INPUT);
  pinMode(BUZZER_PIN, OUTPUT);
  pinMode(LED_PIN, OUTPUT);

  digitalWrite(BUZZER_PIN, LOW);
  digitalWrite(LED_PIN, LOW);

  // ADC
  analogReadResolution(12);

  // DHT
  dht.begin();

  // WIFI
  connectWiFi();

  // MQTT TLS
  // Prototype / đồ án:
  // TLS được mã hóa nhưng chưa verify Root CA.
  secureClient.setInsecure();

  mqttClient.setServer(MQTT_HOST, MQTT_PORT);
  mqttClient.setCallback(mqttCallback);
  mqttClient.setBufferSize(512);

  connectMQTT();

  // Hiệu chuẩn mức nền MQ-135 sau khi Wi-Fi & MQTT đã chạy ổn định
  calibrateMQ135();

  Serial.println();
  Serial.println("SYSTEM READY");
  Serial.println("Serial Cmds: [1]=Force Presence | [0]=Force Clear | [2]=Real Radar | [c]=Recalibrate MQ135");
}

// =====================================================
// LOOP
// =====================================================
void loop() {
  // Kiểm tra lệnh điều khiển nhanh từ Serial Monitor
  handleSerialCommands();

  // WIFI
  if (WiFi.status() != WL_CONNECTED) {
    connectWiFi();
  }

  // MQTT
  if (!mqttClient.connected()) {
    connectMQTT();
  }

  mqttClient.loop();

  // SENSOR
  readMQ135();
  readRadar();

  unsigned long now = millis();

  // DHT21 mỗi 2 giây
  if (now - lastDHT >= DHT_INTERVAL) {
    lastDHT = now;
    readDHT21();
  }

  // MQTT SEND mỗi 1 giây
  if (now - lastSend >= SEND_INTERVAL) {
    lastSend = now;
    sendSensorData();
  }

  // SERIAL DEBUG
  if (now - lastPrint >= PRINT_INTERVAL) {
    lastPrint = now;
    printDebug();
  }

  delay(10);
}