#include "esp_camera.h"
#include <WiFi.h>
#include "esp_http_server.h"

// =====================================================
// ESP32-CAM AI THINKER
// =====================================================
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27

#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5

#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22
#define FLASH_LED_PIN      4

// =====================================================
// WIFI
// =====================================================
// WIFI_SSID, WIFI_PASSWORD được định nghĩa trong secrets.h (không đưa lên Git)
#include "secrets.h"

// =====================================================
// HTTP SERVER & STATE
// =====================================================
httpd_handle_t stream_httpd = NULL;
bool cameraReady = false;

// =====================================================
// MJPEG STREAM
// =====================================================
static esp_err_t stream_handler(httpd_req_t *req) {
  camera_fb_t *fb = NULL;
  esp_err_t res = httpd_resp_set_type(
    req,
    "multipart/x-mixed-replace;boundary=frame"
  );

  if (res != ESP_OK) {
    return res;
  }

  // Giảm độ trễ cho trình duyệt
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");

  while (true) {
    fb = esp_camera_fb_get();

    if (!fb) {
      Serial.println("Camera capture failed");
      continue;
    }

    char header[128];
    int header_len = snprintf(
      header,
      sizeof(header),
      "--frame\r\n"
      "Content-Type: image/jpeg\r\n"
      "Content-Length: %u\r\n\r\n",
      fb->len
    );

    res = httpd_resp_send_chunk(req, header, header_len);

    if (res == ESP_OK) {
      res = httpd_resp_send_chunk(
        req,
        (const char *)fb->buf,
        fb->len
      );
    }

    if (res == ESP_OK) {
      res = httpd_resp_send_chunk(req, "\r\n", 2);
    }

    esp_camera_fb_return(fb);

    if (res != ESP_OK) {
      Serial.println("Stream client disconnected");
      break;
    }
  }

  return res;
}

// =====================================================
// START CAMERA SERVER
// =====================================================
void startCameraServer() {
  httpd_config_t config = HTTPD_DEFAULT_CONFIG();

  config.server_port = 8080;
  config.max_uri_handlers = 4;

  httpd_uri_t stream_uri;
  stream_uri.uri      = "/stream";
  stream_uri.method   = HTTP_GET;
  stream_uri.handler  = stream_handler;
  stream_uri.user_ctx = NULL;

  esp_err_t result = httpd_start(&stream_httpd, &config);

  if (result == ESP_OK) {
    httpd_register_uri_handler(stream_httpd, &stream_uri);
    Serial.println("Camera HTTP server started");
  } else {
    Serial.printf("HTTP server failed: 0x%x\n", result);
  }
}

// =====================================================
// CAMERA INIT (TOI UU TOC DO & GIAM DELAY)
// =====================================================
bool initCamera() {
  camera_config_t config = {};

  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;

  config.pin_d0       = Y2_GPIO_NUM;
  config.pin_d1       = Y3_GPIO_NUM;
  config.pin_d2       = Y4_GPIO_NUM;
  config.pin_d3       = Y5_GPIO_NUM;
  config.pin_d4       = Y6_GPIO_NUM;
  config.pin_d5       = Y7_GPIO_NUM;
  config.pin_d6       = Y8_GPIO_NUM;
  config.pin_d7       = Y9_GPIO_NUM;

  config.pin_xclk     = XCLK_GPIO_NUM;
  config.pin_pclk     = PCLK_GPIO_NUM;
  config.pin_vsync    = VSYNC_GPIO_NUM;
  config.pin_href     = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn     = PWDN_GPIO_NUM;
  config.pin_reset    = RESET_GPIO_NUM;

  // Tang len 20MHz de tang FPS (neu bi loi 0x106 thi ha xuong 16000000)
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;

  if (psramFound()) {
    Serial.println("PSRAM OK -> Dung PSRAM (Toi uu FPS)");
    config.fb_location  = CAMERA_FB_IN_PSRAM;
    config.frame_size   = FRAMESIZE_QVGA; // 320x240 (rat muot)
    config.jpeg_quality = 15;             // Giam dung luong anh de truyen nhanh hon
    config.fb_count     = 2;
    config.grab_mode    = CAMERA_GRAB_LATEST; // Luon lay khung hinh moi nhat, bo khung tre
  } else {
    Serial.println("Khong co PSRAM -> Ep dung DRAM (QQVGA)");
    config.fb_location  = CAMERA_FB_IN_DRAM;
    config.frame_size   = FRAMESIZE_QQVGA;
    config.jpeg_quality = 20;
    config.fb_count     = 1;
    config.grab_mode    = CAMERA_GRAB_WHEN_EMPTY;
  }

  esp_err_t err = esp_camera_init(&config);

  if (err != ESP_OK) {
    Serial.printf("Camera init FAILED: 0x%x\n", err);
    return false;
  }

  sensor_t *s = esp_camera_sensor_get();
  if (s != NULL) {
    s->set_brightness(s, 0);
    s->set_contrast(s, 0);
    s->set_saturation(s, 0);
  }

  Serial.println("Camera init OK");
  return true;
}

// =====================================================
// WIFI
// =====================================================
void connectWiFi() {
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);
  WiFi.setMinSecurity(WIFI_AUTH_WPA_WPA2_PSK);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  Serial.print("Connecting WiFi");

  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }

  Serial.println();
  Serial.println("WiFi connected");

  Serial.print("ESP32-CAM IP: ");
  Serial.println(WiFi.localIP());
}

// =====================================================
// SETUP
// =====================================================
void setup() {
  pinMode(FLASH_LED_PIN, OUTPUT);
  digitalWrite(FLASH_LED_PIN, LOW);

  Serial.begin(115200);
  delay(1500);

  Serial.println();
  Serial.println("==================================");
  Serial.println(" AIoT SMART SPACE - ESP32 CAM");
  Serial.println("==================================");

  if (!initCamera()) {
    Serial.println("STOP: Camera init error");
    return;
  }

  cameraReady = true;
  connectWiFi();
  startCameraServer();

  Serial.println();
  Serial.println("CAMERA READY");

  Serial.print("Stream URL: http://");
  Serial.print(WiFi.localIP());
  Serial.println(":8080/stream");
}

// =====================================================
// LOOP
// =====================================================
void loop() {
  if (!cameraReady) {
    delay(1000);
    return;
  }

  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("WiFi lost - reconnecting");
    connectWiFi();
  }

  delay(1000);
}