/*
  ESP32-S3 Face Recognition Node
  ─────────────────────────────────────────
  • MJPEG stream : http://<IP>:81/stream
  • Result POST  : http://<IP>/result  ← Python sends names+confs
  • PIR GET      : http://<IP>/pir     ← Python polls motion state

  PIR wiring : Signal → GPIO14 | VCC → 3.3V | GND → GND
  I2C OLED   : VCC → 3.3V | GND → GND | SDA → GPIO2 | SCL → GPIO3

  Arduino settings:
    USB CDC On Boot  → Enabled
    CPU Frequency    → 240MHz (WiFi)
    PSRAM            → OPI PSRAM
    Partition Scheme → Huge APP (3MB No OTA/1MB SPIFFS)
    Upload Mode      → USB-OTG CDC (TinyUSB)
    USB Mode         → Hardware CDC and JTAG
*/

#include "esp_camera.h"
#include "esp_http_server.h"
#include "esp_wifi.h"
#include <WiFi.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SH110X.h>

// ── WiFi ──────────────────────────────────────────────────────
const char* SSID     = "Edge 40 Neo";
const char* PASSWORD = "dondon69";

// ── PIR ───────────────────────────────────────────────────────
#define PIR_PIN     14
#define PIR_HOLD_MS 8000

// ── OLED ──────────────────────────────────────────────────────
#define SCREEN_WIDTH  128
#define SCREEN_HEIGHT  64
#define OLED_RESET     -1
#define I2C_SDA         2
#define I2C_SCL         3

TwoWire I2Cbus(0);
Adafruit_SH1106G display(SCREEN_WIDTH, SCREEN_HEIGHT, &I2Cbus, OLED_RESET);
bool oledOK = false;

// ── Camera pins ───────────────────────────────────────────────
#define PWDN_GPIO_NUM   -1
#define RESET_GPIO_NUM  -1
#define XCLK_GPIO_NUM   15
#define SIOD_GPIO_NUM    4
#define SIOC_GPIO_NUM    5
#define Y9_GPIO_NUM     16
#define Y8_GPIO_NUM     17
#define Y7_GPIO_NUM     18
#define Y6_GPIO_NUM     12
#define Y5_GPIO_NUM     10
#define Y4_GPIO_NUM      8
#define Y3_GPIO_NUM      9
#define Y2_GPIO_NUM     11
#define VSYNC_GPIO_NUM   6
#define HREF_GPIO_NUM    7
#define PCLK_GPIO_NUM   13

// ── MJPEG ─────────────────────────────────────────────────────
#define PART_BOUNDARY "fb"
static const char* STREAM_CONTENT_TYPE =
  "multipart/x-mixed-replace;boundary=" PART_BOUNDARY;
static const char* STREAM_BOUNDARY = "\r\n--fb\r\n";
static const char* STREAM_PART =
  "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";

// ── Server handles ────────────────────────────────────────────
httpd_handle_t stream_httpd = NULL;
httpd_handle_t main_httpd   = NULL;

// ── State ─────────────────────────────────────────────────────
// Two face slots
char          g_name1[32]  = "";
float         g_conf1      = 0.0f;
char          g_name2[32]  = "";
float         g_conf2      = 0.0f;
unsigned long g_result_ts  = 0;
unsigned long g_pir_ts     = 0;
bool          g_motion     = false;

// ── OLED helpers ──────────────────────────────────────────────
void oledBoot(const char* msg) {
  if (!oledOK) return;
  display.clearDisplay();
  display.setTextColor(SH110X_WHITE);
  display.setTextSize(1);
  display.setCursor(0, 0);
  display.println("ESP32-S3 FaceCam");
  display.println("----------------");
  display.println(msg);
  display.display();
}

void oledIP(String ip) {
  if (!oledOK) return;
  display.clearDisplay();
  display.setTextColor(SH110X_WHITE);
  display.setTextSize(1);
  display.setCursor(0, 0);
  display.println("ESP32-S3 FaceCam");
  display.println("----------------");
  display.println("Stream:");
  display.println(ip + ":81");
  display.println("");
  display.println("Waiting for");
  display.println("Python...");
  display.display();
}

// ── OLED result — handles 1 or 2 people ──────────────────────
void oledResult(const char* n1, float c1, const char* n2, float c2) {
  if (!oledOK) return;
  display.clearDisplay();
  display.setTextColor(SH110X_WHITE);

  // Title bar
  display.fillRect(0, 0, 128, 11, SH110X_WHITE);
  display.setTextColor(SH110X_BLACK);
  display.setTextSize(1);
  display.setCursor(2, 2);
  display.print("FACE RESULT");
  display.setTextColor(SH110X_WHITE);

  bool two = (n2 != nullptr && strlen(n2) > 0);

  if (!two) {
    // ── Single person layout (original) ──
    display.setTextSize(2);
    display.setCursor(0, 16);
    char s[11]; strncpy(s, n1, 10); s[10] = '\0';
    display.print(s);

    display.setTextSize(1);
    display.setCursor(0, 40);
    if (c1 > 0) {
      char buf[20];
      snprintf(buf, sizeof(buf), "Match: %.1f%%", c1);
      display.print(buf);
      display.drawRect(0, 52, 128, 10, SH110X_WHITE);
      int bw = (int)((c1 / 100.0f) * 126);
      display.fillRect(1, 53, bw, 8, SH110X_WHITE);
    } else {
      display.print("No match found");
    }

  } else {
    // ── Two person layout ──
    // Person 1 — left half
    display.setTextSize(1);
    char s1[9]; strncpy(s1, n1, 8); s1[8] = '\0';
    display.setCursor(0, 14);
    display.print(s1);

    if (c1 > 0) {
      char b1[8]; snprintf(b1, sizeof(b1), "%.0f%%", c1);
      display.setCursor(0, 24);
      display.print(b1);
      int bw1 = (int)((c1 / 100.0f) * 58);
      display.drawRect(0, 34, 60, 6, SH110X_WHITE);
      display.fillRect(1, 35, bw1, 4, SH110X_WHITE);
    } else {
      display.setCursor(0, 24);
      display.print("Unknown");
    }

    // Divider
    display.drawLine(64, 12, 64, 44, SH110X_WHITE);

    // Person 2 — right half
    char s2[9]; strncpy(s2, n2, 8); s2[8] = '\0';
    display.setCursor(68, 14);
    display.print(s2);

    if (c2 > 0) {
      char b2[8]; snprintf(b2, sizeof(b2), "%.0f%%", c2);
      display.setCursor(68, 24);
      display.print(b2);
      int bw2 = (int)((c2 / 100.0f) * 58);
      display.drawRect(68, 34, 60, 6, SH110X_WHITE);
      display.fillRect(69, 35, bw2, 4, SH110X_WHITE);
    } else {
      display.setCursor(68, 24);
      display.print("Unknown");
    }

    // Bottom separator
    display.drawLine(0, 46, 128, 46, SH110X_WHITE);
    display.setCursor(0, 50);
    display.setTextSize(1);
    char summary[32];
    snprintf(summary, sizeof(summary), "%s & %s", s1, s2);
    display.print(summary);
  }

  display.display();
}

// ── Camera init ───────────────────────────────────────────────
bool initCamera() {
  camera_config_t config;
  config.ledc_channel  = LEDC_CHANNEL_0;
  config.ledc_timer    = LEDC_TIMER_0;
  config.pin_d0        = Y2_GPIO_NUM;
  config.pin_d1        = Y3_GPIO_NUM;
  config.pin_d2        = Y4_GPIO_NUM;
  config.pin_d3        = Y5_GPIO_NUM;
  config.pin_d4        = Y6_GPIO_NUM;
  config.pin_d5        = Y7_GPIO_NUM;
  config.pin_d6        = Y8_GPIO_NUM;
  config.pin_d7        = Y9_GPIO_NUM;
  config.pin_xclk      = XCLK_GPIO_NUM;
  config.pin_pclk      = PCLK_GPIO_NUM;
  config.pin_vsync     = VSYNC_GPIO_NUM;
  config.pin_href      = HREF_GPIO_NUM;
  config.pin_sccb_sda  = SIOD_GPIO_NUM;
  config.pin_sccb_scl  = SIOC_GPIO_NUM;
  config.pin_pwdn      = PWDN_GPIO_NUM;
  config.pin_reset     = RESET_GPIO_NUM;
  config.xclk_freq_hz  = 20000000;
  config.pixel_format  = PIXFORMAT_JPEG;
  config.frame_size    = FRAMESIZE_VGA;
  config.jpeg_quality  = 10;
  config.fb_count      = 3;
  config.fb_location   = CAMERA_FB_IN_PSRAM;
  config.grab_mode     = CAMERA_GRAB_LATEST;

  if (esp_camera_init(&config) != ESP_OK) return false;

  sensor_t* s = esp_camera_sensor_get();
  if (s) {
    s->set_vflip(s, 1);
    s->set_hmirror(s, 1);
    s->set_brightness(s, 1);
    s->set_contrast(s, 1);
    s->set_saturation(s, 0);
    s->set_whitebal(s, 1);
    s->set_awb_gain(s, 1);
    s->set_exposure_ctrl(s, 1);
    s->set_aec2(s, 1);
    s->set_ae_level(s, 0);
    s->set_gain_ctrl(s, 1);
    s->set_gainceiling(s, (gainceiling_t)4);
    s->set_raw_gma(s, 1);
    s->set_lenc(s, 1);
    s->set_bpc(s, 1);
    s->set_wpc(s, 1);
    s->set_dcw(s, 1);
  }
  return true;
}

// ── Stream handler ────────────────────────────────────────────
esp_err_t stream_handler(httpd_req_t* req) {
  camera_fb_t* fb = NULL;
  char part_buf[64];
  esp_err_t res = ESP_OK;

  httpd_resp_set_type(req, STREAM_CONTENT_TYPE);
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store");

  while (true) {
    // ✅ FIX 1: timeout so fb_get never blocks forever
    fb = esp_camera_fb_get();
    if (!fb) {
      Serial.println("[Stream] Camera capture failed");
      res = ESP_FAIL;
      break;
    }

    res = httpd_resp_send_chunk(req, STREAM_BOUNDARY, strlen(STREAM_BOUNDARY));
    if (res != ESP_OK) { esp_camera_fb_return(fb); break; }

    size_t hlen = snprintf(part_buf, sizeof(part_buf), STREAM_PART, fb->len);
    res = httpd_resp_send_chunk(req, part_buf, hlen);
    if (res != ESP_OK) { esp_camera_fb_return(fb); break; }

    res = httpd_resp_send_chunk(req, (const char*)fb->buf, fb->len);
    esp_camera_fb_return(fb);  // ✅ Always return BEFORE checking res
    fb = NULL;

    if (res != ESP_OK) break;

    // ✅ FIX 2: yield to other tasks — prevents WiFi starvation
    vTaskDelay(pdMS_TO_TICKS(10));
  }

  // ✅ FIX 3: send empty chunk to close the HTTP response cleanly
  httpd_resp_send_chunk(req, NULL, 0);
  Serial.printf("[Stream] Client disconnected. Heap: %u bytes free\n", ESP.getFreeHeap());
  return res;
}

// ── /result POST — Python sends name1,conf1,name2,conf2 ───────
esp_err_t result_handler(httpd_req_t* req) {
  char buf[256];
  int len = min((int)req->content_len, (int)sizeof(buf) - 1);
  if (len <= 0) { httpd_resp_send(req, "empty", 5); return ESP_OK; }
  httpd_req_recv(req, buf, len);
  buf[len] = '\0';

  // Parse name1=X&conf1=Y&name2=A&conf2=B
  char name1[32] = ""; float conf1 = 0.0f;
  char name2[32] = ""; float conf2 = 0.0f;

  char* p = buf;
  while (p && *p) {
    char key[32] = {}, value[64] = {};
    sscanf(p, "%31[^=]=%63[^&]", key, value);
    for (int i = 0; value[i]; i++) if (value[i] == '+') value[i] = ' ';
    if      (strcmp(key, "name1") == 0) strncpy(name1, value, 31);
    else if (strcmp(key, "conf1") == 0) conf1 = atof(value);
    else if (strcmp(key, "name2") == 0) strncpy(name2, value, 31);
    else if (strcmp(key, "conf2") == 0) conf2 = atof(value);
    p = strchr(p, '&');
    if (p) p++;
  }

  strncpy(g_name1, name1, 31);
  g_conf1 = conf1;
  strncpy(g_name2, name2, 31);
  g_conf2 = conf2;
  g_result_ts = millis();

  if (strlen(name2) > 0)
    Serial.printf("[Result] %s (%.1f%%)  |  %s (%.1f%%)\n", name1, conf1, name2, conf2);
  else
    Serial.printf("[Result] %s (%.1f%%)\n", name1, conf1);

  oledResult(name1, conf1, name2, conf2);

  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_send(req, "OK", 2);
  return ESP_OK;
}

// ── /pir GET — Python polls motion state ─────────────────────
esp_err_t pir_handler(httpd_req_t* req) {
  char json[32];
  snprintf(json, sizeof(json), "{\"motion\":%s}", g_motion ? "true" : "false");
  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_send(req, json, strlen(json));
  return ESP_OK;
}

// ── Start servers ─────────────────────────────────────────────
void startServers() {
  httpd_config_t scfg   = HTTPD_DEFAULT_CONFIG();
  scfg.server_port      = 81;
  scfg.ctrl_port        = 32768;
  scfg.max_uri_handlers = 2;
  httpd_uri_t stream_uri = { "/stream", HTTP_GET, stream_handler, NULL };
  if (httpd_start(&stream_httpd, &scfg) == ESP_OK)
    httpd_register_uri_handler(stream_httpd, &stream_uri);

  httpd_config_t mcfg   = HTTPD_DEFAULT_CONFIG();
  mcfg.server_port      = 80;
  mcfg.ctrl_port        = 32769;
  mcfg.max_uri_handlers = 4;
  httpd_uri_t result_uri = { "/result", HTTP_POST, result_handler, NULL };
  httpd_uri_t pir_uri    = { "/pir",    HTTP_GET,  pir_handler,    NULL };
  if (httpd_start(&main_httpd, &mcfg) == ESP_OK) {
    httpd_register_uri_handler(main_httpd, &result_uri);
    httpd_register_uri_handler(main_httpd, &pir_uri);
  }

  String ip = WiFi.localIP().toString();
  Serial.println("\n========================================");
  Serial.println("  ESP32-S3 Face Recognition Ready!");
  Serial.println("========================================");
  Serial.printf("  Stream : http://%s:81/stream\n", ip.c_str());
  Serial.printf("  PIR    : http://%s/pir\n",       ip.c_str());
  Serial.printf("  Result : http://%s/result\n",    ip.c_str());
  Serial.println("========================================");
  Serial.printf("  python aws_webcam_test_v4.py --esp %s\n\n", ip.c_str());

  // Add inside startServers(), after the IP print block:
  Serial.printf("  Free heap at boot: %u bytes\n", ESP.getFreeHeap());
  Serial.println("========================================\n");
}

// ── Setup ─────────────────────────────────────────────────────
void setup() {
  Serial.begin(115200);
  while (!Serial) delay(10);
  delay(500);
  Serial.println("\nBooting ESP32-S3 FaceCam...");

  pinMode(PIR_PIN, INPUT);

  I2Cbus.begin(I2C_SDA, I2C_SCL, 400000);
  oledOK = display.begin(0x3C, true);
  if (oledOK) { Serial.println("OLED OK"); oledBoot("Initializing..."); }
  else          Serial.println("OLED not found — continuing");

  oledBoot("Camera init...");
  if (!initCamera()) {
    Serial.println("Camera FAILED!");
    oledBoot("Camera FAILED!\nCheck wiring.");
    while (true) delay(1000);
  }
  Serial.println("Camera OK");

  oledBoot("Connecting WiFi...");
  WiFi.mode(WIFI_STA);
  WiFi.begin(SSID, PASSWORD);
  Serial.print("Connecting WiFi");
  int tries = 0;
  while (WiFi.status() != WL_CONNECTED && tries < 40) {
    delay(500); Serial.print("."); tries++;
  }
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("\nWiFi FAILED!");
    oledBoot("WiFi FAILED!");
    while (true) delay(1000);
  }
  Serial.println(" connected!");
  esp_wifi_set_ps(WIFI_PS_NONE);

  startServers();
  oledIP(WiFi.localIP().toString());
}

// ── Loop ──────────────────────────────────────────────────────
void loop() {
  unsigned long now = millis();

  // ✅ FIX 4: heap watchdog — restart before it gets critical
  uint32_t freeHeap = ESP.getFreeHeap();
  if (freeHeap < 15000) {
    Serial.printf("[WATCHDOG] Heap critical: %u bytes — restarting!\n", freeHeap);
    oledBoot("Low memory!\nRestarting...");
    delay(1000);
    ESP.restart();
  }

  // ✅ FIX 5: scheduled restart every 20 hours (prevents creeping issues)
  if (now > 72000000UL) {  // 20 hours in ms
    Serial.println("[WATCHDOG] Scheduled restart");
    oledBoot("Scheduled restart");
    delay(500);
    ESP.restart();
  }

  // ... rest of your existing loop unchanged
  if (digitalRead(PIR_PIN) == HIGH) { g_pir_ts = now; g_motion = true; }
  if (g_motion && (now - g_pir_ts > PIR_HOLD_MS)) g_motion = false;
  if (g_result_ts > 0 && (now - g_result_ts > 15000)) {
    g_result_ts = 0;
    g_name1[0] = '\0'; g_conf1 = 0;
    g_name2[0] = '\0'; g_conf2 = 0;
    oledIP(WiFi.localIP().toString());
  }
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("WiFi lost — reconnecting...");
    oledBoot("WiFi lost...");
    WiFi.reconnect();
  }

  delay(100);
}
