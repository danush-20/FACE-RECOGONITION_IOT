/*
  ESP32-S3 Face Recognition Node — Minimal
  ─────────────────────────────────────────
  • MJPEG stream : http://<IP>:81/stream
  • Result POST  : http://<IP>/result  ← Python sends name+conf here

  I2C OLED wiring:
    VCC → 3.3V  |  GND → GND  |  SDA → GPIO2  |  SCL → GPIO3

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

// ── Server handles ────────────────────────────────────────────
httpd_handle_t stream_httpd = NULL;
httpd_handle_t main_httpd   = NULL;

// ── Result state ──────────────────────────────────────────────
char  g_name[64] = "Waiting...";
float g_conf     = 0.0f;
unsigned long g_result_ts = 0;

// ── OLED display ──────────────────────────────────────────────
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

void oledResult(const char* name, float conf) {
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

  // Name big
  display.setTextSize(2);
  display.setCursor(0, 16);
  char shortName[11];
  strncpy(shortName, name, 10);
  shortName[10] = '\0';
  display.print(shortName);

  // Confidence
  display.setTextSize(1);
  display.setCursor(0, 40);
  if (conf > 0) {
    char buf[20];
    snprintf(buf, sizeof(buf), "Match: %.1f%%", conf);
    display.print(buf);
    // Bar
    display.drawRect(0, 52, 128, 10, SH110X_WHITE);
    int barW = (int)((conf / 100.0f) * 126);
    display.fillRect(1, 53, barW, 8, SH110X_WHITE);
  } else {
    display.print("No match found");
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
  config.frame_size    = FRAMESIZE_VGA;    // 640x480 — best for face recognition
  config.jpeg_quality  = 10;               // sharp enough, not too heavy
  config.fb_count      = 3;               // triple buffer for smooth stream
  config.fb_location   = CAMERA_FB_IN_PSRAM;
  config.grab_mode     = CAMERA_GRAB_LATEST; // always freshest frame

  if (esp_camera_init(&config) != ESP_OK) return false;

  sensor_t* s = esp_camera_sensor_get();
  if (s) {
    s->set_vflip(s, 1);           // flip vertical
    s->set_hmirror(s, 1);         // mirror horizontal
    s->set_brightness(s, 1);      // slight brightness boost
    s->set_contrast(s, 1);        // slight contrast boost
    s->set_saturation(s, 0);      // natural color
    s->set_whitebal(s, 1);        // auto white balance on
    s->set_awb_gain(s, 1);        // AWB gain on
    s->set_exposure_ctrl(s, 1);   // auto exposure on
    s->set_aec2(s, 1);            // night mode auto exposure
    s->set_ae_level(s, 0);        // neutral AE level
    s->set_gain_ctrl(s, 1);       // auto gain on
    s->set_gainceiling(s, (gainceiling_t)4); // gain ceiling
    s->set_raw_gma(s, 1);         // raw gamma on
    s->set_lenc(s, 1);            // lens correction on
    s->set_bpc(s, 1);             // black pixel correction
    s->set_wpc(s, 1);             // white pixel correction
    s->set_dcw(s, 1);             // downsize enable
  }
  return true;
}

// ── MJPEG stream handler ──────────────────────────────────────
#define PART_BOUNDARY "fb"
static const char* STREAM_CONTENT_TYPE =
  "multipart/x-mixed-replace;boundary=" PART_BOUNDARY;
static const char* STREAM_BOUNDARY = "\r\n--fb\r\n";
static const char* STREAM_PART =
  "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";

esp_err_t stream_handler(httpd_req_t* req) {
  camera_fb_t* fb = NULL;
  char part_buf[64];

  httpd_resp_set_type(req, STREAM_CONTENT_TYPE);
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store");

  while (true) {
    fb = esp_camera_fb_get();
    if (!fb) break;

    if (httpd_resp_send_chunk(req, STREAM_BOUNDARY, strlen(STREAM_BOUNDARY)) != ESP_OK) {
      esp_camera_fb_return(fb); break;
    }
    size_t hlen = snprintf(part_buf, sizeof(part_buf), STREAM_PART, fb->len);
    if (httpd_resp_send_chunk(req, part_buf, hlen) != ESP_OK) {
      esp_camera_fb_return(fb); break;
    }
    if (httpd_resp_send_chunk(req, (const char*)fb->buf, fb->len) != ESP_OK) {
      esp_camera_fb_return(fb); break;
    }
    esp_camera_fb_return(fb);
  }
  return ESP_OK;
}

// ── /result POST handler ──────────────────────────────────────
esp_err_t result_handler(httpd_req_t* req) {
  char buf[128];
  int len = min((int)req->content_len, (int)sizeof(buf) - 1);
  if (len <= 0) { httpd_resp_send(req, "empty", 5); return ESP_OK; }
  httpd_req_recv(req, buf, len);
  buf[len] = '\0';

  // Parse name=X&conf=Y
  char name[64] = "Unknown";
  float conf = 0.0f;
  char* p = buf;
  while (p && *p) {
    char key[32] = {}, value[64] = {};
    sscanf(p, "%31[^=]=%63[^&]", key, value);
    if (strcmp(key, "name") == 0) {
      for (int i = 0; value[i]; i++) if (value[i] == '+') value[i] = ' ';
      strncpy(name, value, 63);
    }
    if (strcmp(key, "conf") == 0) conf = atof(value);
    p = strchr(p, '&');
    if (p) p++;
  }

  strncpy(g_name, name, 63);
  g_conf     = conf;
  g_result_ts = millis();

  Serial.printf("[Result] %s  %.1f%%\n", name, conf);
  oledResult(name, conf);

  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_send(req, "OK", 2);
  return ESP_OK;
}

// ── Start servers ─────────────────────────────────────────────
void startServers() {
  // Stream server on port 81
  httpd_config_t scfg = HTTPD_DEFAULT_CONFIG();
  scfg.server_port = 81;
  scfg.ctrl_port   = 32768;
  scfg.max_uri_handlers = 2;
  httpd_uri_t stream_uri = { "/stream", HTTP_GET, stream_handler, NULL };
  if (httpd_start(&stream_httpd, &scfg) == ESP_OK)
    httpd_register_uri_handler(stream_httpd, &stream_uri);

  // Main server on port 80 — result endpoint only
  httpd_config_t mcfg = HTTPD_DEFAULT_CONFIG();
  mcfg.server_port      = 80;
  mcfg.ctrl_port        = 32769;
  mcfg.max_uri_handlers = 2;
  httpd_uri_t result_uri = { "/result", HTTP_POST, result_handler, NULL };
  if (httpd_start(&main_httpd, &mcfg) == ESP_OK)
    httpd_register_uri_handler(main_httpd, &result_uri);

  String ip = WiFi.localIP().toString();
  Serial.println("\n========================================");
  Serial.println("  ESP32-S3 Face Recognition Ready!");
  Serial.println("========================================");
  Serial.printf("  Stream : http://%s:81/stream\n", ip.c_str());
  Serial.printf("  Result : http://%s/result (POST)\n", ip.c_str());
  Serial.println("========================================");
  Serial.printf("\n  Run Python:\n");
  Serial.printf("  python face_recognition.py --esp %s\n\n", ip.c_str());
}

// ── Setup ─────────────────────────────────────────────────────
void setup() {
  Serial.begin(115200);
  while (!Serial) delay(10); // wait for USB CDC — critical for OTG boards
  delay(500);
  Serial.println("\nBooting ESP32-S3 FaceCam...");

  // OLED init first so we can show status
  I2Cbus.begin(I2C_SDA, I2C_SCL, 400000);
  oledOK = display.begin(0x3C, true);
  if (oledOK) {
    Serial.println("OLED OK");
    oledBoot("Initializing...");
  } else {
    Serial.println("OLED not found — continuing without display");
  }

  // Camera
  oledBoot("Camera init...");
  if (!initCamera()) {
    Serial.println("Camera FAILED!");
    oledBoot("Camera FAILED!\nCheck wiring.");
    while (true) delay(1000);
  }
  Serial.println("Camera OK");

  // WiFi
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
    oledBoot("WiFi FAILED!\nCheck credentials.");
    while (true) delay(1000);
  }
  Serial.println(" connected!");
  esp_wifi_set_ps(WIFI_PS_NONE); // disable power save = max FPS

  // Servers
  startServers();
  oledIP(WiFi.localIP().toString());
}

// ── Loop ──────────────────────────────────────────────────────
void loop() {
  delay(10000);

  // Clear stale result after 15 seconds
  if (g_result_ts > 0 && millis() - g_result_ts > 15000) {
    g_result_ts = 0;
    strncpy(g_name, "Scanning...", 63);
    g_conf = 0;
    oledIP(WiFi.localIP().toString());
  }

  // WiFi watchdog
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("WiFi lost — reconnecting...");
    oledBoot("WiFi lost...\nReconnecting");
    WiFi.reconnect();
  }
}
