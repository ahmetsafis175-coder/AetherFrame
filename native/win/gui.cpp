// gui.cpp -- the control window: pick how to show the video, press Start. Arabic / English.
#include <windows.h>
#include <shellapi.h>

#include <atomic>
#include <cstdio>
#include <cwchar>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "app.h"
#include "log.h"
#include "plugins.h"
#include "support.h"
#include "../engine/update.h"

#ifdef _MSC_VER
#pragma comment(linker, "\"/manifestdependency:type='win32' name='Microsoft.Windows.Common-Controls' version='6.0.0.0' processorArchitecture='*' publicKeyToken='6595b64144ccf1df' language='*'\"")
#endif

namespace {

enum { ID_MODE = 101, ID_GEN, ID_FLOW, ID_UPS, ID_SHARP, ID_GPU, ID_MON, ID_PERF, ID_CAPWIN, ID_PROFILE, ID_OSD, ID_VSYNC, ID_START, ID_STOP, ID_TEST, ID_TESTDISP,
       ID_OPENLOG, ID_LANG, ID_LOG, ID_TITLE, ID_SUB, ID_HINT, ID_DELAY, ID_LBL_MODE, ID_LBL_GEN, ID_LBL_FLOW, ID_LBL_UPS, ID_LBL_SHARP, ID_LBL_GPU, ID_LBL_MON,
       ID_BLUR, ID_PRESET, ID_LBL_BLUR, ID_LBL_PRESET,
       ID_LIMIT, ID_PLUGIN, ID_LBL_LIMIT, ID_LBL_PLUGIN, ID_HUD, ID_PROFILES, ID_REPORT, ID_UPDATE };
const UINT WM_APP_LOG = WM_APP + 1, WM_APP_DONE = WM_APP + 2;

// generation choices: 0..5 = fixed multipliers, 6..12 = target frame rates
const int kMults[6] = {2, 3, 4, 5, 6, 8};
const int kTargets[7] = {60, 72, 90, 120, 144, 165, 240};
const int kFlows[6] = {0, 100, 50, 33, 25, 20};       // 0 = automatic
const int kSharps[5] = {0, 15, 30, 50, 80};
const int kBlurs[4] = {0, 25, 50, 100};
const int kLimits[6] = {0, 30, 60, 90, 120, 144};
const int kHotkeyScale = 1;                                   // Ctrl+Alt+F7: start / stop scaling the game that is in front, with no countdown

struct Text {
  const wchar_t *sub, *mode, *modes[3], *gen, *gens[13], *flow, *flows[6], *ups, *upss[6], *sharp, *sharps[5], *gpu, *mon, *perf, *capwin, *profile, *osd, *vsync, *start,
      *stop, *testGpu, *testDisp, *openLog, *lang, *hint, *started, *testing, *testingDisp, *idle, *delayFixed, *delayTarget, *needWindow, *gpuAuto,
      *blur, *blurs[4], *preset, *presets[4], *limit, *noLimit, *plugin, *noPlugin, *hud, *profiles, *report, *update, *reportDone, *noProfiles, *checking,
      *upToDate, *newer, *localBuild;
};
const Text kAr = {
    L"مضاعفة إطارات الألعاب — برنامج مستقل",
    L"طريقة العرض", {L"نافذة", L"ملء الشاشة (بلا حواف)", L"طبقة فوق اللعبة"},
    L"توليد الإطارات", {L"×2", L"×3", L"×4", L"×5", L"×6", L"×8", L"هدف 60 إطار/ث", L"هدف 72", L"هدف 90", L"هدف 120", L"هدف 144", L"هدف 165", L"هدف 240"},
    L"Flow Scale (دقة الحركة)", {L"تلقائي (موصى به)", L"100%", L"50%", L"33%", L"25%", L"20%"},
    L"رفع الدقة", {L"بدون", L"أقرب نقطة (Nearest)", L"ثنائي الخطية", L"ثلاثي (Bicubic)", L"Lanczos (الأفضل)", L"AI شبكة عصبية (أوضح)"},
    L"الحدّة", {L"بدون", L"خفيفة", L"متوسطة", L"قوية", L"قوية جداً"},
    L"كرت الشاشة", L"الشاشة", L"وضع الأداء (أسرع، أقل دقة قليلاً)", L"التقاط نافذة اللعبة فقط (اضغط على اللعبة بعد العدّ التنازلي)", L"تذكّر إعدادات كل لعبة",
    L"عرض المعلومات على الشاشة (FPS والتأخير)", L"مزامنة عمودية (VSync)", L"ابدأ", L"إيقاف", L"اختبر كرت الشاشة", L"اختبر العرض (بلا لعبة)", L"افتح مجلد السجل", L"English",
    L"للعب على نفس الشاشة اختر «طبقة فوق اللعبة» وشغّل اللعبة بوضع «نافذة» أو «بلا حواف» (لا ملء الشاشة الحصري). للخروج: Ctrl+Alt+F10، إيقاف مؤقت: Ctrl+Alt+F9، "
    L"إظهار/إخفاء المعلومات: Ctrl+Alt+F8. عند أي مشكلة أرسل ملف السجل (زر «افتح مجلد السجل»).",
    L"يعمل… (للإيقاف: Ctrl+Alt+F7 أو Ctrl+Alt+F10)", L"جارٍ قياس كرت الشاشة… قد يستغرق دقيقة",
    L"صورة اختبار متحركة بلا لعبة… أغلق نافذة العرض أو اضغط Ctrl+Alt+F10 للإنهاء", L"جاهز. نصيحة: واللعبة أمامك اضغط Ctrl+Alt+F7 للبدء أو الإيقاف فورًا (بلا عدّ تنازلي).",
    L"التأخير الإضافي المتوقع: نحو %d/%d من زمن إطار اللعبة (%d ms عند 30 إطار/ث، %d ms عند 60). التأخير الصفري مستحيل: لا يمكن رسم إطار بين إطارين قبل وصول الثاني.",
    L"التأخير الإضافي المتوقع: نحو إطار واحد من اللعبة (25 ms عند 40 إطار/ث). إذا كان الهدف من مضاعفات سرعة اللعبة يُستخدم الجدول الأقل تأخيراً تلقائياً.",
    L"رفع الدقة يحتاج التقاط نافذة اللعبة؛ تم تفعيل ذلك.",
    L"تلقائي (أقوى كرت — موصى به)",
    L"ضبابية الحركة", {L"بدون", L"خفيفة", L"متوسطة", L"قوية"}, L"وضع سريع", {L"مخصص", L"أداء", L"متوازن", L"جودة"},
    L"محدد FPS (للعرض)", L"بدون", L"إضافة (Plugin)", L"بدون", L"حماية واجهة اللعبة (HUD)", L"بروفايلات الألعاب", L"تقرير أخطاء", L"فحص التحديثات",
    L"حُفظ التقرير وفُتح. أرسله عند أي مشكلة.", L"لا توجد بروفايلات بعد. فعّل «تذكّر إعدادات كل لعبة» وشغّل لعبة.", L"جارٍ فحص التحديثات…", L"لديك آخر إصدار: ",
    L"يوجد إصدار أحدث، فُتحت صفحة التنزيل: ", L"نسخة محلية بلا رقم إصدار. آخر إصدار منشور: "};
const Text kEn = {
    L"Game frame generation — standalone",
    L"Display mode", {L"Window", L"Borderless full screen", L"Overlay on top of the game"},
    L"Frame generation", {L"x2", L"x3", L"x4", L"x5", L"x6", L"x8", L"Target 60 fps", L"Target 72", L"Target 90", L"Target 120", L"Target 144", L"Target 165", L"Target 240"},
    L"Flow Scale (motion detail)", {L"Auto (recommended)", L"100%", L"50%", L"33%", L"25%", L"20%"},
    L"Upscaling", {L"Off", L"Nearest", L"Bilinear", L"Bicubic", L"Lanczos (best)", L"AI neural (sharpest)"},
    L"Sharpening", {L"Off", L"Light", L"Medium", L"Strong", L"Very strong"},
    L"Graphics card", L"Monitor", L"Performance mode (faster, slightly less exact)", L"Capture only the game window (click on the game after the countdown)",
    L"Remember settings per game", L"On-screen display (FPS and delay)", L"VSync", L"Start", L"Stop", L"Test my graphics card", L"Test the display (no game)",
    L"Open the log folder", L"العربية",
    L"To play on one screen choose “Overlay on top of the game” and run the game Windowed or Borderless (not exclusive full screen). Quit: Ctrl+Alt+F10, "
    L"pause generation: Ctrl+Alt+F9, on-screen display: Ctrl+Alt+F8. If something fails, send the log file (button “Open the log folder”).",
    L"Running... (stop with Ctrl+Alt+F7 or Ctrl+Alt+F10)", L"Measuring your graphics card... this can take a minute",
    L"Showing a moving test picture, no game needed... close the output window or press Ctrl+Alt+F10 to end", L"Ready. Tip: with your game in front, press Ctrl+Alt+F7 to start or stop at once (no countdown).",
    L"Expected extra delay: about %d/%d of one game frame (%d ms at 30 fps, %d ms at 60 fps). Zero delay is impossible: a frame between two real frames can only be drawn once the second one exists.",
    L"Expected extra delay: about one game frame (25 ms at 40 fps). If the target is a whole multiple of the game's frame rate the lower-delay fixed schedule is used automatically.",
    L"Upscaling needs the game window to be captured; that option was switched on.",
    L"Automatic (strongest card, recommended)",
    L"Motion blur", {L"Off", L"Light", L"Medium", L"Strong"}, L"Preset", {L"Custom", L"Performance", L"Balanced", L"Quality"},
    L"FPS limit (shown)", L"Off", L"Plugin effect", L"None", L"HUD protection", L"Game profiles", L"Error report", L"Check for updates",
    L"The report was saved and opened. Send it when something goes wrong.", L"No profiles yet. Switch on “Remember settings per game” and start a game.", L"Checking for updates...",
    L"You have the newest version: ", L"A newer version exists, the download page was opened: ", L"Local build without a version number. Newest release: "};

struct App {
  HWND wnd = nullptr;
  HFONT font = nullptr, big = nullptr;
  bool ar = true;
  int dpi = 96;
  std::vector<ae::AdapterInfo> adapters;
  std::vector<ae::MonitorInfo> monitors;       // all monitors of all cards: the window's list and ae::Settings::output use this order
  std::thread worker;
  std::atomic<bool> stop{false};
  bool busy = false;
  bool hotkeyRun = false;       // the running session was started with the hotkey: the window was not minimised, so it is not restored either
} g;

int S(int v) { return MulDiv(v, g.dpi, 96); }
HWND C(int id) { return GetDlgItem(g.wnd, id); }
const Text& T() { return g.ar ? kAr : kEn; }

std::wstring widen(const std::string& s) {
  const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
  std::wstring w(n > 0 ? n - 1 : 0, L'\0');
  if (n > 1) MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, &w[0], n);
  return w;
}

// ---- saved settings (%LOCALAPPDATA%\AETHERFRAME\settings.ini) -------------------------------------------------------------------
std::wstring iniPath() { return ae::dataDirW() + L"\\settings.ini"; }
const wchar_t* kSec = L"AETHERFRAME";

void putInt(const wchar_t* key, int v) {
  wchar_t b[24];
  wsprintfW(b, L"%d", v);
  WritePrivateProfileStringW(kSec, key, b, iniPath().c_str());
}
int getInt(const wchar_t* key, int def) { return (int)GetPrivateProfileIntW(kSec, key, def, iniPath().c_str()); }

void setSel(int id, int v) {
  const int n = (int)SendMessageW(C(id), CB_GETCOUNT, 0, 0);
  if (v < 0 || v >= n) v = 0;
  SendMessageW(C(id), CB_SETCURSEL, (WPARAM)v, 0);
}

HWND make(const wchar_t* cls, const wchar_t* text, DWORD style, int x, int y, int w, int h, int id, DWORD ex = 0) {
  HWND c = CreateWindowExW(ex, cls, text, WS_CHILD | WS_VISIBLE | style, S(x), S(y), S(w), S(h), g.wnd, (HMENU)(INT_PTR)id, GetModuleHandleW(nullptr), nullptr);
  SendMessageW(c, WM_SETFONT, (WPARAM)(id == ID_TITLE ? g.big : g.font), TRUE);
  return c;
}

void fillCombo(int id, const wchar_t* const* items, int n, int sel) {
  HWND c = C(id);
  SendMessageW(c, CB_RESETCONTENT, 0, 0);
  for (int i = 0; i < n; i++) SendMessageW(c, CB_ADDSTRING, 0, (LPARAM)items[i]);
  SendMessageW(c, CB_SETCURSEL, (WPARAM)(sel < 0 ? 0 : sel), 0);
}
int selOf(int id) { const LRESULT r = SendMessageW(C(id), CB_GETCURSEL, 0, 0); return r < 0 ? 0 : (int)r; }

void fillMonitors() {
  HWND c = C(ID_MON);
  SendMessageW(c, CB_RESETCONTENT, 0, 0);
  for (size_t k = 0; k < g.monitors.size(); k++) {
    const ae::MonitorInfo& m = g.monitors[k];
    std::string label = std::to_string(k + 1) + ":  " + m.name;
    if (g.adapters.size() > 1 && m.adapter >= 0 && m.adapter < (int)g.adapters.size()) label += "   (" + g.adapters[(size_t)m.adapter].name + ")";
    SendMessageW(c, CB_ADDSTRING, 0, (LPARAM)widen(label).c_str());
  }
  if (SendMessageW(c, CB_GETCOUNT, 0, 0) == 0) SendMessageW(c, CB_ADDSTRING, 0, (LPARAM)L"-");
  SendMessageW(c, CB_SETCURSEL, 0, 0);
}

std::vector<std::string> g_plugins;
void fillLimitsAndPlugins() {
  const Text& t = T();
  const int lim = selOf(ID_LIMIT), plg = selOf(ID_PLUGIN);
  const std::wstring n[6] = {t.noLimit, L"30", L"60", L"90", L"120", L"144"};
  const wchar_t* items[6];
  for (int i = 0; i < 6; i++) items[i] = n[i].c_str();
  fillCombo(ID_LIMIT, items, 6, lim);
  HWND c = C(ID_PLUGIN);
  SendMessageW(c, CB_RESETCONTENT, 0, 0);
  SendMessageW(c, CB_ADDSTRING, 0, (LPARAM)t.noPlugin);
  for (const std::string& p : g_plugins) SendMessageW(c, CB_ADDSTRING, 0, (LPARAM)widen(p).c_str());
  SendMessageW(c, CB_SETCURSEL, (WPARAM)(plg <= (int)g_plugins.size() ? plg : 0), 0);
}

void updateDelayInfo() {
  const Text& t = T();
  const int gsel = selOf(ID_GEN);
  wchar_t b[400];
  if (gsel < 6) {
    const int n = kMults[gsel];
    std::swprintf(b, 400, t.delayFixed, n - 1, n, (n - 1) * 1000 / (n * 30), (n - 1) * 1000 / (n * 60));
    b[399] = L'\0';
  } else {
    lstrcpynW(b, t.delayTarget, 400);
  }
  SetWindowTextW(C(ID_DELAY), b);
}

void applyLanguage() {
  const Text& t = T();
  const int m = selOf(ID_MODE), x = selOf(ID_GEN), f = selOf(ID_FLOW), u = selOf(ID_UPS), sh = selOf(ID_SHARP), bl = selOf(ID_BLUR), pr = selOf(ID_PRESET);
  SetWindowTextW(C(ID_SUB), t.sub);
  SetWindowTextW(C(ID_LBL_MODE), t.mode);
  SetWindowTextW(C(ID_LBL_GEN), t.gen);
  SetWindowTextW(C(ID_LBL_FLOW), t.flow);
  SetWindowTextW(C(ID_LBL_UPS), t.ups);
  SetWindowTextW(C(ID_LBL_SHARP), t.sharp);
  SetWindowTextW(C(ID_LBL_GPU), t.gpu);
  SetWindowTextW(C(ID_LBL_MON), t.mon);
  SetWindowTextW(C(ID_LBL_BLUR), t.blur);
  SetWindowTextW(C(ID_LBL_PRESET), t.preset);
  SetWindowTextW(C(ID_PERF), t.perf);
  SetWindowTextW(C(ID_LBL_LIMIT), t.limit);
  SetWindowTextW(C(ID_LBL_PLUGIN), t.plugin);
  SetWindowTextW(C(ID_HUD), t.hud);
  SetWindowTextW(C(ID_PROFILES), t.profiles);
  SetWindowTextW(C(ID_REPORT), t.report);
  SetWindowTextW(C(ID_UPDATE), t.update);
  fillLimitsAndPlugins();
  SetWindowTextW(C(ID_CAPWIN), t.capwin);
  SetWindowTextW(C(ID_PROFILE), t.profile);
  SetWindowTextW(C(ID_OSD), t.osd);
  SetWindowTextW(C(ID_VSYNC), t.vsync);
  SetWindowTextW(C(ID_START), t.start);
  SetWindowTextW(C(ID_STOP), t.stop);
  SetWindowTextW(C(ID_TEST), t.testGpu);
  SetWindowTextW(C(ID_TESTDISP), t.testDisp);
  SetWindowTextW(C(ID_OPENLOG), t.openLog);
  SetWindowTextW(C(ID_LANG), t.lang);
  SetWindowTextW(C(ID_HINT), t.hint);
  fillCombo(ID_MODE, t.modes, 3, m);
  fillCombo(ID_GEN, t.gens, 13, x);
  fillCombo(ID_FLOW, t.flows, 6, f);
  fillCombo(ID_UPS, t.upss, 6, u);
  fillCombo(ID_SHARP, t.sharps, 5, sh);
  fillCombo(ID_BLUR, t.blurs, 4, bl);
  fillCombo(ID_PRESET, t.presets, 4, pr);
  {
    HWND gc = C(ID_GPU);
    const int keep = selOf(ID_GPU);
    if (SendMessageW(gc, CB_GETCOUNT, 0, 0) > 0) {                // item 0 is always "Automatic"
      SendMessageW(gc, CB_DELETESTRING, 0, 0);
      SendMessageW(gc, CB_INSERTSTRING, 0, (LPARAM)t.gpuAuto);
      SendMessageW(gc, CB_SETCURSEL, keep, 0);
    }
  }
  updateDelayInfo();
}

bool checked(int id) { return SendMessageW(C(id), BM_GETCHECK, 0, 0) == BST_CHECKED; }
void setChecked(int id, bool v) { SendMessageW(C(id), BM_SETCHECK, v ? BST_CHECKED : BST_UNCHECKED, 0); }

// A preset is only a shortcut for Flow Scale + Performance mode (the two settings that trade speed for motion detail).
void applyPreset() {
  const int p = selOf(ID_PRESET);
  if (p == 0) return;
  setSel(ID_FLOW, p == 1 ? 4 : (p == 3 ? 2 : 0));      // 25 % | automatic | 50 %
  setChecked(ID_PERF, p == 1);
}

void saveSettings() {
  putInt(L"lang", g.ar ? 0 : 1);
  putInt(L"mode", selOf(ID_MODE));
  putInt(L"gen", selOf(ID_GEN));
  putInt(L"flow", selOf(ID_FLOW));
  putInt(L"upscale", selOf(ID_UPS));
  putInt(L"sharpen", selOf(ID_SHARP));
  putInt(L"blur", selOf(ID_BLUR));
  putInt(L"preset", selOf(ID_PRESET));
  putInt(L"gpu", selOf(ID_GPU));
  putInt(L"monitor", selOf(ID_MON));
  putInt(L"perf", checked(ID_PERF) ? 1 : 0);
  putInt(L"capwin", checked(ID_CAPWIN) ? 1 : 0);
  putInt(L"profile", checked(ID_PROFILE) ? 1 : 0);
  putInt(L"osd", checked(ID_OSD) ? 1 : 0);
  putInt(L"vsync", checked(ID_VSYNC) ? 1 : 0);
  putInt(L"limit", selOf(ID_LIMIT));
  putInt(L"hud", checked(ID_HUD) ? 1 : 0);
  const int ps = selOf(ID_PLUGIN) - 1;
  WritePrivateProfileStringW(kSec, L"plugin", ps >= 0 && ps < (int)g_plugins.size() ? widen(g_plugins[(size_t)ps]).c_str() : L"", iniPath().c_str());
}

void loadSettings() {
  setSel(ID_MODE, getInt(L"mode", 0));
  setSel(ID_GEN, getInt(L"gen", 0));
  setSel(ID_FLOW, getInt(L"flow", 0));
  setSel(ID_UPS, getInt(L"upscale", 0));
  setSel(ID_SHARP, getInt(L"sharpen", 0));
  setSel(ID_BLUR, getInt(L"blur", 0));
  setSel(ID_PRESET, getInt(L"preset", 0));
  setSel(ID_GPU, getInt(L"gpu", 0));                  // 0 = Automatic
  fillMonitors();
  setSel(ID_MON, getInt(L"monitor", 0));
  setChecked(ID_PERF, getInt(L"perf", 0) != 0);
  setChecked(ID_CAPWIN, getInt(L"capwin", 0) != 0);
  setChecked(ID_PROFILE, getInt(L"profile", 0) != 0);
  setChecked(ID_OSD, getInt(L"osd", 1) != 0);
  setChecked(ID_VSYNC, getInt(L"vsync", 0) != 0);
  setSel(ID_LIMIT, getInt(L"limit", 0));
  setChecked(ID_HUD, getInt(L"hud", 1) != 0);
  wchar_t name[260] = L"";
  GetPrivateProfileStringW(kSec, L"plugin", L"", name, 260, iniPath().c_str());
  for (size_t i = 0; i < g_plugins.size(); i++) if (widen(g_plugins[i]) == name) setSel(ID_PLUGIN, (int)i + 1);
  updateDelayInfo();
}

void appendLog(const std::wstring& text) {
  std::wstring w;
  for (wchar_t ch : text) { if (ch == L'\n') w += L'\r'; w += ch; }
  w += L"\r\n";
  HWND e = C(ID_LOG);
  int len = GetWindowTextLengthW(e);
  if (len > 20000) {                               // keep the box small when the program runs for hours
    SendMessageW(e, EM_SETSEL, 0, (LPARAM)(len - 12000));
    SendMessageW(e, EM_REPLACESEL, FALSE, (LPARAM)L"");
    len = GetWindowTextLengthW(e);
  }
  SendMessageW(e, EM_SETSEL, (WPARAM)len, (LPARAM)len);
  SendMessageW(e, EM_REPLACESEL, FALSE, (LPARAM)w.c_str());
}

void post(const std::string& s) { PostMessageW(g.wnd, WM_APP_LOG, 0, (LPARAM) new std::wstring(widen(s))); }

void setBusy(bool b) {
  g.busy = b;
  EnableWindow(C(ID_START), !b);
  EnableWindow(C(ID_TEST), !b);
  EnableWindow(C(ID_TESTDISP), !b);
  EnableWindow(C(ID_STOP), b);
  for (int id : {ID_MODE, ID_PRESET, ID_BLUR, ID_GEN, ID_FLOW, ID_UPS, ID_SHARP, ID_GPU, ID_MON, ID_PERF, ID_CAPWIN, ID_PROFILE, ID_OSD, ID_VSYNC, ID_LIMIT, ID_PLUGIN, ID_HUD}) EnableWindow(C(id), !b);
}

ae::Settings collect() {
  ae::Settings s;
  s.adapter = selOf(ID_GPU) - 1;                      // item 0 = Automatic = -1
  s.output = g.monitors.empty() ? 0 : selOf(ID_MON);
  const int gsel = selOf(ID_GEN);
  if (gsel < 6) { s.mult = kMults[gsel]; s.targetFps = 0; }
  else { s.mult = 2; s.targetFps = kTargets[gsel - 6 < 7 ? gsel - 6 : 6]; }
  s.flowPercent = kFlows[selOf(ID_FLOW) < 6 ? selOf(ID_FLOW) : 0];
  s.autoTune = s.flowPercent == 0;
  s.perf = checked(ID_PERF);
  s.upscale = selOf(ID_UPS);
  s.sharpen = kSharps[selOf(ID_SHARP) < 5 ? selOf(ID_SHARP) : 0];
  s.motionBlur = kBlurs[selOf(ID_BLUR) < 4 ? selOf(ID_BLUR) : 0];
  s.captureWindow = checked(ID_CAPWIN);
  s.profiles = checked(ID_PROFILE);
  s.osd = checked(ID_OSD);
  const int m = selOf(ID_MODE);
  s.mode = m == 1 ? "fullscreen" : (m == 2 ? "overlay" : "window");
  s.vsync = checked(ID_VSYNC);
  s.fpsLimit = kLimits[selOf(ID_LIMIT) < 6 ? selOf(ID_LIMIT) : 0];
  s.hudProtect = checked(ID_HUD);
  const int ps = selOf(ID_PLUGIN) - 1;
  if (ps >= 0 && ps < (int)g_plugins.size()) s.plugin = g_plugins[(size_t)ps];
  // memory budget: no controls in the window yet; edit these keys in settings.ini
  s.vram.percent = getInt(L"vram_percent", s.vram.percent);
  s.vram.capMB = getInt(L"vram_cap_mb", s.vram.capMB);
  s.vram.reserveMB = getInt(L"vram_reserve_mb", s.vram.reserveMB);
  return s;
}

void joinWorker() { if (g.worker.joinable()) g.worker.join(); }

// Runs the live pipeline on a worker thread. synthetic = a generated test picture instead of the screen (no game needed).
void startLive(bool synthetic, bool fromHotkey = false) {
  if (g.busy) return;
  joinWorker();
  ae::Settings s = collect();
  s.synthetic = synthetic;
  if (fromHotkey) {                                          // the game is already in front: capture its window at once
    s.captureWindow = true;
    s.countdown = 0;
  }
  g.hotkeyRun = fromHotkey;
  if (!synthetic && s.upscale > 0 && !s.captureWindow) {      // scaling up only makes sense for a window smaller than the screen
    s.captureWindow = true;
    setChecked(ID_CAPWIN, true);
    appendLog(T().needWindow);
  }
  saveSettings();
  g.stop = false;
  setBusy(true);
  appendLog(synthetic ? T().testingDisp : T().started);
  if (!synthetic && !fromHotkey) ShowWindow(g.wnd, SW_MINIMIZE);
  g.worker = std::thread([s]() {
    int rc = 1;
    try {
      rc = ae::runLive(s, g.stop, [](const std::string& m) { post(m); });
    } catch (...) {                                   // never let an exception end the program without a word
      ae::logf("worker thread: unexpected exception");
      post("error: unexpected failure (see the log file)");
    }
    PostMessageW(g.wnd, WM_APP_DONE, (WPARAM)rc, 0);
  });
}

void onStart() { startLive(false); }

// Ctrl+Alt+F7 from anywhere: nothing running -> start on the window in front (the game); something running -> stop it.
void onHotkeyScale() {
  if (g.busy) { g.stop = true; return; }
  startLive(false, true);
}

void onTest() {
  if (g.busy) return;
  joinWorker();
  ae::Settings s = collect();
  s.resultFile = ae::narrow((ae::dataDirW() + L"\\selftest.txt").c_str());
  setBusy(true);
  EnableWindow(C(ID_STOP), FALSE);
  appendLog(T().testing);
  g.worker = std::thread([s]() {
    std::ostringstream out;
    int rc = 1;
    try {
      rc = ae::runSelfTest(s, out);
    } catch (...) {
      out << "error: unexpected failure (see the log file)\n";
    }
    post(out.str());
    PostMessageW(g.wnd, WM_APP_DONE, (WPARAM)rc, 1);
  });
}

void onOpenLog() {
  ae::logOpen();
  ShellExecuteW(g.wnd, L"open", ae::dataDirW().c_str(), nullptr, nullptr, SW_SHOWNORMAL);
}

void onProfiles() {
  const std::wstring p = ae::dataDirW() + L"\\profiles.ini";
  if (GetFileAttributesW(p.c_str()) == INVALID_FILE_ATTRIBUTES) { appendLog(T().noProfiles); return; }
  ShellExecuteW(g.wnd, L"open", L"notepad.exe", (L"\"" + p + L"\"").c_str(), nullptr, SW_SHOWNORMAL);
}

void onReport() {
  const std::wstring p = ae::writeReport();
  if (p.empty()) return;
  appendLog(T().reportDone);
  ShellExecuteW(g.wnd, L"open", L"notepad.exe", (L"\"" + p + L"\"").c_str(), nullptr, SW_SHOWNORMAL);
}

// only on request: the program never goes online by itself
void onUpdate() {
  if (g.busy) return;
  joinWorker();
  setBusy(true);
  EnableWindow(C(ID_STOP), FALSE);
  appendLog(T().checking);
  const Text* t = &T();
  g.worker = std::thread([t]() {
    std::string v, err;
    int rc = 0;
    if (!ae::latestRelease(v, err)) post(err);
    else {
      const std::string mine = ae::appVersion();
      std::wstring line;
      if (mine == "dev") line = t->localBuild;
      else if (ae::newerVersion(v, mine)) { line = t->newer; rc = 2; }
      else line = t->upToDate;
      PostMessageW(g.wnd, WM_APP_LOG, 0, (LPARAM) new std::wstring(line + widen(v)));
    }
    PostMessageW(g.wnd, WM_APP_DONE, (WPARAM)rc, 2);
  });
}

LRESULT CALLBACK proc(HWND h, UINT m, WPARAM w, LPARAM l) {
  switch (m) {
    case WM_CREATE: {
      g.wnd = h;
      g.font = CreateFontW(-S(15), 0, 0, 0, FW_NORMAL, 0, 0, 0, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_DONTCARE, L"Segoe UI");
      g.big = CreateFontW(-S(28), 0, 0, 0, FW_BOLD, 0, 0, 0, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_DONTCARE, L"Segoe UI");
      make(L"STATIC", L"AETHERFRAME", 0, 20, 10, 330, 38, ID_TITLE);
      make(L"STATIC", L"", 0, 20, 48, 560, 22, ID_SUB);
      make(L"BUTTON", L"", BS_PUSHBUTTON, 620, 14, 80, 28, ID_LANG);
      const int y0 = 84, dy = 30, lx = 20, cx = 165, cw = 215, rx = 405, rw = 295;
      struct Row { int lbl, ctl; } rows[11] = {{ID_LBL_MODE, ID_MODE}, {ID_LBL_PRESET, ID_PRESET}, {ID_LBL_GEN, ID_GEN}, {ID_LBL_FLOW, ID_FLOW}, {ID_LBL_UPS, ID_UPS},
                                              {ID_LBL_SHARP, ID_SHARP}, {ID_LBL_BLUR, ID_BLUR}, {ID_LBL_GPU, ID_GPU}, {ID_LBL_MON, ID_MON},
                                              {ID_LBL_LIMIT, ID_LIMIT}, {ID_LBL_PLUGIN, ID_PLUGIN}};
      for (int i = 0; i < 11; i++) {
        make(L"STATIC", L"", 0, lx, y0 + i * dy + 4, 140, 22, rows[i].lbl);
        make(L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_VSCROLL | WS_TABSTOP, cx, y0 + i * dy, cw, 240, rows[i].ctl);
      }
      make(L"BUTTON", L"", BS_AUTOCHECKBOX | WS_TABSTOP, rx, y0 + 0 * dy + 2, rw, 24, ID_PERF);
      make(L"BUTTON", L"", BS_AUTOCHECKBOX | BS_MULTILINE | WS_TABSTOP, rx, y0 + 1 * dy, rw, 40, ID_CAPWIN);
      make(L"BUTTON", L"", BS_AUTOCHECKBOX | WS_TABSTOP, rx, y0 + 2 * dy + 12, rw, 24, ID_PROFILE);
      make(L"BUTTON", L"", BS_AUTOCHECKBOX | WS_TABSTOP, rx, y0 + 3 * dy + 12, rw, 24, ID_OSD);
      make(L"BUTTON", L"", BS_AUTOCHECKBOX | WS_TABSTOP, rx, y0 + 4 * dy + 12, rw, 24, ID_VSYNC);
      make(L"BUTTON", L"", BS_AUTOCHECKBOX | WS_TABSTOP, rx, y0 + 5 * dy + 12, rw, 24, ID_HUD);
      make(L"STATIC", L"", 0, rx, y0 + 6 * dy + 12, rw, 90, ID_DELAY);
      const int yb = y0 + 11 * dy + 6, yb2 = yb + 42;
      make(L"BUTTON", L"", BS_DEFPUSHBUTTON | WS_TABSTOP, 20, yb, 140, 34, ID_START);
      make(L"BUTTON", L"", BS_PUSHBUTTON | WS_TABSTOP, 170, yb, 100, 34, ID_STOP);
      make(L"BUTTON", L"", BS_PUSHBUTTON | WS_TABSTOP, 280, yb, 200, 34, ID_TEST);
      make(L"BUTTON", L"", BS_PUSHBUTTON | WS_TABSTOP, 490, yb, 210, 34, ID_TESTDISP);
      make(L"BUTTON", L"", BS_PUSHBUTTON | WS_TABSTOP, 20, yb2, 165, 34, ID_OPENLOG);
      make(L"BUTTON", L"", BS_PUSHBUTTON | WS_TABSTOP, 192, yb2, 165, 34, ID_PROFILES);
      make(L"BUTTON", L"", BS_PUSHBUTTON | WS_TABSTOP, 364, yb2, 165, 34, ID_REPORT);
      make(L"BUTTON", L"", BS_PUSHBUTTON | WS_TABSTOP, 536, yb2, 164, 34, ID_UPDATE);
      make(L"EDIT", L"", ES_MULTILINE | ES_READONLY | WS_VSCROLL | ES_AUTOVSCROLL | WS_BORDER, 20, yb2 + 42, 680, 64, ID_LOG);
      make(L"STATIC", L"", 0, 20, yb2 + 42 + 64 + 6, 680, 62, ID_HINT);

      g.adapters = ae::listAdapters();
      g_plugins = ae::listPlugins();
      g.monitors = ae::listMonitors();
      HWND gpu = C(ID_GPU);
      SendMessageW(gpu, CB_ADDSTRING, 0, (LPARAM)T().gpuAuto);                      // item 0: the program picks the strongest card
      for (const auto& a : g.adapters) SendMessageW(gpu, CB_ADDSTRING, 0, (LPARAM)widen(a.name + (a.software ? " (software)" : "") + "  [" + std::to_string(a.vramMB) + " MB]").c_str());
      if (getInt(L"lang", -1) >= 0) g.ar = getInt(L"lang", 0) == 0;     // the saved language wins over the system's
      applyLanguage();
      loadSettings();
      EnableWindow(C(ID_STOP), FALSE);
      appendLog(T().idle);
      ae::logf("window opened; %d graphics card(s) found", (int)g.adapters.size());
      if (!RegisterHotKey(h, kHotkeyScale, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, VK_F7)) ae::logf("hotkey Ctrl+Alt+F7 is already taken by another program; use the Start button");
      return 0;
    }
    case WM_HOTKEY:
      if ((int)w == kHotkeyScale) onHotkeyScale();
      return 0;
    case WM_COMMAND: {
      const int id = LOWORD(w), code = HIWORD(w);
      if (id == ID_LANG) { g.ar = !g.ar; applyLanguage(); saveSettings(); }
      else if (id == ID_START) onStart();
      else if (id == ID_STOP) g.stop = true;
      else if (id == ID_TEST) onTest();
      else if (id == ID_TESTDISP) startLive(true);
      else if (id == ID_OPENLOG) onOpenLog();
      else if (id == ID_PROFILES) onProfiles();
      else if (id == ID_REPORT) onReport();
      else if (id == ID_UPDATE) onUpdate();
      else if (id == ID_GEN && code == CBN_SELCHANGE) updateDelayInfo();
      else if (id == ID_PRESET && code == CBN_SELCHANGE) applyPreset();
      else if ((id == ID_FLOW && code == CBN_SELCHANGE) || (id == ID_PERF && code == BN_CLICKED)) setSel(ID_PRESET, 0);   // now "Custom"
      return 0;
    }
    case WM_APP_LOG: {
      std::wstring* s = (std::wstring*)l;
      if (s) { appendLog(*s); delete s; }
      return 0;
    }
    case WM_APP_DONE:
      joinWorker();
      setBusy(false);
      if (l == 2) {                                        // the update check
        if (w == 2) ShellExecuteW(h, L"open", ae::kReleasesUrl, nullptr, nullptr, SW_SHOWNORMAL);
        return 0;
      }
      if (!g.hotkeyRun) ShowWindow(h, SW_RESTORE);      // after a hotkey start the window stayed where it was: do not pull it in front of the game
      g.hotkeyRun = false;
      appendLog(T().idle);
      return 0;
    case WM_CLOSE:
      saveSettings();
      g.stop = true;
      ShowWindow(h, SW_HIDE);                      // a running self-test cannot be interrupted: hide the window while it finishes
      joinWorker();
      DestroyWindow(h);
      return 0;
    case WM_DESTROY:
      UnregisterHotKey(h, kHotkeyScale);
      PostQuitMessage(0);
      return 0;
  }
  return DefWindowProcW(h, m, w, l);
}

}  // namespace

int runGui(HINSTANCE inst) {
  HDC dc = GetDC(nullptr);
  g.dpi = GetDeviceCaps(dc, LOGPIXELSX);
  ReleaseDC(nullptr, dc);
  g.ar = (GetUserDefaultUILanguage() & 0x3ff) == 0x01;      // Arabic UI -> Arabic text, otherwise English

  WNDCLASSEXW wc = {};
  wc.cbSize = sizeof wc;
  wc.lpfnWndProc = proc;
  wc.hInstance = inst;
  wc.hCursor = LoadCursorW(nullptr, (LPCWSTR)IDC_ARROW);
  wc.hbrBackground = (HBRUSH)(COLOR_WINDOW + 1);
  wc.lpszClassName = L"AETHERFRAME_Gui";
  RegisterClassExW(&wc);

  const DWORD style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
  RECT r = {0, 0, S(720), S(660)};
  AdjustWindowRect(&r, style, FALSE);
  const int w = r.right - r.left, hgt = r.bottom - r.top;
  const int x = (GetSystemMetrics(SM_CXSCREEN) - w) / 2, y = (GetSystemMetrics(SM_CYSCREEN) - hgt) / 2;
  HWND wnd = CreateWindowExW(0, wc.lpszClassName, L"AETHERFRAME", style, x, y, w, hgt, nullptr, nullptr, inst, nullptr);
  if (!wnd) return 1;
  ShowWindow(wnd, SW_SHOW);
  UpdateWindow(wnd);
  MSG msg;
  while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
    if (!IsDialogMessageW(wnd, &msg)) { TranslateMessage(&msg); DispatchMessageW(&msg); }
  }
  return (int)msg.wParam;
}
