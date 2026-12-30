#include "plugins.h"
#include "app.h"

#include <windows.h>
#include <d3d11.h>
#include <dxgi1_4.h>

#include <cmath>
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "../engine/engine.h"
#include "../engine/gpu_caps.h"
#include "../engine/governor.h"
#include "../engine/layout.h"
#include "../engine/pacing.h"
#include "../engine/profiles.h"
#include "../engine/selftest.h"
#include "../engine/upscaler.h"
#include "capture_dxgi.h"
#include "com_ptr.h"
#include "d3d11_backend.h"
#include "log.h"
#include "osd.h"
#include "presenter.h"
#include "sysmon.h"

#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif

namespace ae {

std::string narrow(const wchar_t* w) {
  int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
  std::string s(n > 0 ? n - 1 : 0, '\0');
  if (n > 1) WideCharToMultiByte(CP_UTF8, 0, w, -1, &s[0], n, nullptr, nullptr);
  return s;
}

static std::string adapterLine(IDXGIAdapter1* ad) {
  DXGI_ADAPTER_DESC1 d = {};
  ad->GetDesc1(&d);
  char b[512];
  std::snprintf(b, sizeof b, "%s  (vendor 0x%04X, device 0x%04X, %llu MB dedicated%s)", narrow(d.Description).c_str(), d.VendorId, d.DeviceId,
                (unsigned long long)(d.DedicatedVideoMemory >> 20), (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) ? ", SOFTWARE" : "");
  return b;
}

std::vector<AdapterInfo> listAdapters() {
  std::vector<AdapterInfo> r;
  ComPtr<IDXGIFactory1> f;
  if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), (void**)f.put()))) return r;
  for (UINT i = 0;; i++) {
    ComPtr<IDXGIAdapter1> ad;
    if (f->EnumAdapters1(i, ad.put()) == DXGI_ERROR_NOT_FOUND) break;
    DXGI_ADAPTER_DESC1 d = {};
    ad->GetDesc1(&d);
    AdapterInfo a;
    a.name = narrow(d.Description);
    a.vramMB = (unsigned long long)(d.DedicatedVideoMemory >> 20);
    a.software = (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
    for (UINT j = 0;; j++) {
      ComPtr<IDXGIOutput> o;
      if (ad->EnumOutputs(j, o.put()) == DXGI_ERROR_NOT_FOUND) break;
      DXGI_OUTPUT_DESC od = {};
      o->GetDesc(&od);
      char b[256];
      std::snprintf(b, sizeof b, "%s  %ldx%ld", narrow(od.DeviceName).c_str(), (long)(od.DesktopCoordinates.right - od.DesktopCoordinates.left),
                    (long)(od.DesktopCoordinates.bottom - od.DesktopCoordinates.top));
      a.outputs.push_back(b);
    }
    r.push_back(a);
  }
  return r;
}

int bestAdapterIndex() {
  std::vector<CardInfo> cards;
  for (const AdapterInfo& a : listAdapters()) cards.push_back(CardInfo{a.vramMB, a.software});
  const int best = pickBestCard(cards);
  return best < 0 ? 0 : best;
}

std::vector<MonitorInfo> listMonitors() {
  std::vector<MonitorInfo> r;
  ComPtr<IDXGIFactory1> f;
  if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), (void**)f.put()))) return r;
  for (UINT i = 0;; i++) {
    ComPtr<IDXGIAdapter1> ad;
    if (f->EnumAdapters1(i, ad.put()) == DXGI_ERROR_NOT_FOUND) break;
    for (UINT j = 0;; j++) {
      ComPtr<IDXGIOutput> o;
      if (ad->EnumOutputs(j, o.put()) == DXGI_ERROR_NOT_FOUND) break;
      DXGI_OUTPUT_DESC od = {};
      o->GetDesc(&od);
      MonitorInfo m;
      m.adapter = (int)i;
      m.output = (int)j;
      const RECT& d = od.DesktopCoordinates;
      m.left = d.left; m.top = d.top; m.right = d.right; m.bottom = d.bottom;
      char b[256];
      std::snprintf(b, sizeof b, "%s  %ldx%ld", narrow(od.DeviceName).c_str(), (long)(d.right - d.left), (long)(d.bottom - d.top));
      m.name = b;
      r.push_back(m);
    }
  }
  return r;
}

void printAdapters() {
  const std::vector<AdapterInfo> v = listAdapters();
  for (size_t i = 0; i < v.size(); i++)
    std::printf("adapter %zu: %s  (%llu MB%s)\n", i, v[i].name.c_str(), v[i].vramMB, v[i].software ? ", SOFTWARE" : "");
  const std::vector<MonitorInfo> m = listMonitors();
  for (size_t k = 0; k < m.size(); k++)
    std::printf("monitor %zu: %s   (connected to adapter %d)\n", k, m[k].name.c_str(), m[k].adapter);
  std::printf("automatic choice (the card that does the work): adapter %d\n", bestAdapterIndex());
}

// index < 0 = automatic
static ComPtr<IDXGIAdapter1> getAdapter(int index) {
  ComPtr<IDXGIFactory1> fac;
  ComPtr<IDXGIAdapter1> ad;
  if (index < 0) index = bestAdapterIndex();
  if (SUCCEEDED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), (void**)fac.put()))) fac->EnumAdapters1((UINT)index, ad.put());
  return ad;
}

// what the card can do right now (dedicated memory, what Windows still grants us, Direct3D support)
static GpuCaps queryCaps(IDXGIAdapter1* ad) {
  GpuCaps c;
  DXGI_ADAPTER_DESC1 d = {};
  ad->GetDesc1(&d);
  c.name = narrow(d.Description);
  c.vendorId = d.VendorId;
  c.deviceId = d.DeviceId;
  c.software = (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
  c.memory.dedicatedMB = (unsigned long long)(d.DedicatedVideoMemory >> 20);
  c.sharedMB = (unsigned long long)(d.SharedSystemMemory >> 20);
  LARGE_INTEGER v = {};
  if (SUCCEEDED(ad->CheckInterfaceSupport(__uuidof(IDXGIDevice), &v))) {
    char t[64];
    std::snprintf(t, sizeof t, "%u.%u.%u.%u", (unsigned)HIWORD(v.HighPart), (unsigned)LOWORD(v.HighPart), (unsigned)HIWORD(v.LowPart), (unsigned)LOWORD(v.LowPart));
    c.driver = t;
  }
  ComPtr<IDXGIAdapter3> ad3;                              // Windows 10+
  DXGI_QUERY_VIDEO_MEMORY_INFO vm = {};
  if (SUCCEEDED(ad->QueryInterface(__uuidof(IDXGIAdapter3), (void**)ad3.put())) &&
      SUCCEEDED(ad3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &vm)) && vm.Budget > 0) {
    c.memory.osKnown = true;
    c.memory.osBudgetMB = (unsigned long long)(vm.Budget >> 20);
    c.memory.osUsageMB = (unsigned long long)(vm.CurrentUsage >> 20);
  }
  const D3D_FEATURE_LEVEL want[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_10_0};
  D3D_FEATURE_LEVEL got = D3D_FEATURE_LEVEL_10_0;
  ComPtr<ID3D11Device> dev;
  ComPtr<ID3D11DeviceContext> ctx;
  HRESULT hr = D3D11CreateDevice(ad, D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, want, 3, D3D11_SDK_VERSION, dev.put(), &got, ctx.put());
  if (hr == E_INVALIDARG) hr = D3D11CreateDevice(ad, D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, want + 1, 2, D3D11_SDK_VERSION, dev.put(), &got, ctx.put());
  if (SUCCEEDED(hr)) {
    c.featureLevel = (int)got;
    c.typedUavStore = true;
    for (DXGI_FORMAT f : {DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM}) {
      D3D11_FEATURE_DATA_FORMAT_SUPPORT2 s2 = {f, 0};
      if (FAILED(dev->CheckFeatureSupport(D3D11_FEATURE_FORMAT_SUPPORT2, &s2, sizeof s2)) || !(s2.OutFormatSupport2 & D3D11_FORMAT_SUPPORT2_UAV_TYPED_STORE))
        c.typedUavStore = false;
    }
  }
  return c;
}

std::string gpuReport(int adapter, const BudgetPolicy& policy) {
  ComPtr<IDXGIAdapter1> ad = getAdapter(adapter);
  if (!ad) return "graphics card not found\n";
  return capsReport(queryCaps(ad.get()), policy);
}

// On a real Direct3D 11 device: (1) the memory estimate equals what the backend really allocates, (2) a too small budget
// stops the allocation with an error instead of going past it.
static int runDeviceBudgetTest(D3D11Backend& be, std::ostream& log) {
  int fails = 0;
  PipelineShape p;
  p.engine.W = 640; p.engine.H = 360; p.engine.flowFactor = 2;
  p.dstW = 960; p.dstH = 540; p.sharpen = 0.3f;
  be.releaseResources();
  {
    Engine eng(be, p.engine);
    eng.newInput();
    eng.newInput();
    UpscaleConfig uc;
    uc.srcW = 640; uc.srcH = 360; uc.dstW = 960; uc.dstH = 540; uc.mode = p.mode; uc.sharpen = p.sharpen;
    Upscaler up(be, uc);
    const bool same = be.allocatedBytes() == estimatePipelineBytes(p);
    log << "Direct3D memory accounting\n  " << (same ? "ok    " : "FAIL  ") << "estimate " << estimatePipelineBytes(p) << " bytes, allocated " << be.allocatedBytes() << "\n";
    if (!same) fails++;
  }
  be.releaseResources();
  be.setBudgetBytes(1ull << 20);
  bool refused = false;
  try {
    Engine eng(be, p.engine);
  } catch (const std::runtime_error&) {
    refused = true;
  }
  log << "  " << (refused && be.allocatedBytes() <= (1ull << 20) ? "ok    " : "FAIL  ") << "a 1 MB budget refuses the engine\n";
  if (!refused || be.allocatedBytes() > (1ull << 20)) fails++;
  be.setBudgetBytes(0);
  be.releaseResources();
  return fails ? 1 : 0;
}

// ---- timing helpers ---------------------------------------------------------------------------------------------------------
static long long qpcNow() { LARGE_INTEGER v; QueryPerformanceCounter(&v); return v.QuadPart; }
static double qpcFreq() { LARGE_INTEGER v; QueryPerformanceFrequency(&v); return (double)v.QuadPart; }

// Waits until the QPC time `target`. Returns true when the target had already passed by more than `tolSec` on entry
// (the pipeline is running late).
static bool waitUntil(long long target, HANDLE timer, double freq, double tolSec = 0.0) {
  const bool late = (double)(qpcNow() - target) / freq > tolSec;
  for (;;) {
    const double ms = (double)(target - qpcNow()) * 1000.0 / freq;
    if (ms <= 0.0) return late;
    if (ms > 2.0 && timer) {
      LARGE_INTEGER due;
      due.QuadPart = -(LONGLONG)((ms - 1.5) * 10000.0);       // 100 ns units, relative
      SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE);
      WaitForSingleObject(timer, 100);
    } else if (ms > 2.0) {
      Sleep((DWORD)(ms - 1.5));
    } else {
      YieldProcessor();
    }
  }
}

// ---- self test ----------------------------------------------------------------------------------------------------------------------
int runSelfTest(const Settings& s, std::ostream& out) {
  logOpen();
  logf("self-test requested: %s, size %d", s.warp ? "WARP" : "GPU", s.size);
  ComPtr<IDXGIAdapter1> adapter;
  if (!s.warp) {
    adapter = getAdapter(s.adapter);
    if (!adapter) { out << "adapter " << s.adapter << " not found\n"; return 2; }
  }
  D3D11Backend be;
  be.useWarp = s.warp;
  std::string err;
  if (!be.init(adapter.get(), s.shaders, s.debug, err)) { out << "GPU init failed: " << err << "\n"; return 1; }
  std::ostringstream log;
  log << "AETHERFRAME native engine self-test (Direct3D 11, feature level " << be.featureLevelName() << ")\n";
  log << "GPU: " << (s.warp ? std::string("WARP (Microsoft software renderer)") : adapterLine(adapter.get())) << "\n";
  if (adapter) log << capsReport(queryCaps(adapter.get()), s.vram);
  std::vector<SelfTestCase> cases;
  if (s.size == 0 || s.size == 360) cases.push_back({640, 360, 2});
  if (s.size == 0 || s.size == 720) cases.push_back({1280, 720, 3});
  if (s.size == 0 || s.size == 1080) { cases.push_back({1920, 1080, 4}); cases.push_back({1920, 1080, 3}); }
  if (cases.empty()) { out << "--size must be 360, 720 or 1080\n"; return 2; }
  int rc = 0;
  try {
    rc = runSelfTest(be, cases, s.warp ? 2 : 8, log);
    rc |= runUpscaleTest(be, log);            // the upscaler / sharpener on this GPU
    rc |= runBlurTest(be, log) ? 1 : 0;      // motion blur on this GPU
    rc |= runPacingTest(log);                 // frame pacing maths (no GPU involved)
    rc |= runLayoutProfileTest(log);          // window fit, per-game profile file, quality controller
    rc |= runBudgetTest(log) ? 1 : 0;         // memory budget maths (no GPU involved)
    rc |= runDeviceBudgetTest(be, log);       // ... and on this Direct3D device
    log << "=== plugins\n";
    {
      const Tex in = be.newTex(64, 64, Fmt::RGBA8);
      std::vector<unsigned> px(64 * 64, 0xFF804020u);
      be.upload(in, px.data(), 64 * 4);
      for (const std::string& name : listPlugins()) {
        Plugin p;
        std::string pe;
        if (!p.load(be.device(), name, pe)) { log << "  " << name << ": not loaded: " << pe << "\n"; continue; }
        const bool ran = p.run(be.context(), be.nativeTex(in)) != be.nativeTex(in);
        log << "  " << name << (ran ? ": compiled and ran\n" : ": did not run\n");
      }
    }
  } catch (const std::exception& e) {
    log << "ERROR: " << e.what() << "\n";
    rc = 1;
  } catch (...) {
    log << "ERROR: unknown failure\n";
    rc = 1;
  }
  logLine(log.str());
  out << log.str();
  if (!s.resultFile.empty()) {
    // resultFile is UTF-8; a plain std::ofstream would read it in the ANSI code page and fail for e.g. an Arabic user name
    std::ofstream f(std::filesystem::u8path(s.resultFile));
    f << log.str();
    f.close();
    if (f) out << "\n(saved to " << s.resultFile << " -- please send that file back)\n";
    else out << "\n(could NOT write " << s.resultFile << "; copy the text above instead)\n";
  }
  return rc;
}

// ---- live mode: capture -> generate -> present ------------------------------------------------------------------------
namespace {

struct HandleGuard {
  HANDLE h;
  explicit HandleGuard(HANDLE x) : h(x) {}
  ~HandleGuard() { if (h) CloseHandle(h); }
};

// A moving test picture for "test the display without a game": a bright disc on a Lissajous path over a scrolling checkerboard
// plus a static "HUD" block. BGRA8, little endian: 0xAARRGGBB.
void synthFrame(std::vector<unsigned>& px, int W, int H, int n) {
  const float t = 0.12f * (float)n;
  const float cx = (float)W * (0.5f + 0.32f * std::sin(t)), cy = (float)H * (0.5f + 0.26f * std::sin(1.31f * t));
  const float r = (float)H * 0.11f, r2 = r * r;
  const int cell = H / 14 > 8 ? H / 14 : 8;
  for (int y = 0; y < H; y++) {
    for (int x = 0; x < W; x++) {
      unsigned R = 24, G = 28 + (unsigned)((((x + 7 * n) / cell) + (y / cell)) & 1) * 36, B = 48 + (unsigned)(110 * y / H);
      const float dx = (float)x - cx, dy = (float)y - cy;
      if (dx * dx + dy * dy < r2) { R = 245; G = 200; B = 60; }
      if (y < H / 12 && x < W / 4) { R = G = B = 225; }
      px[(size_t)y * (size_t)W + (size_t)x] = 0xFF000000u | (R << 16) | (G << 8) | B;
    }
  }
}

// ---- game window + per-game profiles ---------------------------------------------------------------------------------------------
struct GameWindow {
  HWND hwnd = nullptr;
  std::string exe, title;
  RECT client = {};          // client area in desktop coordinates
};

IRect toIRect(const RECT& r) { IRect o; o.l = r.left; o.t = r.top; o.r = r.right; o.b = r.bottom; return o; }
RECT toRECT(const IRect& r) { RECT o; o.left = r.l; o.top = r.t; o.right = r.r; o.bottom = r.b; return o; }

bool clientRectOf(HWND h, RECT& r) {
  RECT c = {};
  POINT p = {0, 0};
  if (!GetClientRect(h, &c) || !ClientToScreen(h, &p)) return false;
  r.left = p.x; r.top = p.y; r.right = p.x + c.right; r.bottom = p.y + c.bottom;
  return true;
}

std::string exeOfWindow(HWND h) {
  DWORD pid = 0;
  GetWindowThreadProcessId(h, &pid);
  if (!pid) return "";
  HANDLE hp = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid);
  if (!hp) return "";
  wchar_t buf[2 * MAX_PATH];
  DWORD n = 2 * MAX_PATH;
  std::string r;
  if (QueryFullProcessImageNameW(hp, 0, buf, &n)) r = normalizeExeName(narrow(buf));
  CloseHandle(hp);
  return r;
}

// the window that has the focus right now (the game the user just clicked on)
bool pickGameWindow(GameWindow& g, std::string& err) {
  HWND h = GetForegroundWindow();
  if (!h) { err = "no window was in front. Click on your game during the countdown."; return false; }
  DWORD pid = 0;
  GetWindowThreadProcessId(h, &pid);
  if (pid == GetCurrentProcessId()) { err = "AETHERFRAME's own window was in front. Click on your game during the countdown."; return false; }
  if (IsIconic(h)) { err = "the game window is minimised"; return false; }
  g.hwnd = h;
  g.exe = exeOfWindow(h);
  if (g.exe == "explorer.exe") { err = "the desktop or the taskbar was in front, not a game. Click on your game during the countdown."; return false; }
  wchar_t t[256] = {};
  GetWindowTextW(h, t, 256);
  g.title = narrow(t);
  if (!clientRectOf(h, g.client)) { err = "cannot read the game window's size"; return false; }
  return true;
}

// index (in `mons`) of the monitor that holds the centre of r, or -1
int monitorContaining(const std::vector<MonitorInfo>& mons, const RECT& r) {
  std::vector<IRect> rects;
  for (const MonitorInfo& m : mons) rects.push_back(IRect{(int)m.left, (int)m.top, (int)m.right, (int)m.bottom});
  return monitorIndexContaining(rects, IRect{(int)r.left, (int)r.top, (int)r.right, (int)r.bottom});
}

std::string readTextFile(const std::wstring& path) {
  std::string s;
  FILE* f = _wfopen(path.c_str(), L"rb");
  if (!f) return s;
  char buf[4096];
  size_t n;
  while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
  std::fclose(f);
  return s;
}
bool writeTextFile(const std::wstring& path, const std::string& text) {
  FILE* f = _wfopen(path.c_str(), L"wb");
  if (!f) return false;
  const bool ok = std::fwrite(text.data(), 1, text.size(), f) == text.size();
  std::fclose(f);
  return ok;
}

GameProfile profileOf(const Settings& s) {
  GameProfile p;
  p.mult = s.mult; p.targetFps = s.targetFps; p.flowPercent = s.flowPercent; p.perf = s.perf; p.upscale = s.upscale; p.sharpen = s.sharpen; p.motionBlur = s.motionBlur; p.hud = s.hudProtect; p.fpsLimit = s.fpsLimit;
  return sanitizeProfile(p);
}
void applyProfile(Settings& s, const GameProfile& p) {
  s.mult = p.mult; s.targetFps = p.targetFps; s.flowPercent = p.flowPercent; s.perf = p.perf; s.upscale = p.upscale; s.sharpen = p.sharpen; s.motionBlur = p.motionBlur; s.hudProtect = p.hud; s.fpsLimit = p.fpsLimit;
  if (p.flowPercent > 0) s.factor = 0;
}

const char* scaleName(int upscale) {
  static const char* n[] = {"off", "nearest", "bilinear", "bicubic", "Lanczos", "AI (neural)"};
  return n[upscale < 0 || upscale > 5 ? 0 : upscale];
}

// sleeps for up to `seconds`, returns false when stop was requested
bool sleepOrStop(double seconds, const std::atomic<bool>& stop) {
  const long long end = qpcNow() + (long long)(seconds * qpcFreq());
  while (qpcNow() < end) {
    if (stop.load()) return false;
    Sleep(25);
  }
  return !stop.load();
}

struct Pipeline {
  std::unique_ptr<Engine> eng;
  std::unique_ptr<Upscaler> up;
  Img slot[2];
};

int runLiveImpl(const Settings& sIn, const std::atomic<bool>& stop, const Logger& say) {
  Settings s = sIn;
  if (s.mult < 2) s.mult = 2;
  if (s.mult > pacing::kMaxMultiplier) s.mult = pacing::kMaxMultiplier;
  logf("live mode: adapter %d, output %d, mode %s, x%d, target %d fps, flow %d%% (factor %d), perf %d, auto %d, upscale %s, sharpen %d, window capture %d, vsync %d, cuts %d, synthetic %d",
       s.adapter, s.output, s.mode.c_str(), s.mult, s.targetFps, s.flowPercent, s.factor, (int)s.perf, (int)s.autoTune, scaleName(s.upscale), s.sharpen,
       (int)s.captureWindow, (int)s.vsync, (int)!s.noCut, (int)s.synthetic);
  const int procIdx = s.adapter >= 0 ? s.adapter : bestAdapterIndex();
  ComPtr<IDXGIAdapter1> adapter = getAdapter(procIdx);
  if (!adapter) { say("graphics card " + std::to_string(procIdx) + " not found"); return 2; }
  logf("graphics card that does the work (%s): %s", s.adapter >= 0 ? "chosen" : "picked automatically", adapterLine(adapter.get()).c_str());
  const GpuCaps caps = queryCaps(adapter.get());
  const unsigned long long vramMB = caps.memory.dedicatedMB;
  const Budget budget = computeBudget(caps.memory, s.vram);
  logLine(capsReport(caps, s.vram));
  if (!unsupportedReason(caps).empty()) { say("this graphics card cannot run AETHERFRAME: " + unsupportedReason(caps)); return 1; }

  // ---- 1. which game? (countdown, then the window that has the focus) -------------------------------------------------------------
  GameWindow gw;
  bool haveGame = false;
  if (!s.synthetic && (s.captureWindow || s.profiles)) {
    for (int i = s.countdown; i >= 1; i--) {                 // countdown 0 (the hotkey start): the game is already in front
      say("Click on your game window now. Capturing starts in " + std::to_string(i) + " s ...");
      if (!sleepOrStop(1.0, stop)) return 0;
    }
    std::string e;
    haveGame = pickGameWindow(gw, e);
    if (!haveGame) {
      if (s.captureWindow) { say("cannot pick the game: " + e); return 1; }
      say("note: " + e + " Per-game settings are skipped this time.");
    } else {
      say("game: " + (gw.title.empty() ? std::string("(no title)") : gw.title) + "  [" + (gw.exe.empty() ? std::string("program name unavailable") : gw.exe) + "]");
      logf("game window: '%s', program %s, client area %ld,%ld - %ld,%ld", gw.title.c_str(), gw.exe.c_str(), gw.client.left, gw.client.top, gw.client.right, gw.client.bottom);
    }
  }
  // ---- 2. per-game profile ---------------------------------------------------------------------------------------------------------
  if (s.profiles && haveGame) {
    if (gw.exe.empty()) {
      say("per-game settings need the program's name; Windows would not tell it (try running AETHERFRAME as administrator).");
    } else {
      const std::wstring path = dataDirW() + L"\\profiles.ini";
      ProfileMap pm = profilesFromText(readTextFile(path));
      auto it = pm.find(gw.exe);
      if (it != pm.end()) {
        applyProfile(s, it->second);
        say("loaded the saved settings for " + gw.exe + " (delete its section in profiles.ini to start over)");
      } else {
        pm[gw.exe] = profileOf(s);
        if (writeTextFile(path, profilesToText(pm))) say("saved the current settings for " + gw.exe);
        else say("could not write profiles.ini");
      }
    }
  }

  if (s.safe) {
    s.upscale = 0; s.sharpen = 0; s.motionBlur = 0; s.flowPercent = 25; s.factor = 0; s.perf = true; s.autoTune = false;
    say("safe mode: real frames only, no upscaling, sharpening or motion blur (Ctrl+Alt+F9 switches generation on)");
  }

  // ---- 3. GPU, capture, sizes ------------------------------------------------------------------------------------------------------
  D3D11Backend be;
  std::string err;
  if (!be.init(adapter.get(), s.shaders, s.debug, err)) { say("GPU init failed: " + err); return 1; }
  DesktopCapture cap;
  ComPtr<ID3D11Device> capDev;           // bridge mode only: a capture-only device on the card that owns the monitor
  int monW = 1280, monH = 720;           // the captured monitor
  IRect monRect{0, 0, 1280, 720};
  if (!s.synthetic) {
    const std::vector<MonitorInfo> mons = listMonitors();
    if (mons.empty()) { say("no monitor was found by Windows (DXGI lists none). Is the screen on and the graphics driver installed?"); return 1; }
    int mi = s.output >= 0 && s.output < (int)mons.size() ? s.output : 0;
    if (haveGame && s.captureWindow) {
      const int o = monitorContaining(mons, gw.client);
      if (o < 0) { say("cannot tell which monitor the game is on (its window is outside every monitor)"); return 1; }
      if (o != mi) { logf("the game is on monitor %d, not %d: switching", o + 1, mi + 1); mi = o; }
    }
    const MonitorInfo& mon = mons[(size_t)mi];
    ComPtr<IDXGIAdapter1> capAdapter = ComPtr<IDXGIAdapter1>::share(adapter.get());
    ID3D11Device* useDev = be.device();
    bool bridge = false;
    if (needsCardBridge(mon.adapter, procIdx)) {
      // The monitor is wired to another card (typical laptop: the screen belongs to the Intel card, the strong card has no screen).
      capAdapter = getAdapter(mon.adapter);
      if (!capAdapter) { say("graphics card " + std::to_string(mon.adapter) + " (the one that owns the monitor) not found"); return 1; }
      D3D_FEATURE_LEVEL got = D3D_FEATURE_LEVEL_11_0;
      ComPtr<ID3D11DeviceContext> capCtx;
      const HRESULT chr = D3D11CreateDevice(capAdapter.get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, 0, nullptr, 0, D3D11_SDK_VERSION, capDev.put(), &got, capCtx.put());
      if (FAILED(chr)) { { char hb[16]; std::snprintf(hb, sizeof hb, "0x%08X", (unsigned)chr); say(std::string("cannot open the graphics card that owns the monitor (D3D11CreateDevice ") + hb + ")"); } return 1; }
      useDev = capDev.get();
      bridge = true;
      logf("graphics-card bridge: the monitor belongs to '%s' (card %d) but the work runs on card %d; frames are copied through system memory",
           adapterLine(capAdapter.get()).c_str(), mon.adapter, procIdx);
      say("note: your screen is connected to another graphics card, so every frame is copied across to the strong one (a few ms of extra delay). A laptop setting for the discrete card only (BIOS / NVIDIA control panel) removes that.");
    }
    if (!cap.init(useDev, capAdapter.get(), mon.output, err, bridge)) { say("capture failed: " + err); return 1; }
    monW = cap.width(); monH = cap.height();
    monRect = toIRect(cap.desktopRect());
  }
  // the part of the monitor that is processed
  int srcW = monW, srcH = monH;
  IRect rel{0, 0, monW, monH};
  RECT crop = {0, 0, monW, monH};
  const bool useCrop = haveGame && s.captureWindow;
  if (useCrop) {
    if (!captureRegion(toIRect(gw.client), monRect, rel, err)) { say("cannot capture the game window: " + err); return 1; }
    crop = toRECT(rel);
    srcW = rel.w(); srcH = rel.h();
  }
  // the picture that is shown
  int dstW = srcW, dstH = srcH;
  if (s.upscale > 0 && s.synthetic) { dstW = srcW * 3 / 2; dstH = srcH * 3 / 2; }
  else if (s.upscale > 0 && useCrop) fitInside(srcW, srcH, monW, monH, dstW, dstH);
  IRect placeI = useCrop ? (dstW != srcW || dstH != srcH ? centeredIn(monRect, dstW, dstH) : IRect{monRect.l + rel.l, monRect.t + rel.t, monRect.l + rel.l + srcW, monRect.t + rel.t + srcH}) : monRect;
  const RECT place = toRECT(placeI);

  // ---- 4. engine settings ----------------------------------------------------------------------------------------------------------
  int baseFactor;
  if (s.flowPercent > 0) baseFactor = flowFactorFromPercent(s.flowPercent);
  else if (s.factor > 0) baseFactor = s.factor;
  else baseFactor = autoFlowFactor(srcW, srcH);
  const bool governed = s.autoTune && s.flowPercent <= 0 && s.factor <= 0;
  QualityGovernor gov;
  gov.setup(baseFactor, s.perf, srcW, srcH, governed && vramMB <= 4096 ? 1 : 0);   // small cards start with Performance mode on
  Pipeline pl;
  auto build = [&]() {
    pl.up.reset();
    pl.eng.reset();
    be.releaseResources();
    Config cfg;
    cfg.W = srcW; cfg.H = srcH;
    cfg.flowFactor = governed ? gov.level().factor : baseFactor;
    cfg.detectCuts = !s.noCut;
    cfg.hudProtect = s.hudProtect;
    cfg.sharpWarp = !s.noSharpWarp;
    cfg.staticThr = s.staticThr;
    cfg.motionBlur = (float)s.motionBlur / 100.f;
    cfg = withPerformanceMode(cfg, governed ? gov.level().perf : s.perf);
    PipelineShape want;
    want.engine = cfg;
    want.dstW = dstW; want.dstH = dstH;
    want.mode = (ScaleMode)(s.upscale > 0 ? s.upscale - 1 : (int)ScaleMode::Lanczos);
    want.sharpen = (float)s.sharpen / 100.f;
    const FitResult fit = fitToBudget(want, budget.mb);
    if (!fit.fits)
      throw std::runtime_error("not enough graphics memory: the smallest setting needs " + std::to_string(fit.needMB) + " MB but the budget is " +
                               std::to_string(budget.mb) + " MB (" + budget.why + "). Use a smaller window, or close other programs.");
    if (!fit.changes.empty()) say("to stay inside the " + std::to_string(budget.mb) + " MB memory budget: " + fit.changes);
    cfg = fit.shape.engine;
    be.setBudgetBytes(budget.mb << 20);
    pl.eng.reset(new Engine(be, cfg));
    pl.slot[0] = pl.eng->newInput();
    pl.slot[1] = pl.eng->newInput();
    UpscaleConfig uc;
    uc.srcW = srcW; uc.srcH = srcH; uc.dstW = dstW; uc.dstH = dstH;
    uc.mode = fit.shape.mode;
    uc.sharpen = fit.shape.sharpen;
    pl.up.reset(new Upscaler(be, uc));
    if (uc.mode == ScaleMode::AI) logf("%s", pl.up->aiNote().c_str());
  };
  build();
  const unsigned long long usedMB = be.allocatedBytes() >> 20;
  logf("engine ready: %llu MB of GPU memory in use (the card reports %llu MB dedicated)", usedMB, vramMB);
  if (vramMB > 512 && usedMB * 10 > vramMB * 7) say("warning: the engine needs most of this card's memory; lower the Flow Scale or the upscaling if it stutters");

  const Presenter::Mode mode = s.synthetic ? Presenter::Mode::Window
                                           : (s.mode == "fullscreen" ? Presenter::Mode::Fullscreen : (s.mode == "overlay" ? Presenter::Mode::Overlay : Presenter::Mode::Window));
  Presenter pres;
  if (!pres.init(be.device(), mode, dstW, dstH, place, s.vsync, !s.noExclude, err)) { say("window failed: " + err); return 1; }
  Osd osd;
  if (s.osd && osd.init(pres.hwnd(), mode != Presenter::Mode::Window)) osd.setVisible(true);
  bool osdOn = s.osd;
  char b[320];
  std::snprintf(b, sizeof b, "%s %dx%d%s, shown at %dx%d (%s), flow %d%%%s, %s, mode %s, tearing %s", s.synthetic ? "test picture" : "capturing", srcW, srcH,
                useCrop ? " (game window)" : "", dstW, dstH, scaleName(s.upscale), percentFromFlowFactor(governed ? gov.level().factor : baseFactor),
                (governed ? gov.level().perf : s.perf) ? " + performance mode" : "",
                s.targetFps > 0 ? ("target " + std::to_string(s.targetFps) + " fps").c_str() : ("x" + std::to_string(s.mult)).c_str(),
                s.synthetic ? "window" : s.mode.c_str(), pres.tearing() && !s.vsync ? "on" : "off");
  say(b);
  say("Ctrl+Alt+PageUp / PageDown changes x2..x8, Ctrl+Alt+Home switches HUD protection, Ctrl+Alt+End changes the FPS limit.");
  say("Ctrl+Alt+F10 quits, Ctrl+Alt+F9 switches generation on/off, Ctrl+Alt+F8 shows/hides the on-screen display.");

  HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
  if (!timer) timer = CreateWaitableTimerW(nullptr, FALSE, nullptr);
  HandleGuard timerGuard(timer);
  const double freq = qpcFreq();
  ID3D11DeviceContext* ctx = be.context();

  // ---- 5. the loop -----------------------------------------------------------------------------------------------------------------
  using pacing::Schedule;
  pacing::PeriodEstimator est;
  pacing::AdaptiveClock clk;
  Schedule sch;                                                                     // target mode: pass through until the source rate is measured
  if (s.targetFps <= 0 && s.fpsLimit <= 0) sch = pacing::chooseSchedule(30.0, 0.0, s.mult);                    // fixed multiplier: known at once
  Schedule::Kind votedKind = sch.kind;
  int votedN = sch.n, votes = 0;

  int cur = 0;
  bool havePrev = false, bypass = s.safe, lostSaid = false, pairReady = false, iconicSaid = false;
  long long lastSrc = 0, nextTick = 0;
  long long statT0 = qpcNow(), winCheck = qpcNow();
  int srcCount = 0, outCount = 0, statTicks = 0, errStreak = 0, paced = 0, late = 0, sampleIn = 60;
  double lateSumMs = 0, lateMaxMs = 0;                  // how long after its due time each scheduled frame could be started (a slow GPU or present shows up here)
  long long frameNo = 0, lastWarn = 0;
  bool timingOpen = false, rebuilt = false;
  double gpuCostMs = -1, gpuAms = -1, gpuSms = -1;
  std::string lostMsg;
  std::vector<unsigned> synPx;
  if (s.synthetic) synPx.resize((size_t)srcW * (size_t)srcH);
  long long nextSyn = qpcNow();
  int synN = 0;
  RECT liveCrop = crop;

  unsigned long long realShown = 0, genShown = 0;                                    // totals for the display and the log
  SysMonitor sysmon;
  sysmon.init(adapter.get());
  Plugin plugin;
  if (!s.plugin.empty()) {
    std::string pe;
    if (plugin.load(be.device(), s.plugin, pe)) say("plugin: " + s.plugin);
    else say("plugin " + s.plugin + " was not loaded: " + pe);
  }
  double limitDue = 0;
  auto present = [&](const Img& im) {
    if (!pres.present(ctx, plugin.run(ctx, be.nativeTex(im.id)))) be.checkDevice();
    outCount++;
  };
  // shown frames per captured frame: motion blur covers the motion between two SHOWN frames, not between two captured ones
  auto shownPerSource = [&]() -> float {
    if (sch.kind == Schedule::Fixed) return (float)sch.n;
    if (sch.kind == Schedule::Adaptive && est.ready()) return (float)std::max(1.0, sch.outputFps * est.period());
    return 1.f;
  };
  // side: 0 = no analysed pair for this frame (never blurred), -1 = it is the older frame of the pair, +1 = the newer one
  auto showReal = [&](const Img& frame, int side) {                                    // a captured (BGRA8) frame
    realShown++;
    if (s.motionBlur > 0 && side != 0) {
      const Img& blurred = pl.eng->blurReal(frame, side > 0, shownPerSource());
      if (blurred.id != frame.id) { present(pl.up->run(blurred, true)); return; }
    }
    present(pl.up->run(frame, false));
  };
  auto showGen = [&](const Img& f0, const Img& f1, float t) {
    pl.eng->synthesize(f0, f1, t);
    genShown++;
    present(pl.up->run(s.motionBlur > 0 ? pl.eng->blurGenerated(shownPerSource()) : pl.eng->output(), true));
  };
  auto closeTiming = [&]() {                                                           // the first generated frame after an analysis has been shown
    if (!timingOpen) return;
    timingOpen = false;
    be.endFrameTiming();
    std::vector<std::pair<std::string, double>> st;
    if (!be.stageTimes(st)) return;
    // A = analysis (once per source pair), R = flow projection + cues (built once per pair, paid by the first generated frame),
    // L = what every generated frame costs (derive its flows from the projection + warp/blend), U = upscaling of every shown frame
    double A = 0, R = 0, L = 0, U = 0, blurSum = 0;
    int blurs = 0;
    std::string line = "GPU ms:";
    for (auto& e : st) {
      char t[64];
      std::snprintf(t, sizeof t, " %s=%.2f", e.first.c_str(), e.second);
      line += t;
      if (e.first == "gray" || e.first == "flow" || e.first == "static" || e.first == "cut") A += e.second;
      else if (e.first == "project" || e.first == "pushpull" || e.first == "cues") R += e.second;
      else if (e.first == "advect" || e.first == "synth") L += e.second;
      else if (e.first == "upscale") U += e.second;
      else if (e.first == "blur") { blurSum += e.second; blurs++; }
    }
    const double Pn = est.ready() ? est.period() : 1.0 / 30;
    const double srcFps = 1.0 / Pn;
    const double outPer = sch.kind == Schedule::Fixed ? (double)sch.n : (sch.kind == Schedule::Adaptive ? std::max(1.0, sch.outputFps / srcFps) : 1.0);
    const double blurMs = blurs ? blurSum / blurs : 0.0;  // one pass per shown frame, the captured ones included
    L += blurMs;
    gpuAms = A; gpuSms = R + L + U;                      // = GPU time until the first generated frame is ready
    gpuCostMs = pacing::gpuCostPerSource(A, R, L, U, blurMs, outPer);
    char t[160];
    std::snprintf(t, sizeof t, "  -> %.2f ms of GPU per source frame (budget %.1f ms)", gpuCostMs, Pn * 1000.0);
    if (s.stats) say(line + t); else logLine(line + t);
    if (governed) {
      const double lateFrac = paced >= 10 ? (double)late / paced : 0.0;
      if (gov.sample(gpuCostMs, Pn * 1000.0, lateFrac, (double)qpcNow() / freq)) {
        logf("quality controller: GPU cost %.1f ms of %.1f ms budget -> flow %d%%%s", gpuCostMs, Pn * 1000.0, percentFromFlowFactor(gov.level().factor), gov.level().perf ? " + performance mode" : "");
        build();                                         // new Engine at the new Flow Scale (old GPU memory is freed first)
        havePrev = false; pairReady = false; nextTick = 0; rebuilt = true;
        std::snprintf(t, sizeof t, "quality controller: Flow Scale %d%%%s (the GPU needed %.0f%% of the frame time)", percentFromFlowFactor(gov.level().factor),
                      gov.level().perf ? " + performance mode" : "", 100.0 * gpuCostMs / (Pn * 1000.0));
        say(t);
      }
    }
  };

  while (pres.pump() && !stop.load()) {
    if (pres.takeToggle()) { bypass = !bypass; pairReady = false; say(bypass ? "generation OFF (real frames only)" : "generation ON"); }
    if (pres.takeOsdToggle()) { osdOn = !osdOn; osd.setVisible(osdOn); }
    {                                                        // live controls; the change is also saved for this game
      const int step = pres.takeMultStep();
      const bool hud = pres.takeHudToggle(), lim = pres.takeLimitCycle();
      if (step || hud || lim) {
        if (step) {
          s.mult = std::min(pacing::kMaxMultiplier, std::max(2, s.mult + step));
          s.targetFps = 0;
          say("generation: x" + std::to_string(s.mult));
        }
        if (lim) {
          const int choices[] = {0, 60, 90, 120, 144};
          int next = 0;
          for (int c : choices) if (c > s.fpsLimit) { next = c; break; }
          s.fpsLimit = next;
          say(next ? "FPS limit: " + std::to_string(next) : std::string("FPS limit: off"));
        }
        if (step || lim) {
          sch = (s.targetFps <= 0 && s.fpsLimit <= 0) || !est.ready()
                    ? (s.fpsLimit > 0 ? Schedule() : pacing::chooseSchedule(30.0, 0.0, s.mult))
                    : pacing::chooseScheduleLimited(est.fps(), (double)s.targetFps, s.mult, (double)s.fpsLimit);
          votes = 0;
        }
        if (hud) {
          s.hudProtect = !s.hudProtect;
          say(s.hudProtect ? "HUD protection ON" : "HUD protection OFF");
          build();                                           // the mask history must start clean
          havePrev = false;
        }
        pairReady = false; nextTick = 0;
        if (s.profiles && haveGame && !gw.exe.empty()) {
          const std::wstring path = dataDirW() + L"\\profiles.ini";
          ProfileMap pm = profilesFromText(readTextFile(path));
          GameProfile p = pm.count(gw.exe) ? pm[gw.exe] : profileOf(s);
          p.mult = s.mult; p.targetFps = s.targetFps; p.hud = s.hudProtect; p.fpsLimit = s.fpsLimit;
          pm[gw.exe] = sanitizeProfile(p);
          if (!writeTextFile(path, profilesToText(pm))) say("could not write profiles.ini");
        }
      }
    }
    const Schedule::Kind kind = bypass ? Schedule::Off : sch.kind;

    // the game window: follow it when it moves, stop when it closes, wait while it is minimised
    if (useCrop && qpcNow() - winCheck > (long long)(freq * 0.5)) {
      winCheck = qpcNow();
      if (!IsWindow(gw.hwnd)) { say("the game window was closed; stopping."); break; }
      if (IsIconic(gw.hwnd)) {
        if (!iconicSaid) { say("the game window is minimised; paused."); iconicSaid = true; }
        Sleep(100);
        continue;
      }
      iconicSaid = false;
      RECT nc;
      IRect nrel;
      std::string e2;
      if (clientRectOf(gw.hwnd, nc) && captureRegion(toIRect(nc), monRect, nrel, e2)) {
        if (nrel.w() != srcW || nrel.h() != srcH) { say("the game window changed size (" + std::to_string(nrel.w()) + "x" + std::to_string(nrel.h()) + "). Please start again."); break; }
        liveCrop = toRECT(nrel);
      }
    }

    // ---- get a source frame (adaptive mode must not wait past the next output tick) ------------------------------------------------------
    unsigned timeoutMs = 50;
    if (kind == Schedule::Adaptive && pairReady && nextTick) {
      const double msLeft = (double)(nextTick - qpcNow()) * 1000.0 / freq;
      timeoutMs = msLeft < 1.0 ? 0u : (msLeft > 50.0 ? 50u : (unsigned)msLeft);
    }
    long long srcQpc = 0;
    DesktopCapture::Result r = DesktopCapture::Result::Frame;
    if (s.synthetic) {
      const long long now = qpcNow();
      if (now < nextSyn) {
        const long long wait = std::min<long long>(nextSyn - now, (long long)(freq * timeoutMs / 1000.0));
        if (wait > 0) waitUntil(now + wait, timer, freq);
        r = qpcNow() >= nextSyn ? DesktopCapture::Result::Frame : DesktopCapture::Result::Timeout;
      }
      if (r == DesktopCapture::Result::Frame) {
        nextSyn += (long long)(freq / 30.0);                // the test picture plays at 30 fps
        if (qpcNow() - nextSyn > (long long)(freq * 0.5)) nextSyn = qpcNow();
        synthFrame(synPx, srcW, srcH, synN++);
        be.upload(pl.slot[cur].id, synPx.data(), srcW * 4);
        srcQpc = qpcNow();
      }
    } else {
      r = cap.acquire(ctx, be.nativeTex(pl.slot[cur].id), timeoutMs, &srcQpc, useCrop ? &liveCrop : nullptr);
    }
    if (r == DesktopCapture::Result::Error) {
      if (cap.deviceGone()) be.checkDevice();              // throws with the reason
      if (errStreak == 0) say("capture problem: " + cap.lastError());
      if (++errStreak >= 100) { say("the screen capture keeps failing, stopping. Details are in the log file."); return 1; }
      Sleep(20);
      continue;
    }
    if (r == DesktopCapture::Result::Lost) {
      logf("desktop duplication lost (display mode change, secure desktop or exclusive full screen); trying again");
      Sleep(250);
      if (!cap.recreate(err)) {
        if (err != lostMsg) say("capture lost: " + err);   // said once per distinct reason, not every second
        lostMsg = err;
        lostSaid = true;
        Sleep(1000);
        continue;
      }
      if (lostSaid) say("capture is back");
      lostSaid = false;
      lostMsg.clear();
      if (cap.width() != monW || cap.height() != monH) { say("display mode changed; please restart AETHERFRAME"); return 1; }
      havePrev = false; pairReady = false;
      continue;
    }

    if (r == DesktopCapture::Result::Frame) {
      errStreak = 0;
      srcCount++;
      const double tSrc = (double)srcQpc / freq;
      const double dt = lastSrc ? (double)(srcQpc - lastSrc) / freq : 0.0;
      lastSrc = srcQpc;
      const bool gap = dt <= 0.0 || dt >= 0.25;     // first frame, or the picture stood still for a while: nothing to interpolate
      est.add(tSrc);
      clk.onSource(tSrc);
      if (gap) { pairReady = false; nextTick = 0; if (pl.eng) pl.eng->resetStaticHistory(); }   // no predecessor pair for the HUD mask

      if (!havePrev || kind == Schedule::Off || gap) {
        if (pacing::frameDue((double)qpcNow() / freq, (double)s.fpsLimit, limitDue)) showReal(pl.slot[cur], 0);
        havePrev = true;
        cur = 1 - cur;
        pairReady = false;
      } else {
        const Img& f0 = pl.slot[1 - cur];
        const Img& f1 = pl.slot[cur];
        const bool wantTiming = !timingOpen && ((s.stats && frameNo % 120 == 0) || (governed && --sampleIn <= 0));
        if (wantTiming) { be.beginFrameTiming(); timingOpen = true; sampleIn = 60; }
        pl.eng->analyze(f0, f1);
        ctx->Flush();                                   // start the GPU work now, not at the next Present
        frameNo++;
        if (kind == Schedule::Fixed) {
          const double P = est.ready() ? est.period() : 1.0 / 30.0;
          const long long t0 = qpcNow();
          const std::vector<pacing::Step> plan = pacing::fixedPlan(sch.n, P);
          for (const pacing::Step& st : plan) {
            paced++;
            const long long due = t0 + (long long)(st.offset * freq);
            if (waitUntil(due, timer, freq, 0.5 * P / sch.n)) late++;
            { const double lm = 1000.0 * (double)(qpcNow() - due) / freq; if (lm > 0) { lateSumMs += lm; if (lm > lateMaxMs) lateMaxMs = lm; } }
            if (st.real) showReal(f1, 1); else { showGen(f0, f1, (float)st.t); closeTiming(); }
            if (rebuilt) break;                           // the quality controller built a new Engine: f0 / f1 are gone
          }
          closeTiming();
          rebuilt = false;
          cur = 1 - cur;
          be.checkDevice();                              // a GPU reset shows up here (cheap query), not as a hang
        } else {                                         // Adaptive: the ticks below show the pair
          pairReady = true;
          cur = 1 - cur;
        }
      }
    }

    // ---- adaptive output clock: one tick per 1/target second ---------------------------------------------------------------------------
    if (kind == Schedule::Adaptive && pairReady && clk.ready()) {
      const long long Qt = (long long)(freq / std::max(1.0, sch.outputFps));
      long long now = qpcNow();
      if (nextTick == 0 || now - nextTick > 3 * Qt) nextTick = now;                 // first tick, or resynchronise after a stall
      const Img& older = pl.slot[cur];                                              // `cur` was flipped after the capture: it holds the older frame
      const Img& newer = pl.slot[1 - cur];
      for (int guard = 0; nextTick <= now && guard < 4; guard++) {
        const pacing::Step st = clk.at((double)nextTick / freq);
        paced++;
        if ((double)(now - nextTick) > 0.5 * (double)Qt) late++;
        if (st.real) showReal(st.t <= 0.0 ? older : newer, st.t <= 0.0 ? -1 : 1); else { showGen(older, newer, (float)st.t); closeTiming(); }
        nextTick += Qt;
        if (rebuilt) { rebuilt = false; break; }
        now = qpcNow();
      }
      be.checkDevice();
    }

    // ---- once a second: numbers, schedule choice, on-screen display ----------------------------------------------------------------------
    const double el = (double)(qpcNow() - statT0) / freq;
    if (el >= 1.0) {
      statTicks++;
      const double srcFps = srcCount / el, outFps = outCount / el;
      char t[200];
      std::snprintf(t, sizeof t, "source %.1f fps -> output %.1f fps", srcFps, outFps);
      if (statTicks == 1 || statTicks % 5 == 0) say(t); else logLine(t);
      if (paced > 0) {                                  // measured pacing: how far behind its due time the average / worst frame was handed over
        char pl2[200];
        std::snprintf(pl2, sizeof pl2, "pacing: %d scheduled frames, %d late, mean start lateness %.2f ms, worst %.2f ms", paced, late, lateSumMs / paced, lateMaxMs);
        logLine(pl2);
      }
      const SysSample sys = sysmon.sample();
      const std::string sysLine = describe(sys);
      if (statTicks == 1 || statTicks % 5 == 0)
        logLine(sysLine + " | shown so far: " + std::to_string(realShown) + " real, " + std::to_string(genShown) + " generated frames");
      wchar_t title[128];
      std::swprintf(title, 128, L"AETHERFRAME  %.0f -> %.0f fps", srcFps, outFps);
      pres.setTitle(title);

      if ((s.targetFps > 0 || s.fpsLimit > 0) && est.ready()) {
        const Schedule want = pacing::chooseScheduleLimited(est.fps(), (double)s.targetFps, s.mult, (double)s.fpsLimit);
        if (want.kind == sch.kind && (want.kind != Schedule::Fixed || want.n == sch.n)) {
          votes = 0;
        } else {
          if (want.kind == votedKind && want.n == votedN) votes++;
          else { votedKind = want.kind; votedN = want.n; votes = 1; }
          if (votes >= 2 || sch.kind == Schedule::Off) {              // two seconds in a row (or the very first decision)
            sch = want; votes = 0; pairReady = false; nextTick = 0;
            logf("schedule: %s (source %.1f fps, target %d fps)", sch.kind == Schedule::Fixed ? "fixed multiplier" : (sch.kind == Schedule::Adaptive ? "adaptive" : "pass-through"), est.fps(), (int)(sch.outputFps + 0.5));
            if (sch.kind == Schedule::Fixed) { std::snprintf(t, sizeof t, "%d fps from %.0f fps: using x%d (lowest delay)", (int)(sch.outputFps + 0.5), est.fps(), sch.n); say(t); }
            else if (sch.kind == Schedule::Adaptive) { std::snprintf(t, sizeof t, "%d fps from %.0f fps: adaptive pacing (about one source frame of extra delay)", (int)(sch.outputFps + 0.5), est.fps()); say(t); }
            else say("the game already runs at or above the target: generation is not needed");
          }
        }
      }
      // when most output frames are presented after their due time, the GPU or the driver is not keeping up
      if (paced >= 10 && late * 10 > paced * 4 && qpcNow() - lastWarn > (long long)(freq * 10.0)) {
        say(governed ? "warning: the pipeline is running late; the quality controller is lowering the Flow Scale."
                     : "warning: the pipeline is running late; the GPU cannot keep up at this resolution. Lower the Flow Scale, switch on Performance mode or use x2.");
        lastWarn = qpcNow();
      }
      if (osdOn) {
        const double P = est.ready() ? est.period() : 1.0 / 30.0;
        const double delayMs = 1000.0 * pacing::addedDelay(sch, P, clk.ready() ? clk.delay() : P);
        std::wstring o = L"AETHERFRAME\n";
        wchar_t w[200];
        std::swprintf(w, 200, L"%.0f fps -> %.0f fps   (%ls)\n", srcFps, outFps,
                      sch.kind == Schedule::Fixed ? (L"x" + std::to_wstring(sch.n)).c_str() : (sch.kind == Schedule::Adaptive ? L"target, adaptive" : L"off"));
        o += w;
        if (gpuCostMs >= 0) std::swprintf(w, 200, L"extra delay ~%.0f ms + GPU ~%.1f ms\n", delayMs, gpuAms + gpuSms);
        else std::swprintf(w, 200, L"extra delay ~%.0f ms\n", delayMs);
        o += w;
        std::swprintf(w, 200, L"flow %d%%%ls", percentFromFlowFactor(governed ? gov.level().factor : baseFactor), (governed ? gov.level().perf : s.perf) ? L" + perf" : L"");
        o += w;
        if (dstW != srcW || dstH != srcH || s.sharpen > 0) {
          std::swprintf(w, 200, L"\n%dx%d -> %dx%d  sharpen %d", srcW, srcH, dstW, dstH, s.sharpen);
          o += w;
        }
        std::swprintf(w, 200, L"\nframes: %llu real, %llu generated", realShown, genShown);
        o += w;
        if (srcFps > 0) { std::swprintf(w, 200, L"\nframe time %.1f ms -> %.1f ms", 1000.0 / srcFps, outFps > 0 ? 1000.0 / outFps : 0.0); o += w; }
        std::swprintf(w, 200, L"\nHUD protection %ls, limit %ls", s.hudProtect ? L"on" : L"off", s.fpsLimit ? std::to_wstring(s.fpsLimit).c_str() : L"off");
        o += w;
        o += L"\nCtrl+Alt: PgUp/PgDn xN, Home HUD, End limit";
        o += L"\n";
        o += std::wstring(sysLine.begin(), sysLine.end());          // ASCII only
        RECT anchor;
        if (pres.clientRectOnScreen(anchor)) osd.update(o, anchor);
      }
      srcCount = outCount = paced = late = 0;
      lateSumMs = lateMaxMs = 0;
      statT0 = qpcNow();
    }
  }
  logf("live mode stopped normally");
  return 0;
}

}  // namespace

int runLive(const Settings& s, const std::atomic<bool>& stop, const Logger& sayRaw) {
  logOpen();
  const Logger say = [&sayRaw](const std::string& m) { logLine(m); sayRaw(m); };
  auto attempt = [&](const Settings& cfg) -> int {             // -1 = it failed with an error
    try {
      return runLiveImpl(cfg, stop, say);
    } catch (const std::exception& e) {
      say(std::string("error: ") + e.what());
    } catch (...) {
      say("error: unknown failure (see the log file)");
    }
    return -1;
  };
  int rc = attempt(s);
  if (rc != -1) return rc;
  if (s.safe || stop.load()) return 1;
  say("restarting once in safe mode in 2 seconds ...");
  if (!sleepOrStop(2.0, stop)) return 1;                        // a reset graphics driver needs a moment
  Settings safe = s;
  safe.safe = true;
  safe.profiles = false;
  rc = attempt(safe);
  return rc == -1 ? 1 : rc;
}

}  // namespace ae
