// app.h -- the program's actions (self-test, live generation, GPU listing), shared by the command line and the window.
#pragma once
#include <atomic>
#include <functional>
#include <iosfwd>
#include <string>
#include <vector>

#include "../engine/gpu_budget.h"

namespace ae {

struct Settings {
  bool hudProtect = true;
  int fpsLimit = 0;                // most frames shown per second, 0 = no limit
  std::string plugin;              // file name in the plugins folder, "" = none
  int adapter = -1;             // the graphics card that does the work: -1 = automatic (the strongest real card)
  int output = 0;               // the monitor to capture: index in the list of ALL monitors of all cards (--list); with window capture the game's own monitor is used
  int mult = 2;                 // 2..8 output frames per captured frame (used when targetFps == 0)
  int targetFps = 0;            // > 0: show this many frames per second (adaptive pacing; a whole multiple of the game's rate uses the lower-delay fixed schedule)
  int factor = 0;               // flow resolution divisor 1..8; 0 = automatic (see flowPercent)
  int flowPercent = 0;          // "Flow Scale" in percent of the captured size (100/50/33/25/20); 0 = automatic and the quality controller may adjust it
  bool perf = false;            // Performance mode (fewer solver iterations, about 20 % fewer GPU passes)
  bool autoTune = true;         // quality controller: lowers Flow Scale / switches Performance mode on when the GPU is too slow (only when flowPercent and factor are 0)
  int upscale = 0;              // 0 off | 1 nearest | 2 bilinear | 3 bicubic | 4 Lanczos | 5 AI neural (scales the captured game window to the monitor)
  int sharpen = 0;              // 0..100 (with upscale 5 = AI: strength of the learned stage)
  int motionBlur = 0;           // 0..100: shutter as a share of one shown frame (0 = off)
  bool safe = false;            // safe mode: real frames only, no upscaling / sharpening / blur, lowest Flow Scale
  bool captureWindow = false;   // capture the game window (found after a countdown) instead of the whole monitor
  int countdown = 5;            // seconds to click on the game before it is picked
  bool osd = true;              // on-screen display (Ctrl+Alt+F8 toggles)
  bool profiles = false;        // remember / reuse the settings per game (profiles.ini)
  std::string mode = "window";  // window | fullscreen | overlay
  bool vsync = false, noCut = false, noExclude = false, stats = false, debug = false, warp = false;
  float staticThr = 0.f;         // HUD detector tolerance in 0..255 units (0 = pixels must be exactly identical; 1..2 for HUDs that are dithered / re-encoded)
  bool noSharpWarp = false;      // generated frames sample the real frames with bilinear instead of the sharper clamped bicubic (escape hatch)
  bool synthetic = false;       // live mode on a generated moving test picture instead of the screen (checks engine + window without a game)
  int size = 0;                 // self-test only: 0 = all, else 360 / 720 / 1080
  BudgetPolicy vram;            // graphics memory budget: 55 % of the card, at most 3072 MB, 512 MB kept free
  std::string shaders;          // empty = HLSL embedded in the exe
  std::string resultFile = "aetherframe_selftest.txt";
};

struct AdapterInfo {
  std::string name;
  unsigned long long vramMB = 0;
  bool software = false;
  std::vector<std::string> outputs;     // "name  WxH"
};

// One monitor of one graphics card. On laptops with two cards (Intel + NVIDIA "Optimus") the screen usually belongs to the Intel card
// while the strong card has no monitor at all; AETHERFRAME then captures on the first and works on the second.
struct MonitorInfo {
  int adapter = 0, output = 0;          // where DXGI lists it
  std::string name;                     // "\\.\DISPLAY1  1920x1080"
  long left = 0, top = 0, right = 0, bottom = 0;
};

std::string narrow(const wchar_t* w);
std::vector<AdapterInfo> listAdapters();
std::vector<MonitorInfo> listMonitors();   // every monitor of every card, in the order of the window's list and of --list
int bestAdapterIndex();                    // the strongest real card (most dedicated memory; software renderers never), 0 when none
void printAdapters();                    // --list
std::string gpuReport(int adapter, const BudgetPolicy& policy);   // capability report of a card (-1 = automatic); --gpu-info
using Logger = std::function<void(const std::string&)>;

// returns 0 when the self-test passed, 1 on failure. Writes the report to Settings::resultFile as well.
int runSelfTest(const Settings& s, std::ostream& log);
// capture -> generate -> present until stop becomes true, the user presses Ctrl+Alt+F10 or closes the output window
int runLive(const Settings& s, const std::atomic<bool>& stop, const Logger& log);

}  // namespace ae
