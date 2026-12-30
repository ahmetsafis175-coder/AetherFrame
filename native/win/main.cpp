// AETHERFRAME native engine -- entry point.
//   double-click (no arguments)  -> the control window (gui.cpp)
//   aetherframe.exe <options>    -> command line (below)
//
//   aetherframe --selftest [--size 360|720|1080] [--warp]   measure quality and speed, write aetherframe_selftest.txt
//   aetherframe --list                                       list GPUs and monitors
//   aetherframe [--mode window|fullscreen|overlay] [--mult 2..8 | --target-fps N] [--flow 25] [--perf] [--upscale lanczos --sharpen 30]
//               [--capture window] [--profile] [--adapter N] [--output N] [--vsync] [--stats]
#include <windows.h>
#include <shellapi.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

#include "app.h"
#include "log.h"

int runGui(HINSTANCE inst);   // gui.cpp

namespace {

void usage() {
  std::puts(
      "AETHERFRAME native engine (v0.1, Direct3D 11)   -- run without arguments for the window\n"
      "  --selftest [--size 360|720|1080]   measure quality and speed on this GPU (writes aetherframe_selftest.txt)\n"
      "  --warp                             use Microsoft's software renderer (for machines without a GPU, e.g. build servers)\n"
      "  --list                             list GPUs and monitors\n"
      "  --gpu-info                         what the graphics card supports and its memory budget\n"
      "  --vram-percent N / --vram-cap-mb N / --vram-reserve-mb N   memory budget (default 55, 3072, 512)\n"
      "  --mode window|fullscreen|overlay   how the generated video is shown (default window)\n"
      "  --mult 2..8                        output frames per captured frame (default 2)\n"
      "  --target-fps N                     show N frames per second instead (e.g. 90 from a 40 fps game; whole multiples use the lowest-delay schedule)\n"
      "  --flow PERCENT                     Flow Scale: motion is estimated at this % of the picture size (100, 50, 33, 25, 20). Default: automatic\n"
      "  --perf                             Performance mode (about 20 % fewer GPU passes, slightly less exact at very fast motion)\n"
      "  --static-thr N                     HUD detector tolerance, 0..255 levels (default 0 = exactly identical pixels; try 1-2 if a dithered HUD ghosts)\n"
      "  --no-hud                           HUD protection off\n"
      "  --fps-limit <20-1000>              show at most this many frames per second\n"
      "  --plugin <file.hlsl>               run an effect from the plugins folder on every shown frame\n"
      "  --no-sharp-warp                    sample generated frames with bilinear instead of the sharper bicubic (slightly cheaper, softer)\n"
      "  --no-auto                          do not let the quality controller change Flow Scale / Performance mode while running\n"
      "  --upscale off|nearest|bilinear|bicubic|lanczos|ai   scale the captured game window up to the monitor (use with --capture window)\n"
      "  --sharpen 0..100                   sharpening of the shown picture (with --upscale ai: strength of the learned stage)\n"
      "  --motion-blur 0..100               blur along the measured motion (default 0 = off; softer picture, a little more GPU work)\n"
      "  --preset performance|balanced|quality   Flow Scale 25 % + Performance mode | automatic | Flow Scale 50 %\n"
      "  --safe                             real frames only, nothing extra (also used automatically once after a failure)\n"
      "  --capture monitor|window           window: after a countdown the window that has the focus is captured (default monitor)\n"
      "  --countdown SECONDS                time to click on the game before it is picked (default 5, 0 = at once)\n"
      "  --profile                          remember / reuse the settings per game (profiles.ini)\n"
      "  --no-osd                           no on-screen display (Ctrl+Alt+F8 toggles it while running)\n"
      "  --adapter N                        graphics card that does the work (default: automatic = the strongest; see --list)\n"
      "  --output N                         monitor to capture, numbered over ALL cards as in --list (default 0)\n"
      "  --factor 1..8                      flow resolution divisor (older way of setting --flow: 1 = 100 %, 2 = 50 %, 4 = 25 %)\n"
      "  --vsync                            present with vsync (default: tearing allowed when the system supports it, lowest delay)\n"
      "  --stats                            print GPU time per stage every few seconds\n"
      "  --synthetic                        show a generated moving test picture instead of the screen (checks the engine and the window without a game)\n"
      "  --no-cut                           disable scene-cut detection\n"
      "  --no-exclude                       do not hide the output window from the capture\n"
      "  --debug-layer                      create the D3D11 debug device (needs 'Graphics Tools')\n"
      "  --shaders DIR                      use HLSL files from DIR instead of the ones embedded in the exe\n"
      "Hotkeys: Ctrl+Alt+F10 quit, Ctrl+Alt+F9 generation on/off, Ctrl+Alt+F8 on-screen display on/off.\n"
      "Log file: %LOCALAPPDATA%\\AETHERFRAME\\log.txt");
}

}  // namespace

int WINAPI WinMain(HINSTANCE inst, HINSTANCE, LPSTR, int) {
  SetProcessDPIAware();
  int argc = 0;
  LPWSTR* wv = CommandLineToArgvW(GetCommandLineW(), &argc);
  std::vector<std::string> args;
  for (int i = 1; wv && i < argc; i++) args.push_back(ae::narrow(wv[i]));
  if (wv) LocalFree(wv);
  ae::logOpen();
  if (args.empty()) return runGui(inst);

  // command-line use: print into the console that started us
  if (AttachConsole((DWORD)-1)) {                 // ATTACH_PARENT_PROCESS
    freopen("CONOUT$", "w", stdout);
    freopen("CONOUT$", "w", stderr);
  }
  ae::Settings s;
  bool selftest = false, list = false, info = false;
  for (size_t i = 0; i < args.size(); i++) {
    const std::string& a = args[i];
    auto val = [&]() -> std::string {
      if (i + 1 >= args.size()) { std::fprintf(stderr, "missing value after %s\n", a.c_str()); std::exit(2); }
      return args[++i];
    };
    if (a == "--selftest") selftest = true;
    else if (a == "--list") list = true;
    else if (a == "--gpu-info") info = true;
    else if (a == "--vram-percent") s.vram.percent = std::atoi(val().c_str());
    else if (a == "--vram-cap-mb") s.vram.capMB = std::atoi(val().c_str());
    else if (a == "--vram-reserve-mb") s.vram.reserveMB = std::atoi(val().c_str());
    else if (a == "--warp") s.warp = true;
    else if (a == "--debug-layer") s.debug = true;
    else if (a == "--vsync") s.vsync = true;
    else if (a == "--stats") s.stats = true;
    else if (a == "--synthetic") s.synthetic = true;
    else if (a == "--no-cut") s.noCut = true;
    else if (a == "--no-sharp-warp") s.noSharpWarp = true;
    else if (a == "--static-thr") s.staticThr = (float)std::atof(val().c_str());
    else if (a == "--no-exclude") s.noExclude = true;
    else if (a == "--mode") s.mode = val();
    else if (a == "--mult") s.mult = std::atoi(val().c_str());
    else if (a == "--target-fps") s.targetFps = std::atoi(val().c_str());
    else if (a == "--flow") s.flowPercent = std::atoi(val().c_str());
    else if (a == "--perf") s.perf = true;
    else if (a == "--no-auto") s.autoTune = false;
    else if (a == "--sharpen") s.sharpen = std::atoi(val().c_str());
    else if (a == "--motion-blur") s.motionBlur = std::atoi(val().c_str());
    else if (a == "--safe") s.safe = true;
    else if (a == "--no-hud") s.hudProtect = false;
    else if (a == "--fps-limit") s.fpsLimit = std::atoi(val().c_str());
    else if (a == "--plugin") s.plugin = val();
    else if (a == "--preset") {                        // shorthand for --perf / --flow; later options still override it
      const std::string v = val();
      if (v == "performance") { s.perf = true; s.flowPercent = 25; }
      else if (v == "quality") { s.perf = false; s.flowPercent = 50; }
      else if (v == "balanced") { s.perf = false; s.flowPercent = 0; }
      else { std::fprintf(stderr, "--preset must be performance, balanced or quality\n"); return 2; }
      s.autoTune = v == "balanced";
    }
    else if (a == "--countdown") s.countdown = std::atoi(val().c_str());
    else if (a == "--profile") s.profiles = true;
    else if (a == "--no-osd") s.osd = false;
    else if (a == "--upscale") {
      const std::string v = val();
      if (v == "off") s.upscale = 0;
      else if (v == "nearest") s.upscale = 1;
      else if (v == "bilinear") s.upscale = 2;
      else if (v == "bicubic") s.upscale = 3;
      else if (v == "lanczos") s.upscale = 4;
      else if (v == "ai") s.upscale = 5;
      else { std::fprintf(stderr, "--upscale must be off, nearest, bilinear, bicubic, lanczos or ai\n"); return 2; }
    }
    else if (a == "--capture") {
      const std::string v = val();
      if (v != "monitor" && v != "window") { std::fprintf(stderr, "--capture must be monitor or window\n"); return 2; }
      s.captureWindow = v == "window";
    }
    else if (a == "--adapter") s.adapter = std::atoi(val().c_str());
    else if (a == "--output") s.output = std::atoi(val().c_str());
    else if (a == "--factor") s.factor = std::atoi(val().c_str());
    else if (a == "--size") s.size = std::atoi(val().c_str());
    else if (a == "--shaders") s.shaders = val();
    else if (a == "--help" || a == "-h" || a == "/?") { usage(); return 0; }
    else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); usage(); return 2; }
  }
  if (s.mult < 2) s.mult = 2;
  if (s.mult > 8) s.mult = 8;
  if (s.targetFps != 0 && (s.targetFps < 20 || s.targetFps > 1000)) { std::fprintf(stderr, "--target-fps must be between 20 and 1000\n"); return 2; }
  if (s.fpsLimit != 0 && (s.fpsLimit < 20 || s.fpsLimit > 1000)) { std::fprintf(stderr, "--fps-limit must be between 20 and 1000\n"); return 2; }
  if (s.flowPercent != 0 && (s.flowPercent < 10 || s.flowPercent > 100)) { std::fprintf(stderr, "--flow must be between 10 and 100\n"); return 2; }
  if (s.factor < 0 || s.factor > 8) { std::fprintf(stderr, "--factor must be between 1 and 8\n"); return 2; }
  if (s.motionBlur < 0 || s.motionBlur > 100) { std::fprintf(stderr, "--motion-blur must be between 0 and 100\n"); return 2; }
  if (s.sharpen < 0 || s.sharpen > 100) { std::fprintf(stderr, "--sharpen must be between 0 and 100\n"); return 2; }
  if (s.countdown < 0 || s.countdown > 60) s.countdown = 5;
  try {
    if (list) { ae::printAdapters(); return 0; }
    if (info) { std::fputs(ae::gpuReport(s.adapter, s.vram).c_str(), stdout); return 0; }
    if (selftest) return ae::runSelfTest(s, std::cout);
    if (s.mode != "window" && s.mode != "fullscreen" && s.mode != "overlay") { std::fprintf(stderr, "--mode must be window, fullscreen or overlay\n"); return 2; }
    std::atomic<bool> stop(false);
    return ae::runLive(s, stop, [](const std::string& m) { std::printf("%s\n", m.c_str()); std::fflush(stdout); });
  } catch (const std::exception& e) {
    ae::logf("fatal: %s", e.what());
    std::fprintf(stderr, "fatal error: %s\n", e.what());
  } catch (...) {
    ae::logf("fatal: unknown exception");
    std::fprintf(stderr, "fatal error\n");
  }
  return 1;
}
