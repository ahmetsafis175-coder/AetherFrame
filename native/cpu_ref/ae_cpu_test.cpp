// ae_cpu_test: runs the AETHERFRAME native engine on the CPU (same HLSL kernels, via the shim) for a pair of PPM files.
//   ae_cpu_test --unit
//   ae_cpu_test --f0 a.ppm --f1 b.ppm [--t 0.5] [--factor 2] --out mid.ppm [--flows prefix] [--no-cut] [--repeat N]
//   ae_cpu_test --upscale in.ppm --to WxH [--mode 0..4] [--sharpen 0..100] --out big.ppm
//       runs the app's real Upscaler on one picture. mode: 0 nearest, 1 bilinear, 2 bicubic (Catmull-Rom), 3 Lanczos, 4 AI (learned).
//       sharpen uses the same 0..100 scale as the app (Light 15, Medium 30, Strong 50, Very strong 80).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <iostream>
#include "../engine/engine.h"
#include "../engine/selftest.h"
#include "../engine/upscaler.h"
#include "cpu_backend.h"

static bool readPPM(const std::string& path, int& w, int& h, std::vector<unsigned char>& rgb) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  int maxv = 0;
  if (std::fscanf(f, "P6 %d %d %d", &w, &h, &maxv) != 3 || maxv != 255) { std::fclose(f); return false; }
  std::fgetc(f);
  rgb.resize((size_t)w * h * 3);
  size_t n = std::fread(rgb.data(), 1, rgb.size(), f);
  std::fclose(f);
  return n == rgb.size();
}
static void writePPM(const std::string& path, int w, int h, const std::vector<unsigned char>& rgba) {
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) throw std::runtime_error("cannot write " + path);
  std::fprintf(f, "P6\n%d %d\n255\n", w, h);
  std::vector<unsigned char> rgb((size_t)w * h * 3);
  for (size_t i = 0; i < (size_t)w * h; i++) { rgb[i * 3] = rgba[i * 4]; rgb[i * 3 + 1] = rgba[i * 4 + 1]; rgb[i * 3 + 2] = rgba[i * 4 + 2]; }
  std::fwrite(rgb.data(), 1, rgb.size(), f);
  std::fclose(f);
}
static void dumpFlow(ae::Backend& be, const ae::Img& im, const std::string& path) {
  std::vector<float> d((size_t)im.w * im.h * 4);
  be.download(im.id, d.data(), im.w * 16);
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) return;
  int hdr[3] = {im.w, im.h, 4};
  std::fwrite(hdr, sizeof(int), 3, f);
  std::fwrite(d.data(), sizeof(float), d.size(), f);
  std::fclose(f);
}

int main(int argc, char** argv) {
  std::string f0p, f1p, outp, flows, upIn;
  int toW = 0, toH = 0, upMode = 3, upSharp = 0;
  float t = 0.5f;
  int factor = 2, repeat = 1, size = 360;
  bool unit = false, noCut = false, selftest = false, noSharp = false;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto next = [&]() -> std::string { if (i + 1 >= argc) throw std::runtime_error("missing value after " + a); return argv[++i]; };
    if (a == "--unit") unit = true;
    else if (a == "--selftest") selftest = true;
    else if (a == "--f0") f0p = next();
    else if (a == "--f1") f1p = next();
    else if (a == "--out") outp = next();
    else if (a == "--t") t = (float)std::atof(next().c_str());
    else if (a == "--factor") factor = std::atoi(next().c_str());
    else if (a == "--flows") flows = next();
    else if (a == "--repeat") repeat = std::atoi(next().c_str());
    else if (a == "--size") size = std::atoi(next().c_str());   // --selftest only: 360, 720 or 1080
    else if (a == "--no-cut") noCut = true;
    else if (a == "--no-sharp-warp") noSharp = true;   // bilinear instead of bicubic sampling of the generated frame (for A/B tests)
    else if (a == "--upscale") upIn = next();
    else if (a == "--to") { if (std::sscanf(next().c_str(), "%dx%d", &toW, &toH) != 2) throw std::runtime_error("--to needs WxH"); }
    else if (a == "--mode") upMode = std::atoi(next().c_str());
    else if (a == "--sharpen") upSharp = std::atoi(next().c_str());
    else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
  }
  try {
    if (unit) {
      int fails = ae::cpuUnitTests();
      fails += ae::runPacingTest(std::cout);
      fails += ae::runLayoutProfileTest(std::cout);
      std::printf("unit tests: %s (%d failures)\n", fails ? "FAIL" : "ok", fails);
      return fails ? 1 : 0;
    }
    if (selftest) {
      ae::CpuBackend be;
      std::vector<ae::SelfTestCase> cases;
      if (size == 1080) { cases.push_back({1920, 1080, 4}); cases.push_back({1920, 1080, 3}); }
      else if (size == 720) cases.push_back({1280, 720, 3});
      else cases.push_back({640, 360, 2});
      int rc = ae::runSelfTest(be, cases, repeat, std::cout);
      rc |= ae::runUpscaleTest(be, std::cout);
      if (be.oobAccesses()) { std::printf("OOB accesses %lld\n", be.oobAccesses()); rc |= 3; }
      return rc;
    }
    if (!upIn.empty()) {
      int w = 0, h = 0;
      std::vector<unsigned char> rgb;
      if (!readPPM(upIn, w, h, rgb) || toW < 1 || toH < 1 || upMode < 0 || upMode > 4 || upSharp < 0 || upSharp > 100 || outp.empty()) {
        std::fprintf(stderr, "bad --upscale arguments (need a P6 ppm, --to WxH, --mode 0..4, --sharpen 0..100, --out file)\n");
        return 2;
      }
      ae::CpuBackend be;
      ae::UpscaleConfig uc;
      uc.srcW = w; uc.srcH = h; uc.dstW = toW; uc.dstH = toH; uc.mode = (ae::ScaleMode)upMode; uc.sharpen = (float)upSharp / 100.f;
      ae::Upscaler up(be, uc);
      if (uc.mode == ae::ScaleMode::AI) std::fprintf(stderr, "%s\n", up.aiNote().c_str());
      ae::Img im; im.w = w; im.h = h; im.id = be.newTex(w, h, ae::Fmt::RGBA8);
      std::vector<unsigned char> rgba((size_t)w * h * 4, 255);
      for (size_t i = 0; i < (size_t)w * h; i++) { rgba[i * 4] = rgb[i * 3]; rgba[i * 4 + 1] = rgb[i * 3 + 1]; rgba[i * 4 + 2] = rgb[i * 3 + 2]; }
      be.upload(im.id, rgba.data(), w * 4);
      const ae::Img& o = up.run(im, true);
      std::vector<unsigned char> out((size_t)o.w * o.h * 4);
      be.download(o.id, out.data(), o.w * 4);
      writePPM(outp, o.w, o.h, out);
      return be.oobAccesses() ? 3 : 0;
    }
    int w0, h0, w1, h1;
    std::vector<unsigned char> a, b;
    if (!readPPM(f0p, w0, h0, a) || !readPPM(f1p, w1, h1, b) || w0 != w1 || h0 != h1) { std::fprintf(stderr, "bad input\n"); return 2; }
    ae::CpuBackend be;
    ae::Config cfg;
    cfg.W = w0; cfg.H = h0; cfg.flowFactor = factor; cfg.detectCuts = !noCut; cfg.sharpWarp = !noSharp;
    ae::Engine eng(be, cfg);
    ae::Img i0 = eng.newInput(), i1 = eng.newInput();
    std::vector<unsigned char> bgra((size_t)w0 * h0 * 4);
    auto up = [&](const std::vector<unsigned char>& rgb, const ae::Img& im) {
      for (size_t i = 0; i < (size_t)w0 * h0; i++) { bgra[i * 4] = rgb[i * 3 + 2]; bgra[i * 4 + 1] = rgb[i * 3 + 1]; bgra[i * 4 + 2] = rgb[i * 3]; bgra[i * 4 + 3] = 255; }
      be.upload(im.id, bgra.data(), w0 * 4);
    };
    up(a, i0);
    up(b, i1);
    for (int r = 0; r < repeat; r++) {
      eng.resetStats();
      be.resetTimes();
      eng.analyze(i0, i1);
      eng.synthesize(i0, i1, t);
    }
    std::printf("size %dx%d  flow-res %dx%d  levels %d  dispatches/pair %d  OOB accesses %lld\n", w0, h0, w0 / factor, h0 / factor,
                eng.levelCount(), eng.stats().dispatches, be.oobAccesses());
    double total = 0;
    for (auto& kv : be.stageMs()) { std::printf("  stage %-9s %9.1f ms (CPU)\n", kv.first.c_str(), kv.second); total += kv.second; }
    std::printf("  total %.1f ms (CPU reference, single thread)\n", total);
    std::vector<unsigned char> out((size_t)w0 * h0 * 4);
    be.download(eng.output().id, out.data(), w0 * 4);
    if (!outp.empty()) writePPM(outp, w0, h0, out);
    if (!flows.empty()) {
      dumpFlow(be, eng.flow01(), flows + ".f01.bin");
      dumpFlow(be, eng.flow10(), flows + ".f10.bin");
      dumpFlow(be, eng.flowT(), flows + ".ft.bin");
    }
    return be.oobAccesses() ? 3 : 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
