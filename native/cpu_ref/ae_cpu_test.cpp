// ae_cpu_test: runs the AETHERFRAME native engine on the CPU (same HLSL kernels, via the shim) for a pair of PPM files.
//   ae_cpu_test --unit
//   ae_cpu_test --f0 a.ppm --f1 b.ppm [--prev before_a.ppm] [--t 0.5] [--factor 2] --out mid.ppm [--flows prefix] [--no-cut] [--repeat N]
//   ae_cpu_test --upscale in.ppm --to WxH [--mode 0..4] [--sharpen 0..100] --out big.ppm
//       runs the app's real Upscaler on one picture. mode: 0 nearest, 1 bilinear, 2 bicubic (Catmull-Rom), 3 Lanczos, 4 AI (neural).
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
  std::string f0p, f1p, outp, flows, upIn, prevp;
  int toW = 0, toH = 0, upMode = 3, upSharp = 0;
  float t = 0.5f;
  int factor = 2, repeat = 1, size = 360;
  bool unit = false, noCut = false, selftest = false, noSharp = false;
  std::vector<std::string> sets;
  int multi = 0;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto next = [&]() -> std::string { if (i + 1 >= argc) throw std::runtime_error("missing value after " + a); return argv[++i]; };
    if (a == "--unit") unit = true;
    else if (a == "--selftest") selftest = true;
    else if (a == "--f0") f0p = next();
    else if (a == "--f1") f1p = next();
    else if (a == "--prev") prevp = next();          // the source frame BEFORE --f0: the previous pair (prev, f0) feeds the static (HUD) history, as in the live loop
    else if (a == "--out") outp = next();
    else if (a == "--t") t = (float)std::atof(next().c_str());
    else if (a == "--factor") factor = std::atoi(next().c_str());
    else if (a == "--flows") flows = next();
    else if (a == "--repeat") repeat = std::atoi(next().c_str());
    else if (a == "--size") size = std::atoi(next().c_str());   // --selftest only: 360, 720 or 1080
    else if (a == "--no-cut") noCut = true;
    else if (a == "--multi") multi = std::atoi(next().c_str());   // --f0/--f1 --multi N: one analysis + the N-1 generated frames of an xN schedule, cost of each step
    else if (a == "--set") sets.push_back(next());      // --set key=value : any numeric Config field (tuning experiments)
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
      fails += ae::runBudgetTest(std::cout);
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
      rc |= ae::runBlurTest(be, std::cout) ? 1 : 0;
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
    for (const std::string& kv : sets) {
      size_t eq = kv.find('=');
      if (eq == std::string::npos) throw std::runtime_error("--set needs key=value");
      std::string k = kv.substr(0, eq);
      double v = std::atof(kv.c_str() + eq + 1);
      if (k == "maxLevels") cfg.maxLevels = (int)v;
      else if (k == "minCoarse") cfg.minCoarse = (int)v;
      else if (k == "itersFine") cfg.itersFine = (int)v;
      else if (k == "itersCoarse") cfg.itersCoarse = (int)v;
      else if (k == "lkMaxStep") cfg.lkMaxStep = (float)v;
      else if (k == "lkReg") cfg.lkReg = (float)v;
      else if (k == "lkConfK") cfg.lkConfK = (float)v;
      else if (k == "splatAlpha") cfg.splatAlpha = (float)v;
      else if (k == "splatGamma") cfg.splatGamma = (float)v;
      else if (k == "occlSigma") cfg.occlSigma = (float)v;
      else if (k == "reuseProjection") cfg.reuseProjection = v != 0;
      else if (k == "refTime") cfg.refTime = (float)v;
      else if (k == "staticDilate") cfg.staticDilate = (int)v;
      else if (k == "staticCluster") cfg.staticCluster = (float)v;
      else if (k == "staticRimMax") cfg.staticRimMax = (float)v;
      else if (k == "staticReject") cfg.staticReject = (float)v;
      else if (k == "staticEdge") cfg.staticEdge = (float)v;
      else if (k == "staticRidge") cfg.staticRidge = (float)v;
      else if (k == "motionBlur") cfg.motionBlur = (float)v;          // also writes the blurred generated frame instead of the sharp one
      else if (k == "lkWindow") cfg.lkWindow = (int)v;
      else if (k == "candMask") cfg.candMask = (int)v;
      else if (k == "candD1") cfg.candD1 = (int)v;
      else if (k == "candD2") cfg.candD2 = (int)v;
      else if (k == "candLambda") cfg.candLambda = (float)v;
      else if (k == "edgeMargin") cfg.edgeMargin = (float)v;
      else if (k == "staticThr") cfg.staticThr = (float)v;
      else if (k == "hudProtect") cfg.hudProtect = v != 0;
      else if (k == "ppLevels") cfg.ppLevels = (int)v;
      else throw std::runtime_error("unknown --set key " + k);
    }
    ae::Engine eng(be, cfg);
    ae::Img i0 = eng.newInput(), i1 = eng.newInput();
    std::vector<unsigned char> bgra((size_t)w0 * h0 * 4);
    auto up = [&](const std::vector<unsigned char>& rgb, const ae::Img& im) {
      for (size_t i = 0; i < (size_t)w0 * h0; i++) { bgra[i * 4] = rgb[i * 3 + 2]; bgra[i * 4 + 1] = rgb[i * 3 + 1]; bgra[i * 4 + 2] = rgb[i * 3]; bgra[i * 4 + 3] = 255; }
      be.upload(im.id, bgra.data(), w0 * 4);
    };
    up(a, i0);
    up(b, i1);
    if (!prevp.empty()) {
      int wp, hp;
      std::vector<unsigned char> pv;
      if (!readPPM(prevp, wp, hp, pv) || wp != w0 || hp != h0) { std::fprintf(stderr, "bad --prev\n"); return 2; }
      ae::Img ip = eng.newInput();
      up(pv, ip);
      eng.primeStatic(ip, i0);
    }
    if (multi >= 2) {
      // cost of one source pair at xN: analysis once, then every generated frame. Dispatches and texel traffic are exact and hardware
      // independent; milliseconds are single-thread CPU time of the same kernels (only the ratios mean something).
      auto snap = [&](double& ms, double& mb, int& disp) {
        ms = 0; mb = 0;
        for (auto& kv : be.stageMs()) ms += kv.second;
        for (auto& kv : be.stageReadMB()) mb += kv.second;
        for (auto& kv : be.stageWriteMB()) mb += kv.second;
        disp = eng.stats().dispatches;
      };
      eng.resetStats(); be.resetTimes();
      eng.analyze(i0, i1);
      double aMs, aMb; int aD;
      snap(aMs, aMb, aD);
      std::printf("multi x%d  size %dx%d  flow-res %dx%d\n", multi, w0, h0, w0 / factor, h0 / factor);
      std::printf("  analysis (once per source pair)   %4d dispatches  %8.1f MB  %8.1f ms\n", aD, aMb, aMs);
      double sumMb = aMb, sumMs = aMs; int sumD = aD;
      for (int j = 1; j < multi; j++) {
        eng.resetStats(); be.resetTimes();
        eng.synthesize(i0, i1, (float)j / (float)multi);
        double ms, mb; int d;
        snap(ms, mb, d);
        std::printf("  generated frame %d/%d (t=%.3f)      %4d dispatches  %8.1f MB  %8.1f ms\n", j, multi, (double)j / multi, d, mb, ms);
        sumMb += mb; sumMs += ms; sumD += d;
      }
      std::printf("  per source pair, total            %4d dispatches  %8.1f MB  %8.1f ms\n", sumD, sumMb, sumMs);
      return be.oobAccesses() ? 3 : 0;
    }
    for (int r = 0; r < repeat; r++) {
      eng.resetStats();
      be.resetTimes();
      eng.analyze(i0, i1);
      eng.synthesize(i0, i1, t);
    }
    std::printf("size %dx%d  flow-res %dx%d  levels %d  dispatches/pair %d  OOB accesses %lld\n", w0, h0, w0 / factor, h0 / factor,
                eng.levelCount(), eng.stats().dispatches, be.oobAccesses());
    double total = 0;
    double totRd = 0, totWr = 0, totBuf = 0;
    for (auto& kv : be.stageMs()) {
      const double rd = be.stageReadMB().count(kv.first) ? be.stageReadMB().at(kv.first) : 0.0;
      const double wr = be.stageWriteMB().count(kv.first) ? be.stageWriteMB().at(kv.first) : 0.0;
      const double bo = be.stageBufMops().count(kv.first) ? be.stageBufMops().at(kv.first) : 0.0;
      std::printf("  stage %-9s %9.1f ms (CPU)   %8.1f MB read  %7.1f MB written  %6.2f M buffer ops\n", kv.first.c_str(), kv.second, rd, wr, bo);
      total += kv.second; totRd += rd; totWr += wr; totBuf += bo;
    }
    std::printf("  total %.1f ms (CPU reference, single thread)   traffic %.1f MB read, %.1f MB written, %.2f M buffer ops\n", total, totRd, totWr, totBuf);
    std::vector<unsigned char> out((size_t)w0 * h0 * 4);
    be.download((cfg.motionBlur > 0.f ? eng.blurGenerated(2.f) : eng.output()).id, out.data(), w0 * 4);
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
