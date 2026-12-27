// gpu_budget.h -- how much graphics memory AETHERFRAME may use, and what to give up when a configuration does not fit.
// Platform independent (unit-tested on the CPU); the Windows host supplies the card's numbers.
//
// Budget = min(percent of dedicated memory, cap, dedicated - reserve), further limited by what Windows says is still free
// for this process (IDXGIAdapter3::QueryVideoMemoryInfo) when that is known.
//
// The memory a configuration needs is NOT a hand-written formula: the real Engine and Upscaler are built on a backend that
// only counts bytes, so the estimate follows the engine automatically when textures are added or removed.
#pragma once
#include <algorithm>
#include <cstdio>
#include <memory>
#include <string>

#include "backend.h"
#include "engine.h"
#include "upscaler.h"

namespace ae {

struct BudgetPolicy {
  int percent = 55;            // of the card's dedicated memory
  int capMB = 3072;            // never more than this
  int reserveMB = 512;         // always left free for the game and Windows
  int fallbackMB = 1024;       // when the card reports no usable dedicated memory (integrated graphics)
};

inline BudgetPolicy sanitizeBudgetPolicy(BudgetPolicy p) {
  p.percent = std::min(90, std::max(10, p.percent));
  p.capMB = std::min(65536, std::max(128, p.capMB));
  p.reserveMB = std::min(8192, std::max(0, p.reserveMB));
  p.fallbackMB = std::min(65536, std::max(128, p.fallbackMB));
  return p;
}

struct MemoryInfo {
  unsigned long long dedicatedMB = 0;
  bool osKnown = false;                    // QueryVideoMemoryInfo answered
  unsigned long long osBudgetMB = 0;       // what Windows grants this process
  unsigned long long osUsageMB = 0;        // what this process already uses
};

struct Budget {
  unsigned long long mb = 0;
  std::string why;
};

inline Budget computeBudget(const MemoryInfo& m, const BudgetPolicy& policy) {
  const BudgetPolicy p = sanitizeBudgetPolicy(policy);
  Budget b;
  char t[200];
  if (m.dedicatedMB >= 512) {
    b.mb = std::min<unsigned long long>(m.dedicatedMB * (unsigned)p.percent / 100u, (unsigned)p.capMB);
    b.mb = std::min<unsigned long long>(b.mb, m.dedicatedMB > (unsigned)p.reserveMB ? m.dedicatedMB - (unsigned)p.reserveMB : 0);
    std::snprintf(t, sizeof t, "%d%% of %llu MB, cap %d MB, %d MB kept free", p.percent, m.dedicatedMB, p.capMB, p.reserveMB);
  } else {
    b.mb = (unsigned)std::min(p.fallbackMB, p.capMB);
    std::snprintf(t, sizeof t, "default budget: the card reports only %llu MB of dedicated memory", m.dedicatedMB);
  }
  b.why = t;
  if (m.osKnown) {
    const unsigned long long taken = m.osUsageMB + (unsigned)p.reserveMB;
    const unsigned long long free_ = m.osBudgetMB > taken ? m.osBudgetMB - taken : 0;
    if (free_ < b.mb) {
      b.mb = free_;
      std::snprintf(t, sizeof t, "Windows reports only %llu MB still available (after keeping %d MB free)", free_, p.reserveMB);
      b.why = t;
    }
  }
  return b;
}

// ---- estimate -----------------------------------------------------------------------------------------------------------------
class CountingBackend : public Backend {
 public:
  Tex newTex(int w, int h, Fmt f) override {
    bytes += (unsigned long long)w * (unsigned long long)h * (f == Fmt::F32x4 ? 16u : 4u);
    return n_++;
  }
  Buf newBuf(int nInts) override { bytes += (unsigned long long)nInts * 4u; return n_++; }
  void dispatch(K, const Bind&, const Params&) override {}
  void upload(Tex, const void*, int) override {}
  void download(Tex, void*, int) override {}
  unsigned long long bytes = 0;

 private:
  int n_ = 0;
};

struct PipelineShape {
  Config engine;                                   // W, H, flowFactor ...
  int dstW = 0, dstH = 0;                          // size that is presented
  ScaleMode mode = ScaleMode::Lanczos;
  float sharpen = 0.f;
};

// bytes of the engine, its two input frames and the output stage (the swap chain is not included, see swapChainBytes)
inline unsigned long long estimatePipelineBytes(const PipelineShape& s) {
  CountingBackend be;
  Engine eng(be, s.engine);
  eng.newInput();
  eng.newInput();
  UpscaleConfig uc;
  uc.srcW = s.engine.W; uc.srcH = s.engine.H; uc.dstW = s.dstW; uc.dstH = s.dstH;
  uc.mode = s.mode; uc.sharpen = s.sharpen;
  Upscaler up(be, uc);
  return be.bytes;
}
inline unsigned long long swapChainBytes(int w, int h) { return (unsigned long long)w * (unsigned long long)h * 4u * 3u; }

struct FitResult {
  bool fits = false;
  PipelineShape shape;              // what to build (possibly reduced)
  unsigned long long needMB = 0;    // memory of `shape`, swap chain included
  std::string changes;              // empty when nothing had to be given up
};

inline bool flowFactorAllowed(const Config& c, int f) { return f >= 1 && f <= 8 && c.W / f >= 32 && c.H / f >= 32; }

// Gives up, in this order, until the pipeline fits: AI upscaling (-> Lanczos), Flow Scale, sharpening.
inline FitResult fitToBudget(PipelineShape s, unsigned long long budgetMB) {
  // a Flow Scale that is too coarse for a small window is corrected, not reported as a failure
  while (s.engine.flowFactor > 1 && !flowFactorAllowed(s.engine, s.engine.flowFactor)) s.engine.flowFactor--;
  auto need = [&]() {
    const unsigned long long b = estimatePipelineBytes(s) + swapChainBytes(s.dstW, s.dstH);
    return (b + (1ull << 20) - 1) >> 20;
  };
  FitResult r;
  r.needMB = need();
  auto note = [&](const std::string& c) { r.changes += r.changes.empty() ? c : ", " + c; r.needMB = need(); };
  if (r.needMB > budgetMB && s.mode == ScaleMode::AI) { s.mode = ScaleMode::Lanczos; note("AI upscaling replaced by Lanczos"); }
  if (r.needMB > budgetMB) {
    const int before = s.engine.flowFactor;
    while (r.needMB > budgetMB && flowFactorAllowed(s.engine, s.engine.flowFactor + 1)) { s.engine.flowFactor++; r.needMB = need(); }
    if (s.engine.flowFactor != before) note("Flow Scale lowered to " + std::to_string(percentFromFlowFactor(s.engine.flowFactor)) + "%");
  }
  if (r.needMB > budgetMB && s.engine.motionBlur > 0.f) { s.engine.motionBlur = 0.f; note("motion blur switched off"); }
  if (r.needMB > budgetMB && s.sharpen > 0.f) { s.sharpen = 0.f; note("sharpening switched off"); }
  r.fits = r.needMB <= budgetMB;
  r.shape = s;
  return r;
}

}  // namespace ae
