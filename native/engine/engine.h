// engine.h -- AETHERFRAME native engine: sequences the compute kernels (shaders/aether_kernels.hlsl) through a Backend.
//
// Per source-frame pair (f0, f1):          analyze():    luma pyramids -> bidirectional flow (coarse-to-fine LK)
//                                                         -> static (HUD) mask -> scene-cut flag
// Per generated frame at time t in (0,1):  synthesize(): flow projection (softmax splat) -> push-pull hole fill
//                                                         -> occlusion cues -> warp + blend into output()
// Several in-between frames (x3, x4 ...) reuse one analyze().
#pragma once
#include <string>
#include <vector>
#include "backend.h"

namespace ae {

struct Config {
  int W = 0, H = 0;             // size of the captured / presented frame
  int flowFactor = 4;           // flow resolution = (W / flowFactor) x (H / flowFactor); 4 -> 480x270 for 1080p
  int maxLevels = 5, minCoarse = 20;
  int itersFine = 2, itersCoarse = 4;                       // iterations per level = itersFine + min(level, itersCoarse - itersFine)
  float lkReg = 1e-3f, lkConfK = 4e-3f, lkMaxStep = 2.5f;   // same constants as the Python reference
  float splatAlpha = 10.f, splatGamma = 0.02f;
  float occlSigma = 3.f;
  float staticThr = 3.f;                                    // 0..255 units: pixels that changed less than this are "HUD"
  float cutThr = 0.18f;                                     // mean abs luminance change that counts as a scene cut
  float validThr = 1e-4f * 0.049787068f;                    // splat-denominator threshold (= 1e-4 * exp(-3))
  int ppLevels = 6;                                         // push-pull pyramid depth
  bool detectCuts = true;
  bool sharpWarp = true;                                    // generated frames sample the real frames with a clamped bicubic instead of bilinear (sharper; ~+0.4..0.9 dB, clarity 63 -> 78 %, synthetic scenes)
};

// Performance mode: fewer Lucas-Kanade iterations (1 per level, at most 2 on the coarse levels instead of 2 / 4).
// Measured on the CPU reference at 720p: about 40 % fewer GPU dispatches for about 0.5 dB less on average (mostly at very
// fast motion). Returns the config unchanged when off.
inline Config withPerformanceMode(Config c, bool on) {
  if (on) { c.itersFine = 1; c.itersCoarse = 2; }
  return c;
}

// ---- Flow Scale / Performance mode ------------------------------------------------------------------------------
// "Flow Scale" is the resolution (in % of the captured frame) at which motion is estimated: 100 % = full resolution,
// 50 % = half, 25 % = quarter ... Lower is faster and a bit less exact on fine detail. It maps to Config::flowFactor.
// The nearest whole divisor is used (100->1, 50->2, 33->3, 25->4, 20->5, 17->6, ... clamped to 1..8) and the factor is
// raised automatically if the flow field would otherwise drop below the engine's 32 px minimum.
inline int flowFactorFromPercent(int percent) {
  if (percent < 1) percent = 1;
  if (percent > 100) percent = 100;
  int f = (int)(100.0 / (double)percent + 0.5);
  return f < 1 ? 1 : (f > 8 ? 8 : f);
}
inline int percentFromFlowFactor(int factor) { return factor < 1 ? 100 : (int)(100.0 / (double)factor + 0.5); }
// "Auto" picks a flow field of roughly 480 px width (what the 1080p / factor 4 default gives), never below 32 px.
inline int autoFlowFactor(int W, int H) {
  int f = (int)((double)W / 480.0 + 0.5);
  if (f < 1) f = 1;
  if (f > 8) f = 8;
  while (f > 1 && (W / f < 32 || H / f < 32)) f--;
  return f;
}

struct Img { Tex id = kNone; int w = 0, h = 0; };

struct Stats {
  int dispatches = 0;                       // kernel launches since resetStats()
  int perKernel[(int)K::COUNT] = {};
};

class Engine {
 public:
  Engine(Backend& be, const Config& cfg);
  const Config& config() const { return cfg_; }
  void setSharpWarp(bool on) { cfg_.sharpWarp = on; }   // takes effect at the next synthesize() (nothing is rebuilt)

  Img newInput();                           // BGRA8 W x H texture the host fills (upload / copy from the capture)
  const Img& output() const { return out_; }          // RGBA8 W x H texture with the generated frame
  const Img& flow01() const { return f01_; }          // F32x4 flow-resolution flow fields (xy used), valid after analyze()
  const Img& flow10() const { return f10_; }
  const Img& flowT() const { return ft_; }            // projected flows (t->0, t->1) of the last synthesize()
  Img flowSize() const { return Img{kNone, fw_, fh_}; }

  const Img& blit(const Img& frame);                  // real (captured) frame -> RGBA8 texture for the presenter
  void analyze(const Img& f0, const Img& f1);
  void synthesize(const Img& f0, const Img& f1, float t);

  const Stats& stats() const { return stats_; }
  void resetStats() { stats_ = Stats(); }
  int levelCount() const { return (int)lv_.size(); }

 private:
  struct Scratch { Img warp, prodA, prodB, tmpA, tmpB, blA, blB, solve, smooth, smTmp, smBl, mix; };
  struct Level { int w = 0, h = 0; Img g[2]; Img flow[2][2]; Scratch s; };

  Img tex(int w, int h, Fmt f = Fmt::F32x4);
  void go(K k, const Bind& b, const Params& p);
  void clear(Buf b, int nInts);                          // zero an int buffer with the clear_buf kernel
  void blur(const Img& src, const Img& tmp, const Img& dst, int table);
  void lkStep(Level& L, const Img& A, const Img& B, const Img& flowIn, const Img& flowOut);

  Backend& be_;
  Config cfg_;
  int fw_ = 0, fh_ = 0;
  std::vector<Level> lv_;
  Img f01_, f10_;
  Img staticMask_, staticTmp_;
  Buf cutBuf_ = kNone;
  Img thumb_[2];
  int thumbFactor_ = 1;
  // synthesis scratch
  Img wt_, ftm_, valid_, ft_, cues_;
  std::vector<Img> ppN_, ppD_, ppE_;
  Buf num_ = kNone, den_ = kNone;
  Img out_, blit_;
  Stats stats_;
};

}  // namespace ae
