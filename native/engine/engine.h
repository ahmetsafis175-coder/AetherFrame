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
  int maxLevels = 7, minCoarse = 16;                       // pyramid depth: levels until the coarsest side is about minCoarse px (480x270 flow -> 5 levels, 960x540 -> 6)
  int itersFine = 1, itersCoarse = 3;                       // iterations per level = itersFine + min(level, itersCoarse - itersFine)
  float lkReg = 1e-3f, lkConfK = 4e-3f, lkMaxStep = 2.5f;   // same constants as the Python reference
  float splatAlpha = 10.f, splatGamma = 0.02f;
  float occlSigma = 3.f;
  int lkWindow = 0;                                         // Lucas-Kanade window: 0 Gaussian sigma 2 (17 taps), 2 sigma 1.5 (11 taps)
  int candMask = 0x7F;                                         // multi-hypothesis flow selection (flow_cand): bit L = before the first LK step of pyramid level L, bit 8+L = between the LK steps of level L, bit 16 = after the last step of the finest level
  int candD1 = 4, candD2 = 12;                               // neighbour distances (px of that pyramid level) of the two candidate rings (candD2 = 0: one ring)
  float candLambda = 0.004f;                                // cost per px of deviation from the pixel's own flow
  bool reuseProjection = true;                              // the flow projection (splat, push-pull, occlusion cues) is built once per source pair, at refTime, and the generated frames at other times are derived from it
  float refTime = 0.5f;                                     // ... where it is built (the middle of the pair keeps every derived frame close to it)
  float edgeMargin = 3.f;                                   // flow px: a match / sample closer than this to the frame edge counts less (0 outside); 0 = off
  float staticThr = 0.f;                                    // 0..255 units: pixels that changed by at most this are "HUD" (0 = exactly identical; a larger value also catches dithered / noisy HUDs but starts to freeze moving content)
  int staticDilate = 5;                                     // px: the static (HUD) mask grows by this much around pixel-identical ones, so soft glyph / icon edges stay part of the HUD (0 = off)
  float staticCluster = 2.f;                                // ... when at least this many pixels of the (2*dilate+1)^2 window are persistently static (identical in this source pair AND the previous one; thin HUD text has only a few, a coincidence in moving content never lasts two pairs)
  float staticRimMax = 60.f;                                // ... but only over pixels that changed by at most this (0..255 units)
  float staticEdge = 40.f;                                  // persistent static pixels count only if they differ this much (0..255) from a neighbour (glyph / icon edges); 0 = every static pixel counts
  float staticRidge = 50.f;                                 // thin half-transparent lines (crosshairs): contrast (0..255 luma) against both sides that marks a stable line as HUD; 0 = off
  float motionBlur = 0.f;                                   // optional motion blur: shutter as a fraction of one shown frame, 0..1 (0 = off, nothing is allocated)
  float staticReject = 1.f;                                 // 1 = a generated pixel never samples a real-frame pixel that lies inside the HUD mask (it takes the other frame instead): no ghost copies of thin HUD text pushed around by the background motion; 0 = off
  float cutThr = 0.18f;                                     // mean abs luminance change that counts as a scene cut
  float validThr = 1e-4f * 0.049787068f;                    // splat-denominator threshold (= 1e-4 * exp(-3))
  int ppLevels = 6;                                         // push-pull pyramid depth
  bool hudProtect = true;                                   // false = no HUD detection at all: every pixel is interpolated
  bool detectCuts = true;
  bool sharpWarp = true;                                    // generated frames sample the real frames with a clamped bicubic instead of bilinear (sharper; ~+0.4..0.9 dB, clarity 63 -> 78 %, synthetic scenes)
};

// Performance mode: one Lucas-Kanade iteration less on the coarser levels (itersCoarse 3 -> 2). Measured with the CPU reference on the
// synthetic motion benchmark (tools/bench_motion.py): about 20 % fewer GPU dispatches (328 -> 262 per source pair), about 0.1 dB less
// on average. Returns the config unchanged when off.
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
  void setReuseProjection(bool on) { cfg_.reuseProjection = on; refValid_ = false; }   // for A/B tests; takes effect at the next synthesize()
  void setSharpWarp(bool on) { cfg_.sharpWarp = on; }   // takes effect at the next synthesize() (nothing is rebuilt)

  Img newInput();                           // BGRA8 W x H texture the host fills (upload / copy from the capture)
  const Img& output() const { return out_; }          // RGBA8 W x H texture with the generated frame
  const Img& flow01() const { return f01_; }          // F32x4 flow-resolution flow fields (xy used), valid after analyze()
  const Img& flow10() const { return f10_; }
  const Img& flowT() const { return curFt_ ? *curFt_ : ft_; }   // projected flows (t->0, t->1) used by the last synthesize()
  Img flowSize() const { return Img{kNone, fw_, fh_}; }

  const Img& blit(const Img& frame);                  // real (captured) frame -> RGBA8 texture for the presenter
  void analyze(const Img& f0, const Img& f1);
  void primeStatic(const Img& f0, const Img& f1);     // only the static (HUD) history step of analyze(): tells the engine that (f0, f1) was the previous source pair (tests / tools)
  void resetStaticHistory() { histValid_ = false; }   // the next pair has no predecessor (capture gap, display change)
  void synthesize(const Img& f0, const Img& f1, float t);
  // Motion blur (only when Config::motionBlur > 0; call after analyze()). shownPerSource = shown frames per captured frame (2 for x2).
  const Img& blurGenerated(float shownPerSource);                             // blurs output() of the last synthesize()
  const Img& blurReal(const Img& frame, bool newer, float shownPerSource);    // blurs a captured frame of the analysed pair (newer = f1)
  void buildProjection(float t);                      // splat + push-pull + occlusion cues for time t into ft_ / cues_ (part of synthesize())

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
  Img staticMask_, staticTmp_, staticAux_;
  Img staticHist_[2];                                // RGBA8 W x H: which pixels were identical in the previous source pair (ping-pong)
  int histCur_ = 0;
  bool histValid_ = false;
  void staticDiff(const Img& f0, const Img& f1);
  Buf cutBuf_ = kNone;
  Img thumb_[2];
  int thumbFactor_ = 1;
  // synthesis scratch
  Img wt_, ftm_, valid_, ft_, cues_, ftT_, cuesT_;
  bool refValid_ = false; float tRef_ = 0.5f;     // ft_ / cues_ hold the projection of tRef_ for the current source pair
  const Img* curFt_ = nullptr;
  const Img* curCues_ = nullptr;
  std::vector<Img> ppN_, ppD_, ppE_;
  Buf num_ = kNone, den_ = kNone;
  Img out_, blit_, mb_;
  const Img& blurWith(const Img& pic, const Img& flow, int projected, float shownPerSource);
  Stats stats_;
};

}  // namespace ae
