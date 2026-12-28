#include "upscaler.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>


namespace ae {

static Params dimsOf(int w, int h) {
  Params p;
  p.dim[0] = w; p.dim[1] = h;
  return p;
}

namespace {
constexpr float kAiOvershoot = 0.25f;   // how far past the local min/max the learned residual may go (fraction of the local range)
constexpr float kAiMinRatio = 1.12f, kAiMaxRatio = 4.0f;
constexpr int kAiGroups = 4;            // 16 features, 4 per texel, side by side in one texture
constexpr int kMaxTexWidth = 16384;     // D3D11 limit
}

bool Upscaler::aiAvailable(const Backend& be) {
  return be.hasKernel(K::ai_sr0) && be.hasKernel(K::ai_sr1) && be.hasKernel(K::ai_sr2) && be.hasKernel(K::ai_sr3) && be.hasKernel(K::ai_srout) &&
         be.hasKernel(K::ai_compose);
}

Upscaler::Upscaler(Backend& be, const UpscaleConfig& cfg) : be_(be), cfg_(cfg) {
  if (cfg_.srcW < 16 || cfg_.srcH < 16 || cfg_.dstW < 16 || cfg_.dstH < 16) throw std::runtime_error("AETHERFRAME: upscaler sizes too small");
  cfg_.sharpen = std::min(1.5f, std::max(0.f, cfg_.sharpen));
  cfg_.overshoot = std::min(0.5f, std::max(0.f, cfg_.overshoot));
  // shrinking is not what this stage is for: use plain bilinear instead of a 4x4 kernel that would alias
  if (cfg_.dstW < cfg_.srcW || cfg_.dstH < cfg_.srcH) cfg_.mode = ScaleMode::Bilinear;
  if (cfg_.mode == ScaleMode::AI) {
    const float ratio = std::sqrt((float)cfg_.dstW / (float)cfg_.srcW * (float)cfg_.dstH / (float)cfg_.srcH);
    char note[200];
    if (!aiAvailable(be_)) {
      std::snprintf(note, sizeof note, "AI upscale unavailable on this GPU/driver (its shaders did not compile): using Lanczos");
    } else if (ratio < kAiMinRatio || ratio > kAiMaxRatio) {
      std::snprintf(note, sizeof note, "AI upscale needs a scale factor between %.2f and %.1f (this one is %.2f): using Lanczos", kAiMinRatio, kAiMaxRatio, ratio);
    } else if (cfg_.srcW * kAiGroups > kMaxTexWidth) {
      std::snprintf(note, sizeof note, "AI upscale: the input is too wide (%d px): using Lanczos", cfg_.srcW);
    } else {
      ai_ = true;
      std::snprintf(note, sizeof note, "AI upscale: neural network, %dx%d -> %dx%d (x%.2f)", cfg_.srcW, cfg_.srcH, cfg_.dstW, cfg_.dstH, ratio);
    }
    aiNote_ = note;
    if (!ai_) cfg_.mode = ScaleMode::Lanczos;
  }
  out_.w = cfg_.dstW; out_.h = cfg_.dstH;
  out_.id = be_.newTex(cfg_.dstW, cfg_.dstH, Fmt::RGBA8);
  if (ai_) {
    mid_.w = cfg_.dstW; mid_.h = cfg_.dstH;
    mid_.id = be_.newTex(cfg_.dstW, cfg_.dstH, Fmt::RGBA8);
    fa_.w = fb_.w = cfg_.srcW * kAiGroups; fa_.h = fb_.h = cfg_.srcH;
    fa_.id = be_.newTex(fa_.w, fa_.h, Fmt::F32x4);
    fb_.id = be_.newTex(fb_.w, fb_.h, Fmt::F32x4);
    hr_.w = cfg_.srcW; hr_.h = cfg_.srcH;
    hr_.id = be_.newTex(hr_.w, hr_.h, Fmt::F32x4);
  } else if (scales() && sharpens()) {
    mid_.w = cfg_.dstW; mid_.h = cfg_.dstH;
    mid_.id = be_.newTex(cfg_.dstW, cfg_.dstH, Fmt::RGBA8);
  }
}

const Img& Upscaler::run(const Img& src, bool srcIsRgba8) {
  if (src.w != cfg_.srcW || src.h != cfg_.srcH) throw std::runtime_error("AETHERFRAME: upscaler input has the wrong size");
  if (!active()) {
    if (srcIsRgba8) return src;
    Bind b;
    b.t[0] = src.id; b.u[0] = out_.id;
    be_.dispatch(K::blit, b, dimsOf(out_.w, out_.h));
    return out_;
  }
  be_.beginStage("upscale");
  if (ai_) {
    // 1) the network on the small picture (4 layers + the output layer)  2) Lanczos upscale (colour)  3) put the two together
    Params ps = dimsOf(cfg_.srcW, cfg_.srcH);
    { Bind b; b.t[0] = src.id; b.u[0] = fa_.id; be_.dispatch(K::ai_sr0, b, ps); }
    { Bind b; b.t[0] = fa_.id; b.u[0] = fb_.id; be_.dispatch(K::ai_sr1, b, ps); }
    { Bind b; b.t[0] = fb_.id; b.u[0] = fa_.id; be_.dispatch(K::ai_sr2, b, ps); }
    { Bind b; b.t[0] = fa_.id; b.u[0] = fb_.id; be_.dispatch(K::ai_sr3, b, ps); }
    { Bind b; b.t[0] = fb_.id; b.t[1] = src.id; b.u[0] = hr_.id; be_.dispatch(K::ai_srout, b, ps); }
    Params pd = dimsOf(cfg_.dstW, cfg_.dstH);
    pd.dim2[0] = cfg_.srcW; pd.dim2[1] = cfg_.srcH;
    {
      Bind b; b.t[0] = src.id; b.u[0] = mid_.id;
      Params p = pd; p.i[0] = (int)ScaleMode::Lanczos;
      be_.dispatch(K::scale, b, p);
    }
    {
      Bind b; b.t[0] = hr_.id; b.t[1] = mid_.id; b.t[2] = src.id; b.u[0] = out_.id;
      Params p = pd; p.f[0] = 1.f + 0.6f * cfg_.sharpen; p.f[1] = kAiOvershoot;
      be_.dispatch(K::ai_compose, b, p);
    }
    be_.endStage();
    return out_;
  }
  if (scales()) {
    Bind b;
    b.t[0] = src.id;
    b.u[0] = sharpens() ? mid_.id : out_.id;
    Params p = dimsOf(cfg_.dstW, cfg_.dstH);
    p.dim2[0] = cfg_.srcW; p.dim2[1] = cfg_.srcH;
    p.i[0] = (int)cfg_.mode;
    be_.dispatch(K::scale, b, p);
  }
  if (sharpens()) {
    Bind b;
    b.t[0] = scales() ? mid_.id : src.id;
    b.u[0] = out_.id;
    Params p = dimsOf(cfg_.dstW, cfg_.dstH);
    p.f[0] = cfg_.sharpen;
    p.f[1] = cfg_.overshoot;
    be_.dispatch(K::sharpen, b, p);
  }
  be_.endStage();
  return out_;
}

}  // namespace ae
