#include "upscaler.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "ai_weights.h"

namespace ae {

static Params dimsOf(int w, int h) {
  Params p;
  p.dim[0] = w; p.dim[1] = h;
  return p;
}

namespace {
constexpr float kAiOvershoot = 0.25f;   // how far past the local min/max the learned residual may go (fraction of the local range)
constexpr float kAiMinRatio = 1.12f, kAiMaxRatio = 4.0f;
}

bool Upscaler::aiAvailable(const Backend& be) {
  return be.hasKernel(K::ai_prep) && be.hasKernel(K::ai_blur_h) && be.hasKernel(K::ai_blur_v) && be.hasKernel(K::ai_apply);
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
    } else {
      int best = 0;
      for (int m = 1; m < aiw::kModels; m++)
        if (std::fabs(std::log(ratio / aiw::kRatios[m])) < std::fabs(std::log(ratio / aiw::kRatios[best]))) best = m;
      aiModel_ = best; ai_ = true;
      std::snprintf(note, sizeof note, "AI upscale: learned filters trained for x%.2f (this picture is x%.2f)", aiw::kRatios[best], ratio);
    }
    aiNote_ = note;
    if (!ai_) cfg_.mode = ScaleMode::Lanczos;
  }
  out_.w = cfg_.dstW; out_.h = cfg_.dstH;
  out_.id = be_.newTex(cfg_.dstW, cfg_.dstH, Fmt::RGBA8);
  if (ai_) {
    mid_.w = cfg_.dstW; mid_.h = cfg_.dstH;
    mid_.id = be_.newTex(cfg_.dstW, cfg_.dstH, Fmt::RGBA8);
    ta_.w = tb_.w = cfg_.dstW; ta_.h = tb_.h = cfg_.dstH;
    ta_.id = be_.newTex(cfg_.dstW, cfg_.dstH, Fmt::F32x4);
    tb_.id = be_.newTex(cfg_.dstW, cfg_.dstH, Fmt::F32x4);
    // weight texture of the chosen model: 21 texels (4 taps each) per row, 216 bucket rows + 1 header row (thresholds)
    constexpr int kRows = aiw::kBuckets + 1, kTexW = 21;
    std::vector<float> w((size_t)kRows * kTexW * 4, 0.f);
    for (int b = 0; b < aiw::kBuckets; b++)
      for (int t = 0; t < aiw::kTaps; t++) w[((size_t)b * kTexW) * 4 + t] = (float)aiw::kW[aiModel_][b][t] / aiw::kWeightScale;
    for (int i = 0; i < 4; i++) w[(size_t)aiw::kBuckets * kTexW * 4 + i] = aiw::kThresh[aiModel_][i];
    wt_.w = kTexW; wt_.h = kRows;
    wt_.id = be_.newTex(kTexW, kRows, Fmt::F32x4);
    be_.upload(wt_.id, w.data(), kTexW * 16);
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
    // 1) Lanczos upscale  2) luma + gradient products  3) Gaussian blur of the products (H, V)  4) learned filter per pixel
    Params pd = dimsOf(cfg_.dstW, cfg_.dstH);
    {
      Bind b; b.t[0] = src.id; b.u[0] = mid_.id;
      Params p = pd; p.dim2[0] = cfg_.srcW; p.dim2[1] = cfg_.srcH; p.i[0] = (int)ScaleMode::Lanczos;
      be_.dispatch(K::scale, b, p);
    }
    { Bind b; b.t[0] = mid_.id; b.u[0] = ta_.id; be_.dispatch(K::ai_prep, b, pd); }
    { Bind b; b.t[0] = ta_.id; b.u[0] = tb_.id; be_.dispatch(K::ai_blur_h, b, pd); }
    { Bind b; b.t[0] = tb_.id; b.u[0] = ta_.id; be_.dispatch(K::ai_blur_v, b, pd); }
    {
      Bind b; b.t[0] = ta_.id; b.t[1] = mid_.id; b.t[2] = wt_.id; b.u[0] = out_.id;
      Params p = pd; p.f[0] = 1.f + 2.5f * cfg_.sharpen; p.f[1] = kAiOvershoot;
      be_.dispatch(K::ai_apply, b, p);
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
