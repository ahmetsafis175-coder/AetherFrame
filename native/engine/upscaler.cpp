#include "upscaler.h"

#include <algorithm>
#include <stdexcept>

namespace ae {

static Params dimsOf(int w, int h) {
  Params p;
  p.dim[0] = w; p.dim[1] = h;
  return p;
}

Upscaler::Upscaler(Backend& be, const UpscaleConfig& cfg) : be_(be), cfg_(cfg) {
  if (cfg_.srcW < 16 || cfg_.srcH < 16 || cfg_.dstW < 16 || cfg_.dstH < 16) throw std::runtime_error("AETHERFRAME: upscaler sizes too small");
  cfg_.sharpen = std::min(1.5f, std::max(0.f, cfg_.sharpen));
  cfg_.overshoot = std::min(0.5f, std::max(0.f, cfg_.overshoot));
  // shrinking is not what this stage is for: use plain bilinear instead of a 4x4 kernel that would alias
  if (cfg_.dstW < cfg_.srcW || cfg_.dstH < cfg_.srcH) cfg_.mode = ScaleMode::Bilinear;
  out_.w = cfg_.dstW; out_.h = cfg_.dstH;
  out_.id = be_.newTex(cfg_.dstW, cfg_.dstH, Fmt::RGBA8);
  if (scales() && sharpens()) {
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
