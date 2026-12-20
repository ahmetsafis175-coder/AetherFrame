// upscaler.h -- AETHERFRAME native engine: optional output stage that scales a frame to the monitor resolution and sharpens it.
//
// Used when the game runs in a smaller window / render resolution than the screen (a typical Lossless-Scaling-style setup):
//   capture of the game window (W x H)  ->  frame generation at W x H  ->  Upscaler  ->  monitor-sized picture.
// Every shown frame (real or generated) goes through run(); with no scaling and no sharpening the stage costs nothing.
//
// These are our own kernels (shaders/aether_kernels.hlsl, k_scale / k_sharpen): textbook nearest / bilinear / Catmull-Rom /
// Lanczos-2 resampling plus a limited unsharp mask. They are NOT AMD FSR, NVIDIA NIS/DLSS or any other vendor's algorithm.
//
// ScaleMode::AI = Lanczos upscale followed by a LEARNED sharpening stage (shaders/aether_ai.hlsl, weights in ai_weights.h, trained by
// tools/ai_upscale.py): per pixel, one of 216 trained 9x9 filters is chosen from the local edge direction / strength. It is machine
// learning of the RAISR kind, not a deep neural network. It needs the optional ai_* kernels and an upscale ratio of about 1.12 .. 4;
// otherwise the stage silently becomes plain Lanczos (see aiNote()). In AI mode `sharpen` is the strength of the learned residual
// (gain = 1 + 2.5 * sharpen), not the classic unsharp mask.
#pragma once
#include <string>

#include "backend.h"
#include "engine.h"

namespace ae {

enum class ScaleMode { Nearest = 0, Bilinear = 1, Bicubic = 2, Lanczos = 3, AI = 4 };

struct UpscaleConfig {
  int srcW = 0, srcH = 0;            // size of the frames fed to run()
  int dstW = 0, dstH = 0;            // size of the picture to present (the monitor / swap chain)
  ScaleMode mode = ScaleMode::Lanczos;
  float sharpen = 0.f;               // 0 = off, 1 = strong (kernel strength = 4 * sharpen), clamped to 0..1.5
  float overshoot = 0.08f;           // sharpening may go this fraction of the local range past the local min/max (0 = no halos)
};

class Upscaler {
 public:
  Upscaler(Backend& be, const UpscaleConfig& cfg);
  const UpscaleConfig& config() const { return cfg_; }
  bool scales() const { return cfg_.dstW != cfg_.srcW || cfg_.dstH != cfg_.srcH; }
  bool sharpens() const { return cfg_.sharpen > 0.f; }
  bool active() const { return scales() || sharpens(); }
  bool aiActive() const { return ai_; }                  // true when the learned stage is really in use (mode() may have fallen back)
  const std::string& aiNote() const { return aiNote_; }  // when AI was asked for: which model is used, or why it fell back to Lanczos
  static bool aiAvailable(const Backend& be);            // all four ai_* kernels exist on this backend

  // src: any frame of size srcW x srcH. Returns an RGBA8 texture of size dstW x dstH to present.
  //  - active:   scale (and sharpen) into the stage's own output texture (overwritten by the next call)
  //  - inactive: returns src itself when srcIsRgba8 (no work at all), else converts it with the blit kernel
  const Img& run(const Img& src, bool srcIsRgba8);
  const Img& output() const { return out_; }

 private:
  Backend& be_;
  UpscaleConfig cfg_;
  Img mid_, out_;
  bool ai_ = false;
  int aiModel_ = 0;
  std::string aiNote_;
  Img ta_, tb_, wt_;      // AI stage: two RGBA32F work textures (luma + structure tensor) and the weight texture of the chosen model
};

}  // namespace ae
