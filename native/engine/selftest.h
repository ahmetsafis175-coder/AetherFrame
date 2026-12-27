// selftest.h -- built-in synthetic scene + measurements. Runs on any Backend (CPU reference here, D3D11 on Windows), so the
// numbers a user sends back are directly comparable with the ones measured on the CPU.
#pragma once
#include <iosfwd>
#include <vector>
#include "backend.h"

namespace ae {

struct SelfTestCase { int W, H, factor; };

// For each case: renders two frames of a procedural game-like scene (panning background, a faster object moving the other way,
// a static HUD bar) plus the exact in-between frame, runs analyze()+synthesize(), and prints
//   - PSNR against the exact frame (vs. repeating the frame and vs. a 50/50 blend),
//   - flow error on the background in flow-resolution pixels,
//   - per-stage time and the milliseconds needed per source frame for x2/x3/x4 generation.
// Returns 0 when every case produced a better picture than both baselines, 1 otherwise.
int runSelfTest(Backend& be, const std::vector<SelfTestCase>& cases, int repeats, std::ostream& log);

// Upscaler / sharpener checks: untouched pass-through, exact nearest x2, flat colours stay flat, quality against the original
// picture (Lanczos > bilinear on sharp edges, sharpening helps, game-like picture above 38 dB), odd sizes. Returns 0 when all pass.
int runUpscaleTest(Backend& be, std::ostream& log);

// Motion blur checks (engine kernel mblur): off / still picture untouched, moving picture softened, HUD untouched. 0 = all pass.
int runBlurTest(Backend& be, std::ostream& log);

// Frame pacing maths (engine/pacing.h): fixed x1..x8 plans and their delay P(1-1/N), source-rate estimator, adaptive target-FPS
// clock (age of the shown picture ~ one source period, never backwards, never extrapolates), schedule selection. 0 = all pass.
int runPacingTest(std::ostream& log);

// Geometry (fit into the monitor, window capture region) and the per-game profile file format (engine/layout.h, profiles.h).
int runLayoutProfileTest(std::ostream& log);

// Memory budget, fit ladder and GPU report (engine/gpu_budget.h, gpu_caps.h). 0 = all pass.
int runBudgetTest(std::ostream& log);

}  // namespace ae
