#include "selftest.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ostream>

#include "engine.h"
#include "pacing.h"
#include "upscaler.h"

namespace ae {
namespace {

// ---- procedural texture: 4 octaves of smooth value noise, deterministic, evaluated at any float position --------------------
inline uint32_t hash2(int x, int y, uint32_t seed) {
  uint32_t h = (uint32_t)x * 374761393u + (uint32_t)y * 668265263u + seed * 2246822519u;
  h = (h ^ (h >> 13)) * 1274126177u;
  return h ^ (h >> 16);
}
inline float vnoise(float x, float y, uint32_t seed) {
  float fx = std::floor(x), fy = std::floor(y);
  int ix = (int)fx, iy = (int)fy;
  float ax = x - fx, ay = y - fy;
  ax = ax * ax * (3.f - 2.f * ax);
  ay = ay * ay * (3.f - 2.f * ay);
  auto v = [&](int dx, int dy) { return (hash2(ix + dx, iy + dy, seed) & 0xffff) * (1.0f / 65535.0f); };
  float a = v(0, 0) + (v(1, 0) - v(0, 0)) * ax;
  float b = v(0, 1) + (v(1, 1) - v(0, 1)) * ax;
  return a + (b - a) * ay;
}
inline float fbm(float x, float y, uint32_t seed) {
  float s = 0, amp = 0.5f, f = 1.f;
  for (int o = 0; o < 4; o++) { s += amp * vnoise(x * f, y * f, seed + 17u * o); f *= 2.f; amp *= 0.5f; }
  return s / 0.9375f;
}

struct SceneGeom {
  int W, H;
  float k;                       // resolution scale relative to 640 px wide
  float vx = 8.f, vy = 2.8f;     // background speed, px per 60 fps frame at 640 px
  float ox = 9.f, oy = -4.f;     // object speed
  SceneGeom(int w, int h) : W(w), H(h), k(w / 640.f) {}
  void objCenter(float tau, float& cx, float& cy) const { cx = 0.40f * W + tau * ox * k; cy = 0.55f * H + tau * oy * k; }
  float objRadius() const { return 0.17f * H; }
};

// Frame at time tau (in 60 fps frames) as BGRA8
void renderFrame(const SceneGeom& g, float tau, std::vector<uint8_t>& bgra) {
  bgra.assign((size_t)g.W * g.H * 4, 255);
  float cx, cy;
  g.objCenter(tau, cx, cy);
  const float R = g.objRadius();
  for (int y = 0; y < g.H; y++) {
    for (int x = 0; x < g.W; x++) {
      float r, gg, b;
      const float dx = x + 0.5f - cx, dy = y + 0.5f - cy;
      if (dx * dx + dy * dy < R * R) {
        const float u = dx / (g.k * 14.f), v = dy / (g.k * 14.f);
        r = 0.25f + 0.7f * fbm(u, v, 101); gg = 0.25f + 0.7f * fbm(u, v, 202); b = 0.25f + 0.7f * fbm(u, v, 303);
      } else {
        const float u = ((x + 0.5f) / g.k + tau * g.vx) / 20.f, v = ((y + 0.5f) / g.k + tau * g.vy) / 20.f;
        r = fbm(u, v, 1); gg = fbm(u, v, 2); b = fbm(u, v, 3);
      }
      if (x < (int)(0.22f * g.W) && y < (int)(0.06f * g.H)) { r = 1.f; gg = 0.78f; b = 0.f; }   // static HUD bar
      uint8_t* p = &bgra[((size_t)y * g.W + x) * 4];
      p[0] = (uint8_t)(std::min(std::max(b, 0.f), 1.f) * 255.f + 0.5f);
      p[1] = (uint8_t)(std::min(std::max(gg, 0.f), 1.f) * 255.f + 0.5f);
      p[2] = (uint8_t)(std::min(std::max(r, 0.f), 1.f) * 255.f + 0.5f);
    }
  }
}

double psnrBgraVsRgba(const std::vector<uint8_t>& bgra, const std::vector<uint8_t>& rgba) {
  double se = 0;
  const size_t n = bgra.size() / 4;
  for (size_t i = 0; i < n; i++) {
    for (int c = 0; c < 3; c++) {
      const double d = (double)bgra[i * 4 + (2 - c)] - (double)rgba[i * 4 + c];
      se += d * d;
    }
  }
  const double mse = se / (double)(n * 3);
  return mse < 1e-10 ? 99.0 : 10.0 * std::log10(255.0 * 255.0 / mse);
}
double psnrBgraVsBgra(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
  double se = 0;
  const size_t n = a.size() / 4;
  for (size_t i = 0; i < n; i++)
    for (int c = 0; c < 3; c++) { const double d = (double)a[i * 4 + c] - (double)b[i * 4 + c]; se += d * d; }
  const double mse = se / (double)(n * 3);
  return mse < 1e-10 ? 99.0 : 10.0 * std::log10(255.0 * 255.0 / mse);
}


// ---- sharp synthetic content for the upscaler test: checkers, rings, diagonal lines, bars ------------------------------------
void edgesScene(int W, int H, std::vector<uint8_t>& bgra) {
  bgra.assign((size_t)W * H * 4, 255);
  const float k = W / 640.f;
  for (int y = 0; y < H; y++)
    for (int x = 0; x < W; x++) {
      const float u = (x + .5f) / W, v = (y + .5f) / H;
      float c;
      if (u < 0.33f) { const int cx = (int)((x + .5f) / (8 * k)), cy = (int)((y + .5f) / (8 * k)); c = ((cx + cy) & 1) ? 0.9f : 0.1f; }
      else if (u < 0.66f) { const float r = std::hypot(x + .5f - W * 0.5f, y + .5f - H * 0.5f) / (5 * k); c = ((int)r & 1) ? 0.85f : 0.15f; }
      else { const float d = (x + y) / (6 * k); c = (v < 0.5f) ? (((int)d & 1) ? 0.95f : 0.05f) : (0.2f + 0.6f * (((int)((x + .5f) / (3 * k)) % 3 == 0) ? 1.f : (u - 0.66f) * 3.f)); }
      const uint8_t q = (uint8_t)(c * 255.f + .5f);
      uint8_t* p = &bgra[((size_t)y * W + x) * 4];
      p[0] = q; p[1] = (uint8_t)(255 - q / 2); p[2] = (uint8_t)(q / 2 + 40);
    }
}
// area (box) downscale by 8x8 supersampling -- what a game renderer's lower resolution looks like
void areaDown(const std::vector<uint8_t>& s, int W, int H, int w, int h, std::vector<uint8_t>& o) {
  o.assign((size_t)w * h * 4, 255);
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++)
      for (int c = 0; c < 3; c++) {
        double acc = 0;
        for (int j = 0; j < 8; j++)
          for (int i = 0; i < 8; i++) {
            const int sx = std::min(W - 1, (int)((x + (i + .5) / 8) * W / (double)w)), sy = std::min(H - 1, (int)((y + (j + .5) / 8) * H / (double)h));
            acc += s[((size_t)sy * W + sx) * 4 + c];
          }
        o[((size_t)y * w + x) * 4 + c] = (uint8_t)(acc / 64.0 + .5);
      }
}

double nowMs() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

}  // namespace

int runSelfTest(Backend& be, const std::vector<SelfTestCase>& cases, int repeats, std::ostream& log) {
  int failures = 0;
  char line[512];
  for (const SelfTestCase& c : cases) {
    Config cfg;
    cfg.W = c.W; cfg.H = c.H; cfg.flowFactor = c.factor;
    Engine eng(be, cfg);
    SceneGeom g(c.W, c.H);
    std::vector<uint8_t> f0, f1, gt;
    renderFrame(g, 0.f, f0);
    renderFrame(g, 2.f, f1);
    renderFrame(g, 1.f, gt);
    Img i0 = eng.newInput(), i1 = eng.newInput();
    be.upload(i0.id, f0.data(), c.W * 4);
    be.upload(i1.id, f1.data(), c.W * 4);

    // warm-up (shader/driver caches), then timing
    for (int w = 0; w < 2; w++) { eng.analyze(i0, i1); eng.synthesize(i0, i1, 0.5f); }
    be.finish();
    double tA = 0, tS = 0;
    std::vector<std::pair<std::string, double>> stages;
    for (int r = 0; r < repeats; r++) {
      if (r == repeats - 1) { be.beginFrameTiming(); eng.resetStats(); }
      double t0 = nowMs();
      eng.analyze(i0, i1);
      be.finish();
      double t1 = nowMs();
      eng.synthesize(i0, i1, 0.5f);
      be.finish();
      double t2 = nowMs();
      if (r == repeats - 1) be.endFrameTiming();
      tA += t1 - t0;
      tS += t2 - t1;
    }
    tA /= repeats;
    tS /= repeats;
    const bool haveStages = be.stageTimes(stages);

    std::vector<uint8_t> out((size_t)c.W * c.H * 4);
    be.download(eng.output().id, out.data(), c.W * 4);
    std::vector<uint8_t> blend(f0.size());
    for (size_t i = 0; i < f0.size(); i++) blend[i] = (uint8_t)(((int)f0[i] + (int)f1[i] + 1) / 2);
    const double pOut = psnrBgraVsRgba(gt, out), pRep = psnrBgraVsBgra(gt, f0), pBl = psnrBgraVsBgra(gt, blend);

    // flow error on the background: F01 should be -(2*v) / factor everywhere outside the object
    const Img fi = eng.flow01();
    std::vector<float> fl((size_t)fi.w * fi.h * 4);
    be.download(fi.id, fl.data(), fi.w * 16);
    const float ex = -2.f * g.vx * g.k / c.factor, ey = -2.f * g.vy * g.k / c.factor;
    float c0x, c0y, c2x, c2y;
    g.objCenter(0.f, c0x, c0y);
    g.objCenter(2.f, c2x, c2y);
    const float guard = g.objRadius() + 24.f * g.k;
    double sum = 0;
    long cnt = 0;
    for (int y = 0; y < fi.h; y++)
      for (int x = 0; x < fi.w; x++) {
        const float px = (x + 0.5f) * c.factor, py = (y + 0.5f) * c.factor;
        if (px < 40 * g.k || py < 40 * g.k || px > c.W - 40 * g.k || py > c.H - 40 * g.k) continue;
        if (std::hypot(px - c0x, py - c0y) < guard || std::hypot(px - c2x, py - c2y) < guard) continue;
        if (px < 0.22f * c.W + 20 * g.k && py < 0.06f * c.H + 20 * g.k) continue;
        const float* f = &fl[((size_t)y * fi.w + x) * 4];
        sum += std::hypot(f[0] - ex, f[1] - ey);
        cnt++;
      }
    const double epe = cnt ? sum / cnt : -1.0;

    std::snprintf(line, sizeof line, "=== %dx%d, flow resolution %dx%d (factor %d), %d pyramid levels, %d dispatches per generated frame",
                  c.W, c.H, c.W / c.factor, c.H / c.factor, c.factor, eng.levelCount(), eng.stats().dispatches);
    log << line << "\n";
    std::snprintf(line, sizeof line, "  quality   PSNR vs exact middle frame: AETHERFRAME %.2f dB | repeat %.2f dB | 50/50 blend %.2f dB   (background flow error %.3f px at flow resolution)",
                  pOut, pRep, pBl, epe);
    log << line << "\n";
    if (haveStages) {
      log << "  last-frame stage times (ms):";
      for (auto& s : stages) { std::snprintf(line, sizeof line, " %s=%.2f", s.first.c_str(), s.second); log << line; }
      log << "\n";
    }
    std::snprintf(line, sizeof line, "  timing    analyze %.2f ms | one generated frame %.2f ms", tA, tS);
    log << line << "\n";
    for (int n = 2; n <= 4; n++) {
      const double per = tA + (n - 1) * tS;
      std::snprintf(line, sizeof line, "            x%d: %.2f ms per source frame  ->  up to %.1f source fps (%.1f output fps)", n, per, 1000.0 / per, n * 1000.0 / per);
      log << line << "\n";
    }
    {
      // what this means for a game that shares the card (worst case: the game is limited by the card itself)
      const double cost2 = tA + tS;
      log << "  shared card (a game limited by the GPU itself; only meaningful on a real GPU):\n";
      const double games[3] = {30.0, 45.0, 60.0};
      for (double gf : games) {
        const pacing::SharedGpuEstimate e = pacing::sharedGpuEstimate(gf, cost2, 2);
        std::snprintf(line, sizeof line, "            game alone %.0f fps -> with x2: source %.1f fps, shown %.1f fps%s", gf, e.sourceFps, e.outputFps,
                      e.gain ? "" : "   (no gain: the work costs more than it adds)");
        log << line << "\n";
      }
    }
    if (!(pOut > std::max(pRep, pBl) + 1.0)) {
      log << "  RESULT: FAIL -- the generated frame is not clearly better than repeating/blending (a kernel or driver problem)\n";
      failures++;
    } else {
      log << "  RESULT: ok\n";
    }
  }
  return failures ? 1 : 0;
}

int runUpscaleTest(Backend& be, std::ostream& log) {
  int failures = 0;
  char line[512];
  auto fail = [&](const char* what) { log << "  FAIL: " << what << "\n"; failures++; };
  auto upload = [&](const std::vector<uint8_t>& px, int w, int h, Fmt f) { Img i; i.w = w; i.h = h; i.id = be.newTex(w, h, f); be.upload(i.id, px.data(), w * 4); return i; };
  auto fetch = [&](const Img& im) { std::vector<uint8_t> o((size_t)im.w * im.h * 4); be.download(im.id, o.data(), im.w * 4); return o; };
  log << "=== upscaler / sharpener\n";

  // 1) nothing to do -> no work, same texture back; BGRA8 input -> converted copy
  {
    std::vector<uint8_t> px((size_t)64 * 48 * 4);
    for (size_t i = 0; i < px.size(); i++) px[i] = (uint8_t)(i * 7 + (i >> 8));
    UpscaleConfig uc; uc.srcW = 64; uc.srcH = 48; uc.dstW = 64; uc.dstH = 48; uc.sharpen = 0.f;
    Upscaler up(be, uc);
    Img rgba = upload(px, 64, 48, Fmt::RGBA8);
    if (up.active() || up.run(rgba, true).id != rgba.id) fail("same size without sharpening should return the input untouched");
    Img bgra = upload(px, 64, 48, Fmt::BGRA8);
    std::vector<uint8_t> o = fetch(up.run(bgra, false));
    int bad = 0;
    for (size_t i = 0; i < 64 * 48; i++) bad += (o[i * 4] != px[i * 4 + 2]) + (o[i * 4 + 1] != px[i * 4 + 1]) + (o[i * 4 + 2] != px[i * 4]);
    if (bad) fail("BGRA8 -> RGBA8 conversion in the inactive path is wrong");
  }
  // 2) nearest x2 is exact pixel replication
  {
    std::vector<uint8_t> px((size_t)64 * 48 * 4, 255);
    for (size_t i = 0; i < 64 * 48; i++) { px[i * 4] = (uint8_t)(i * 37); px[i * 4 + 1] = (uint8_t)(i * 11 + 3); px[i * 4 + 2] = (uint8_t)(i * 5 + 9); }
    UpscaleConfig uc; uc.srcW = 64; uc.srcH = 48; uc.dstW = 128; uc.dstH = 96; uc.mode = ScaleMode::Nearest;
    Upscaler up(be, uc);
    std::vector<uint8_t> o = fetch(up.run(upload(px, 64, 48, Fmt::RGBA8), true));
    int bad = 0;
    for (int y = 0; y < 96; y++)
      for (int x = 0; x < 128; x++)
        for (int c = 0; c < 3; c++) bad += o[((size_t)y * 128 + x) * 4 + c] != px[((size_t)(y / 2) * 64 + x / 2) * 4 + c];
    if (bad) fail("nearest x2 is not exact pixel replication");
  }
  // 3) flat colour stays flat in every mode, with and without sharpening
  {
    std::vector<uint8_t> px((size_t)40 * 30 * 4);
    for (size_t i = 0; i < 40 * 30; i++) { px[i * 4] = 200; px[i * 4 + 1] = 90; px[i * 4 + 2] = 17; px[i * 4 + 3] = 255; }
    int bad = 0;
    for (int m = 0; m < 4; m++)
      for (float sh : {0.f, 0.5f, 1.5f}) {
        UpscaleConfig uc; uc.srcW = 40; uc.srcH = 30; uc.dstW = 97; uc.dstH = 71; uc.mode = (ScaleMode)m; uc.sharpen = sh;
        Upscaler up(be, uc);
        std::vector<uint8_t> o = fetch(up.run(upload(px, 40, 30, Fmt::RGBA8), true));
        for (size_t i = 0; i < 97 * 71; i++) bad += std::abs((int)o[i * 4] - 200) > 1 || std::abs((int)o[i * 4 + 1] - 90) > 1 || std::abs((int)o[i * 4 + 2] - 17) > 1;
      }
    if (bad) fail("a flat colour changed while scaling / sharpening");
  }
  // 4) picture quality: downscale a sharp / a game-like picture, scale it back up, compare with the original
  double pBil = 0, pLan = 0, pLanSharp = 0, pGame = 0;
  for (int pass = 0; pass < 2; pass++) {
    const int W = 480, H = 270;
    std::vector<uint8_t> gt, src;
    if (pass == 0) edgesScene(W, H, gt); else { SceneGeom g(W, H); renderFrame(g, 0.f, gt); }
    areaDown(gt, W, H, W / 2, H / 2, src);
    auto eval = [&](ScaleMode m, float sh) {
      UpscaleConfig uc; uc.srcW = W / 2; uc.srcH = H / 2; uc.dstW = W; uc.dstH = H; uc.mode = m; uc.sharpen = sh;
      Upscaler up(be, uc);
      return psnrBgraVsRgba(gt, fetch(up.run(upload(src, W / 2, H / 2, Fmt::BGRA8), false)));
    };
    if (pass == 0) { pBil = eval(ScaleMode::Bilinear, 0.f); pLan = eval(ScaleMode::Lanczos, 0.f); pLanSharp = eval(ScaleMode::Lanczos, 0.45f); }
    else pGame = eval(ScaleMode::Lanczos, 0.25f);
  }
  std::snprintf(line, sizeof line, "  quality   sharp-edge picture, x2 up (PSNR vs original): bilinear %.2f dB | Lanczos %.2f dB | Lanczos + sharpen 0.45 %.2f dB;  game-like picture, Lanczos + sharpen 0.25: %.2f dB",
                pBil, pLan, pLanSharp, pGame);
  log << line << "\n";
  if (!(pLan > pBil + 0.5)) fail("Lanczos should clearly beat bilinear on sharp edges");
  if (!(pLanSharp > pLan + 0.3)) fail("sharpening should help on a softly upscaled sharp picture");
  if (!(pGame > 38.0)) fail("game-like picture after x2 upscale + sharpen is below 38 dB");
  // 5) odd sizes and non-integer ratios must just work
  {
    std::vector<uint8_t> px((size_t)321 * 181 * 4, 255);
    for (size_t i = 0; i < 321 * 181; i++) { px[i * 4] = (uint8_t)(i * 3); px[i * 4 + 1] = (uint8_t)(i / 7); px[i * 4 + 2] = (uint8_t)(i / 331); }
    for (int m = 0; m < 4; m++) {
      UpscaleConfig uc; uc.srcW = 321; uc.srcH = 181; uc.dstW = 641; uc.dstH = 361; uc.mode = (ScaleMode)m; uc.sharpen = 0.3f;
      Upscaler up(be, uc);
      const Img& r = up.run(upload(px, 321, 181, Fmt::BGRA8), false);
      if (r.w != 641 || r.h != 361) fail("wrong output size for an odd-size upscale");
      fetch(r);
    }
  }
  log << (failures ? "  RESULT: FAIL\n" : "  RESULT: ok\n");
  return failures ? 1 : 0;
}

}  // namespace ae
