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
// rock / grass like texture: six octaves of smooth value noise (cells of 64 .. 2 pixels at 480 wide), deterministic
float hash2(int x, int y, int s) {
  unsigned h = (unsigned)x * 374761393u + (unsigned)y * 668265263u + (unsigned)s * 2246822519u;
  h = (h ^ (h >> 13)) * 1274126177u;
  h ^= h >> 16;
  return (float)(h & 0xFFFFFFu) / 16777215.f;
}
float vnoise(float x, float y, int s) {
  const int xi = (int)std::floor(x), yi = (int)std::floor(y);
  float fx = x - xi, fy = y - yi;
  fx = fx * fx * (3.f - 2.f * fx); fy = fy * fy * (3.f - 2.f * fy);
  const float a = hash2(xi, yi, s), b = hash2(xi + 1, yi, s), c = hash2(xi, yi + 1, s), d = hash2(xi + 1, yi + 1, s);
  return (a + (b - a) * fx) + ((c + (d - c) * fx) - (a + (b - a) * fx)) * fy;
}
void textureScene(int W, int H, std::vector<uint8_t>& bgra) {
  bgra.assign((size_t)W * H * 4, 255);
  const float k = W / 480.f;
  for (int y = 0; y < H; y++)
    for (int x = 0; x < W; x++) {
      float v = 0.f, amp = 0.5f, cell = 64.f * k, norm = 0.f;
      for (int o = 0; o < 6; o++, amp *= 0.62f, cell *= 0.5f) { v += amp * vnoise((x + .5f) / cell, (y + .5f) / cell, o); norm += amp; }
      v /= norm;
      v = std::min(1.f, std::max(0.f, (v - 0.5f) * 2.4f + 0.5f));
      uint8_t* p = &bgra[((size_t)y * W + x) * 4];
      p[0] = (uint8_t)(255.f * (0.20f + 0.55f * v) + .5f);      // B
      p[1] = (uint8_t)(255.f * (0.28f + 0.60f * v) + .5f);      // G
      p[2] = (uint8_t)(255.f * (0.34f + 0.62f * v) + .5f);      // R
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

    // the frames of a longer schedule (x3 .. x8): the first one builds the flow projection and derives its own frame from it, every
    // later one only derives its frame -- timed (and counted) separately because that is where the multipliers differ
    double tF = 0, tL = 0;
    int dA = 0, dB = 0, dF = 0, dL = 0;
    for (int r = 0; r < repeats; r++) {
      eng.resetStats();
      eng.analyze(i0, i1);
      be.finish();
      if (r == 0) dA = eng.stats().dispatches;
      eng.resetStats();
      const double u0 = nowMs();
      eng.synthesize(i0, i1, 0.25f);
      be.finish();
      const double u1 = nowMs();
      if (r == 0) dF = eng.stats().dispatches;
      eng.resetStats();
      eng.synthesize(i0, i1, 0.75f);
      be.finish();
      const double u2 = nowMs();
      if (r == 0) dL = eng.stats().dispatches;
      tF += u1 - u0;
      tL += u2 - u1;
    }
    tF /= repeats;
    tL /= repeats;
    {
      eng.analyze(i0, i1);
      eng.resetStats();
      eng.synthesize(i0, i1, 0.5f);
      dB = eng.stats().dispatches;
    }

    std::vector<uint8_t> out((size_t)c.W * c.H * 4);
    be.download(eng.output().id, out.data(), c.W * 4);
    std::vector<uint8_t> blend(f0.size());
    for (size_t i = 0; i < f0.size(); i++) blend[i] = (uint8_t)(((int)f0[i] + (int)f1[i] + 1) / 2);
    const double pOut = psnrBgraVsRgba(gt, out), pRep = psnrBgraVsBgra(gt, f0), pBl = psnrBgraVsBgra(gt, blend);

    // the same generated frame with bilinear sampling (the old behaviour): the bicubic warp must not be worse
    double pBil = pOut;
    {
      eng.setSharpWarp(false);
      eng.synthesize(i0, i1, 0.5f);
      std::vector<uint8_t> o2((size_t)c.W * c.H * 4);
      be.download(eng.output().id, o2.data(), c.W * 4);
      pBil = psnrBgraVsRgba(gt, o2);
      eng.setSharpWarp(true);
      eng.synthesize(i0, i1, 0.5f);
    }

    // generated frames at t = 1/4 and 3/4 (x4): derived from the cached projection vs. a projection built for that very t
    double pD = 0, pF = 0;
    {
      std::vector<uint8_t> g25, g75, o;
      renderFrame(g, 0.5f, g25);
      renderFrame(g, 1.5f, g75);
      o.assign((size_t)c.W * c.H * 4, 0);
      double dsum = 0, fsum = 0;
      for (int k = 0; k < 2; k++) {
        const float tt = k == 0 ? 0.25f : 0.75f;
        eng.setReuseProjection(true);
        eng.analyze(i0, i1);
        eng.synthesize(i0, i1, 0.5f);                 // builds the projection (as the first frame of an x2 / x4 pair does)
        eng.synthesize(i0, i1, tt);
        be.download(eng.output().id, o.data(), c.W * 4);
        dsum += psnrBgraVsRgba(k == 0 ? g25 : g75, o);
        eng.setReuseProjection(false);
        eng.analyze(i0, i1);
        eng.synthesize(i0, i1, tt);
        be.download(eng.output().id, o.data(), c.W * 4);
        fsum += psnrBgraVsRgba(k == 0 ? g25 : g75, o);
      }
      eng.setReuseProjection(true);
      pD = dsum / 2;
      pF = fsum / 2;
    }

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

    std::snprintf(line, sizeof line, "=== %dx%d, flow resolution %dx%d (factor %d), %d pyramid levels",
                  c.W, c.H, c.W / c.factor, c.H / c.factor, c.factor, eng.levelCount());
    log << line << "\n";
    std::snprintf(line, sizeof line, "  quality   PSNR vs exact middle frame: AETHERFRAME %.2f dB | repeat %.2f dB | 50/50 blend %.2f dB   (background flow error %.3f px at flow resolution)",
                  pOut, pRep, pBl, epe);
    log << line << "\n";
    std::snprintf(line, sizeof line, "  sharp warp (clamped bicubic) %.2f dB | bilinear warp %.2f dB   [%s]", pOut, pBil, pOut >= pBil - 0.15 ? "RESULT ok" : "RESULT FAIL: the bicubic warp is clearly worse");
    log << line << "\n";
    if (pOut < pBil - 0.15) failures++;
    if (haveStages) {
      log << "  last-frame stage times (ms):";
      for (auto& s : stages) { std::snprintf(line, sizeof line, " %s=%.2f", s.first.c_str(), s.second); log << line; }
      log << "\n";
    }
    std::snprintf(line, sizeof line, "  derived frames (x4: t = 1/4 and 3/4)   from the cached projection %.2f dB | projection built for each t %.2f dB   [%s]", pD, pF,
                  pD >= pF - 0.3 ? "RESULT ok" : "RESULT FAIL: deriving the frames from the cached projection loses too much");
    log << line << "\n";
    if (pD < pF - 0.3) failures++;
    std::snprintf(line, sizeof line, "  dispatches   analysis %d | first generated frame %d (t = 1/2: %d) | every later generated frame %d", dA, dF, dB, dL);
    log << line << "\n";
    std::snprintf(line, sizeof line, "  timing       analysis %.2f ms | first generated frame %.2f ms (t = 1/2: %.2f ms) | every later generated frame %.2f ms", tA, tF, tS, tL);
    log << line << "\n";
    for (int n = 2; n <= 8; n += (n < 4 ? 1 : 4)) {
      const double per = n == 2 ? tA + tS : tA + tF + (n - 2) * tL;
      std::snprintf(line, sizeof line, "            x%d: %.2f ms per source frame  ->  up to %.1f source fps (%.1f output fps)", n, per, 1000.0 / per, n * 1000.0 / per);
      log << line << "\n";
    }
    {
      // what this means for a game that shares the card (worst case: the game is limited by the card itself)
      const double cost2 = tA + tS;   // x2: analysis + the first generated frame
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

// Motion blur: off = untouched, still picture = untouched, moving picture = softer along the motion, HUD stays sharp.
int runBlurTest(Backend& be, std::ostream& log) {
  const int W = 320, H = 180, shift = 16, pad = 64;
  int failures = 0;
  log << "=== motion blur\n";
  auto check = [&](bool ok, const char* what) { log << (ok ? "  ok    " : "  FAIL  ") << what << "\n"; if (!ok) failures++; };
  std::vector<uint8_t> wide;
  textureScene(W + pad, H, wide);
  auto frame = [&](int offset) {                              // the background panned by `offset` px + a static HUD block
    std::vector<uint8_t> o((size_t)W * H * 4);
    for (int y = 0; y < H; y++)
      for (int x = 0; x < W; x++) {
        uint8_t* d = &o[((size_t)y * W + x) * 4];
        const uint8_t* src = &wide[((size_t)y * (W + pad) + (x + offset)) * 4];
        for (int c = 0; c < 4; c++) d[c] = src[c];
        if (x >= 16 && x < 80 && y >= 8 && y < 24) d[0] = d[1] = d[2] = ((x / 2 + y / 2) & 1) ? 255 : 0;
      }
    return o;
  };
  auto fetch = [&](const Img& im) { std::vector<uint8_t> o((size_t)im.w * im.h * 4); be.download(im.id, o.data(), im.w * 4); return o; };
  auto run = [&](float blur, int step, std::vector<uint8_t>& sharp, std::vector<uint8_t>& soft, bool& sameTexture) {
    Config cfg;
    cfg.W = W; cfg.H = H; cfg.flowFactor = 2; cfg.motionBlur = blur;
    Engine eng(be, cfg);
    Img in[3] = {eng.newInput(), eng.newInput(), eng.newInput()};
    for (int i = 0; i < 3; i++) { const std::vector<uint8_t> px = frame(8 + step * i); be.upload(in[i].id, px.data(), W * 4); }
    eng.analyze(in[0], in[1]);                                // two pairs, so the HUD history is valid
    eng.analyze(in[1], in[2]);
    eng.synthesize(in[1], in[2], 0.5f);
    sharp = fetch(eng.output());
    const Img& b = eng.blurGenerated(2.f);
    sameTexture = b.id == eng.output().id;
    soft = fetch(b);
  };
  auto detail = [&](const std::vector<uint8_t>& p) {          // horizontal gradient energy away from the HUD and the borders
    double e = 0;
    for (int y = 40; y < H - 16; y++)
      for (int x = 32; x < W - 32; x++) { const double d = (double)p[((size_t)y * W + x + 1) * 4 + 1] - p[((size_t)y * W + x) * 4 + 1]; e += d * d; }
    return e;
  };
  auto maxDiff = [&](const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, int x0, int y0, int x1, int y1) {
    int m = 0;
    for (int y = y0; y < y1; y++)
      for (int x = x0; x < x1; x++)
        for (int c = 0; c < 3; c++) m = std::max(m, std::abs((int)a[((size_t)y * W + x) * 4 + c] - (int)b[((size_t)y * W + x) * 4 + c]));
    return m;
  };
  std::vector<uint8_t> sharp, soft;
  bool same = false;
  run(0.f, shift, sharp, soft, same);
  check(same, "switched off: the picture is passed through");
  run(1.f, 0, sharp, soft, same);
  check(!same && maxDiff(sharp, soft, 0, 0, W, H) <= 1, "still picture: unchanged");
  run(1.f, shift, sharp, soft, same);
  check(detail(soft) < 0.85 * detail(sharp), "moving picture: softer along the motion");
  check(maxDiff(sharp, soft, 20, 11, 76, 21) <= 2, "static HUD block: stays sharp");
  // a half-transparent 1 px crosshair over a fast moving background must stay where it is
  {
    auto cross = [&](int offset) {
      std::vector<uint8_t> o = frame(offset);
      for (int k = 5; k < 14; k++)
        for (int q = 0; q < 4; q++) {
          const int x = W / 2 + (q == 0 ? k : q == 1 ? -k : 0), y = H / 2 + (q == 2 ? k : q == 3 ? -k : 0);
          for (int c = 0; c < 3; c++) { uint8_t& v = o[((size_t)y * W + x) * 4 + c]; v = (uint8_t)((v * 1 + 235 * 9) / 10); }
        }
      return o;
    };
    auto error = [&](float ridge) {
      Config cfg;
      cfg.W = W; cfg.H = H; cfg.flowFactor = 2; cfg.staticRidge = ridge;
      Engine eng(be, cfg);
      Img in[3] = {eng.newInput(), eng.newInput(), eng.newInput()};
      for (int i = 0; i < 3; i++) { const std::vector<uint8_t> px = cross(8 + shift * i); be.upload(in[i].id, px.data(), W * 4); }
      eng.analyze(in[0], in[1]);
      eng.analyze(in[1], in[2]);
      eng.synthesize(in[1], in[2], 0.5f);
      const std::vector<uint8_t> out = fetch(eng.output()), ref = cross(8 + shift + shift / 2);
      double e = 0;
      for (int k = 5; k < 14; k++)
        for (int q = 0; q < 4; q++) {
          const int x = W / 2 + (q == 0 ? k : q == 1 ? -k : 0), y = H / 2 + (q == 2 ? k : q == 3 ? -k : 0);
          e += std::abs((int)out[((size_t)y * W + x) * 4 + 1] - (int)ref[((size_t)y * W + x) * 4 + 1]);
        }
      return e / 36.0;                          // mean absolute error of the green channel on the crosshair pixels
    };
    const double without = error(0.f), with = error(Config().staticRidge);
    log << "  crosshair error (0..255): without thin-line protection " << without << ", with " << with << "\n";
    check(with < 20.0 && with < 0.6 * without, "half-transparent crosshair stays put over a moving background");
  }
  return failures;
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
  // 6) "AI (learned)" mode: uses the optional ai_* kernels. Where they do not exist the program uses Lanczos, which is checked too.
  if (!Upscaler::aiAvailable(be)) {
    log << "  AI (learned) mode: its kernels are not available on this GPU/driver, so the program uses Lanczos instead (not tested)\n";
  } else {
    // 6a) it really switches on for x2 / x1.5 and really falls back outside the trained range
    {
      struct Case { int sw, sh, dw, dh; bool ai; } cases[] = {{240, 135, 480, 270, true}, {320, 180, 480, 270, true}, {384, 216, 480, 270, true},
                                                             {480, 270, 480, 270, false}, {480, 270, 500, 280, false}, {64, 36, 480, 270, false}, {480, 270, 320, 180, false}};
      for (const Case& c : cases) {
        UpscaleConfig uc; uc.srcW = c.sw; uc.srcH = c.sh; uc.dstW = c.dw; uc.dstH = c.dh; uc.mode = ScaleMode::AI;
        Upscaler up(be, uc);
        if (up.aiActive() != c.ai) { std::snprintf(line, sizeof line, "AI mode %dx%d -> %dx%d: expected %s but got '%s'", c.sw, c.sh, c.dw, c.dh, c.ai ? "AI" : "fallback", up.aiNote().c_str()); fail(line); }
      }
    }
    // 6b) flat colour stays flat, at every strength
    {
      std::vector<uint8_t> px((size_t)60 * 40 * 4);
      for (size_t i = 0; i < 60 * 40; i++) { px[i * 4] = 30; px[i * 4 + 1] = 160; px[i * 4 + 2] = 220; px[i * 4 + 3] = 255; }
      int bad = 0;
      for (float st : {0.f, 0.3f, 1.2f}) {
        UpscaleConfig uc; uc.srcW = 60; uc.srcH = 40; uc.dstW = 120; uc.dstH = 80; uc.mode = ScaleMode::AI; uc.sharpen = st;
        Upscaler up(be, uc);
        std::vector<uint8_t> o = fetch(up.run(upload(px, 60, 40, Fmt::RGBA8), true));
        for (size_t i = 0; i < 120 * 80; i++) bad += std::abs((int)o[i * 4] - 30) > 1 || std::abs((int)o[i * 4 + 1] - 160) > 1 || std::abs((int)o[i * 4 + 2] - 220) > 1;
      }
      if (bad) fail("AI mode changed a flat colour");
    }
    // 6c) picture quality against the plain Lanczos result, x2 and x1.5 (the model is trained on natural-looking synthetic scenes)
    double gain[3][2] = {};
    for (int pass = 0; pass < 3; pass++)
      for (int r = 0; r < 2; r++) {
        const int W = 480, H = 270, sw = r == 0 ? W / 2 : W * 2 / 3, sh = r == 0 ? H / 2 : H * 2 / 3;
        std::vector<uint8_t> gt, src;
        if (pass == 0) edgesScene(W, H, gt); else if (pass == 1) { SceneGeom g(W, H); renderFrame(g, 0.f, gt); } else textureScene(W, H, gt);
        areaDown(gt, W, H, sw, sh, src);
        auto eval = [&](ScaleMode m) {
          UpscaleConfig uc; uc.srcW = sw; uc.srcH = sh; uc.dstW = W; uc.dstH = H; uc.mode = m; uc.sharpen = 0.f;
          Upscaler up(be, uc);
          return psnrBgraVsRgba(gt, fetch(up.run(upload(src, sw, sh, Fmt::BGRA8), false)));
        };
        gain[pass][r] = eval(ScaleMode::AI) - eval(ScaleMode::Lanczos);
      }
    std::snprintf(line, sizeof line, "  AI (learned) vs plain Lanczos (PSNR gain, x2 / x1.5): textured picture %+.2f / %+.2f dB;  game-like picture %+.2f / %+.2f dB;  hard-edge picture %+.2f / %+.2f dB",
                  gain[2][0], gain[2][1], gain[1][0], gain[1][1], gain[0][0], gain[0][1]);
    log << line << "\n";
    if (!(gain[2][0] > 0.3 && gain[2][1] > 0.3)) fail("AI mode should clearly beat plain Lanczos on the textured picture");
    if (!(gain[1][0] > 0.05 && gain[1][1] > 0.05)) fail("AI mode should not be worse than plain Lanczos on the game-like picture");
    if (!(gain[0][0] > -0.3 && gain[0][1] > -0.3)) fail("AI mode made the sharp-edge picture clearly worse than plain Lanczos");
  }
  log << (failures ? "  RESULT: FAIL\n" : "  RESULT: ok\n");
  return failures ? 1 : 0;
}

}  // namespace ae
