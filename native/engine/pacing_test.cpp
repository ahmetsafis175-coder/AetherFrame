#include "update.h"
#include <cstdint>
#include <cstdio>
#include <ostream>
#include "governor.h"
#include "layout.h"
#include "pacing.h"
#include "profiles.h"
#include "selftest.h"

namespace ae {
namespace {
struct Rng {      // tiny deterministic generator, uniform in [-1, 1]
  uint32_t s = 12345;
  double next() { s = s * 1664525u + 1013904223u; return ((s >> 8) & 0xffff) / 32767.5 - 1.0; }
};
}  // namespace

int runPacingTest(std::ostream& log) {
  using namespace pacing;
  int fails = 0;
  auto fail = [&](const char* what) { log << "  FAIL: " << what << "\n"; fails++; };
  log << "=== pacing (x2..x8, adaptive target FPS)\n";

  // 1) fixed plans: generated frames t = j/N spaced P/N apart, real frame last, delay = P (1 - 1/N)
  for (int n = 1; n <= 8; n++) {
    const double P = 1.0 / 30;
    auto v = fixedPlan(n, P);
    bool ok = (int)v.size() == n && v.back().real && std::fabs(v.back().t - 1.0) < 1e-12 && std::fabs(v.back().offset - fixedAddedDelay(n, P)) < 1e-12;
    for (int j = 1; j < n; j++) ok = ok && !v[j - 1].real && std::fabs(v[j - 1].t - (double)j / n) < 1e-12 && std::fabs(v[j - 1].offset - (j - 1) * P / n) < 1e-12;
    if (!ok) fail("fixed plan");
    if (std::fabs(fixedAddedDelay(n, P) - P * (n - 1) / n) > 1e-12) fail("fixed delay formula");
  }
  if (fixedPlan(0, 0.02).size() != 1 || fixedPlan(20, 0.02).size() != 8) fail("multiplier clamp to 1..8");

  // 2) period estimator: steady rate, jitter, a stall, a rate change
  {
    PeriodEstimator e;
    for (int k = 0; k < 20; k++) e.add(k / 30.0);
    if (!e.ready() || std::fabs(e.period() - 1.0 / 30) > 1e-9 || e.jitter() > 1e-9) fail("estimator on a perfect 30 fps source");
    Rng r;
    PeriodEstimator j;
    for (int k = 0; k < 120; k++) j.add(k / 40.0 + 0.001 * r.next());
    if (std::fabs(j.period() * 40.0 - 1.0) > 0.02 || j.jitter() > 0.0015) fail("estimator with +-1 ms jitter");
    const double before = e.period();
    e.add(20 / 30.0 + 0.4);                                    // 400 ms stall, then back to normal
    e.add(20 / 30.0 + 0.4 + 1 / 30.0);
    if (std::fabs(e.period() - before) > 1e-6) fail("estimator must ignore a stall");
    PeriodEstimator c;
    double t = 0;
    for (int k = 0; k < 30; k++) { c.add(t); t += 1.0 / 30; }
    for (int k = 0; k < 12; k++) { c.add(t); t += 1.0 / 60; }  // the game switches from 30 to 60 fps
    if (std::fabs(c.fps() - 60.0) > 3.0) fail("estimator must follow a real rate change");
  }

  // 3) adaptive clock: 40 fps source with jitter -> 90 Hz output, 10 s
  for (int scenario = 0; scenario < 2; scenario++) {
    const double P = 1.0 / 40, Q = 1.0 / 90;
    Rng r;
    AdaptiveClock clk;
    std::vector<double> src;
    for (int k = 0; k < 420; k++) {
      double T = k * P + 0.0005 * r.next();
      if (scenario == 1 && k >= 200) T += 0.25;            // the game stalls for 250 ms at 5 s
      src.push_back(T);
    }
    size_t nextSrc = 0;
    int ticks = 0, bad = 0, backwards = 0, held = 0, generated = 0;
    double lastC = -1e18, maxLag = 0, sumLag = 0;
    int counted = 0;
    for (double tau = 0.5; tau < 10.0; tau += Q) {
      while (nextSrc < src.size() && src[nextSrc] <= tau) clk.onSource(src[nextSrc++]);
      ticks++;
      Step s = clk.at(tau);
      if (!(s.t >= 0.0 && s.t <= 1.0)) bad++;
      if (!clk.ready()) continue;
      const double c = clk.previous() + s.t * (clk.current() - clk.previous());
      if (c < lastC - 1e-9) backwards++;
      lastC = c;
      if (s.real && s.t >= 1.0) held++;
      if (!s.real) generated++;
      const double lag = tau - c;
      if (lag < -1e-9) bad++;
      if (lag > maxLag) maxLag = lag;
      if (scenario == 0) { sumLag += lag; counted++; }
    }
    if (ticks < 850 || ticks > 856) fail("adaptive: wrong number of output ticks");
    if (bad) fail("adaptive: t outside 0..1 or content from the future");
    if (backwards) fail("adaptive: content time went backwards");
    if (scenario == 0) {
      const double meanLag = sumLag / counted;
      if (meanLag < P * 0.99 || meanLag > P * 1.2) fail("adaptive: shown picture should be about one source period old");
      if (maxLag > 1.35 * P) fail("adaptive: lag above 1.35 source periods");
      if (generated < ticks * 0.8) fail("adaptive: most ticks should show generated frames at 40 -> 90");
      log << "  adaptive 40 -> 90 fps: mean picture age " << meanLag * 1000 << " ms (source period " << P * 1000 << " ms), max " << maxLag * 1000
          << " ms, " << generated << " of " << ticks << " ticks generated\n";
    } else if (held < 15) fail("adaptive: should hold the newest real frame while the source stalls (no extrapolation)");
  }

  // 4) which schedule is used
  struct { double src, target; int mult; Schedule::Kind kind; int n; } cases[] = {
    {30, 60, 1, Schedule::Fixed, 2}, {40, 120, 1, Schedule::Fixed, 3}, {40, 90, 1, Schedule::Adaptive, 1}, {59, 60, 1, Schedule::Off, 1},
    {30, 61, 1, Schedule::Fixed, 2}, {30, 0, 4, Schedule::Fixed, 4}, {30, 0, 1, Schedule::Off, 1}, {24, 144, 1, Schedule::Fixed, 6},
    {10, 240, 1, Schedule::Adaptive, 1}, {60, 240, 1, Schedule::Fixed, 4}, {45, 90.2, 1, Schedule::Fixed, 2}, {30, 0, 12, Schedule::Fixed, 8},
    {50, 40, 1, Schedule::Off, 1}, {35, 150, 1, Schedule::Adaptive, 1}, {35, 144, 1, Schedule::Fixed, 4},
  };
  for (auto& c : cases) {
    Schedule s = chooseSchedule(c.src, c.target, c.mult);
    if (s.kind != c.kind || (c.kind == Schedule::Fixed && s.n != c.n)) {
      std::printf("  schedule(%g -> %g, x%d) gave kind %d n %d\n", c.src, c.target, c.mult, (int)s.kind, s.n);
      fail("chooseSchedule");
    }
  }
  {
    Schedule f = chooseSchedule(30, 0, 2), a = chooseSchedule(40, 90, 1), o = chooseSchedule(60, 60, 1);
    if (std::fabs(addedDelay(f, 1.0 / 30, 0) - 1.0 / 60) > 1e-12 || std::fabs(addedDelay(a, 1.0 / 40, 0.03) - 0.03) > 1e-12 || addedDelay(o, 1.0 / 60, 0) != 0.0)
      fail("addedDelay");
  }

  // 5) shared-GPU estimate: a GPU-limited game at 30 fps (33.3 ms) plus 10 ms of our work -> 23.1 source fps -> 46.2 shown at x2
  {
    const SharedGpuEstimate e = sharedGpuEstimate(30, 10, 2);
    if (std::fabs(e.sourceFps - 1000.0 / (1000.0 / 30 + 10)) > 1e-9 || std::fabs(e.outputFps - 2 * e.sourceFps) > 1e-9 || !e.gain) fail("shared-GPU estimate, cheap work");
    const SharedGpuEstimate z = sharedGpuEstimate(60, 0, 2);               // free work: exactly x2
    if (std::fabs(z.outputFps - 120) > 1e-9 || !z.gain) fail("shared-GPU estimate, free work");
    const SharedGpuEstimate h = sharedGpuEstimate(60, 25, 2);              // 16.7 + 25 ms: 24 source, 48 shown < 60 -> no gain
    if (h.gain || std::fabs(h.outputFps - 2000.0 / (1000.0 / 60 + 25)) > 1e-9) fail("shared-GPU estimate, heavy work");
    const SharedGpuEstimate bad = sharedGpuEstimate(0, 5, 2);
    if (bad.gain || bad.outputFps != 0.0) fail("shared-GPU estimate, bad input");
    // the more the game already costs, the less a fixed amount of work hurts relatively: output at x2 grows with the multiplier
    if (!(sharedGpuEstimate(30, 8, 4).outputFps > sharedGpuEstimate(30, 8, 2).outputFps)) fail("shared-GPU estimate, multiplier");
  }
  // 6) GPU cost per captured frame: x2 = 5 + 1 + 1*3 + 2*0.5 = 10; motion blur adds the captured frame's own pass (1.5); x3 = one more generated and shown frame
  if (std::fabs(gpuCostPerSource(5, 1, 3, 0.5, 0, 2) - 10.0) > 1e-9) fail("GPU cost, x2");
  if (std::fabs(gpuCostPerSource(5, 1, 3, 0.5, 1.5, 2) - 11.5) > 1e-9) fail("GPU cost, x2 with motion blur on the captured frame");
  if (std::fabs(gpuCostPerSource(5, 1, 3, 0.5, 0, 3) - 13.5) > 1e-9) fail("GPU cost, x3");
  log << (fails ? "  RESULT: FAIL\n" : "  RESULT: ok\n");
  return fails ? 1 : 0;
}

int runLayoutProfileTest(std::ostream& log) {
  int fails = 0;
  auto fail = [&](const char* what) { log << "  FAIL: " << what << "\n"; fails++; };
  log << "=== layout + profiles + quality controller\n";
  // fit the game picture into the monitor
  int w = 0, h = 0;
  fitInside(1280, 720, 1920, 1080, w, h);
  if (w != 1920 || h != 1080) fail("1280x720 on 1920x1080 must fill the screen");
  fitInside(1366, 768, 1920, 1080, w, h);
  if (w != 1920 || h != 1080) fail("1366x768 is within 1 % of 16:9 and should fill the screen");
  fitInside(1024, 768, 1920, 1080, w, h);
  if (w != 1440 || h != 1080) fail("4:3 on 16:9 must be pillar-boxed to 1440x1080");
  fitInside(1920, 800, 1920, 1080, w, h);
  if (w != 1920 || h != 800) fail("21:9 content on 16:9 keeps its size when it already fits");
  fitInside(960, 540, 3840, 2160, w, h);
  if (w != 3840 || h != 2160) fail("x4 on 4K");
  IRect c = centeredIn(IRect{100, 50, 2020, 1130}, 1440, 1080);
  if (c.l != 340 || c.t != 50 || c.w() != 1440 || c.h() != 1080) fail("centeredIn");
  // capture region of a window
  IRect mon{0, 0, 1920, 1080}, rel;
  std::string err;
  if (!captureRegion(IRect{320, 180, 1601, 901}, mon, rel, err) || rel.l != 320 || rel.t != 180 || rel.w() != 1280 || rel.h() != 720) fail("capture region of a centred 1281x721 window (odd size is rounded down to even)");
  if (!captureRegion(IRect{-100, -50, 1180, 670}, mon, rel, err) || rel.l != 0 || rel.t != 0 || rel.w() != 1180 || rel.h() != 670) fail("window sticking out of the monitor is cut");
  if (captureRegion(IRect{2000, 0, 3000, 600}, mon, rel, err) || err.empty()) fail("window on another monitor must be refused");
  if (captureRegion(IRect{10, 10, 50, 50}, mon, rel, err)) fail("a 40x40 window is too small");
  IRect m2{1920, 0, 3840, 1080};
  {
    // two graphics cards in one laptop: Intel (128 MB shared) owns the screen, the Quadro (4096 MB) has none
    const std::vector<CardInfo> cards = {{128, false}, {4096, false}, {0, true}};
    if (pickBestCard(cards) != 1) fail("the strongest real card is chosen");
    if (pickBestCard({{0, true}}) != -1 || pickBestCard({}) != -1) fail("no real card -> -1");
    if (pickBestCard({{2048, false}, {2048, false}}) != 0) fail("a tie keeps the first card");
    if (pickBestCard({{512, true}, {256, false}}) != 1) fail("a software renderer is never chosen, even with more memory");
    const std::vector<IRect> mons = {IRect{0, 0, 1920, 1080}, IRect{1920, 0, 3840, 1080}};
    if (monitorIndexContaining(mons, IRect{100, 100, 1700, 900}) != 0 || monitorIndexContaining(mons, IRect{2000, 100, 3700, 900}) != 1) fail("the game's monitor is found by its window centre");
    if (monitorIndexContaining(mons, IRect{5000, 0, 5200, 200}) != -1) fail("a window outside every monitor");
    if (monitorIndexContaining(mons, IRect{1800, 0, 2040, 100}) != 1) fail("a window across two monitors belongs to the one holding its centre");
    if (!needsCardBridge(0, 1) || needsCardBridge(1, 1)) fail("bridge only when the monitor's card differs from the working card");
  }
  if (!captureRegion(IRect{2240, 180, 3520, 900}, m2, rel, err) || rel.l != 320 || rel.t != 180) fail("region on the second monitor is relative to that monitor");

  // profiles
  ProfileMap pm;
  GameProfile a; a.mult = 3; a.flowPercent = 25; a.perf = true; a.upscale = 4; a.sharpen = 30; a.motionBlur = 50;
  GameProfile b; b.mult = 2; b.targetFps = 120;
  pm["game.exe"] = a;
  pm["other game.exe"] = b;
  ProfileMap back = profilesFromText(profilesToText(pm));
  if (back.size() != 2 || !(back["game.exe"] == a) || !(back["other game.exe"] == b)) fail("profiles must survive a write/read round trip");
  ProfileMap messy = profilesFromText("junk before\n[ C:\\Games\\Foo.EXE ]\nmult = 99\nflow=5\nupscale=9\nsharpen=-4\nblur=500\nfoo=1\n; comment\n[bad\nmult=4\n[]\nmult=5\n");
  if (messy.size() != 1 || !messy.count("foo.exe")) fail("section names are normalised to the lower-case exe name; broken sections ignored");
  else {
    const GameProfile& p = messy["foo.exe"];
    if (p.mult != 8 || p.flowPercent != 10 || p.upscale != 5 || p.sharpen != 0 || p.motionBlur != 100) fail("profile values are clamped");
  }
  if (normalizeExeName("C:\\Games\\Foo\\Game.EXE") != "game.exe" || normalizeExeName("a/b\\c<d>.exe") != "c_d_.exe" || !normalizeExeName("").empty())
    fail("normalizeExeName");
  if (!profilesFromText("").empty()) fail("empty file");

  // FPS limiter and HUD setting
  {
    using pacing::Schedule;
    Schedule s = pacing::chooseScheduleLimited(40, 0, 4, 0);
    if (s.kind != Schedule::Fixed || s.n != 4) fail("no limit: the multiplier is used");
    s = pacing::chooseScheduleLimited(40, 0, 2, 90);
    if (s.kind != Schedule::Fixed || s.n != 2) fail("a limit above the output changes nothing");
    s = pacing::chooseScheduleLimited(40, 0, 4, 90);
    if (s.kind != Schedule::Adaptive || s.outputFps != 90) fail("x4 of 40 fps limited to 90: adaptive at 90");
    s = pacing::chooseScheduleLimited(30, 0, 4, 60);
    if (s.kind != Schedule::Fixed || s.n != 2) fail("x4 of 30 fps limited to 60: x2");
    s = pacing::chooseScheduleLimited(100, 0, 2, 60);
    if (s.kind != Schedule::Off) fail("source above the limit: nothing generated");
    s = pacing::chooseScheduleLimited(30, 240, 2, 120);
    if (s.outputFps > 121) fail("the limit also caps a target");
    double due = 0;
    int shown = 0;
    for (int i = 0; i < 1440; i++) if (pacing::frameDue(10.0 + i / 144.0, 60, due)) shown++;
    if (shown < 590 || shown > 610) fail("144 fps thinned to 60 fps");
    GameProfile g; g.hud = false; g.fpsLimit = 5;
    ProfileMap one; one["g.exe"] = g;
    const GameProfile r = profilesFromText(profilesToText(one))["g.exe"];
    if (r.hud || r.fpsLimit != 20) fail("hud and limit survive the profile file, the limit is clamped");
    if (!profilesFromText("[old.exe]\nmult=3\n")["old.exe"].hud) fail("an old profile keeps HUD protection on");
  }

  // update check
  if (releaseTag("{\"url\":\"x\",\"tag_name\": \"v0.1.21\"}") != "0.1.21" || !releaseTag("{}").empty() || !releaseTag("{\"tag_name\":\"<x>\"}").empty()) fail("releaseTag");
  if (!newerVersion("0.1.21", "0.1.20") || newerVersion("0.1.20", "0.1.20") || !newerVersion("0.1.100", "0.1.99") || newerVersion("0.1.9", "0.1.10")) fail("newerVersion");

  // quality controller
  {
    QualityGovernor g;
    g.setup(4, false, 1920, 1080, 0);
    if (g.count() != 4 || g.level().factor != 4 || g.level().perf) fail("governor ladder: 4 levels starting at the base");
    g.setup(4, true, 1920, 1080, 0);
    if (g.count() != 3 || !g.level().perf) fail("governor ladder with Performance mode already on has 3 levels");
    g.setup(8, false, 3840, 2160, 0);
    if (g.count() != 2 || g.level().factor != 8) fail("governor ladder is capped at flow divisor 8");
    g.setup(5, false, 200, 200, 0);
    if (g.level().factor != 5 || g.count() < 2) fail("governor ladder on a small frame");
    for (int i = 0; i < g.count(); i++) if (200 / (g.level().factor) < 32) fail("flow field below 32 px");
    g.setup(4, false, 1920, 1080, 1);
    if (g.index() != 1 || !g.level().perf) fail("start level 1 begins with Performance mode");
    // too slow by a lot: steps down at once, every sample, to the bottom, and no further
    g.setup(4, false, 1920, 1080, 0);
    double now = 0;
    for (int i = 0; i < 6; i++) { g.sample(40, 25, 0, now += 2); }
    if (g.index() != g.count() - 1) fail("a severely slow GPU should walk down the whole ladder");
    // a bit too slow: needs two samples in a row
    g.setup(4, false, 1920, 1080, 0);
    if (g.sample(20, 25, 0, 1) || g.index() != 0) fail("one slightly slow sample must not change anything");
    if (!g.sample(20, 25, 0, 3) || g.index() != 1) fail("two slightly slow samples step down once");
    // late frames alone are enough
    g.setup(4, false, 1920, 1080, 0);
    g.sample(5, 25, 0.5, 1);
    if (!g.sample(5, 25, 0.5, 3)) fail("late frames count as overload");
    // comfortable: steps back up only after 8 samples AND 60 s since the last change
    g.setup(4, false, 1920, 1080, 0);
    g.sample(40, 25, 0, 1);                                       // -> level 1 at t = 1
    bool up = false;
    for (int i = 0; i < 20; i++) up = up || g.sample(3, 25, 0, 2 + i);   // t = 2..21 s: too early
    if (up || g.index() != 1) fail("no step up within 60 s of the last change");
    for (int i = 0; i < 9; i++) up = up || g.sample(3, 25, 0, 100 + i);
    if (!up || g.index() != 0) fail("step back up after 60 s of comfort");
    // middle ground: nothing happens
    g.setup(4, false, 1920, 1080, 0);
    for (int i = 0; i < 30; i++) if (g.sample(12, 25, 0.1, 1000 + i)) fail("a half-loaded GPU must be left alone");
  }
  log << (fails ? "  RESULT: FAIL\n" : "  RESULT: ok\n");
  return fails ? 1 : 0;
}

}  // namespace ae
