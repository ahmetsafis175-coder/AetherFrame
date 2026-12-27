// budget_test.cpp -- tests of the memory budget, the fit ladder and the GPU report (no GPU involved).
#include <ostream>
#include <string>

#include "gpu_budget.h"
#include "gpu_caps.h"
#include "selftest.h"

namespace ae {

int runBudgetTest(std::ostream& log) {
  int fails = 0;
  auto check = [&](bool ok, const char* what) {
    log << (ok ? "  ok    " : "  FAIL  ") << what << "\n";
    if (!ok) fails++;
  };
  log << "GPU memory budget and capability report\n";
  const BudgetPolicy def;
  MemoryInfo m;
  m.dedicatedMB = 4096;
  check(computeBudget(m, def).mb == 2252, "4 GB card: 55% = 2252 MB");
  m.dedicatedMB = 8192;
  check(computeBudget(m, def).mb == 3072, "8 GB card: capped at 3072 MB");
  m.dedicatedMB = 768;
  check(computeBudget(m, def).mb == 256, "768 MB card: 512 MB stay free");
  m.dedicatedMB = 128;
  check(computeBudget(m, def).mb == 1024, "integrated graphics: default budget");
  m.dedicatedMB = 4096; m.osKnown = true; m.osBudgetMB = 1500; m.osUsageMB = 100;
  check(computeBudget(m, def).mb == 888, "Windows' free amount limits the budget");
  m.osBudgetMB = 400;
  check(computeBudget(m, def).mb == 0, "nothing free: budget 0");
  BudgetPolicy wild;
  wild.percent = 500; wild.capMB = -1; wild.reserveMB = -5;
  const BudgetPolicy s = sanitizeBudgetPolicy(wild);
  check(s.percent == 90 && s.capMB == 128 && s.reserveMB == 0, "settings outside the range are clamped");

  PipelineShape p;
  p.engine.W = 1920; p.engine.H = 1080; p.engine.flowFactor = 4;
  p.dstW = 1920; p.dstH = 1080;
  const FitResult full = fitToBudget(p, 2252);
  check(full.fits && full.changes.empty(), "1080p fits the 4 GB card's budget unchanged");
  log << "        1080p, flow 25%: " << full.needMB << " MB\n";

  p.engine.flowFactor = 1; p.mode = ScaleMode::AI; p.dstW = 2560; p.dstH = 1440; p.sharpen = 0.3f;
  const FitResult big = fitToBudget(p, 100000);
  const FitResult tight = fitToBudget(p, big.needMB / 2);
  check(big.fits && tight.fits && tight.needMB <= big.needMB / 2 && !tight.changes.empty(), "a configuration that is too big is reduced until it fits");
  log << "        flow 100% + AI to 1440p: " << big.needMB << " MB -> " << tight.needMB << " MB (" << tight.changes << ")\n";
  check(!fitToBudget(p, 16).fits, "an impossible budget is reported, not ignored");

  PipelineShape small;
  small.engine.W = 160; small.engine.H = 120; small.engine.flowFactor = 8; small.dstW = 160; small.dstH = 120;
  const FitResult sm = fitToBudget(small, 2252);
  check(sm.fits && sm.shape.engine.flowFactor == 3, "too coarse a Flow Scale on a tiny window is corrected");

  GpuCaps c;
  c.name = std::string(5000, 'x'); c.featureLevel = 0xb000; c.typedUavStore = true;
  check(capsReport(c, def).size() < 1600, "an absurdly long card name is cut off, not overflowed");
  c.name = "card"; c.featureLevel = 0xa000;
  check(!unsupportedReason(c).empty(), "feature level 10 is reported as unsupported");
  return fails;
}

}  // namespace ae
