// governor.h -- the automatic quality controller ("Flow Scale: Auto"). Header only, no GPU: it only turns measurements into a decision.
//
// The GPU time the pipeline needs for one source frame (analysis + generated frames + upscaling) is measured with GPU timestamps and
// compared with the time budget (one source period). Too slow -> step down a ladder of cheaper settings (Performance mode, then a
// lower Flow Scale); lots of room for a long time -> step back up. It never touches the multiplier, so the game's frame rate and the
// number of generated frames stay what the user chose.
//
// Why it exists: the speed of a particular GPU (e.g. a Quadro M4000M that also has to render the game) cannot be known in advance.
#pragma once
#include <algorithm>
#include <vector>

namespace ae {

struct QualityLevel {
  int factor = 4;        // flow resolution divisor (Flow Scale = 100 / factor percent)
  bool perf = false;     // Performance mode
};

class QualityGovernor {
 public:
  // baseFactor / userPerf: what the user (or "Auto") asks for = the best level. W,H: captured size (flow field must stay >= 32 px).
  // startLevel: first level to use (1 = begin with Performance mode, for small GPUs).
  void setup(int baseFactor, bool userPerf, int W, int H, int startLevel) {
    levels_.clear();
    auto add = [&](int f, bool p) {
      f = std::max(1, std::min(8, f));
      while (f > 1 && (W / f < 32 || H / f < 32)) f--;
      if (levels_.empty() || levels_.back().factor != f || levels_.back().perf != p) levels_.push_back({f, p});
    };
    add(baseFactor, userPerf);
    if (!userPerf) add(baseFactor, true);
    add(baseFactor + 1, true);
    add(baseFactor + 2, true);
    idx_ = std::max(0, std::min((int)levels_.size() - 1, startLevel));
    over_ = head_ = 0;
    lastChange_ = -1e9;
  }
  const QualityLevel& level() const { return levels_[idx_]; }
  int index() const { return idx_; }
  int count() const { return (int)levels_.size(); }

  // costMs: GPU milliseconds spent per source frame; budgetMs: one source period in ms; lateFraction: share of output frames that were
  // presented late (0..1); nowSec: any monotonic clock. Returns true when level() changed.
  bool sample(double costMs, double budgetMs, double lateFraction, double nowSec) {
    if (budgetMs <= 0) return false;
    const bool severe = costMs > 1.3 * budgetMs;
    const bool overload = severe || costMs > 0.7 * budgetMs || lateFraction >= 0.4;
    const bool headroom = costMs < 0.30 * budgetMs && lateFraction < 0.05;
    if (overload) {
      head_ = 0;
      if (++over_ >= (severe ? 1 : 2) && idx_ + 1 < (int)levels_.size()) { idx_++; over_ = 0; lastChange_ = nowSec; return true; }
      return false;
    }
    over_ = 0;
    if (headroom) {
      if (++head_ >= 8 && idx_ > 0 && nowSec - lastChange_ > 60.0) { idx_--; head_ = 0; lastChange_ = nowSec; return true; }
    } else {
      head_ = 0;
    }
    return false;
  }

 private:
  std::vector<QualityLevel> levels_{QualityLevel()};
  int idx_ = 0, over_ = 0, head_ = 0;
  double lastChange_ = -1e9;
};

}  // namespace ae
