// pacing.h -- AETHERFRAME native engine: WHEN to show which frame. Header only, no GPU, fully unit-tested on the CPU.
//
// Interpolation needs the NEWER real frame before it can show anything between the two, so a delay can never be zero. What can
// be done is to make it as small as the maths allows (P = time between two source frames):
//
//   fixed multiplier x N : the real frame is shown (N-1)/N of a source period after it was captured, the generated frames
//                          fill the gaps evenly.                          added delay = P * (1 - 1/N)   (x2: P/2, x4: 3P/4)
//   adaptive target FPS  : a uniform output clock (e.g. 90 Hz from a 40 fps game). Every tick shows the picture that belongs
//                          to "now minus D", D = one source period plus a safety margin that follows the measured jitter.
//                                                                         added delay = D  (about P)
//   target close to a whole multiple of the source rate (within 4 %)  ->  the fixed schedule is used (less delay).
//   target below 1.05 x the source rate                                 ->  nothing is generated (pass-through, no delay).
//
// All times are seconds.
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

namespace ae {
namespace pacing {

constexpr int kMaxMultiplier = 8;

// One thing to put on the screen.
struct Step {
  double offset = 0;   // fixed plan: seconds after the newer source frame arrived (and was analysed)
  double t = 1;        // position between the older (0) and the newer (1) source frame
  bool real = false;   // true: show a real frame as it is (t <= 0 -> older one, t >= 1 -> newer one); false: synthesize(t)
};

// ---- fixed multiplier ---------------------------------------------------------------------------------------------------
inline int clampMultiplier(int n) { return n < 1 ? 1 : (n > kMaxMultiplier ? kMaxMultiplier : n); }

// Steps to run when a new source frame has just arrived: generated frames t = j/N spaced P/N apart (the first one right away),
// then the real frame itself. x1 = just the real frame.
inline std::vector<Step> fixedPlan(int n, double P) {
  n = clampMultiplier(n);
  std::vector<Step> v;
  for (int j = 1; j < n; j++) v.push_back({(j - 1) * P / n, (double)j / n, false});
  v.push_back({(n - 1) * P / n, 1.0, true});
  return v;
}
inline double fixedAddedDelay(int n, double P) { n = clampMultiplier(n); return P * (1.0 - 1.0 / n); }

// ---- source period + jitter estimate --------------------------------------------------------------------------------------
class PeriodEstimator {
 public:
  // call with the arrival time of every NEW source frame; returns true once the estimate is usable
  bool add(double t) {
    if (!have_) { last_ = t; have_ = true; return false; }
    const double dt = t - last_;
    last_ = t;
    if (dt <= 1e-6) return ready();
    if (n_ == 0) { p_ = dt; dev_ = 0; n_ = 1; return false; }
    // ignore stalls and wildly different readings (more than 30 % off), but follow a real rate change once 4 in a row agree
    // that the rate moved (the new rate is taken from the 4th reading)
    if (std::fabs(dt - p_) > 0.3 * p_) {
      if (++odd_ >= 4) { p_ = dt; dev_ = 0; odd_ = 0; }
      return ready();
    }
    odd_ = 0;
    const double a = n_ < 8 ? 1.0 / (n_ + 1) : 0.1;
    dev_ += a * (std::fabs(dt - p_) - dev_);
    p_ += a * (dt - p_);
    n_++;
    return ready();
  }
  bool ready() const { return n_ >= 3; }
  double period() const { return p_; }
  double fps() const { return p_ > 0 ? 1.0 / p_ : 0.0; }
  double jitter() const { return dev_; }     // mean absolute deviation of the interval
  void reset() { *this = PeriodEstimator(); }

 private:
  double p_ = 0, dev_ = 0, last_ = 0;
  int n_ = 0, odd_ = 0;
  bool have_ = false;
};

// ---- adaptive target FPS --------------------------------------------------------------------------------------------------
// Keeps the arrival times of the two newest source frames; every output tick asks at(tau).
class AdaptiveClock {
 public:
  void onSource(double t) {
    prev_ = cur_;
    cur_ = t;
    count_++;
    est_.add(t);
  }
  bool ready() const { return count_ >= 2 && est_.ready(); }
  // how far behind real time the shown picture is: one source period plus a margin that follows the measured jitter (max P/4)
  double delay() const {
    const double P = est_.period();
    return P + std::min(2.0 * est_.jitter(), 0.25 * P);
  }
  // the decision for an output tick at time tau. Never extrapolates (holds the newer real frame while the source is late) and
  // the content time it returns never goes backwards, even while the delay estimate wobbles.
  Step at(double tau, double snap = 0.04) {
    Step s;
    if (!ready()) { s.t = 1; s.real = true; return s; }
    const double span = cur_ - prev_;
    if (span <= 1e-6) { s.t = 1; s.real = true; return s; }
    double c = std::max(tau - delay(), lastContent_);
    c = std::min(cur_, std::max(prev_, c));
    lastContent_ = c;
    double t = (c - prev_) / span;
    if (t >= 1.0 - snap) t = 1.0;
    else if (t <= snap) t = 0.0;
    s.t = t;
    s.real = t <= 0.0 || t >= 1.0;
    return s;
  }
  double contentTime() const { return lastContent_; }     // content time chosen by the last at()
  double period() const { return est_.period(); }
  double fps() const { return est_.fps(); }
  double previous() const { return prev_; }
  double current() const { return cur_; }
  void reset() { *this = AdaptiveClock(); }

 private:
  PeriodEstimator est_;
  double prev_ = 0, cur_ = 0, lastContent_ = -1e18;
  int count_ = 0;
};

// ---- choosing the schedule ----------------------------------------------------------------------------------------------------
struct Schedule {
  enum Kind { Off, Fixed, Adaptive } kind = Off;
  int n = 1;                       // multiplier for Fixed
  double outputFps = 0;            // what the screen will get (source fps * n for Fixed, the target for Adaptive)
};

// srcFps: measured source rate. targetFps <= 0 -> fixed multiplier `multiplier` is used as asked.
inline Schedule chooseSchedule(double srcFps, double targetFps, int multiplier) {
  Schedule s;
  if (targetFps <= 0) {
    s.n = clampMultiplier(multiplier);
    s.kind = s.n > 1 ? Schedule::Fixed : Schedule::Off;
    s.outputFps = srcFps * s.n;
    return s;
  }
  const double r = srcFps > 0 ? targetFps / srcFps : 1.0;
  if (r < 1.05) { s.kind = Schedule::Off; s.n = 1; s.outputFps = srcFps; return s; }
  const int rn = (int)std::floor(r + 0.5);
  if (rn >= 2 && rn <= kMaxMultiplier && std::fabs(r - rn) <= 0.04 * rn) {
    s.kind = Schedule::Fixed; s.n = rn; s.outputFps = srcFps * rn;
    return s;
  }
  s.kind = Schedule::Adaptive;
  s.n = 1;
  s.outputFps = targetFps;
  return s;
}

// FPS limiter: the schedule never shows more than `limit` frames per second (0 = no limit). This limits what AETHERFRAME SHOWS;
// a program outside the game cannot limit how many frames the game itself renders.
inline Schedule chooseScheduleLimited(double srcFps, double targetFps, int multiplier, double limit) {
  const Schedule s = chooseSchedule(srcFps, targetFps, multiplier);
  if (limit <= 0 || s.outputFps <= limit * 1.01) return s;
  return chooseSchedule(srcFps, limit, multiplier);      // at or below the source rate this is pass-through: frameDue() then thins real frames
}
// pass-through under a limit: true when the next real frame may be shown. `due` keeps the clock between calls.
inline bool frameDue(double now, double limit, double& due) {
  if (limit <= 0) return true;
  const double step = 1.0 / limit;
  if (now + 0.1 * step < due) return false;
  due = (now - due > step ? now : due) + step;
  return true;
}

// expected extra delay (seconds) of a schedule, not counting GPU processing time
inline double addedDelay(const Schedule& s, double P, double adaptiveDelay) {
  switch (s.kind) {
    case Schedule::Off: return 0.0;
    case Schedule::Fixed: return fixedAddedDelay(s.n, P);
    default: return adaptiveDelay;
  }
}

// When the game and AETHERFRAME share ONE graphics card, the worst case is a game that is limited by that card: every source frame then costs
// the game's own GPU time plus AETHERFRAME's work, so the source rate drops. (A game limited by the CPU leaves idle GPU time and does better.)
//   gameFps  : what the game reaches alone
//   costMs   : GPU time AETHERFRAME needs per source frame (analysis + (mult-1) generated frames), measured by the self-test
struct SharedGpuEstimate {
  double sourceFps = 0;   // source frame rate with AETHERFRAME running
  double outputFps = 0;   // what is shown
  bool gain = false;      // output rate above what the game reached alone
};
inline SharedGpuEstimate sharedGpuEstimate(double gameFps, double costMs, int mult) {
  SharedGpuEstimate e;
  if (!(gameFps > 0) || !(costMs >= 0) || mult < 1) return e;
  e.sourceFps = 1000.0 / (1000.0 / gameFps + costMs);
  e.outputFps = e.sourceFps * mult;
  e.gain = e.outputFps > gameFps * 1.05;
  return e;
}

// GPU time AETHERFRAME needs per captured frame, from the measured stage times (ms):
//   analysis, projection : once per captured frame
//   perGenerated         : every generated frame (flows + warp/blend + its motion blur)
//   upscale              : every shown frame
//   realBlur             : motion blur of the captured frame itself (0 when motion blur is off); it is shown once per captured frame
//   shownPerSource       : shown frames per captured frame (1 = nothing generated)
inline double gpuCostPerSource(double analysis, double projection, double perGenerated, double upscale, double realBlur, double shownPerSource) {
  const double n = shownPerSource < 1.0 ? 1.0 : shownPerSource;
  return analysis + projection + (n - 1.0) * perGenerated + n * upscale + realBlur;
}

}  // namespace pacing
}  // namespace ae
