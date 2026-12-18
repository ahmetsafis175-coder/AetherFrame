// layout.h -- plain geometry for "capture the game window, scale it up, show it on the monitor". Header only, no Windows types,
// so the rules are unit-tested on the CPU.
#pragma once
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace ae {

struct IRect {
  int l = 0, t = 0, r = 0, b = 0;
  int w() const { return r - l; }
  int h() const { return b - t; }
  bool empty() const { return r <= l || b <= t; }
};

inline IRect intersectRect(const IRect& a, const IRect& c) {
  IRect o;
  o.l = std::max(a.l, c.l); o.t = std::max(a.t, c.t); o.r = std::min(a.r, c.r); o.b = std::min(a.b, c.b);
  if (o.r < o.l) o.r = o.l;
  if (o.b < o.t) o.b = o.t;
  return o;
}

// The part of a game window to capture. client = the window's client area in desktop coordinates, monitor = the captured monitor
// in desktop coordinates. rel = that part relative to the monitor's top-left corner, with an even width and height (>= 64).
// A window that sticks out of the monitor is cut to the visible part.
inline bool captureRegion(const IRect& client, const IRect& monitor, IRect& rel, std::string& err) {
  const IRect in = intersectRect(client, monitor);
  if (in.empty()) { err = "the game window is not on the selected monitor"; return false; }
  int w = in.w() & ~1, h = in.h() & ~1;
  if (w < 64 || h < 64) { err = "the game window is too small (" + std::to_string(in.w()) + "x" + std::to_string(in.h()) + "); the minimum is 64x64"; return false; }
  rel.l = in.l - monitor.l;
  rel.t = in.t - monitor.t;
  rel.r = rel.l + w;
  rel.b = rel.t + h;
  return true;
}

// Which graphics card should do the work? The strongest real one = the most dedicated memory; a software renderer never; on a tie the
// first one. -1 when there is no real card (the caller then falls back to card 0).
struct CardInfo {
  unsigned long long vramMB = 0;
  bool software = false;
};
inline int pickBestCard(const std::vector<CardInfo>& cards) {
  int best = -1;
  for (size_t i = 0; i < cards.size(); i++) {
    if (cards[i].software) continue;
    if (best < 0 || cards[i].vramMB > cards[(size_t)best].vramMB) best = (int)i;
  }
  return best;
}

// Index of the monitor that holds the centre of r, or -1.
inline int monitorIndexContaining(const std::vector<IRect>& monitors, const IRect& r) {
  const int cx = (r.l + r.r) / 2, cy = (r.t + r.b) / 2;
  for (size_t k = 0; k < monitors.size(); k++)
    if (cx >= monitors[k].l && cx < monitors[k].r && cy >= monitors[k].t && cy < monitors[k].b) return (int)k;
  return -1;
}

// The monitor belongs to one card and the work runs on another (typical laptop: Intel owns the screen, the strong card has none).
inline bool needsCardBridge(int monitorCard, int workCard) { return monitorCard != workCard; }

// Largest size that fits into maxW x maxH with the aspect ratio of w x h. Within 1 % of the screen's own aspect ratio the picture
// is stretched to the whole screen (1366x768 on a 1920x1080 monitor, ...) instead of leaving a thin strip.
inline void fitInside(int w, int h, int maxW, int maxH, int& outW, int& outH) {
  if (w < 1 || h < 1) { outW = maxW; outH = maxH; return; }
  const double a = (double)w / h, m = (double)maxW / maxH;
  if (std::fabs(a - m) < 0.01 * m) { outW = maxW; outH = maxH; return; }
  const double s = std::min((double)maxW / w, (double)maxH / h);
  outW = std::max(1, std::min(maxW, (int)std::lround(w * s)));
  outH = std::max(1, std::min(maxH, (int)std::lround(h * s)));
}

inline IRect centeredIn(const IRect& monitor, int w, int h) {
  IRect o;
  o.l = monitor.l + (monitor.w() - w) / 2;
  o.t = monitor.t + (monitor.h() - h) / 2;
  o.r = o.l + w;
  o.b = o.t + h;
  return o;
}

}  // namespace ae
