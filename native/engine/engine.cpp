#include "engine.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ae {

static Params dims(const Img& d);

Engine::Engine(Backend& be, const Config& cfg) : be_(be), cfg_(cfg) {
  if (cfg_.W < 64 || cfg_.H < 64) throw std::runtime_error("AETHERFRAME: frame too small");
  if (cfg_.flowFactor < 1) cfg_.flowFactor = 1;
  fw_ = cfg_.W / cfg_.flowFactor;
  fh_ = cfg_.H / cfg_.flowFactor;
  if (fw_ < 32 || fh_ < 32) throw std::runtime_error("AETHERFRAME: flow resolution below 32 px; lower flowFactor");

  // --- Lucas-Kanade pyramid: same level-count rule as the Python reference
  int n = std::max(1, std::min(cfg_.maxLevels, (int)std::log2((double)std::min(fh_, fw_) / cfg_.minCoarse) + 1));
  lv_.resize(n);
  for (int l = 0; l < n; l++) {
    Level& L = lv_[l];
    L.w = l == 0 ? fw_ : (lv_[l - 1].w + 1) / 2;
    L.h = l == 0 ? fh_ : (lv_[l - 1].h + 1) / 2;
    for (int k = 0; k < 2; k++) L.g[k] = tex(L.w, L.h);
    for (int d = 0; d < 2; d++)
      for (int k = 0; k < 2; k++) L.flow[d][k] = tex(L.w, L.h);
    Scratch& s = L.s;
    Img* all[] = {&s.warp, &s.prodA, &s.prodB, &s.tmpA, &s.tmpB, &s.blA, &s.blB, &s.solve, &s.smooth, &s.smTmp, &s.smBl, &s.mix};
    for (Img* im : all) *im = tex(L.w, L.h);
  }
  // scene-cut thumbnails: about 64 px wide boxes-averages of the colour frame (like Python's INTER_AREA 64x36)
  thumbFactor_ = std::max(1, cfg_.W / 64);
  for (int k = 0; k < 2; k++) thumb_[k] = tex(cfg_.W / thumbFactor_, cfg_.H / thumbFactor_);
  cutBuf_ = be_.newBuf(1 + thumb_[0].h);

  staticMask_ = tex(cfg_.W, cfg_.H);
  staticTmp_ = tex(cfg_.W, cfg_.H);
  staticAux_ = tex(cfg_.W, cfg_.H);
  for (int k = 0; k < 2; k++) staticHist_[k] = tex(cfg_.W, cfg_.H, Fmt::RGBA8);

  // --- synthesis scratch (flow resolution)
  wt_ = tex(fw_, fh_);
  ftm_ = tex(fw_, fh_);
  valid_ = tex(fw_, fh_);
  ft_ = tex(fw_, fh_);
  cues_ = tex(fw_, fh_);
  ftT_ = tex(fw_, fh_);
  cuesT_ = tex(fw_, fh_);
  num_ = be_.newBuf(fw_ * fh_ * 4);
  den_ = be_.newBuf(fw_ * fh_);
  // push-pull pyramid: up to ppLevels pyrDowns, stop when the smaller side drops below 4
  std::vector<std::pair<int, int>> dims{{fw_, fh_}};
  while ((int)dims.size() - 1 < cfg_.ppLevels && std::min(dims.back().first, dims.back().second) >= 4)
    dims.push_back({(dims.back().first + 1) / 2, (dims.back().second + 1) / 2});
  ppN_.resize(dims.size());
  ppD_.resize(dims.size());
  ppE_.resize(dims.size());
  for (size_t l = 0; l < dims.size(); l++) {
    if (l == 0) { ppN_[0] = ftm_; ppD_[0] = valid_; ppE_[0] = ft_; continue; }
    ppN_[l] = tex(dims[l].first, dims[l].second);
    ppD_[l] = tex(dims[l].first, dims[l].second);
    ppE_[l] = tex(dims[l].first, dims[l].second);
  }
  out_ = tex(cfg_.W, cfg_.H, Fmt::RGBA8);
  blit_ = tex(cfg_.W, cfg_.H, Fmt::RGBA8);
  if (cfg_.motionBlur > 0.f) mb_ = tex(cfg_.W, cfg_.H, Fmt::RGBA8);
}

Img Engine::tex(int w, int h, Fmt f) {
  Img i;
  i.w = w;
  i.h = h;
  i.id = be_.newTex(w, h, f);
  return i;
}

Img Engine::newInput() { return tex(cfg_.W, cfg_.H, Fmt::BGRA8); }

const Img& Engine::blit(const Img& frame) {
  Bind b;
  b.t[0] = frame.id;
  b.u[0] = blit_.id;
  go(K::blit, b, dims(blit_));
  return blit_;
}

void Engine::go(K k, const Bind& b, const Params& p) {
  stats_.dispatches++;
  stats_.perKernel[(int)k]++;
  be_.dispatch(k, b, p);
}

static Params dims(const Img& d) {
  Params p;
  p.dim[0] = d.w;
  p.dim[1] = d.h;
  return p;
}

void Engine::clear(Buf buf, int n) {
  Bind b;
  b.b[0] = buf;
  Params p;
  p.dim[0] = 4096;
  p.dim[1] = (n + 4095) / 4096;
  p.i[0] = n;
  go(K::clear_buf, b, p);
}

void Engine::blur(const Img& src, const Img& tmp, const Img& dst, int table) {
  Bind b;
  Params p = dims(src);
  p.i[0] = table;
  b.t[0] = src.id;
  b.u[0] = tmp.id;
  go(K::blur_h, b, p);
  b = Bind();
  b.t[0] = tmp.id;
  b.u[0] = dst.id;
  go(K::blur_v, b, p);
}

// One refinement step at one pyramid level (11 dispatches). Mirrors AetherFlow._step in flow.py.
void Engine::lkStep(Level& L, const Img& A, const Img& B, const Img& flowIn, const Img& flowOut) {
  Scratch& s = L.s;
  Bind b;
  Params p = dims(A);
  // warp B by the current flow
  b.t[0] = B.id; b.t[1] = flowIn.id; b.u[0] = s.warp.id;
  go(K::lk_warp, b, p);
  // gradient products (structure tensor terms and right-hand side)
  b = Bind();
  b.t[0] = A.id; b.t[1] = s.warp.id; b.u[0] = s.prodA.id; b.u[1] = s.prodB.id;
  go(K::lk_prod, b, p);
  blur(s.prodA, s.tmpA, s.blA, cfg_.lkWindow);
  blur(s.prodB, s.tmpB, s.blB, cfg_.lkWindow);
  // Newton step + confidence
  b = Bind();
  p = dims(A);
  p.f[0] = cfg_.lkReg; p.f[1] = cfg_.lkConfK; p.f[2] = cfg_.lkMaxStep;
  b.t[0] = s.blA.id; b.t[1] = s.blB.id; b.t[2] = flowIn.id; b.u[0] = s.solve.id; b.u[1] = s.smooth.id;
  go(K::lk_solve, b, p);
  // confidence-weighted smoothing, then 3x3 median
  blur(s.smooth, s.smTmp, s.smBl, cfg_.lkWindow);
  b = Bind();
  p = dims(A);
  b.t[0] = s.solve.id; b.t[1] = s.smBl.id; b.u[0] = s.mix.id;
  go(K::lk_mix, b, p);
  b = Bind();
  b.t[0] = s.mix.id; b.u[0] = flowOut.id;
  go(K::median3, b, p);
}

// pixel-identical flags of this pair (staticAux_) and of the previous one (staticHist_), then the history moves on
void Engine::staticDiff(const Img& f0, const Img& f1) {
  Bind b;
  Params p = dims(staticMask_);
  p.f[0] = cfg_.hudProtect ? cfg_.staticThr : -1.f;       // -1: no difference is small enough, so nothing is ever flagged
  p.f[1] = histValid_ ? 1.f : 0.f;
  p.f[2] = cfg_.staticEdge;
  p.f[3] = cfg_.hudProtect ? cfg_.staticRidge : 0.f;
  b.t[0] = f0.id; b.t[1] = f1.id; b.t[2] = staticHist_[histCur_].id;
  b.u[0] = staticAux_.id; b.u[1] = staticHist_[1 - histCur_].id;
  go(K::static_diff, b, p);
  histCur_ = 1 - histCur_;
  histValid_ = true;
}

void Engine::primeStatic(const Img& f0, const Img& f1) {
  be_.beginStage("static");
  staticDiff(f0, f1);
  be_.endStage();
}

void Engine::analyze(const Img& f0, const Img& f1) {
  const int n = (int)lv_.size();
  refValid_ = false;                                   // a new source pair: the cached flow projection is stale
  // ---- static (HUD) mask at full resolution -------------------------------------------------------------
  be_.beginStage("static");
  {
    staticDiff(f0, f1);
    if (cfg_.staticDilate > 0) {
      for (int pass = 0; pass < 2; pass++) {              // square max filter (h then v), then keep the rim pixels that changed only moderately
        Bind c;
        Params q = dims(staticMask_);
        q.i[0] = pass == 0 ? 1 : 0; q.i[1] = pass == 0 ? 0 : 1; q.i[2] = cfg_.staticDilate; q.i[3] = pass;
        c.t[0] = (pass == 0 ? staticAux_ : staticTmp_).id; c.u[0] = (pass == 0 ? staticTmp_ : staticMask_).id;
        go(K::static_dilate, c, q);
      }
      Bind g;
      Params q = dims(staticMask_);
      q.f[0] = cfg_.staticRimMax; q.f[1] = cfg_.staticCluster;
      g.t[0] = staticAux_.id; g.t[1] = staticMask_.id; g.u[0] = staticTmp_.id;
      go(K::static_gate, g, q);
      blur(staticTmp_, staticAux_, staticMask_, 1);
    } else {
      blur(staticAux_, staticTmp_, staticMask_, 1);
    }
  }
  be_.endStage();

  // ---- luminance pyramids ------------------------------------------------------------------------
  be_.beginStage("gray");
  for (int k = 0; k < 2; k++) {
    Bind b;
    Params p = dims(lv_[0].g[k]);
    p.i[0] = cfg_.flowFactor;
    b.t[0] = (k == 0 ? f0 : f1).id;
    b.u[0] = lv_[0].g[k].id;
    go(K::luma_down, b, p);
    for (int l = 1; l < n; l++) {
      Bind c;
      Params q = dims(lv_[l].g[k]);
      q.dim2[0] = lv_[l - 1].w;
      q.dim2[1] = lv_[l - 1].h;
      c.t[0] = lv_[l - 1].g[k].id;
      c.u[0] = lv_[l].g[k].id;
      go(K::pyr_down, c, q);
    }
  }
  be_.endStage();

  // ---- bidirectional coarse-to-fine flow ---------------------------------------------------------------
  be_.beginStage("flow");
  for (int dir = 0; dir < 2; dir++) {
    const int a = dir, bI = 1 - dir;     // dir 0: F01 (A=f0, B=f1), dir 1: F10
    Img prev;
    for (int l = n - 1; l >= 0; l--) {
      Level& L = lv_[l];
      Bind b;
      Params p = dims(L.flow[dir][0]);
      b.u[0] = L.flow[dir][0].id;
      if (l == n - 1) {
        go(K::fill, b, p);                 // zero flow at the coarsest level
      } else {
        b.t[0] = prev.id;
        p.dim2[0] = lv_[l + 1].w;
        p.dim2[1] = lv_[l + 1].h;
        p.f[0] = 2.0f;
        go(K::flow_up, b, p);
      }
      int cur = 0;
      auto cand = [&]() {
        Bind c;
        Params q = dims(L.flow[dir][cur]);
        q.f[0] = cfg_.candLambda; q.i[0] = cfg_.candD1; q.i[1] = cfg_.candD2;
        c.t[0] = L.g[a].id; c.t[1] = L.g[bI].id; c.t[2] = L.flow[dir][cur].id; c.u[0] = L.flow[dir][1 - cur].id;
        go(K::flow_cand, c, q);
        cur = 1 - cur;
      };
      if (l < n - 1 && ((cfg_.candMask >> l) & 1)) cand();
      const int iters = cfg_.itersFine + std::min(l, cfg_.itersCoarse - cfg_.itersFine);
      for (int it = 0; it < iters; it++) {
        if (it > 0 && l < n - 1 && ((cfg_.candMask >> (8 + l)) & 1)) cand();
        lkStep(L, L.g[a], L.g[bI], L.flow[dir][cur], L.flow[dir][1 - cur]);
        cur = 1 - cur;
      }
      if ((cfg_.candMask >> 16) & 1) { if (l == 0) cand(); }
      prev = L.flow[dir][cur];
    }
    (dir == 0 ? f01_ : f10_) = prev;
  }
  be_.endStage();

  // ---- scene-cut flag -------------------------------------------------------------------------------
  be_.beginStage("cut");
  if (cfg_.detectCuts) {
    for (int k = 0; k < 2; k++) {
      Bind b;
      Params p = dims(thumb_[k]);
      p.i[0] = thumbFactor_;
      b.t[0] = (k == 0 ? f0 : f1).id; b.u[0] = thumb_[k].id;
      go(K::thumb_down, b, p);
    }
    Bind b;
    b.t[0] = thumb_[0].id; b.t[1] = thumb_[1].id; b.b[2] = cutBuf_;
    Params p;
    p.dim[0] = thumb_[0].h; p.dim[1] = 1;
    p.dim2[0] = thumb_[0].w; p.dim2[1] = thumb_[0].h;
    go(K::cut_rows, b, p);
    Params q;
    q.dim[0] = 1; q.dim[1] = 1;
    q.dim2[0] = thumb_[0].w; q.dim2[1] = thumb_[0].h;
    q.i[0] = thumb_[0].h;
    q.f[0] = cfg_.cutThr;
    Bind c;
    c.b[2] = cutBuf_;
    go(K::cut_final, c, q);
  } else {
    clear(cutBuf_, 1 + thumb_[0].h);
  }
  be_.endStage();
}

void Engine::buildProjection(float t) {
  const Level& L0 = lv_[0];
  // ---- flow projection to time t ---------------------------------------------------------------------------
  be_.beginStage("project");
  {
    Bind b;
    Params p = dims(wt_);
    p.f[0] = cfg_.splatAlpha; p.f[1] = cfg_.splatGamma; p.f[2] = cfg_.edgeMargin;
    b.t[0] = L0.g[0].id; b.t[1] = L0.g[1].id; b.t[2] = f01_.id; b.t[3] = f10_.id; b.u[0] = wt_.id;
    go(K::proj_weight, b, p);
  }
  clear(num_, fw_ * fh_ * 4);
  clear(den_, fw_ * fh_);
  {
    Bind b;
    Params p = dims(wt_);
    p.f[0] = t;
    b.t[0] = f01_.id; b.t[1] = f10_.id; b.t[2] = wt_.id; b.b[0] = num_; b.b[1] = den_;
    go(K::splat, b, p);
    Bind c;
    Params q = dims(wt_);
    q.f[0] = cfg_.validThr;
    c.b[0] = num_; c.b[1] = den_; c.u[0] = ftm_.id; c.u[1] = valid_.id;
    go(K::splat_resolve, c, q);
  }
  be_.endStage();

  // ---- push-pull hole filling ------------------------------------------------------------------------------
  be_.beginStage("pushpull");
  const int top = (int)ppN_.size() - 1;
  for (int l = 1; l <= top; l++) {
    for (int k = 0; k < 2; k++) {
      const Img& src = (k == 0 ? ppN_ : ppD_)[l - 1];
      const Img& dst = (k == 0 ? ppN_ : ppD_)[l];
      Bind b;
      Params p = dims(dst);
      p.dim2[0] = src.w; p.dim2[1] = src.h;
      b.t[0] = src.id; b.u[0] = dst.id;
      go(K::pyr_down, b, p);
    }
  }
  {
    Bind b;
    Params p = dims(ppE_[top]);
    b.t[0] = ppN_[top].id; b.t[1] = ppD_[top].id; b.u[0] = ppE_[top].id;
    go(K::pp_top, b, p);
  }
  for (int l = top - 1; l >= 0; l--) {
    Bind b;
    Params p = dims(ppE_[l]);
    p.dim2[0] = ppE_[l + 1].w; p.dim2[1] = ppE_[l + 1].h;
    b.t[0] = ppE_[l + 1].id; b.t[1] = ppN_[l].id; b.t[2] = ppD_[l].id; b.u[0] = ppE_[l].id;
    go(K::pp_up, b, p);
  }
  be_.endStage();

  // ---- occlusion cues -------------------------------------------------------------------------------------
  be_.beginStage("cues");
  {
    Bind b;
    Params p = dims(cues_);
    b.t[0] = f01_.id; b.t[1] = f10_.id; b.t[2] = ft_.id; b.u[0] = cues_.id;
    go(K::occl_cues, b, p);
  }
  be_.endStage();
  refValid_ = true;
  tRef_ = t;
}

void Engine::synthesize(const Img& f0, const Img& f1, float t) {
  // ---- projected flows + cues for time t ----------------------------------------------------------------------
  if (!cfg_.reuseProjection) {
    buildProjection(t);
    curFt_ = &ft_; curCues_ = &cues_;
  } else {
    if (!refValid_) buildProjection(cfg_.refTime);      // the first generated frame of a source pair pays for it; the others only derive
    if (std::fabs(t - tRef_) < 1e-4f) {
      curFt_ = &ft_; curCues_ = &cues_;
    } else {
      be_.beginStage("advect");
      Bind b;
      Params p = dims(ftT_);
      p.f[0] = tRef_; p.f[1] = t;
      b.t[0] = ft_.id; b.t[1] = cues_.id; b.u[0] = ftT_.id; b.u[1] = cuesT_.id;
      go(K::proj_advect, b, p);
      be_.endStage();
      curFt_ = &ftT_; curCues_ = &cuesT_;
    }
  }

  // ---- final warp/blend at full resolution --------------------------------------------------------------------
  be_.beginStage("synth");
  {
    Bind b;
    Params p = dims(out_);
    p.dim2[0] = fw_; p.dim2[1] = fh_;
    p.f[0] = t; p.f[1] = cfg_.occlSigma; p.f[2] = cfg_.edgeMargin * (float)out_.w / (float)fw_; p.f[3] = cfg_.staticReject;
    p.i[0] = cfg_.sharpWarp ? 1 : 0;
    b.t[0] = f0.id; b.t[1] = f1.id; b.t[2] = curFt_->id; b.t[3] = curCues_->id; b.t[4] = staticMask_.id;
    b.b[2] = cutBuf_; b.u[0] = out_.id;
    go(K::synth, b, p);
  }
  be_.endStage();
}

const Img& Engine::blurWith(const Img& pic, const Img& flow, int projected, float shownPerSource) {
  if (mb_.id == kNone) return pic;
  be_.beginStage("blur");
  Bind b;
  Params p = dims(mb_);
  p.dim2[0] = fw_; p.dim2[1] = fh_;
  p.f[0] = std::min(1.f, cfg_.motionBlur) / std::max(1.f, shownPerSource);
  p.i[0] = projected;
  b.t[0] = pic.id; b.t[1] = flow.id; b.t[4] = staticMask_.id;
  b.b[2] = cutBuf_; b.u[0] = mb_.id;
  go(K::mblur, b, p);
  be_.endStage();
  return mb_;
}

const Img& Engine::blurGenerated(float shownPerSource) { return blurWith(out_, curFt_ ? *curFt_ : ft_, 1, shownPerSource); }
const Img& Engine::blurReal(const Img& frame, bool newer, float shownPerSource) { return blurWith(frame, newer ? f10_ : f01_, 0, shownPerSource); }

}  // namespace ae
