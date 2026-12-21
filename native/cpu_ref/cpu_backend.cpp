// The kernel source is compiled as C++ here, so every kernel in shaders/aether_kernels.hlsl runs unchanged.
#include "cpu_backend.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>

#include "hlsl_shim.h"
#include "../engine/engine.h"

// ---- the globals the kernels expect (cbuffer + slots) -------------------------------------------------------------
long long g_oob_loads = 0;
long long g_rd_bytes = 0, g_wr_bytes = 0, g_buf_ops = 0;
Texture2D<float4> T0, T1, T2, T3, T4;
RWTexture2D<float4> U0, U1;
RWStructuredBuffer<int> B0, B1, B2;
int2 gDim, gDim2;
float4 gF;
int4 gI;

#include "../shaders/aether_kernels.hlsl"
#include "../shaders/aether_ai.hlsl"

namespace ae {

static double nowMs() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

long long CpuBackend::oobAccesses() const { return g_oob_loads; }

Tex CpuBackend::newTex(int w, int h, Fmt fmt) {
  T t;
  t.w = w; t.h = h; t.f = fmt;
  t.d.assign((size_t)w * h * (fmt == Fmt::F32x4 ? 16 : 4), 0);
  tex_.push_back(std::move(t));
  return (Tex)tex_.size() - 1;
}
Buf CpuBackend::newBuf(int nInts) {
  buf_.emplace_back((size_t)nInts, 0);
  return (Buf)buf_.size() - 1;
}
bool CpuBackend::stageTimes(std::vector<std::pair<std::string, double>>& out) {
  out.assign(stageMs_.begin(), stageMs_.end());
  return true;
}

void CpuBackend::upload(Tex t, const void* src, int rowBytes) {
  T& x = tex_[t];
  const int bpp = x.f == Fmt::F32x4 ? 16 : 4;
  for (int y = 0; y < x.h; y++) std::memcpy(&x.d[(size_t)y * x.w * bpp], (const unsigned char*)src + (size_t)y * rowBytes, (size_t)x.w * bpp);
}
void CpuBackend::download(Tex t, void* dst, int rowBytes) {
  T& x = tex_[t];
  const int bpp = x.f == Fmt::F32x4 ? 16 : 4;
  for (int y = 0; y < x.h; y++) std::memcpy((unsigned char*)dst + (size_t)y * rowBytes, &x.d[(size_t)y * x.w * bpp], (size_t)x.w * bpp);
}
void CpuBackend::beginStage(const char* name) { stage_ = name; stageT0_ = nowMs(); rd0_ = g_rd_bytes; wr0_ = g_wr_bytes; bo0_ = g_buf_ops; }
void CpuBackend::endStage() {
  stageMs_[stage_] += nowMs() - stageT0_;
  stageRdMB_[stage_] += (double)(g_rd_bytes - rd0_) / 1048576.0;
  stageWrMB_[stage_] += (double)(g_wr_bytes - wr0_) / 1048576.0;
  stageBufM_[stage_] += (double)(g_buf_ops - bo0_) / 1.0e6;
}

static int shimFmt(Fmt f) { return f == Fmt::F32x4 ? SHIM_F32X4 : (f == Fmt::BGRA8 ? SHIM_BGRA8 : SHIM_RGBA8); }

void CpuBackend::dispatch(K k, const Bind& b, const Params& p) {
  // a texture may not be read and written by the same dispatch (illegal on D3D11, and a real hazard on any GPU)
  for (int u = 0; u < 2; u++) {
    if (b.u[u] < 0) continue;
    for (int t = 0; t < 5; t++)
      if (b.t[t] == b.u[u]) throw std::runtime_error(std::string("SRV/UAV alias in kernel ") + kernelName(k));
  }
  if (b.u[0] >= 0 && b.u[0] == b.u[1]) throw std::runtime_error(std::string("two UAV slots alias in kernel ") + kernelName(k));

  Texture2D<float4>* ts[5] = {&T0, &T1, &T2, &T3, &T4};
  for (int i = 0; i < 5; i++) {
    if (b.t[i] < 0) { ts[i]->data = nullptr; ts[i]->w = ts[i]->h = 0; continue; }
    T& x = tex_[b.t[i]];
    ts[i]->data = x.d.data(); ts[i]->w = x.w; ts[i]->h = x.h; ts[i]->fmt = shimFmt(x.f);
  }
  RWTexture2D<float4>* us[2] = {&U0, &U1};
  for (int i = 0; i < 2; i++) {
    if (b.u[i] < 0) { us[i]->data = nullptr; us[i]->w = us[i]->h = 0; continue; }
    T& x = tex_[b.u[i]];
    us[i]->data = x.d.data(); us[i]->w = x.w; us[i]->h = x.h; us[i]->fmt = shimFmt(x.f);
  }
  RWStructuredBuffer<int>* bs[3] = {&B0, &B1, &B2};
  for (int i = 0; i < 3; i++) {
    if (b.b[i] < 0) { bs[i]->data = nullptr; bs[i]->n = 0; continue; }
    bs[i]->data = buf_[b.b[i]].data(); bs[i]->n = (int)buf_[b.b[i]].size();
  }
  gDim = int2(p.dim[0], p.dim[1]);
  gDim2 = int2(p.dim2[0], p.dim2[1]);
  gF = float4(p.f[0], p.f[1], p.f[2], p.f[3]);
  gI = int4(p.i[0], p.i[1], p.i[2], p.i[3]);

  const double t0 = nowMs();
  switch (k) {
#define X(n) case K::n: for (int y = 0; y < gDim.y; y++) for (int x = 0; x < gDim.x; x++) k_##n(int2(x, y)); break;
    AE_KERNEL_LIST(X)
#undef X
    default: throw std::runtime_error("unknown kernel");
  }
  kernelMs_[kernelName(k)] += nowMs() - t0;
}

// ---------------------------------------------------------------------------------------------------------------
int cpuUnitTests() {
  int fails = 0;
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> U(-3.f, 3.f);
  // med9 against a brute-force median (random data + many ties)
  for (int it = 0; it < 200000; it++) {
    float v[9], w[9];
    for (int i = 0; i < 9; i++) { v[i] = (it % 3 == 0) ? (float)(int)(U(rng)) : U(rng); w[i] = v[i]; }
    std::sort(w, w + 9);
    float m = med9(v);
    if (m != w[4]) { if (fails < 5) std::printf("med9 mismatch\n"); fails++; }
  }
  // reflect-101 against cv2.BORDER_REFLECT_101 semantics
  const int n = 5;
  const int expect[] = {2, 1, 0, 1, 2, 3, 4, 3, 2};   // i = -2 .. 6
  for (int i = -2; i <= 6; i++)
    if (r101(i, n) != expect[i + 2]) { std::printf("r101(%d,%d)=%d expected %d\n", i, n, r101(i, n), expect[i + 2]); fails++; }
  if (r101(0, 1) != 0 || r101(-3, 2) != 1) fails++;
  // Gaussian tables sum to one
  float s2 = 0, s7 = 0;
  for (int i = 0; i < 17; i++) s2 += G_SIGMA2[i];
  for (int i = 0; i < 7; i++) s7 += G_SIGMA07[i];
  if (std::fabs(s2 - 1.f) > 1e-6f || std::fabs(s7 - 1.f) > 1e-6f) { std::printf("gaussian tables do not sum to 1\n"); fails++; }
  // Flow Scale mapping
  const int pct[] = {100, 50, 33, 25, 20, 17, 12, 1}, fac[] = {1, 2, 3, 4, 5, 6, 8, 8};
  for (int i = 0; i < 8; i++)
    if (flowFactorFromPercent(pct[i]) != fac[i]) { std::printf("flowFactorFromPercent(%d)=%d expected %d\n", pct[i], flowFactorFromPercent(pct[i]), fac[i]); fails++; }
  if (flowFactorFromPercent(0) != 8 || flowFactorFromPercent(500) != 1) { std::printf("flowFactorFromPercent clamp\n"); fails++; }
  if (autoFlowFactor(1920, 1080) != 4 || autoFlowFactor(640, 360) != 1 || autoFlowFactor(100, 100) != 1 || autoFlowFactor(3840, 2160) != 8) { std::printf("autoFlowFactor\n"); fails++; }
  { Config c; c.W = 640; c.H = 360; Config q = withPerformanceMode(c, true), r = withPerformanceMode(c, false);
    if (q.itersFine != 1 || q.itersCoarse != 2 || r.itersFine != c.itersFine || r.itersCoarse != c.itersCoarse) { std::printf("withPerformanceMode\n"); fails++; } }
  return fails;
}

}  // namespace ae
