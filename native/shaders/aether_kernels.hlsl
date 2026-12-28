// aether_kernels.hlsl -- AETHERFRAME native engine: every compute kernel of the frame-generation pipeline.
//
// One source, two uses:
//   * Windows: compiled at run time with D3DCompile (cs_5_0, entry points CS_<name>) and run on any D3D11 GPU.
//   * CPU reference: compiled as C++ through cpu_ref/hlsl_shim.h, so the kernel maths can be verified against the
//     Python engine on any machine. (That is how this file was tested; see README.)
//
// Style rules that keep the file valid HLSL *and* C++: no swizzles, no groupshared, no UAV reads on textures
// (only structured buffers are read/written in place), one thread per output element.
//
// Resource slots (the host binds what each kernel needs and nothing else):
//   t0..t4  Texture2D<float4>            read-only inputs
//   u0,u1   RWTexture2D<float4>          outputs
//   u2..u4  RWStructuredBuffer<int>      B0 = splat numerators, B1 = splat denominators, B2 = scene-cut scratch
//   b0      Params { gDim, gDim2, gF, gI }
//
// Conventions identical to the Python engine: flow F(x) is the displacement so that A(x) ~ B(x + F(x));
// integer pixel coordinates are pixel centres; luminance is computed from logical (R,G,B).
#include "aether_tables.hlsli"

#ifndef __cplusplus
Texture2D<float4> T0 : register(t0);
Texture2D<float4> T1 : register(t1);
Texture2D<float4> T2 : register(t2);
Texture2D<float4> T3 : register(t3);
Texture2D<float4> T4 : register(t4);
RWTexture2D<float4> U0 : register(u0);
RWTexture2D<float4> U1 : register(u1);
RWStructuredBuffer<int> B0 : register(u2);
RWStructuredBuffer<int> B1 : register(u3);
RWStructuredBuffer<int> B2 : register(u4);
cbuffer Params : register(b0) {
  int2 gDim;     // threads to run (= size of the output)
  int2 gDim2;    // secondary size (source of a resize, flow-resolution for the full-resolution kernels, ...)
  float4 gF;     // float parameters, meaning per kernel
  int4 gI;       // int parameters, meaning per kernel
};
#define AE_KERNEL(name) \
  [numthreads(8, 8, 1)] void CS_##name(uint3 id : SV_DispatchThreadID) { \
    if (id.x >= (uint)gDim.x || id.y >= (uint)gDim.y) return; \
    k_##name(int2((int)id.x, (int)id.y)); }
#else
#define AE_KERNEL(name)
#endif

#define NUM_S 16384.0    // fixed-point scale of splat numerators (flow px * weight); sums stay far below 2^31
#define DEN_S 1048576.0  // fixed-point scale of splat denominators (weight); resolution 1e-6

// ------------------------------------------------------------------------------------------------ helpers
int r101(int i, int n) {            // BORDER_REFLECT_101 (OpenCV default for Sobel / Gaussian / pyrDown)
  if (n <= 1) return 0;
  for (int k = 0; k < 4; k++) {
    if (i < 0) i = -i;
    else if (i >= n) i = 2 * n - 2 - i;
    else break;
  }
  return clamp(i, 0, n - 1);
}
float4 ldc(Texture2D<float4> t, int2 sz, int x, int y) {      // load with clamp-to-edge (BORDER_REPLICATE)
  return t.Load(int3(clamp(x, 0, sz.x - 1), clamp(y, 0, sz.y - 1), 0));
}
float4 bilc(Texture2D<float4> t, int2 sz, float2 p) {         // bilinear, clamp-to-edge, integer coords = pixel centres
  float px = clamp(p.x, -4.0, (float)sz.x + 4.0);
  float py = clamp(p.y, -4.0, (float)sz.y + 4.0);
  float fx = floor(px), fy = floor(py);
  float ax = px - fx, ay = py - fy;
  int x0 = (int)fx, y0 = (int)fy;
  float4 a = ldc(t, sz, x0, y0), b = ldc(t, sz, x0 + 1, y0);
  float4 c = ldc(t, sz, x0, y0 + 1), d = ldc(t, sz, x0 + 1, y0 + 1);
  return lerp(lerp(a, b, ax), lerp(c, d, ax), ay);
}
float4 vmin4(float4 a, float4 b) { return float4(min(a.x, b.x), min(a.y, b.y), min(a.z, b.z), min(a.w, b.w)); }
float4 vmax4(float4 a, float4 b) { return float4(max(a.x, b.x), max(a.y, b.y), max(a.z, b.z), max(a.w, b.w)); }
float4 bicc(Texture2D<float4> t, int2 sz, float2 p) {          // Catmull-Rom bicubic, clamp-to-edge, limited to the range of the 2x2 footprint (no ringing)
  float px = clamp(p.x, -4.0, (float)sz.x + 4.0);
  float py = clamp(p.y, -4.0, (float)sz.y + 4.0);
  float fx = floor(px), fy = floor(py);
  float ax = px - fx, ay = py - fy;
  int x0 = (int)fx, y0 = (int)fy;
  float wx[4], wy[4];
  wx[0] = ax * (-0.5 + ax * (1.0 - 0.5 * ax));
  wx[1] = 1.0 + ax * ax * (-2.5 + 1.5 * ax);
  wx[2] = ax * (0.5 + ax * (2.0 - 1.5 * ax));
  wx[3] = ax * ax * (-0.5 + 0.5 * ax);
  wy[0] = ay * (-0.5 + ay * (1.0 - 0.5 * ay));
  wy[1] = 1.0 + ay * ay * (-2.5 + 1.5 * ay);
  wy[2] = ay * (0.5 + ay * (2.0 - 1.5 * ay));
  wy[3] = ay * ay * (-0.5 + 0.5 * ay);
  float4 acc = float4(0.0, 0.0, 0.0, 0.0);
  float4 mn = float4(1.0e9, 1.0e9, 1.0e9, 1.0e9), mx = float4(-1.0e9, -1.0e9, -1.0e9, -1.0e9);
  for (int j = 0; j < 4; j++) {
    float4 row = float4(0.0, 0.0, 0.0, 0.0);
    for (int i = 0; i < 4; i++) {
      float4 c = ldc(t, sz, x0 + i - 1, y0 + j - 1);
      row = row + c * wx[i];
      if (i == 1 || i == 2) {
        if (j == 1 || j == 2) { mn = vmin4(mn, c); mx = vmax4(mx, c); }
      }
    }
    acc = acc + row * wy[j];
  }
  return vmin4(vmax4(acc, mn), mx);
}
float4 resize_bil(Texture2D<float4> t, int2 srcSz, int2 dstSz, int2 p) {   // cv2.resize(INTER_LINEAR) sample for dst pixel p
  float sx = (float)srcSz.x / (float)dstSz.x, sy = (float)srcSz.y / (float)dstSz.y;
  return bilc(t, srcSz, float2(((float)p.x + 0.5) * sx - 0.5, ((float)p.y + 0.5) * sy - 0.5));
}
float luma(float4 c) { return 0.299 * c.x + 0.587 * c.y + 0.114 * c.z; }
// inb: 1 when the point (pixel-centre coordinates) is at least m pixels inside an image of size sz, falling linearly to 0 at the image edge
// (and 0 outside). A sample that falls outside the picture only repeats the border pixel, so it must not count as a match.
float inb(float2 q, int2 sz, float m) {
  if (m <= 0.0) return 1.0;
  float dx = min(q.x + 0.5, (float)sz.x - 0.5 - q.x), dy = min(q.y + 0.5, (float)sz.y - 0.5 - q.y);
  return clamp(min(dx, dy) / m, 0.0, 1.0);
}

// ------------------------------------------------------------------------------------------------ 1. luminance + pyramid
// luma_down: T0 = BGRA8 frame -> U0.x = luminance box-averaged by gI.x (factor s), size gDim = (W/s, H/s)
void k_luma_down(int2 p) {
  int s = gI.x;
  float acc = 0.0;
  for (int j = 0; j < s; j++)
    for (int i = 0; i < s; i++)
      acc += luma(T0.Load(int3(p.x * s + i, p.y * s + j, 0)));
  U0[p] = float4(acc / (float)(s * s), 0.0, 0.0, 0.0);
}
AE_KERNEL(luma_down)

// thumb_down: T0 = BGRA8 frame -> U0 = (R,G,B,0) averaged over gI.x x gI.x boxes (the scene-cut thumbnail, ~64 px wide)
void k_thumb_down(int2 p) {
  int s = gI.x;
  float4 acc = float4(0.0, 0.0, 0.0, 0.0);
  for (int j = 0; j < s; j++)
    for (int i = 0; i < s; i++)
      acc = acc + T0.Load(int3(p.x * s + i, p.y * s + j, 0));
  acc = acc / (float)(s * s);
  U0[p] = float4(acc.x, acc.y, acc.z, 0.0);
}
AE_KERNEL(thumb_down)

// pyr_down: cv2.pyrDown. T0 (size gDim2) -> U0 (size gDim), all four lanes
static const float PK[5] = { 0.0625, 0.25, 0.375, 0.25, 0.0625 };
void k_pyr_down(int2 p) {
  float4 acc = float4(0.0, 0.0, 0.0, 0.0);
  for (int n = 0; n < 5; n++) {
    int yy = r101(2 * p.y + n - 2, gDim2.y);
    for (int m = 0; m < 5; m++) {
      int xx = r101(2 * p.x + m - 2, gDim2.x);
      acc = acc + T0.Load(int3(xx, yy, 0)) * (PK[m] * PK[n]);
    }
  }
  U0[p] = acc;
}
AE_KERNEL(pyr_down)

// fill: U0 = gF
void k_fill(int2 p) { U0[p] = gF; }
AE_KERNEL(fill)

// ------------------------------------------------------------------------------------------------ 2. separable Gaussian
// blur_h / blur_v: T0 -> U0 (same size). gI.x = 0: sigma 2 (17 taps), 1: sigma 0.7 (7 taps), 2: sigma 1.5 (11 taps). BORDER_REFLECT_101.
float4 blur_dir(int2 p, int dx, int dy) {
  float4 acc = float4(0.0, 0.0, 0.0, 0.0);
  if (gI.x == 0) {
    for (int k = -G_SIGMA2_R; k <= G_SIGMA2_R; k++)
      acc = acc + T0.Load(int3(r101(p.x + k * dx, gDim.x), r101(p.y + k * dy, gDim.y), 0)) * G_SIGMA2[k + G_SIGMA2_R];
  } else if (gI.x == 2) {
    for (int k = -G_SIGMA15_R; k <= G_SIGMA15_R; k++)
      acc = acc + T0.Load(int3(r101(p.x + k * dx, gDim.x), r101(p.y + k * dy, gDim.y), 0)) * G_SIGMA15[k + G_SIGMA15_R];
  } else {
    for (int k = -G_SIGMA07_R; k <= G_SIGMA07_R; k++)
      acc = acc + T0.Load(int3(r101(p.x + k * dx, gDim.x), r101(p.y + k * dy, gDim.y), 0)) * G_SIGMA07[k + G_SIGMA07_R];
  }
  return acc;
}
void k_blur_h(int2 p) { U0[p] = blur_dir(p, 1, 0); }
AE_KERNEL(blur_h)
void k_blur_v(int2 p) { U0[p] = blur_dir(p, 0, 1); }
AE_KERNEL(blur_v)

// ------------------------------------------------------------------------------------------------ 3. Lucas-Kanade step
// lk_warp: T0 = B (gray in .x), T1 = flow (.xy) -> U0.x = B(x + flow)
void k_lk_warp(int2 p) {
  float4 f = T1.Load(int3(p.x, p.y, 0));
  float4 v = bilc(T0, gDim, float2((float)p.x + f.x, (float)p.y + f.y));
  U0[p] = float4(v.x, 0.0, 0.0, 0.0);
}
AE_KERNEL(lk_warp)

// Sobel 3x3 scaled by 1/8 on the .x lane, reflect-101 borders: returns (d/dx, d/dy)
float2 sobel(Texture2D<float4> t, int2 sz, int2 p) {
  float v[9];
  for (int j = 0; j < 3; j++)
    for (int i = 0; i < 3; i++)
      v[j * 3 + i] = t.Load(int3(r101(p.x + i - 1, sz.x), r101(p.y + j - 1, sz.y), 0)).x;
  float gx = (v[2] + 2.0 * v[5] + v[8]) - (v[0] + 2.0 * v[3] + v[6]);
  float gy = (v[6] + 2.0 * v[7] + v[8]) - (v[0] + 2.0 * v[1] + v[2]);
  return float2(gx * 0.125, gy * 0.125);
}
// lk_prod: T0 = A gray, T1 = warped B gray -> U0 = (ix*ix, ix*iy, iy*iy, -ix*it), U1.x = -iy*it
void k_lk_prod(int2 p) {
  float2 ga = sobel(T0, gDim, p), gb = sobel(T1, gDim, p);
  float ix = 0.5 * (ga.x + gb.x), iy = 0.5 * (ga.y + gb.y);
  float it = T1.Load(int3(p.x, p.y, 0)).x - T0.Load(int3(p.x, p.y, 0)).x;
  U0[p] = float4(ix * ix, ix * iy, iy * iy, -ix * it);
  U1[p] = float4(-iy * it, 0.0, 0.0, 0.0);
}
AE_KERNEL(lk_prod)

// lk_solve: T0 = blurred products A, T1 = blurred products B, T2 = flow in.
// U0 = (flow + step, confidence, 0), U1 = confidence-weighted flow for the smoothing pass (fx*cw, fy*cw, cw, 0)
// gF = (reg, conf_k, max_step)
void k_lk_solve(int2 p) {
  float4 a = T0.Load(int3(p.x, p.y, 0)), b = T1.Load(int3(p.x, p.y, 0)), f = T2.Load(int3(p.x, p.y, 0));
  float sxx = a.x, sxy = a.y, syy = a.z, bx = a.w, by = b.x;
  float det0 = sxx * syy - sxy * sxy;
  float tr = sxx + syy;
  float lam = 0.5 * (tr - sqrt(max(tr * tr - 4.0 * det0, 0.0)));
  float conf = lam / (lam + gF.y);
  sxx = sxx + gF.x;
  syy = syy + gF.x;
  float det = sxx * syy - sxy * sxy;
  float du = (syy * bx - sxy * by) / det;
  float dv = (sxx * by - sxy * bx) / det;
  du = clamp(du, -gF.z, gF.z);
  dv = clamp(dv, -gF.z, gF.z);
  float fx = f.x + du, fy = f.y + dv;
  float cw = conf + 1.0e-3;
  U0[p] = float4(fx, fy, conf, 0.0);
  U1[p] = float4(fx * cw, fy * cw, cw, 0.0);
}
AE_KERNEL(lk_solve)

// lk_mix: T0 = (flow, conf), T1 = Gaussian-blurred smoothing buffer -> U0 = low-confidence pixels borrow neighbours' flow
void k_lk_mix(int2 p) {
  float4 f = T0.Load(int3(p.x, p.y, 0)), s = T1.Load(int3(p.x, p.y, 0));
  float m = (1.0 - f.z) * 0.85;
  float smx = s.x / s.z, smy = s.y / s.z;
  U0[p] = float4((1.0 - m) * f.x + m * smx, (1.0 - m) * f.y + m * smy, 0.0, 0.0);
}
AE_KERNEL(lk_mix)

// 3x3 median of the two flow lanes with replicate borders (cv2.medianBlur)
#define SWP(a, b) { float t_ = min(a, b); b = max(a, b); a = t_; }
float med9(float v[9]) {
  SWP(v[1], v[2]) SWP(v[4], v[5]) SWP(v[7], v[8])
  SWP(v[0], v[1]) SWP(v[3], v[4]) SWP(v[6], v[7])
  SWP(v[1], v[2]) SWP(v[4], v[5]) SWP(v[7], v[8])
  SWP(v[0], v[3]) SWP(v[5], v[8]) SWP(v[4], v[7])
  SWP(v[3], v[6]) SWP(v[1], v[4]) SWP(v[2], v[5])
  SWP(v[4], v[7]) SWP(v[4], v[2]) SWP(v[6], v[4])
  SWP(v[4], v[2])
  return v[4];
}
void k_median3(int2 p) {
  float vx[9], vy[9];
  for (int j = 0; j < 3; j++)
    for (int i = 0; i < 3; i++) {
      float4 c = ldc(T0, gDim, p.x + i - 1, p.y + j - 1);
      vx[j * 3 + i] = c.x;
      vy[j * 3 + i] = c.y;
    }
  U0[p] = float4(med9(vx), med9(vy), 0.0, 0.0);
}
AE_KERNEL(median3)

// flow_cand: multi-hypothesis flow selection (fixes the motion-boundary contamination of the coarse-to-fine solver).
// T0 = A gray, T1 = B gray, T2 = current flow -> U0 = (best flow, 0, 0). Candidates: the pixel's own flow and the flows of the 8 neighbours
// at distance gI.x px (and 8 more at gI.y px when gI.y > 0); cost = 3x3 sum of |A - B(x + candidate)| + gF.x * |candidate - own flow|.
// A pixel next to a moving object so adopts the background flow of a neighbour on the far side instead of the blend the solver gave it.
void k_flow_cand(int2 p) {
  float4 own = T2.Load(int3(p.x, p.y, 0));
  float a[9] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
  float bestC = -1.0;      // cost of the own flow, computed only when a neighbour offers something different (smooth areas stay cheap)
  float2 best = float2(own.x, own.y);
  int rings = gI.y > 0 ? 2 : 1;
  for (int r = 0; r < rings; r++) {
    int d = r == 0 ? gI.x : gI.y;
    for (int k = 0; k < 9; k++) {
      int ox = (k % 3 - 1) * d, oy = (k / 3 - 1) * d;
      if (ox == 0 && oy == 0) continue;
      float4 c4 = ldc(T2, gDim, p.x + ox, p.y + oy);
      float2 c = float2(c4.x, c4.y);
      float dev = sqrt((c.x - own.x) * (c.x - own.x) + (c.y - own.y) * (c.y - own.y));
      if (dev < 0.5) continue;                 // practically the same hypothesis
      if (bestC < 0.0) {
        for (int j = 0; j < 3; j++)
          for (int i = 0; i < 3; i++) a[j * 3 + i] = ldc(T0, gDim, p.x + i - 1, p.y + j - 1).x;
        bestC = 0.0;
        for (int j = 0; j < 3; j++)
          for (int i = 0; i < 3; i++)
            bestC += abs(a[j * 3 + i] - bilc(T1, gDim, float2((float)(p.x + i - 1) + own.x, (float)(p.y + j - 1) + own.y)).x);
      }
      float cost = gF.x * dev;
      for (int j = 0; j < 3; j++)
        for (int i = 0; i < 3; i++)
          cost += abs(a[j * 3 + i] - bilc(T1, gDim, float2((float)(p.x + i - 1) + c.x, (float)(p.y + j - 1) + c.y)).x);
      if (cost < bestC) { bestC = cost; best = c; }
    }
  }
  U0[p] = float4(best.x, best.y, 0.0, 0.0);
}
AE_KERNEL(flow_cand)

// flow_up: T0 = coarse flow (size gDim2) -> U0 = bilinear x2 upsample, values multiplied by gF.x (= 2)
void k_flow_up(int2 p) {
  float4 v = resize_bil(T0, gDim2, gDim, p);
  U0[p] = float4(v.x * gF.x, v.y * gF.x, 0.0, 0.0);
}
AE_KERNEL(flow_up)

// ------------------------------------------------------------------------------------------------ 4. projection to time t
// proj_weight: T0 = gray A, T1 = gray B, T2 = F01, T3 = F10 -> U0 = (w0, w1, 0, 0), w = exp(-alpha*|photometric error| + gamma*|flow|)
// gF = (alpha, gamma, edge margin in px)
void k_proj_weight(int2 p) {
  float4 f01 = T2.Load(int3(p.x, p.y, 0)), f10 = T3.Load(int3(p.x, p.y, 0));
  float g0 = T0.Load(int3(p.x, p.y, 0)).x, g1 = T1.Load(int3(p.x, p.y, 0)).x;
  float w1v = bilc(T1, gDim, float2((float)p.x + f01.x, (float)p.y + f01.y)).x;
  float w0v = bilc(T0, gDim, float2((float)p.x + f10.x, (float)p.y + f10.y)).x;
  float z0 = -gF.x * abs(g0 - w1v) + gF.y * sqrt(f01.x * f01.x + f01.y * f01.y);
  float z1 = -gF.x * abs(g1 - w0v) + gF.y * sqrt(f10.x * f10.x + f10.y * f10.y);
  // a flow whose target lies outside the other frame has no match (content entering / leaving at the frame edge): it must not
  // be splatted; the hole it leaves is filled from the valid neighbours by push-pull
  float v0 = inb(float2((float)p.x + f01.x, (float)p.y + f01.y), gDim, gF.z);
  float v1 = inb(float2((float)p.x + f10.x, (float)p.y + f10.y), gDim, gF.z);
  U0[p] = float4(exp(z0) * v0, exp(z1) * v1, 0.0, 0.0);
}
AE_KERNEL(proj_weight)

// bilinear forward splat of 4 values with weight `wgt` to p + disp (fixed-point atomics: order independent, deterministic)
void splat_one(int2 p, int2 sz, float2 disp, float4 val, float wgt) {
  float tx = (float)p.x + disp.x, ty = (float)p.y + disp.y;
  if (!(abs(tx) < 1.0e5) || !(abs(ty) < 1.0e5)) return;
  float fx0 = floor(tx), fy0 = floor(ty);
  float ax = tx - fx0, ay = ty - fy0;
  int x0 = (int)fx0, y0 = (int)fy0;
  for (int j = 0; j < 2; j++) {
    for (int i = 0; i < 2; i++) {
      int xi = x0 + i, yi = y0 + j;
      if (xi < 0 || xi >= sz.x || yi < 0 || yi >= sz.y) continue;
      float bw = (i == 0 ? 1.0 - ax : ax) * (j == 0 ? 1.0 - ay : ay);
      float ww = wgt * bw;
      int idx = yi * sz.x + xi;
      InterlockedAdd(B1[idx], (int)floor(ww * DEN_S + 0.5));
      InterlockedAdd(B0[idx * 4 + 0], (int)floor(val.x * ww * NUM_S + 0.5));
      InterlockedAdd(B0[idx * 4 + 1], (int)floor(val.y * ww * NUM_S + 0.5));
      InterlockedAdd(B0[idx * 4 + 2], (int)floor(val.z * ww * NUM_S + 0.5));
      InterlockedAdd(B0[idx * 4 + 3], (int)floor(val.w * ww * NUM_S + 0.5));
    }
  }
}
// splat: T0 = F01, T1 = F10, T2 = weights; gF.x = t.  Both flow fields are splatted to time t:
// F01 moves by t*F01 carrying (-t*F01, (1-t)*F01);  F10 moves by (1-t)*F10 carrying (t*F10, -(1-t)*F10)
void k_splat(int2 p) {
  float t = gF.x;
  float4 f01 = T0.Load(int3(p.x, p.y, 0)), f10 = T1.Load(int3(p.x, p.y, 0)), w = T2.Load(int3(p.x, p.y, 0));
  splat_one(p, gDim, float2(t * f01.x, t * f01.y), float4(-t * f01.x, -t * f01.y, (1.0 - t) * f01.x, (1.0 - t) * f01.y), w.x);
  splat_one(p, gDim, float2((1.0 - t) * f10.x, (1.0 - t) * f10.y), float4(t * f10.x, t * f10.y, -(1.0 - t) * f10.x, -(1.0 - t) * f10.y), w.y);
}
AE_KERNEL(splat)

// splat_resolve: B0/B1 -> U0 = (flow t->0, flow t->1) * valid, U1.x = valid.   gF.x = minimum denominator
void k_splat_resolve(int2 p) {
  int idx = p.y * gDim.x + p.x;
  float den = (float)B1[idx] / DEN_S;
  float valid = den > gF.x ? 1.0 : 0.0;
  float inv = valid > 0.5 ? (1.0 / (den * NUM_S)) : 0.0;
  U0[p] = float4((float)B0[idx * 4 + 0] * inv, (float)B0[idx * 4 + 1] * inv, (float)B0[idx * 4 + 2] * inv, (float)B0[idx * 4 + 3] * inv);
  U1[p] = float4(valid, 0.0, 0.0, 0.0);
}
AE_KERNEL(splat_resolve)

// push-pull hole filling. pp_top: T0 = numerators, T1 = denominators of the coarsest level -> U0 = their ratio
void k_pp_top(int2 p) {
  float4 n = T0.Load(int3(p.x, p.y, 0));
  float d = max(T1.Load(int3(p.x, p.y, 0)).x, 1.0e-6);
  U0[p] = n / d;
}
AE_KERNEL(pp_top)
// pp_up: T0 = estimate of the coarser level (size gDim2), T1/T2 = numerators/denominators of this level -> U0
void k_pp_up(int2 p) {
  float4 up = resize_bil(T0, gDim2, gDim, p);
  float4 n = T1.Load(int3(p.x, p.y, 0));
  float d = T2.Load(int3(p.x, p.y, 0)).x;
  float conf = clamp(d * 4.0, 0.0, 1.0);
  float4 own = n / max(d, 1.0e-6);
  U0[p] = lerp(up, own, conf);
}
AE_KERNEL(pp_up)

// occl_cues: T0 = F01, T1 = F10, T2 = projected flows (ft0, ft1) -> U0 = (c0, c1): does the flow at the sampled source point
// agree with the projected one? (large = occluded / unreliable)
void k_occl_cues(int2 p) {
  float4 ft = T2.Load(int3(p.x, p.y, 0));
  float4 a = bilc(T0, gDim, float2((float)p.x + ft.x, (float)p.y + ft.y));
  float4 b = bilc(T1, gDim, float2((float)p.x + ft.z, (float)p.y + ft.w));
  float ex = a.x - (ft.z - ft.x), ey = a.y - (ft.w - ft.y);
  float fx = b.x - (ft.x - ft.z), fy = b.y - (ft.y - ft.w);
  U0[p] = float4(sqrt(ex * ex + ey * ey), sqrt(fx * fx + fy * fy), 0.0, 0.0);
}
AE_KERNEL(occl_cues)

// proj_advect: derive the projected flows / occlusion cues of time t from those already built for time gF.x (= tRef) -- a few small passes instead of the whole
// splat + push-pull + cue chain for every extra generated frame of the same source pair.
// T0 = projected flows at tRef (ft0 = -tRef*v, ft1 = (1-tRef)*v, so v = ft1 - ft0), T1 = cues at tRef.  U0 = projected flows at t, U1 = cues; gF = (tRef, t).
// The point that is at p at time t was at p + (tRef - t) * v at time tRef (it moves with its own motion v), so its motion is read there
// (two fixed-point steps; exact for smooth motion, and at a motion boundary it moves the boundary by the right amount).
void k_proj_advect(int2 p) {
  float4 f = T0.Load(int3(p.x, p.y, 0));
  float2 v = float2(f.z - f.x, f.w - f.y);
  float k = gF.x - gF.y;
  float2 q = float2((float)p.x + k * v.x, (float)p.y + k * v.y);
  float4 g = bilc(T0, gDim, q);
  v = float2(g.z - g.x, g.w - g.y);
  q = float2((float)p.x + k * v.x, (float)p.y + k * v.y);
  g = bilc(T0, gDim, q);
  v = float2(g.z - g.x, g.w - g.y);
  U0[p] = float4(-gF.y * v.x, -gF.y * v.y, (1.0 - gF.y) * v.x, (1.0 - gF.y) * v.y);
  U1[p] = bilc(T1, gDim, q);
}
AE_KERNEL(proj_advect)

// ------------------------------------------------------------------------------------------------ 5. static HUD mask, scene cut
// static_diff: T0, T1 = the two BGRA8 frames, T2 = the "identical" flags of the previous source pair (what this kernel wrote to U1 last time).
// U0 = (1 where both are (nearly) pixel identical, change in 0..255 units, 0, 1 where that was also true in the previous pair), U1 = (identical, 0, 0, 0) for the next pair.
// Only high-contrast pixels (>= gF.z, 0..255 units, against a neighbour: glyph and icon edges) count as persistent: flat areas of moving content often look identical by chance.
// gF.x = threshold in 0..255 units, gF.y = 1 when T2 really holds the previous pair (0 after a start, a cut in capture or a size change).
float luma_at(Texture2D<float4> t, int x, int y) {
  float4 c = t.Load(int3(clamp(x, 0, gDim.x - 1), clamp(y, 0, gDim.y - 1), 0));
  return (0.299 * c.x + 0.587 * c.y + 0.114 * c.z) * 255.0;
}
// how much a pixel stands out from BOTH sides 2 px away (horizontally or vertically), brighter or darker: large only on lines up to 3 px thin
float thin_ridge(Texture2D<float4> t, int2 p) {
  float c = luma_at(t, p.x, p.y);
  float l = c - luma_at(t, p.x - 2, p.y), r = c - luma_at(t, p.x + 2, p.y);
  float u = c - luma_at(t, p.x, p.y - 2), v = c - luma_at(t, p.x, p.y + 2);
  return max(max(min(l, r), min(-l, -r)), max(min(u, v), min(-u, -v)));
}
void k_static_diff(int2 p) {
  float4 a = T0.Load(int3(p.x, p.y, 0)), b = T1.Load(int3(p.x, p.y, 0));
  float d = max(abs(a.x - b.x), max(abs(a.y - b.y), abs(a.z - b.z))) * 255.0;
  float same = d <= gF.x + 0.01 ? 1.0 : 0.0;
  float before = gF.y > 0.5 ? T2.Load(int3(p.x, p.y, 0)).x : 0.0;
  float edge = 0.0;
  for (int k = 0; k < 4; k++) {
    int2 o = k == 0 ? int2(1, 0) : (k == 1 ? int2(-1, 0) : (k == 2 ? int2(0, 1) : int2(0, -1)));
    float4 n = T0.Load(int3(clamp(p.x + o.x, 0, gDim.x - 1), clamp(p.y + o.y, 0, gDim.y - 1), 0));
    edge = max(edge, max(abs(a.x - n.x), max(abs(a.y - n.y), abs(a.z - n.z))) * 255.0);
  }
  // thin half-transparent lines (crosshairs): never pixel identical over a moving background, but a narrow ridge that stays put and changes little
  float thinLine = (gF.w > 0.0 && d <= 24.0 && thin_ridge(T0, p) >= gF.w && thin_ridge(T1, p) >= gF.w) ? 1.0 : 0.0;
  float keep = thinLine * (before > 0.5 ? 1.0 : 0.0);
  U0[p] = float4(max(same, keep), d, keep, max(same * (before > 0.5 ? 1.0 : 0.0) * (edge >= gF.z ? 1.0 : 0.0), keep));
  U1[p] = float4(max(same, thinLine), 0.0, 0.0, 0.0);
}
AE_KERNEL(static_diff)

// static_dilate: T0 = (static, change, count, persistent) -> U0 = (static, own change, count of persistent pixels along the line of 2*gI.z+1 pixels in direction (gI.x, gI.y), persistent).
// Two passes (h then v; the second one sums the first one's counts) give the number of persistent pixels (pixel identical in this pair AND the previous one: a HUD, not
// a coincidence in moving content) in a (2r+1)^2 window.
void k_static_dilate(int2 p) {
  float m = 0.0;
  for (int k = -gI.z; k <= gI.z; k++) {
    float4 c = ldc(T0, gDim, p.x + k * gI.x, p.y + k * gI.y);
    m += gI.w != 0 ? c.z : c.w;                 // first pass counts the persistent lane, second pass adds up those counts
  }
  float4 o = T0.Load(int3(p.x, p.y, 0));
  U0[p] = float4(o.x, o.y, m, o.w);
}
AE_KERNEL(static_dilate)

// static_gate: T0 = original (static, change), T1 = window counts -> U0.x = 1 for the pixels that are static, plus the ones that sit next to persistent static
// pixels (>= gF.y of the window: the soft rim of a glyph / icon, anti-aliased over a moving background so not pixel identical) and changed
// only moderately (<= gF.x, 0..255 units). Identical pixels that were not identical in the previous pair too (coincidences in moving content) do not count.
void k_static_gate(int2 p) {
  float4 o = T0.Load(int3(p.x, p.y, 0)), d = T1.Load(int3(p.x, p.y, 0));
  float m = (o.x > 0.5 || (d.z >= gF.y && o.y <= gF.x)) ? 1.0 : 0.0;
  for (int k = 0; k < 9 && m < 0.5; k++)          // a thin line (1-2 px) would come out of the following blur at half strength: give it a 1 px margin
    m = ldc(T0, gDim, p.x + k % 3 - 1, p.y + k / 3 - 1).z > 0.5 ? 1.0 : 0.0;
  U0[p] = float4(m, 0.0, 0.0, 0.0);
}
AE_KERNEL(static_gate)

// cut_rows: T0/T1 = RGB thumbnails of frame A/B (size gDim2). One thread per row -> B2[1 + row] = sum of mean-over-channels |a-b| * 65536
void k_cut_rows(int2 p) {
  float acc = 0.0;
  for (int x = 0; x < gDim2.x; x++) {
    float4 a = T0.Load(int3(x, p.x, 0)), b = T1.Load(int3(x, p.x, 0));
    acc += (abs(a.x - b.x) + abs(a.y - b.y) + abs(a.z - b.z)) * (1.0 / 3.0);
  }
  B2[1 + p.x] = (int)floor(acc * 65536.0 + 0.5);
}
AE_KERNEL(cut_rows)
// cut_final: one thread: B2[0] = 1 if the mean absolute luminance difference exceeds gF.x (gI.x = rows)
void k_cut_final(int2 p) {
  float acc = 0.0;
  for (int r = 0; r < gI.x; r++) acc += (float)B2[1 + r] / 65536.0;
  float mean = acc / (float)(gDim2.x * gDim2.y);
  B2[0] = mean > gF.x ? 1 : 0;
}
AE_KERNEL(cut_final)

// ------------------------------------------------------------------------------------------------ 6. synthesis at full resolution
// synth: T0 = frame A, T1 = frame B (BGRA8), T2 = projected flows (flow-res), T3 = occlusion cues (flow-res), T4 = static mask.
// U0 = output (RGBA8). gDim = output size, gDim2 = flow-res size, gF = (t, occl_sigma, edge margin in px, HUD sample rejection 0..1), gI.x = 1: sample the two source frames with the clamped bicubic (sharper), 0: bilinear
// the largest HUD mask value among the pixels the (bicubic) sample at q really mixes in: its inner 2x2 and one pixel around it
float hud_near(float2 q) {
  int x0 = (int)floor(q.x), y0 = (int)floor(q.y);
  float m = 0.0;
  for (int k = 0; k < 4; k++) {
    int x = (k & 1) == 0 ? x0 - 1 : x0 + 2, y = (k & 2) == 0 ? y0 : y0 + 1;
    m = max(m, T4.Load(int3(clamp(x, 0, gDim.x - 1), clamp(y, 0, gDim.y - 1), 0)).x);
    int u = (k & 1) == 0 ? x0 : x0 + 1, v = (k & 2) == 0 ? y0 - 1 : y0 + 2;
    m = max(m, T4.Load(int3(clamp(u, 0, gDim.x - 1), clamp(v, 0, gDim.y - 1), 0)).x);
    m = max(m, T4.Load(int3(clamp(u, 0, gDim.x - 1), clamp((k & 2) == 0 ? y0 : y0 + 1, 0, gDim.y - 1), 0)).x);
  }
  return m;
}
void k_synth(int2 p) {
  float4 src = T0.Load(int3(p.x, p.y, 0));
  if (B2[0] != 0) { U0[p] = float4(src.x, src.y, src.z, 1.0); return; }     // scene cut: do not ghost, show the real frame
  float t = gF.x;
  float4 ft = resize_bil(T2, gDim2, gDim, p);
  float4 cc = resize_bil(T3, gDim2, gDim, p);
  float ux = (float)gDim.x / (float)gDim2.x, uy = (float)gDim.y / (float)gDim2.y;
  float2 q0 = float2((float)p.x + ft.x * ux, (float)p.y + ft.y * uy);
  float2 q1 = float2((float)p.x + ft.z * ux, (float)p.y + ft.w * uy);
  float4 i0, i1;
  if (gI.x != 0) { i0 = bicc(T0, gDim, q0); i1 = bicc(T1, gDim, q1); }
  else { i0 = bilc(T0, gDim, q0); i1 = bilc(T1, gDim, q1); }
  float s2 = gF.y * gF.y;
  float wa = (1.0 - t) * exp(-(cc.x * cc.x) / s2) * inb(q0, gDim, gF.z);     // a sample outside the real frame is no information: use the other frame
  float wb = t * exp(-(cc.y * cc.y) / s2) * inb(q1, gDim, gF.z);
  if (gF.w > 0.0) {                                                         // a sample that lands inside the HUD mask is a HUD pixel dragged along by the background flow (a ghost copy): use the other frame
    wa *= 1.0 - gF.w * hud_near(q0);
    wb *= 1.0 - gF.w * hud_near(q1);
  }
  float a = (wa + 1.0e-4 * (1.0 - t)) / (wa + wb + 1.0e-4);
  float sm = T4.Load(int3(p.x, p.y, 0)).x;
  float r = a * i0.x + (1.0 - a) * i1.x, g = a * i0.y + (1.0 - a) * i1.y, b = a * i0.z + (1.0 - a) * i1.z;
  U0[p] = float4(sm * src.x + (1.0 - sm) * r, sm * src.y + (1.0 - sm) * g, sm * src.z + (1.0 - sm) * b, 1.0);
}
AE_KERNEL(synth)

// mblur: optional motion blur along the measured motion. T0 = picture (BGRA8 real frame or RGBA8 generated frame), T1 = flow (flow-res), T4 = static (HUD) mask,
// B2[0] = scene cut. gDim = picture size, gDim2 = flow-res size, gF.x = part of the pair's motion covered by the blur (shutter / shown frames per source frame),
// gI.x = 1: T1 holds the projected flows (t->0, t->1), 0: a one-way flow (xy). HUD pixels stay sharp and are never smeared into their surroundings.
void k_mblur(int2 p) {
  float4 c = T0.Load(int3(p.x, p.y, 0));
  float hud = T4.Load(int3(p.x, p.y, 0)).x;
  float4 f = resize_bil(T1, gDim2, gDim, p);
  float2 v = gI.x != 0 ? float2(f.z - f.x, f.w - f.y) : float2(f.x, f.y);
  v = float2(v.x * ((float)gDim.x / (float)gDim2.x) * gF.x, v.y * ((float)gDim.y / (float)gDim2.y) * gF.x);
  float len = sqrt(v.x * v.x + v.y * v.y);
  if (B2[0] != 0 || len < 1.0 || hud > 0.99) { U0[p] = float4(c.x, c.y, c.z, 1.0); return; }
  float cap = min(len, 64.0) / len;
  int n = clamp((int)ceil(len * cap * 0.5), 2, 12);
  float3 acc = float3(c.x, c.y, c.z);
  float wsum = 1.0;
  for (int i = 0; i < n; i++) {
    float u = ((float)i + 0.5) / (float)n - 0.5;
    float2 q = float2((float)p.x + u * v.x * cap, (float)p.y + u * v.y * cap);
    float w = 1.0 - T4.Load(int3(clamp((int)floor(q.x + 0.5), 0, gDim.x - 1), clamp((int)floor(q.y + 0.5), 0, gDim.y - 1), 0)).x;
    float4 s = bilc(T0, gDim, q);
    acc = float3(acc.x + s.x * w, acc.y + s.y * w, acc.z + s.z * w);
    wsum += w;
  }
  acc = float3(acc.x / wsum, acc.y / wsum, acc.z / wsum);
  U0[p] = float4(hud * c.x + (1.0 - hud) * acc.x, hud * c.y + (1.0 - hud) * acc.y, hud * c.z + (1.0 - hud) * acc.z, 1.0);
}
AE_KERNEL(mblur)

// ------------------------------------------------------------------------------------------------ 7. utilities
// blit: T0 = BGRA8 frame -> U0 = RGBA8 (the presenter only ever shows RGBA8 textures)
void k_blit(int2 p) {
  float4 c = T0.Load(int3(p.x, p.y, 0));
  U0[p] = float4(c.x, c.y, c.z, 1.0);
}
AE_KERNEL(blit)

// clear_buf: B0[0 .. gI.x) = 0, laid out as a gDim.x-wide 2D grid so that big buffers stay under the 65535-group limit
void k_clear_buf(int2 p) {
  int idx = p.y * gDim.x + p.x;
  if (idx < gI.x) B0[idx] = 0;
}
AE_KERNEL(clear_buf)

// ------------------------------------------------------------------------------------------------ 8. upscaling + sharpening
// Catmull-Rom and Lanczos-2 weights (both written from the textbook definitions)
float w_cubic(float x) {
  float a = abs(x);
  if (a < 1.0) return (1.5 * a - 2.5) * a * a + 1.0;
  if (a < 2.0) return ((-0.5 * a + 2.5) * a - 4.0) * a + 2.0;
  return 0.0;
}
float w_lanczos2(float x) {
  float a = abs(x);
  if (a < 1.0e-4) return 1.0;
  if (a >= 2.0) return 0.0;
  float px = 3.14159265 * a;
  return 2.0 * sin(px) * sin(0.5 * px) / (px * px);
}

// scale: T0 = source (any 8-bit or float format, size gDim2) -> U0 (size gDim, alpha forced to 1).
// gI.x: 0 nearest | 1 bilinear | 2 bicubic (Catmull-Rom) | 3 Lanczos-2 (4x4 taps, clamped to the range of the 4 nearest
// source pixels so it cannot ring). Pixel centres are aligned (no half-pixel shift) in every mode.
void k_scale(int2 p) {
  float sx = ((float)p.x + 0.5) * (float)gDim2.x / (float)gDim.x - 0.5;
  float sy = ((float)p.y + 0.5) * (float)gDim2.y / (float)gDim.y - 0.5;
  float4 r;
  if (gI.x == 0) {
    r = ldc(T0, gDim2, (int)floor(sx + 0.5), (int)floor(sy + 0.5));
  } else if (gI.x == 1) {
    r = bilc(T0, gDim2, float2(sx, sy));
  } else {
    float fx = floor(sx), fy = floor(sy);
    float ax = sx - fx, ay = sy - fy;
    int x0 = (int)fx, y0 = (int)fy;
    float wx[4], wy[4];
    float sumx = 0.0, sumy = 0.0;
    for (int k = 0; k < 4; k++) {
      float d = (float)(k - 1);
      wx[k] = gI.x == 2 ? w_cubic(d - ax) : w_lanczos2(d - ax);
      wy[k] = gI.x == 2 ? w_cubic(d - ay) : w_lanczos2(d - ay);
      sumx += wx[k];
      sumy += wy[k];
    }
    float4 acc = float4(0.0, 0.0, 0.0, 0.0);
    float4 mn = float4(1.0e9, 1.0e9, 1.0e9, 1.0e9), mx = float4(-1.0e9, -1.0e9, -1.0e9, -1.0e9);
    for (int j = 0; j < 4; j++) {
      float4 row = float4(0.0, 0.0, 0.0, 0.0);
      for (int i = 0; i < 4; i++) {
        float4 c = ldc(T0, gDim2, x0 + i - 1, y0 + j - 1);
        row = row + c * wx[i];
        if (i == 1 || i == 2) {
          if (j == 1 || j == 2) { mn = vmin4(mn, c); mx = vmax4(mx, c); }
        }
      }
      acc = acc + row * (wy[j] / (sumx * sumy));
    }
    if (gI.x == 3) acc = vmin4(vmax4(acc, mn), mx);
    r = acc;
  }
  U0[p] = float4(r.x, r.y, r.z, 1.0);
}
AE_KERNEL(scale)

// sharpen: T0 -> U0, same size gDim. gF.x = strength (0..1.5), gF.y = how far past the local min/max the result may go
// (fraction of the local range; 0 = no halos at all). Unsharp mask on the 4-neighbourhood, limited per channel.
float sharp1(float c, float n, float s, float e, float w, float k, float over) {
  float mn = min(min(min(n, s), min(e, w)), c);
  float mx = max(max(max(n, s), max(e, w)), c);
  float d = 0.5 * c - 0.125 * (n + s + e + w);           // c minus a light blur of itself
  float r = c + k * d;
  float o = over * (mx - mn);
  return clamp(r, mn - o, mx + o);
}
void k_sharpen(int2 p) {
  float4 c = ldc(T0, gDim, p.x, p.y);
  float4 n = ldc(T0, gDim, p.x, p.y - 1), s = ldc(T0, gDim, p.x, p.y + 1);
  float4 e = ldc(T0, gDim, p.x + 1, p.y), w = ldc(T0, gDim, p.x - 1, p.y);
  float k = gF.x * 4.0, over = gF.y;
  U0[p] = float4(sharp1(c.x, n.x, s.x, e.x, w.x, k, over), sharp1(c.y, n.y, s.y, e.y, w.y, k, over),
                 sharp1(c.z, n.z, s.z, e.z, w.z, k, over), 1.0);
}
AE_KERNEL(sharpen)
