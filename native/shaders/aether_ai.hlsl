// aether_ai.hlsl -- kernels of the "AI (learned)" upscale mode. OPTIONAL: compiled after (appended to) aether_kernels.hlsl, so they share
// its resource slots, cbuffer and helpers (ldc, vmin4, vmax4). If this file fails to compile on some machine, only these four kernels are
// lost and the program falls back to Lanczos; everything else keeps working.
//
// What it does (a learned sharpening stage, the idea of Google's RAISR -- NOT a deep neural network):
//   input  = the picture after the normal Lanczos upscale (RGBA8)
//   1. ai_prep    luma Y and the products of its gradients (gx*gx, gy*gy, gx*gy)            -> RGBA32F  (Y, Jxx, Jyy, Jxy)
//   2. ai_blur_h  Gaussian (9 taps, sigma 1.5) of the three products, horizontally          -> RGBA32F
//   3. ai_blur_v  same vertically: the smoothed structure tensor = local edge direction, strength, coherence
//   4. ai_apply   216 buckets (24 angles x 3 strengths x 3 coherences); each bucket has a 9x9 filter, learned offline by least squares
//                 to predict (true picture - Lanczos picture) from the neighbouring luma. The predicted residual is added to R,G,B and
//                 limited to the local min/max (+ a small overshoot) so it can never ring badly on content it was not trained on.
// The numpy version in tools/ai_upscale.py is the specification of this file; `ae_cpu_test --selftest` compares the two.
//
// Resources:  ai_prep   T0 = RGBA8 picture              U0 = (Y, Jxx, Jyy, Jxy)
//             ai_blur_* T0 = previous stage             U0 = (Y, blurred Jxx, Jyy, Jxy)
//             ai_apply  T0 = blurred tensor, T1 = RGBA8 picture, T2 = weight texture (RGBA32F, 21 texels per row, 4 taps per texel,
//                       row = bucket, plus one header row (strength-low, strength-high, coherence-low, coherence-high) after the buckets)
//                       U0 = RGBA8 result;  gF.x = gain of the learned residual, gF.y = overshoot (< 0: no limiter)
// All kernels run over the output size gDim.

#define AI_BUCKETS 216
static const float AI_GK[9] = { 0.00761441933f, 0.0360749699f, 0.109586082f, 0.213444546f, 0.266559988f, 0.213444546f, 0.109586082f, 0.0360749699f, 0.00761441933f };

float ai_luma(float4 c) { return c.x * 0.299 + c.y * 0.587 + c.z * 0.114; }

void k_ai_prep(int2 p) {
  float y = ai_luma(ldc(T0, gDim, p.x, p.y));
  float yl = ai_luma(ldc(T0, gDim, p.x - 1, p.y)), yr = ai_luma(ldc(T0, gDim, p.x + 1, p.y));
  float yu = ai_luma(ldc(T0, gDim, p.x, p.y - 1)), yd = ai_luma(ldc(T0, gDim, p.x, p.y + 1));
  float gx = 0.5 * (yr - yl), gy = 0.5 * (yd - yu);
  U0[p] = float4(y, gx * gx, gy * gy, gx * gy);
}
AE_KERNEL(ai_prep)

void k_ai_blur_h(int2 p) {
  float4 c = ldc(T0, gDim, p.x, p.y);
  float4 acc = float4(0.0, 0.0, 0.0, 0.0);
  for (int k = -4; k <= 4; k++) acc = acc + ldc(T0, gDim, p.x + k, p.y) * AI_GK[k + 4];
  U0[p] = float4(c.x, acc.y, acc.z, acc.w);
}
AE_KERNEL(ai_blur_h)

void k_ai_blur_v(int2 p) {
  float4 c = ldc(T0, gDim, p.x, p.y);
  float4 acc = float4(0.0, 0.0, 0.0, 0.0);
  for (int k = -4; k <= 4; k++) acc = acc + ldc(T0, gDim, p.x, p.y + k) * AI_GK[k + 4];
  U0[p] = float4(c.x, acc.y, acc.z, acc.w);
}
AE_KERNEL(ai_blur_v)

float ai_pick(float4 w, int j) { return j == 0 ? w.x : (j == 1 ? w.y : (j == 2 ? w.z : w.w)); }

void k_ai_apply(int2 p) {
  float4 J = T0.Load(int3(p.x, p.y, 0));
  float jxx = J.y, jyy = J.z, jxy = J.w;
  float4 th = T2.Load(int3(0, AI_BUCKETS, 0));                  // header row: thresholds of this model
  float m = 0.5 * (jxx + jyy), d = 0.5 * (jxx - jyy);
  float tmp = sqrt(d * d + jxy * jxy);
  float s = sqrt(max(m + tmp, 0.0)), s2 = sqrt(max(m - tmp, 0.0));
  float coh = (s - s2) / (s + s2 + 1e-6);
  float ang = 0.5 * atan2(2.0 * jxy, jxx - jyy);                // -pi/2 .. pi/2
  int ab = clamp((int)((ang + 1.5707964) / 3.1415927 * 24.0), 0, 23);
  int sb = (s >= th.x ? 1 : 0) + (s >= th.y ? 1 : 0);
  int cb = (coh >= th.z ? 1 : 0) + (coh >= th.w ? 1 : 0);
  int row = (ab * 3 + sb) * 3 + cb;

  float yc = J.x, r = 0.0;
  for (int i = 0; i < 21; i++) {
    float4 w = T2.Load(int3(i, row, 0));
    for (int j = 0; j < 4; j++) {
      int t = i * 4 + j;
      if (t < 81) {
        int dx = t % 9 - 4, dy = t / 9 - 4;
        r = r + ai_pick(w, j) * (ldc(T0, gDim, p.x + dx, p.y + dy).x - yc);
      }
    }
  }

  float4 b = T1.Load(int3(p.x, p.y, 0));
  float g = gF.x * r;
  float4 o = float4(b.x + g, b.y + g, b.z + g, 1.0);
  if (gF.y >= 0.0) {                                            // never leave the local range (+ overshoot): no halos on unseen content
    float4 mn = b, mx = b;
    for (int dy = -1; dy <= 1; dy++)
      for (int dx = -1; dx <= 1; dx++) {
        float4 c = ldc(T1, gDim, p.x + dx, p.y + dy);
        mn = vmin4(mn, c); mx = vmax4(mx, c);
      }
    float4 ov = (mx - mn) * gF.y;
    o = vmin4(vmax4(o, mn - ov), mx + ov);
  }
  U0[p] = float4(o.x, o.y, o.z, 1.0);
}
AE_KERNEL(ai_apply)
