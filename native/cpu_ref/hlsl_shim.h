// hlsl_shim.h -- lets shaders/aether_kernels.hlsl compile as plain C++ so the SAME kernel source that runs on the GPU
// can be executed (and verified) on a CPU. Only the small HLSL subset used by the kernels is provided.
// Nothing in here is used by the Windows/D3D11 build.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

// ---------------------------------------------------------------------------------------------------------------
// scalar helpers (HLSL intrinsics)
inline float saturate(float x) { return x < 0.f ? 0.f : (x > 1.f ? 1.f : x); }
inline float lerp(float a, float b, float t) { return a + (b - a) * t; }
inline int clamp(int x, int lo, int hi) { return x < lo ? lo : (x > hi ? hi : x); }
inline float clamp(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }
inline float rsqrt(float x) { return 1.0f / std::sqrt(x); }
using std::abs; using std::sqrt; using std::exp; using std::floor; using std::min; using std::max; using std::atan2;
inline float min(float a, int b) { return a < (float)b ? a : (float)b; }
inline float max(float a, int b) { return a > (float)b ? a : (float)b; }
inline float min(int a, float b) { return (float)a < b ? (float)a : b; }
inline float max(int a, float b) { return (float)a > b ? (float)a : b; }

// ---------------------------------------------------------------------------------------------------------------
// vectors
struct int2 { int x = 0, y = 0; int2() = default; int2(int a, int b) : x(a), y(b) {} };
struct int3 { int x = 0, y = 0, z = 0; int3() = default; int3(int a, int b, int c) : x(a), y(b), z(c) {} int3(int2 v, int c) : x(v.x), y(v.y), z(c) {} };
struct int4 { int x = 0, y = 0, z = 0, w = 0; int4() = default; int4(int a, int b, int c, int d) : x(a), y(b), z(c), w(d) {} };

struct float2 {
  float x = 0, y = 0;
  float2() = default; float2(float a, float b) : x(a), y(b) {} explicit float2(float a) : x(a), y(a) {} explicit float2(int2 v) : x((float)v.x), y((float)v.y) {}
  float& operator[](int i) { return (&x)[i]; } float operator[](int i) const { return (&x)[i]; }
};
struct float3 {
  float x = 0, y = 0, z = 0;
  float3() = default; float3(float a, float b, float c) : x(a), y(b), z(c) {} explicit float3(float a) : x(a), y(a), z(a) {}
  float& operator[](int i) { return (&x)[i]; } float operator[](int i) const { return (&x)[i]; }
};
struct float4 {
  float x = 0, y = 0, z = 0, w = 0;
  float4() = default; float4(float a, float b, float c, float d) : x(a), y(b), z(c), w(d) {} explicit float4(float a) : x(a), y(a), z(a), w(a) {}
  float4(float2 a, float2 b) : x(a.x), y(a.y), z(b.x), w(b.y) {} float4(float3 a, float d) : x(a.x), y(a.y), z(a.z), w(d) {}
  float& operator[](int i) { return (&x)[i]; } float operator[](int i) const { return (&x)[i]; }
};

template <class V> struct vec_n { static const int n = 0; };
template <> struct vec_n<float2> { static const int n = 2; };
template <> struct vec_n<float3> { static const int n = 3; };
template <> struct vec_n<float4> { static const int n = 4; };
#define AE_VEC(V) typename std::enable_if<vec_n<V>::n != 0, V>::type
template <class V> AE_VEC(V) operator+(V a, V b) { for (int i = 0; i < vec_n<V>::n; i++) a[i] += b[i]; return a; }
template <class V> AE_VEC(V) operator-(V a, V b) { for (int i = 0; i < vec_n<V>::n; i++) a[i] -= b[i]; return a; }
template <class V> AE_VEC(V) operator*(V a, V b) { for (int i = 0; i < vec_n<V>::n; i++) a[i] *= b[i]; return a; }
template <class V> AE_VEC(V) operator/(V a, V b) { for (int i = 0; i < vec_n<V>::n; i++) a[i] /= b[i]; return a; }
template <class V> AE_VEC(V) operator*(V a, float s) { for (int i = 0; i < vec_n<V>::n; i++) a[i] *= s; return a; }
template <class V> AE_VEC(V) operator*(float s, V a) { for (int i = 0; i < vec_n<V>::n; i++) a[i] *= s; return a; }
template <class V> AE_VEC(V) operator/(V a, float s) { for (int i = 0; i < vec_n<V>::n; i++) a[i] /= s; return a; }
template <class V> AE_VEC(V) operator+(V a, float s) { for (int i = 0; i < vec_n<V>::n; i++) a[i] += s; return a; }
template <class V> AE_VEC(V) operator-(V a, float s) { for (int i = 0; i < vec_n<V>::n; i++) a[i] -= s; return a; }
template <class V> AE_VEC(V) operator-(V a) { for (int i = 0; i < vec_n<V>::n; i++) a[i] = -a[i]; return a; }
template <class V> AE_VEC(V) lerp(V a, V b, float t) { for (int i = 0; i < vec_n<V>::n; i++) a[i] = a[i] + (b[i] - a[i]) * t; return a; }
inline float dot(float2 a, float2 b) { return a.x * b.x + a.y * b.y; }
inline float length(float2 a) { return std::sqrt(a.x * a.x + a.y * a.y); }

// ---------------------------------------------------------------------------------------------------------------
// resources: backing store is set by the CPU backend before each dispatch
extern long long g_oob_loads;   // out-of-range Load()s (D3D returns zeros for these; a correct kernel never does it)
extern long long g_rd_bytes, g_wr_bytes, g_buf_ops;   // traffic counters (texel bytes read / written, structured-buffer accesses): a hardware independent cost proxy

enum { SHIM_F32X4 = 0, SHIM_BGRA8 = 1, SHIM_RGBA8 = 2 };

template <class T> struct Texture2D {
  const unsigned char* data = nullptr; int w = 0, h = 0, fmt = SHIM_F32X4;
  float4 Load(int3 p) const {
    if (!data || p.x < 0 || p.y < 0 || p.x >= w || p.y >= h) { g_oob_loads++; return float4(); }
    size_t i = (size_t)p.y * w + p.x;
    g_rd_bytes += fmt == SHIM_F32X4 ? 16 : 4;
    if (fmt == SHIM_F32X4) { const float* f = (const float*)data + i * 4; return float4(f[0], f[1], f[2], f[3]); }
    const unsigned char* b = data + i * 4; const float k = 1.0f / 255.0f;
    if (fmt == SHIM_BGRA8) return float4(b[2] * k, b[1] * k, b[0] * k, b[3] * k);   // shader sees logical (R,G,B,A)
    return float4(b[0] * k, b[1] * k, b[2] * k, b[3] * k);
  }
};
template <class T> struct RWTexture2D {
  unsigned char* data = nullptr; int w = 0, h = 0, fmt = SHIM_F32X4;
  struct Ref {
    RWTexture2D* t; int x, y;
    void operator=(float4 v) const {
      if (!t->data || x < 0 || y < 0 || x >= t->w || y >= t->h) { g_oob_loads++; return; }
      size_t i = (size_t)y * t->w + x;
      g_wr_bytes += t->fmt == SHIM_F32X4 ? 16 : 4;
      if (t->fmt == SHIM_F32X4) { float* f = (float*)t->data + i * 4; f[0] = v.x; f[1] = v.y; f[2] = v.z; f[3] = v.w; return; }
      unsigned char* b = t->data + i * 4;
      auto q = [](float c) { return (unsigned char)(saturate(c) * 255.0f + 0.5f); };
      if (t->fmt == SHIM_BGRA8) { b[2] = q(v.x); b[1] = q(v.y); b[0] = q(v.z); b[3] = q(v.w); }
      else { b[0] = q(v.x); b[1] = q(v.y); b[2] = q(v.z); b[3] = q(v.w); }
    }
  };
  Ref operator[](int2 p) { return Ref{this, p.x, p.y}; }
};
template <class T> struct RWStructuredBuffer {
  T* data = nullptr; int n = 0;
  T& operator[](int i) { g_buf_ops++; if (!data || i < 0 || i >= n) { g_oob_loads++; static T dummy; dummy = T(); return dummy; } return data[i]; }
};
inline void InterlockedAdd(int& dst, int v) { dst += v; }   // CPU dispatch is serial; integer adds are order independent anyway

extern Texture2D<float4> T0, T1, T2, T3, T4;
extern RWTexture2D<float4> U0, U1;
extern RWStructuredBuffer<int> B0, B1, B2;
extern int2 gDim, gDim2;
extern float4 gF;
extern int4 gI;
