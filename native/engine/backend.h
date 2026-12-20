// backend.h -- the only thing the engine needs from a GPU API. Implemented by the CPU reference backend
// (cpu_ref/cpu_backend.cpp, used to verify the kernels on any machine) and by the D3D11 backend (win/d3d11_backend.cpp).
#pragma once
#include <cstddef>
#include <string>
#include <utility>
#include <vector>
#include "aether_kernel_list.h"

namespace ae {

enum class Fmt { F32x4, BGRA8, RGBA8 };

enum class K {
#define X(n) n,
  AE_KERNEL_LIST(X)
#undef X
  COUNT
};
inline const char* kernelName(K k) {
  static const char* names[] = {
#define X(n) #n,
    AE_KERNEL_LIST(X)
#undef X
  };
  return names[(int)k];
}

using Tex = int;   // opaque handles, -1 = none
using Buf = int;
constexpr int kNone = -1;

// mirrors cbuffer Params in aether_kernels.hlsl (48 bytes)
struct Params {
  int dim[2] = {0, 0};
  int dim2[2] = {0, 0};
  float f[4] = {0, 0, 0, 0};
  int i[4] = {0, 0, 0, 0};
};
static_assert(sizeof(Params) == 48, "Params must match the 48-byte cbuffer in aether_kernels.hlsl (and be a multiple of 16 for a D3D11 constant buffer)");
struct Bind {
  Tex t[5] = {-1, -1, -1, -1, -1};   // t0..t4 (read)
  Tex u[2] = {-1, -1};               // u0,u1 (write)
  Buf b[3] = {-1, -1, -1};           // u2..u4 (read/write int buffers)
};

class Backend {
 public:
  virtual ~Backend() {}
  virtual Tex newTex(int w, int h, Fmt fmt) = 0;
  virtual Buf newBuf(int nInts) = 0;
  virtual void dispatch(K k, const Bind& b, const Params& p) = 0;   // runs ceil(dim/8) groups of 8x8 threads
  // false when a kernel could not be compiled on this machine (only the optional ai_* kernels may be missing); never dispatch such a kernel
  virtual bool hasKernel(K k) const { (void)k; return true; }
  virtual void upload(Tex t, const void* src, int rowBytes) = 0;
  virtual void download(Tex t, void* dst, int rowBytes) = 0;       // blocks until the GPU is done
  virtual void beginStage(const char*) {}
  virtual void endStage() {}
  virtual void finish() {}                                   // wait until all queued work has completed
  // optional per-stage timings (GPU timestamps on D3D11, wall clock on the CPU backend); milliseconds
  virtual void beginFrameTiming() {}
  virtual void endFrameTiming() {}
  virtual bool stageTimes(std::vector<std::pair<std::string, double>>& out) { (void)out; return false; }
};

}  // namespace ae
