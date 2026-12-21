// cpu_backend.h -- runs the very same HLSL kernels on the CPU (through hlsl_shim.h). Used to verify the engine on any
// machine and as a slow-but-correct fallback; the Windows build uses win/d3d11_backend.cpp instead.
#pragma once
#include <map>
#include <string>
#include <vector>
#include "../engine/backend.h"

namespace ae {

class CpuBackend : public Backend {
 public:
  Tex newTex(int w, int h, Fmt fmt) override;
  Buf newBuf(int nInts) override;
  void dispatch(K k, const Bind& b, const Params& p) override;
  void upload(Tex t, const void* src, int rowBytes) override;
  void download(Tex t, void* dst, int rowBytes) override;
  void beginStage(const char* name) override;
  void endStage() override;
  void beginFrameTiming() override { stageMs_.clear(); kernelMs_.clear(); stageRdMB_.clear(); stageWrMB_.clear(); stageBufM_.clear(); }
  bool stageTimes(std::vector<std::pair<std::string, double>>& out) override;

  // per-stage wall time in milliseconds, accumulated since the last resetTimes()
  const std::map<std::string, double>& stageMs() const { return stageMs_; }
  const std::map<std::string, double>& kernelMs() const { return kernelMs_; }
  void resetTimes() { stageMs_.clear(); kernelMs_.clear(); stageRdMB_.clear(); stageWrMB_.clear(); stageBufM_.clear(); }
  // hardware independent cost proxy: megabytes of texels read / written and millions of structured-buffer accesses per stage (no cache model)
  const std::map<std::string, double>& stageReadMB() const { return stageRdMB_; }
  const std::map<std::string, double>& stageWriteMB() const { return stageWrMB_; }
  const std::map<std::string, double>& stageBufMops() const { return stageBufM_; }
  long long oobAccesses() const;           // out-of-range Load()s / stores seen by the shim (must stay 0)

 private:
  struct T { std::vector<unsigned char> d; int w, h; Fmt f; };
  std::vector<T> tex_;
  std::vector<std::vector<int>> buf_;
  std::map<std::string, double> stageMs_, kernelMs_, stageRdMB_, stageWrMB_, stageBufM_;
  long long rd0_ = 0, wr0_ = 0, bo0_ = 0;
  std::string stage_;
  double stageT0_ = 0;
};

// self-checks of the shader helpers (3x3 median network, reflect-101, tables); returns the number of failures
int cpuUnitTests();

}  // namespace ae
