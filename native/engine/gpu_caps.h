// gpu_caps.h -- what the graphics card can do, as a plain report. The Windows host fills the struct from DXGI / Direct3D 11.
#pragma once
#include <cstdio>
#include <string>

#include "gpu_budget.h"

namespace ae {

struct GpuCaps {
  std::string name, driver;
  unsigned vendorId = 0, deviceId = 0;
  unsigned long long sharedMB = 0;
  MemoryInfo memory;
  int featureLevel = 0;                 // 0xb000 = 11_0, 0xb100 = 11_1; 0 = no Direct3D 11 device
  bool typedUavStore = false;           // RGBA32F and RGBA8 writable from compute shaders
  bool software = false;
};

inline const char* vendorName(unsigned id) {
  switch (id) {
    case 0x10DE: return "NVIDIA";
    case 0x1002: return "AMD";
    case 0x8086: return "Intel";
    case 0x1414: return "Microsoft";
    default: return "unknown vendor";
  }
}

// empty = the card can run AETHERFRAME, else the reason it cannot
inline std::string unsupportedReason(const GpuCaps& c) {
  if (c.featureLevel == 0) return "no Direct3D 11 device could be created";
  if (c.featureLevel < 0xb000) return "Direct3D feature level below 11_0: no Shader Model 5.0 compute shaders";
  if (!c.typedUavStore) return "compute shaders cannot write the needed texture formats (typed UAV store)";
  return "";
}

inline std::string capsReport(const GpuCaps& c, const BudgetPolicy& policy) {
  const Budget b = computeBudget(c.memory, policy);
  const std::string bad = unsupportedReason(c);
  const bool fl11 = c.featureLevel >= 0xb000;
  char t[1600];
  std::snprintf(t, sizeof t,
                "GPU: %s\n"
                "  vendor: %s (0x%04X), device 0x%04X%s\n"
                "  driver: %s\n"
                "  memory: %llu MB dedicated, %llu MB shared\n"
                "  Direct3D feature level: %s\n"
                "  compute shaders, Shader Model 5.0: %s\n"
                "  typed UAV store (RGBA32F, RGBA8): %s\n"
                "  AETHERFRAME memory budget: %llu MB (%s)\n"
                "  DLSS / Tensor Cores: not used by this program on any card\n"
                "  result: %s\n",
                c.name.c_str(), vendorName(c.vendorId), c.vendorId, c.deviceId, c.software ? " (software renderer)" : "",
                c.driver.empty() ? "unknown" : c.driver.c_str(), c.memory.dedicatedMB, c.sharedMB,
                c.featureLevel >= 0xb100 ? "11_1 or higher" : (fl11 ? "11_0" : "below 11_0"), fl11 ? "yes" : "no",
                c.typedUavStore ? "yes" : "no", b.mb, b.why.c_str(), bad.empty() ? "supported" : ("NOT supported: " + bad).c_str());
  return t;
}

}  // namespace ae
