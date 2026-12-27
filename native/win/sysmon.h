// sysmon.h -- read-only system readings for the on-screen display and the log. Nothing is estimated: a value that Windows or
// the graphics driver does not give is reported as unavailable (negative) and shown as "n/a".
//   CPU, RAM            Win32
//   video memory        DXGI (IDXGIAdapter3, this process's usage on the working card)
//   GPU load/temp/clock NVIDIA's nvml.dll, loaded at run time when the driver installed it (NVIDIA cards only)
#pragma once
#include <windows.h>
#include <dxgi1_4.h>

#include <string>

#include "com_ptr.h"

namespace ae {

struct SysSample {
  double cpuPercent = -1;        // whole system
  long long ramUsedMB = -1, ramTotalMB = -1;
  long long vramProcessMB = -1;  // video memory used by this program
  int gpuPercent = -1, gpuTempC = -1, gpuClockMHz = -1;
  long long gpuMemUsedMB = -1;   // whole card
};

std::string describe(const SysSample& s);   // two ASCII lines

class SysMonitor {
 public:
  SysMonitor() = default;
  SysMonitor(const SysMonitor&) = delete;
  SysMonitor& operator=(const SysMonitor&) = delete;
  ~SysMonitor();
  void init(IDXGIAdapter1* adapter);
  SysSample sample();            // cheap; meant to be called about once a second

 private:
  using Ret = int;               // nvmlReturn_t, 0 = success
  struct Util { unsigned gpu, memory; };
  struct Mem { unsigned long long total, free, used; };
  ComPtr<IDXGIAdapter3> adapter_;
  unsigned long long idle_ = 0, total_ = 0;
  HMODULE nvml_ = nullptr;
  void* dev_ = nullptr;
  Ret (*shutdown_)() = nullptr;
  Ret (*util_)(void*, Util*) = nullptr;
  Ret (*temp_)(void*, int, unsigned*) = nullptr;
  Ret (*clock_)(void*, int, unsigned*) = nullptr;
  Ret (*mem_)(void*, Mem*) = nullptr;
};

}  // namespace ae
