#include "sysmon.h"

#include <cstdio>

namespace ae {

namespace {
unsigned long long u64(const FILETIME& f) { return ((unsigned long long)f.dwHighDateTime << 32) | f.dwLowDateTime; }

template <class F>
void load(HMODULE m, const char* name, F& fn) {
  fn = reinterpret_cast<F>(reinterpret_cast<void*>(GetProcAddress(m, name)));
}
}  // namespace

void SysMonitor::init(IDXGIAdapter1* adapter) {
  DXGI_ADAPTER_DESC1 d = {};
  if (adapter) {
    adapter->GetDesc1(&d);
    adapter->QueryInterface(__uuidof(IDXGIAdapter3), (void**)adapter_.put());
  }
  sample();                                             // first CPU reading is only a reference point
  if (d.VendorId != 0x10DE) return;                     // NVML exists for NVIDIA cards only
  // only from System32 (where current drivers put it): never a same-named DLL next to the game or in the working directory
  nvml_ = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (!nvml_) return;
  Ret (*start)() = nullptr;
  Ret (*count)(unsigned*) = nullptr;
  Ret (*byIndex)(unsigned, void**) = nullptr;
  struct Pci { char legacy[16]; unsigned domain, bus, device, pciDeviceId, pciSubSystemId; char busId[32]; };
  Ret (*pci)(void*, Pci*) = nullptr;
  load(nvml_, "nvmlInit_v2", start);
  load(nvml_, "nvmlShutdown", shutdown_);
  load(nvml_, "nvmlDeviceGetCount_v2", count);
  load(nvml_, "nvmlDeviceGetHandleByIndex_v2", byIndex);
  load(nvml_, "nvmlDeviceGetPciInfo_v3", pci);
  if (!start || !shutdown_ || !count || !byIndex || start() != 0) { shutdown_ = nullptr; return; }
  unsigned n = 0;
  if (count(&n) != 0) return;
  for (unsigned i = 0; i < n && !dev_; i++) {           // the NVML card that is the DXGI card we work on
    void* h = nullptr;
    if (byIndex(i, &h) != 0) continue;
    Pci p = {};
    if (n == 1 || (pci && pci(h, &p) == 0 && p.pciDeviceId == ((d.DeviceId << 16) | d.VendorId))) dev_ = h;
  }
  load(nvml_, "nvmlDeviceGetUtilizationRates", util_);
  load(nvml_, "nvmlDeviceGetTemperature", temp_);
  load(nvml_, "nvmlDeviceGetClockInfo", clock_);
  load(nvml_, "nvmlDeviceGetMemoryInfo", mem_);
}

SysMonitor::~SysMonitor() {
  if (shutdown_) shutdown_();
  if (nvml_) FreeLibrary(nvml_);
}

SysSample SysMonitor::sample() {
  SysSample s;
  FILETIME i, k, u;
  if (GetSystemTimes(&i, &k, &u)) {
    const unsigned long long idle = u64(i), total = u64(k) + u64(u);      // kernel time includes idle time
    if (total_ && total > total_) s.cpuPercent = 100.0 * (1.0 - (double)(idle - idle_) / (double)(total - total_));
    idle_ = idle;
    total_ = total;
  }
  MEMORYSTATUSEX m = {};
  m.dwLength = sizeof m;
  if (GlobalMemoryStatusEx(&m)) {
    s.ramTotalMB = (long long)(m.ullTotalPhys >> 20);
    s.ramUsedMB = (long long)((m.ullTotalPhys - m.ullAvailPhys) >> 20);
  }
  if (adapter_) {
    DXGI_QUERY_VIDEO_MEMORY_INFO v = {};
    if (SUCCEEDED(adapter_->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &v))) s.vramProcessMB = (long long)(v.CurrentUsage >> 20);
  }
  if (dev_) {
    Util ut = {};
    Mem mi = {};
    unsigned x = 0;
    if (util_ && util_(dev_, &ut) == 0) s.gpuPercent = (int)ut.gpu;
    if (temp_ && temp_(dev_, 0, &x) == 0) s.gpuTempC = (int)x;          // 0 = the GPU sensor
    if (clock_ && clock_(dev_, 0, &x) == 0) s.gpuClockMHz = (int)x;     // 0 = graphics clock
    if (mem_ && mem_(dev_, &mi) == 0) s.gpuMemUsedMB = (long long)(mi.used >> 20);
  }
  return s;
}

std::string describe(const SysSample& s) {
  auto num = [](long long v, const char* unit) { return v < 0 ? std::string("n/a") : std::to_string(v) + unit; };
  const long long cpu = s.cpuPercent < 0 ? -1 : (long long)(s.cpuPercent + 0.5);
  return "GPU " + num(s.gpuPercent, "%") + "  " + num(s.gpuTempC, " C") + "  " + num(s.gpuClockMHz, " MHz") + "\nVRAM " + num(s.vramProcessMB, " MB (app)") +
         "  CPU " + num(cpu, "%") + "  RAM " + num(s.ramUsedMB, "") + "/" + num(s.ramTotalMB, " MB");
}

}  // namespace ae
