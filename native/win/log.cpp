#include "log.h"

#include <windows.h>

#include <cstdarg>
#include <cstdio>
#include <mutex>

namespace ae {
namespace {

std::mutex gMu;
FILE* gFile = nullptr;

typedef LONG(WINAPI* RtlGetVersionFn)(OSVERSIONINFOW*);

void putLine(const std::string& s) {                  // caller holds gMu
  if (!gFile) return;
  SYSTEMTIME t;
  GetLocalTime(&t);
  std::fprintf(gFile, "%02d:%02d:%02d.%03d  %s\n", (int)t.wHour, (int)t.wMinute, (int)t.wSecond, (int)t.wMilliseconds, s.c_str());
  std::fflush(gFile);
}

}  // namespace

const std::wstring& dataDirW() {
  static const std::wstring dir = [] {
    wchar_t buf[MAX_PATH] = L"";
    const DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", buf, MAX_PATH);
    std::wstring d = (n > 0 && n < MAX_PATH) ? std::wstring(buf) + L"\\AETHERFRAME" : std::wstring(L".");
    CreateDirectoryW(d.c_str(), nullptr);
    return d;
  }();
  return dir;
}

std::wstring logPathW() { return dataDirW() + L"\\log.txt"; }

void logOpen() {
  std::lock_guard<std::mutex> lock(gMu);
  if (gFile) return;
  const std::wstring path = logPathW();
  WIN32_FILE_ATTRIBUTE_DATA fa = {};
  if (GetFileAttributesExW(path.c_str(), GetFileExInfoStandard, &fa) && (fa.nFileSizeHigh != 0 || fa.nFileSizeLow > (1u << 20)))
    MoveFileExW(path.c_str(), (dataDirW() + L"\\log.old.txt").c_str(), MOVEFILE_REPLACE_EXISTING);
  gFile = _wfopen(path.c_str(), L"ab");
  if (!gFile) return;
  std::fputs("\n==================== AETHERFRAME ====================\n", gFile);
  std::string os = "Windows (version unknown)";
  HMODULE nt = GetModuleHandleW(L"ntdll.dll");
  RtlGetVersionFn rtl = nt ? reinterpret_cast<RtlGetVersionFn>(GetProcAddress(nt, "RtlGetVersion")) : nullptr;
  OSVERSIONINFOW v = {};
  v.dwOSVersionInfoSize = sizeof v;
  if (rtl && rtl(&v) == 0) {
    char b[96];
    std::snprintf(b, sizeof b, "Windows %lu.%lu build %lu", (unsigned long)v.dwMajorVersion, (unsigned long)v.dwMinorVersion, (unsigned long)v.dwBuildNumber);
    os = b;
  }
  putLine(std::string("program built ") + __DATE__ + " " + __TIME__ + "; " + os);
}

void logLine(const std::string& s) {
  std::lock_guard<std::mutex> lock(gMu);
  putLine(s);
}

void logf(const char* fmt, ...) {
  char buf[2048];
  va_list ap;
  va_start(ap, fmt);
  std::vsnprintf(buf, sizeof buf, fmt, ap);
  va_end(ap);
  buf[sizeof buf - 1] = '\0';
  logLine(buf);
}

}  // namespace ae
