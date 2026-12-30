#include "support.h"

#include <windows.h>
#include <winhttp.h>

#include <filesystem>
#include <fstream>
#include <sstream>

#include "log.h"
#include "../engine/update.h"

#ifndef AE_VERSION_STR
#define AE_VERSION_STR "dev"
#endif

namespace ae {

const wchar_t* kReleasesUrl = L"https://github.com/ahmetsafis175-coder/AetherFrame/releases/latest";

std::string appVersion() { return AE_VERSION_STR; }

std::wstring writeReport() {
  logOpen();
  const std::wstring dir = dataDirW(), out = dir + L"\\report.txt";
  std::ofstream f(std::filesystem::path(out), std::ios::binary);
  if (!f) return L"";
  f << "AETHERFRAME report, version " << appVersion() << "\n";
  for (const wchar_t* name : {L"settings.ini", L"profiles.ini", L"selftest.txt", L"log.txt"}) {
    f << "\n===================== " << std::filesystem::path(name).u8string() << " =====================\n";
    std::ifstream in(std::filesystem::path(dir + L"\\" + name), std::ios::binary);
    if (!in) { f << "(not there)\n"; continue; }
    std::ostringstream ss;
    ss << in.rdbuf();
    f << ss.str();
  }
  f.close();
  return f ? out : L"";
}

bool latestRelease(std::string& version, std::string& err) {
  struct Handle {
    HINTERNET h;
    ~Handle() { if (h) WinHttpCloseHandle(h); }
  };
  Handle s{WinHttpOpen(L"AETHERFRAME", WINHTTP_ACCESS_TYPE_DEFAULT_PROXY, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0)};
  if (!s.h) { err = "WinHTTP is not available"; return false; }
  WinHttpSetTimeouts(s.h, 5000, 5000, 5000, 5000);
  Handle c{WinHttpConnect(s.h, L"api.github.com", INTERNET_DEFAULT_HTTPS_PORT, 0)};
  Handle r{c.h ? WinHttpOpenRequest(c.h, L"GET", L"/repos/ahmetsafis175-coder/AetherFrame/releases/latest", nullptr, WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, WINHTTP_FLAG_SECURE)
               : nullptr};
  if (!r.h || !WinHttpSendRequest(r.h, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0, 0) || !WinHttpReceiveResponse(r.h, nullptr)) {
    err = "cannot reach github.com (no internet connection?)";
    return false;
  }
  std::string body;
  char buf[4096];
  DWORD got = 0;
  while (body.size() < 512 * 1024 && WinHttpReadData(r.h, buf, sizeof buf, &got) && got > 0) body.append(buf, got);
  version = releaseTag(body);
  if (version.empty()) { err = "github.com did not name a release"; return false; }
  return true;
}

}  // namespace ae
