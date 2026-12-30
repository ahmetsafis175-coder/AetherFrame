// support.h -- error report and update check (both only when the user presses the button).
#pragma once
#include <string>

namespace ae {

std::string appVersion();                                  // "0.1.N" from the build server, "dev" for a local build
std::wstring writeReport();                                // log + self-test + settings + profiles in one text file; "" if it failed
bool latestRelease(std::string& version, std::string& err);   // asks github.com for the newest release
extern const wchar_t* kReleasesUrl;

}  // namespace ae
