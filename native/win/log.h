// log.h -- a small thread-safe log file: %LOCALAPPDATA%\AETHERFRAME\log.txt
// Everything that matters for support goes in here: the graphics cards found, the checks that passed or failed, shader compile
// errors, capture problems, GPU resets and the speed measured while running. When something does not work the user sends this file.
#pragma once
#include <string>

namespace ae {

const std::wstring& dataDirW();        // %LOCALAPPDATA%\AETHERFRAME (created on first use; "." if the variable is missing)
std::wstring logPathW();
void logOpen();                        // safe to call more than once; a log bigger than 1 MB is moved to log.old.txt first
void logLine(const std::string& s);    // one timestamped line (UTF-8); a no-op before logOpen()
#if defined(__GNUC__)
void logf(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
#else
void logf(const char* fmt, ...);
#endif

}  // namespace ae
