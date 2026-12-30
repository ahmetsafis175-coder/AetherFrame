// update.h -- the two pure parts of the update check (unit-tested): read the release tag and compare versions.
#pragma once
#include <string>

namespace ae {

// "tag_name": "v0.1.21" in GitHub's answer -> "0.1.21"; "" when it is not there or looks wrong
inline std::string releaseTag(const std::string& json) {
  size_t p = json.find("\"tag_name\"");
  if (p == std::string::npos) return "";
  p = json.find('"', json.find(':', p));
  if (p == std::string::npos) return "";
  const size_t e = json.find('"', p + 1);
  if (e == std::string::npos) return "";
  std::string t = json.substr(p + 1, e - p - 1);
  if (!t.empty() && t[0] == 'v') t.erase(0, 1);
  if (t.empty() || t.size() > 20 || t.find_first_not_of("0123456789.") != std::string::npos) return "";
  return t;
}

// true when `latest` is a higher dotted version than `mine`
inline bool newerVersion(const std::string& latest, const std::string& mine) {
  size_t a = 0, b = 0;
  while (a < latest.size() || b < mine.size()) {
    long x = 0, y = 0;
    for (; a < latest.size() && latest[a] != '.'; a++) if (latest[a] >= '0' && latest[a] <= '9') x = x * 10 + (latest[a] - '0');
    for (; b < mine.size() && mine[b] != '.'; b++) if (mine[b] >= '0' && mine[b] <= '9') y = y * 10 + (mine[b] - '0');
    if (x != y) return x > y;
    if (a < latest.size()) a++;
    if (b < mine.size()) b++;
  }
  return false;
}

}  // namespace ae
