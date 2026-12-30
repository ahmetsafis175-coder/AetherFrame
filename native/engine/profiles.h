// profiles.h -- per-game settings ("profiles.ini"). Header only and platform independent: the text format is parsed and written
// here (unit-tested); the Windows host only reads and writes the file.
//
//   [game.exe]
//   mult=3          fixed multiplier 2..8
//   target=0        target FPS (0 = use the multiplier)
//   flow=25         Flow Scale in percent (0 = automatic)
//   perf=1          Performance mode
//   upscale=5       0 off, 1 nearest, 2 bilinear, 3 bicubic, 4 Lanczos, 5 AI (neural network)
//   sharpen=30      0..100
//   blur=0          motion blur 0..100 (0 = off)
//   hud=1           HUD protection (1 = on)
//   limit=0         FPS limiter: most frames shown per second (0 = off)
#pragma once
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <map>
#include <sstream>
#include <string>

namespace ae {

struct GameProfile {
  int mult = 2, targetFps = 0, flowPercent = 0, upscale = 0, sharpen = 0, motionBlur = 0;
  bool perf = false;
  bool hud = true;
  int fpsLimit = 0;
  bool operator==(const GameProfile& o) const {
    return mult == o.mult && targetFps == o.targetFps && flowPercent == o.flowPercent && upscale == o.upscale && sharpen == o.sharpen && perf == o.perf && motionBlur == o.motionBlur && hud == o.hud && fpsLimit == o.fpsLimit;
  }
};
using ProfileMap = std::map<std::string, GameProfile>;

inline GameProfile sanitizeProfile(GameProfile p) {
  p.mult = std::min(8, std::max(2, p.mult));
  p.targetFps = p.targetFps <= 0 ? 0 : std::min(1000, std::max(20, p.targetFps));
  p.flowPercent = p.flowPercent <= 0 ? 0 : std::min(100, std::max(10, p.flowPercent));
  p.upscale = std::min(5, std::max(0, p.upscale));
  p.sharpen = std::min(100, std::max(0, p.sharpen));
  p.motionBlur = std::min(100, std::max(0, p.motionBlur));
  p.fpsLimit = p.fpsLimit <= 0 ? 0 : std::min(1000, std::max(20, p.fpsLimit));
  return p;
}

// "C:\Games\Foo\Game.EXE" -> "game.exe"; characters outside [a-z0-9._ +-] become '_'; at most 64 characters; "" if nothing is left
inline std::string normalizeExeName(const std::string& path) {
  size_t cut = path.find_last_of("\\/");
  std::string n = cut == std::string::npos ? path : path.substr(cut + 1);
  std::string o;
  for (unsigned char c : n) {
    if (o.size() >= 64) break;
    c = (unsigned char)std::tolower(c);
    o += (std::isalnum(c) && c < 128) || c == '.' || c == '_' || c == ' ' || c == '+' || c == '-' ? (char)c : '_';
  }
  while (!o.empty() && o.back() == ' ') o.pop_back();
  return o;
}

inline std::string profilesToText(const ProfileMap& m) {
  std::ostringstream o;
  o << "; AETHERFRAME per-game settings. Edit freely; unknown lines are ignored.\n";
  for (const auto& kv : m) {
    const GameProfile p = sanitizeProfile(kv.second);
    o << "\n[" << kv.first << "]\nmult=" << p.mult << "\ntarget=" << p.targetFps << "\nflow=" << p.flowPercent << "\nperf=" << (p.perf ? 1 : 0)
      << "\nupscale=" << p.upscale << "\nsharpen=" << p.sharpen << "\nblur=" << p.motionBlur << "\nhud=" << (p.hud ? 1 : 0) << "\nlimit=" << p.fpsLimit << "\n";
  }
  return o.str();
}

inline ProfileMap profilesFromText(const std::string& text) {
  ProfileMap m;
  std::istringstream in(text);
  std::string line, cur;
  auto trim = [](std::string s) {
    size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
    return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
  };
  while (std::getline(in, line)) {
    line = trim(line);
    if (line.empty() || line[0] == ';' || line[0] == '#') continue;
    if (line[0] == '[') {
      const size_t e = line.find(']');
      cur = e == std::string::npos ? std::string() : normalizeExeName(line.substr(1, e - 1));
      if (!cur.empty() && !m.count(cur)) m[cur] = GameProfile();
      continue;
    }
    if (cur.empty()) continue;
    const size_t eq = line.find('=');
    if (eq == std::string::npos) continue;
    const std::string k = trim(line.substr(0, eq));
    const int v = std::atoi(trim(line.substr(eq + 1)).c_str());
    GameProfile& p = m[cur];
    if (k == "mult") p.mult = v;
    else if (k == "target") p.targetFps = v;
    else if (k == "flow") p.flowPercent = v;
    else if (k == "perf") p.perf = v != 0;
    else if (k == "upscale") p.upscale = v;
    else if (k == "sharpen") p.sharpen = v;
    else if (k == "blur") p.motionBlur = v;
    else if (k == "hud") p.hud = v != 0;
    else if (k == "limit") p.fpsLimit = v;
  }
  for (auto& kv : m) kv.second = sanitizeProfile(kv.second);
  return m;
}

}  // namespace ae
