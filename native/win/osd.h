// osd.h -- the on-screen display: a small dark panel with a few lines of text (frame rates, delay, settings).
// It is a separate click-through window, hidden from the screen capture, so it never ends up inside the generated picture.
#pragma once
#include <windows.h>

#include <string>

namespace ae {

class Osd {
 public:
  Osd() = default;
  Osd(const Osd&) = delete;
  Osd& operator=(const Osd&) = delete;
  ~Osd();

  // owner: the output window (the panel stays above it). topmost: also above the game (overlay / full-screen output).
  bool init(HWND owner, bool topmost);
  void setVisible(bool v);
  bool visible() const { return visible_; }
  // lines separated by '\n'; the panel is placed at the top-left corner of `anchor` (desktop coordinates)
  void update(const std::wstring& text, const RECT& anchor);

 private:
  static LRESULT CALLBACK wndProc(HWND, UINT, WPARAM, LPARAM);
  void paint();

  HWND hwnd_ = nullptr;
  HFONT font_ = nullptr;
  std::wstring text_;
  bool visible_ = true, topmost_ = false;
  int dpi_ = 96;
};

}  // namespace ae
