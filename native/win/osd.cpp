#include "osd.h"

#ifndef WDA_EXCLUDEFROMCAPTURE
#define WDA_EXCLUDEFROMCAPTURE 0x00000011
#endif

namespace ae {

static const wchar_t* kOsdClass = L"AETHERFRAME_Osd";

LRESULT CALLBACK Osd::wndProc(HWND h, UINT m, WPARAM w, LPARAM l) {
  Osd* self = (Osd*)GetWindowLongPtrW(h, GWLP_USERDATA);
  if (m == WM_NCCREATE) {
    SetWindowLongPtrW(h, GWLP_USERDATA, (LONG_PTR)((CREATESTRUCTW*)l)->lpCreateParams);
    return DefWindowProcW(h, m, w, l);
  }
  if (self && m == WM_PAINT) { self->paint(); return 0; }
  if (m == WM_ERASEBKGND) return 1;
  if (m == WM_NCHITTEST) return HTTRANSPARENT;
  if (m == WM_MOUSEACTIVATE) return MA_NOACTIVATE;
  return DefWindowProcW(h, m, w, l);
}

bool Osd::init(HWND owner, bool topmost) {
  topmost_ = topmost;
  HDC dc = GetDC(nullptr);
  dpi_ = GetDeviceCaps(dc, LOGPIXELSX);
  ReleaseDC(nullptr, dc);
  HINSTANCE inst = GetModuleHandleW(nullptr);
  WNDCLASSEXW wc = {};
  wc.cbSize = sizeof wc;
  wc.lpfnWndProc = &Osd::wndProc;
  wc.hInstance = inst;
  wc.lpszClassName = kOsdClass;
  RegisterClassExW(&wc);
  DWORD ex = WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW;
  if (topmost) ex |= WS_EX_TOPMOST;
  hwnd_ = CreateWindowExW(ex, kOsdClass, L"AETHERFRAME OSD", WS_POPUP, 0, 0, 10, 10, owner, nullptr, inst, this);
  if (!hwnd_) return false;
  SetLayeredWindowAttributes(hwnd_, 0, 225, LWA_ALPHA);
  SetWindowDisplayAffinity(hwnd_, WDA_EXCLUDEFROMCAPTURE);      // if this fails (old Windows) the panel may appear in the picture; it can be switched off with Ctrl+Alt+F8
  font_ = CreateFontW(-MulDiv(15, dpi_, 96), 0, 0, 0, FW_NORMAL, 0, 0, 0, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY,
                      FIXED_PITCH | FF_MODERN, L"Consolas");
  return true;
}

Osd::~Osd() {
  if (hwnd_) DestroyWindow(hwnd_);
  if (font_) DeleteObject(font_);
}

void Osd::setVisible(bool v) {
  visible_ = v;
  if (hwnd_) ShowWindow(hwnd_, v ? SW_SHOWNOACTIVATE : SW_HIDE);
}

void Osd::update(const std::wstring& text, const RECT& anchor) {
  if (!hwnd_) return;
  text_ = text;
  const int pad = MulDiv(8, dpi_, 96), margin = MulDiv(12, dpi_, 96);
  HDC dc = GetDC(hwnd_);
  HGDIOBJ old = SelectObject(dc, font_);
  RECT r = {0, 0, 0, 0};
  DrawTextW(dc, text_.c_str(), -1, &r, DT_CALCRECT | DT_NOPREFIX);
  SelectObject(dc, old);
  ReleaseDC(hwnd_, dc);
  const int w = r.right - r.left + 2 * pad, h = r.bottom - r.top + 2 * pad;
  SetWindowPos(hwnd_, topmost_ ? HWND_TOPMOST : HWND_TOP, anchor.left + margin, anchor.top + margin, w, h,
               SWP_NOACTIVATE | (visible_ ? SWP_SHOWWINDOW : SWP_HIDEWINDOW));
  InvalidateRect(hwnd_, nullptr, FALSE);
}

void Osd::paint() {
  PAINTSTRUCT ps;
  HDC dc = BeginPaint(hwnd_, &ps);
  RECT c;
  GetClientRect(hwnd_, &c);
  HBRUSH br = CreateSolidBrush(RGB(14, 18, 26));
  FillRect(dc, &c, br);
  DeleteObject(br);
  const int pad = MulDiv(8, dpi_, 96);
  RECT t = {c.left + pad, c.top + pad, c.right - pad, c.bottom - pad};
  HGDIOBJ old = SelectObject(dc, font_);
  SetBkMode(dc, TRANSPARENT);
  SetTextColor(dc, RGB(120, 235, 200));
  DrawTextW(dc, text_.c_str(), -1, &t, DT_NOPREFIX);
  SelectObject(dc, old);
  EndPaint(hwnd_, &ps);
}

}  // namespace ae
