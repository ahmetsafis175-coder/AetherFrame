#include "presenter.h"

#include <dxgi1_5.h>

#include <cstdio>

#include "log.h"

#ifndef WDA_EXCLUDEFROMCAPTURE
#define WDA_EXCLUDEFROMCAPTURE 0x00000011
#endif
#ifndef DXGI_PRESENT_ALLOW_TEARING
#define DXGI_PRESENT_ALLOW_TEARING 0x00000200UL
#endif
#ifndef DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING
#define DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING 2048
#endif

namespace ae {

static const wchar_t* kClass = L"AETHERFRAME_Output";
static const int kHotQuit = 1, kHotToggle = 2, kHotOsd = 3, kHotMultUp = 4, kHotMultDown = 5, kHotHud = 6, kHotLimit = 7;

LRESULT CALLBACK Presenter::wndProc(HWND h, UINT m, WPARAM w, LPARAM l) {
  Presenter* self = (Presenter*)GetWindowLongPtrW(h, GWLP_USERDATA);
  if (m == WM_NCCREATE) {
    CREATESTRUCTW* cs = (CREATESTRUCTW*)l;
    SetWindowLongPtrW(h, GWLP_USERDATA, (LONG_PTR)cs->lpCreateParams);
    return DefWindowProcW(h, m, w, l);
  }
  return self ? self->handle(h, m, w, l) : DefWindowProcW(h, m, w, l);
}

LRESULT Presenter::handle(HWND h, UINT m, WPARAM w, LPARAM l) {
  switch (m) {
    case WM_CLOSE: quit_ = true; return 0;
    case WM_DESTROY: return 0;
    case WM_KEYDOWN:
      if (w == VK_ESCAPE && mode_ != Mode::Overlay) quit_ = true;
      return 0;
    case WM_HOTKEY:
      if ((int)w == kHotQuit) quit_ = true;
      if ((int)w == kHotToggle) toggle_ = true;
      if ((int)w == kHotOsd) osdToggle_ = true;
      if ((int)w == kHotMultUp) multStep_++;
      if ((int)w == kHotMultDown) multStep_--;
      if ((int)w == kHotHud) hudToggle_ = true;
      if ((int)w == kHotLimit) limitCycle_ = true;
      return 0;
    case WM_NCHITTEST:
      if (mode_ == Mode::Overlay) return HTTRANSPARENT;       // the mouse and keyboard keep going to the game underneath
      break;
    case WM_ERASEBKGND: return 1;
  }
  return DefWindowProcW(h, m, w, l);
}

bool Presenter::init(ID3D11Device* dev, Mode mode, int w, int h, const RECT& mon, bool vsync, bool excludeFromCapture, std::string& err) {   // mon = placement
  mode_ = mode;
  vsync_ = vsync;
  HINSTANCE inst = GetModuleHandleW(nullptr);
  WNDCLASSEXW wc = {};
  wc.cbSize = sizeof wc;
  wc.lpfnWndProc = &Presenter::wndProc;
  wc.hInstance = inst;
  wc.hCursor = LoadCursorW(nullptr, (LPCWSTR)IDC_ARROW);
  wc.lpszClassName = kClass;
  RegisterClassExW(&wc);

  DWORD style = WS_OVERLAPPEDWINDOW, ex = 0;
  int x = CW_USEDEFAULT, y = CW_USEDEFAULT, ww = w, wh = h;
  if (mode == Mode::Window) {
    int cw = w > 1280 ? 1280 : w;
    int ch = (int)((long long)cw * h / w);
    RECT r = {0, 0, cw, ch};
    AdjustWindowRect(&r, style, FALSE);
    ww = r.right - r.left;
    wh = r.bottom - r.top;
  } else {
    style = WS_POPUP;
    x = mon.left; y = mon.top; ww = mon.right - mon.left; wh = mon.bottom - mon.top;
    if (mode == Mode::Overlay) ex = WS_EX_TOPMOST | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW;
  }
  hwnd_ = CreateWindowExW(ex, kClass, L"AETHERFRAME", style, x, y, ww, wh, nullptr, nullptr, inst, this);
  if (!hwnd_) { err = "CreateWindowEx failed"; return false; }
  if (mode == Mode::Overlay) SetLayeredWindowAttributes(hwnd_, 0, 255, LWA_ALPHA);

  if (excludeFromCapture && !SetWindowDisplayAffinity(hwnd_, WDA_EXCLUDEFROMCAPTURE))
    std::fprintf(stderr, "warning: SetWindowDisplayAffinity(EXCLUDEFROMCAPTURE) failed (needs Windows 10 version 2004 or later). The capture may see this window and feed back on itself; use a second monitor.\n");

  ComPtr<IDXGIDevice> dxgiDev;
  ComPtr<IDXGIAdapter> ad;
  ComPtr<IDXGIFactory2> fac;
  ComPtr<ID3D11Device> d = ComPtr<ID3D11Device>::share(dev);
  if (FAILED(d.as(dxgiDev)) || FAILED(dxgiDev->GetAdapter(ad.put())) || FAILED(ad->GetParent(__uuidof(IDXGIFactory2), (void**)fac.put()))) { err = "cannot get the DXGI factory"; return false; }

  ComPtr<IDXGIFactory5> f5;
  BOOL allow = FALSE;
  if (SUCCEEDED(fac.as(f5)) && SUCCEEDED(f5->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &allow, sizeof allow))) tearing_ = allow != FALSE;

  DXGI_SWAP_CHAIN_DESC1 sd = {};
  sd.Width = (UINT)w;
  sd.Height = (UINT)h;
  sd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
  sd.SampleDesc.Count = 1;
  sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
  sd.BufferCount = 2;
  sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
  sd.Scaling = DXGI_SCALING_STRETCH;
  sd.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
  sd.Flags = tearing_ ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;
  HRESULT hr = fac->CreateSwapChainForHwnd(dev, hwnd_, &sd, nullptr, nullptr, sc_.put());
  if (FAILED(hr)) { char b[64]; std::snprintf(b, sizeof b, "CreateSwapChainForHwnd failed 0x%08X", (unsigned)hr); err = b; return false; }
  fac->MakeWindowAssociation(hwnd_, DXGI_MWA_NO_ALT_ENTER);
  // lowest delay: never let the driver queue more than one frame ahead of what is being shown
  ComPtr<IDXGIDevice1> dxgiDev1;
  if (SUCCEEDED(d.as(dxgiDev1))) {
    const HRESULT lh = dxgiDev1->SetMaximumFrameLatency(1);
    logf("maximum frame latency set to 1 (%s)", SUCCEEDED(lh) ? "ok" : "refused by the driver");
  }

  const BOOL k1 = RegisterHotKey(hwnd_, kHotQuit, MOD_CONTROL | MOD_ALT, VK_F10);
  const BOOL k2 = RegisterHotKey(hwnd_, kHotToggle, MOD_CONTROL | MOD_ALT, VK_F9);
  const BOOL k3 = RegisterHotKey(hwnd_, kHotOsd, MOD_CONTROL | MOD_ALT, VK_F8);
  struct Live { int id; UINT vk; } const live[] = {{kHotMultUp, VK_PRIOR}, {kHotMultDown, VK_NEXT}, {kHotHud, VK_HOME}, {kHotLimit, VK_END}};
  for (const Live& k : live)
    if (!RegisterHotKey(hwnd_, k.id, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, k.vk)) logf("warning: a live-control hot key is used by another program (virtual key 0x%02X)", k.vk);
  hotkeys_ = true;
  if (!k1 || !k2 || !k3) logf("warning: hot key registration failed (another program uses Ctrl+Alt+F8/F9/F10?); close the output window or press Esc instead");
  logf("output window created: mode %s, %dx%d, tearing %s", mode == Mode::Window ? "window" : (mode == Mode::Overlay ? "overlay" : "fullscreen"), w, h, tearing_ ? "available" : "not available");
  ShowWindow(hwnd_, mode == Mode::Overlay ? SW_SHOWNOACTIVATE : SW_SHOW);
  UpdateWindow(hwnd_);
  return true;
}

Presenter::~Presenter() {
  sc_.reset();                                    // the swap chain must go before its window
  if (hwnd_) {
    if (hotkeys_) { UnregisterHotKey(hwnd_, kHotQuit); UnregisterHotKey(hwnd_, kHotToggle); UnregisterHotKey(hwnd_, kHotOsd); for (int id : {kHotMultUp, kHotMultDown, kHotHud, kHotLimit}) UnregisterHotKey(hwnd_, id); }
    DestroyWindow(hwnd_);
    hwnd_ = nullptr;
  }
}

bool Presenter::pump() {
  MSG msg;
  while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
    TranslateMessage(&msg);
    DispatchMessageW(&msg);
  }
  return !quit_;
}

bool Presenter::present(ID3D11DeviceContext* ctx, ID3D11Texture2D* rgba8) {
  ComPtr<ID3D11Texture2D> bb;
  hr_ = sc_->GetBuffer(0, __uuidof(ID3D11Texture2D), (void**)bb.put());
  if (FAILED(hr_)) return false;
  ctx->CopyResource(bb.get(), rgba8);
  const UINT flags = (!vsync_ && tearing_) ? DXGI_PRESENT_ALLOW_TEARING : 0;
  hr_ = sc_->Present(vsync_ ? 1 : 0, flags);          // DXGI_STATUS_OCCLUDED (window hidden) is a success code
  return SUCCEEDED(hr_);
}

bool Presenter::clientRectOnScreen(RECT& r) const {
  if (!hwnd_) return false;
  RECT c = {};
  POINT p = {0, 0};
  if (!GetClientRect(hwnd_, &c) || !ClientToScreen(hwnd_, &p)) return false;
  r.left = p.x; r.top = p.y; r.right = p.x + c.right; r.bottom = p.y + c.bottom;
  return true;
}

void Presenter::setTitle(const std::wstring& t) {
  if (hwnd_ && mode_ == Mode::Window) SetWindowTextW(hwnd_, t.c_str());
}

}  // namespace ae
