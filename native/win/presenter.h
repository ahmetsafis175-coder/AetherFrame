// presenter.h -- the output window: normal window, borderless full screen, or a click-through topmost overlay.
// Frames arrive as RGBA8 textures on the same D3D11 device and are copied into a flip-model swap chain.
#pragma once
#include <windows.h>
#include <d3d11.h>
#include <dxgi1_2.h>

#include <string>

#include "com_ptr.h"

namespace ae {

class Presenter {
 public:
  enum class Mode { Window, Fullscreen, Overlay };
  Presenter() = default;
  Presenter(const Presenter&) = delete;
  Presenter& operator=(const Presenter&) = delete;
  ~Presenter();                                  // releases the swap chain, the hot keys and the window (on the thread that created it)

  // w,h: size of the frames shown. place: the window's rectangle on the desktop for Fullscreen/Overlay (the whole monitor, a centred
  // fit of it, or the captured game window); Window mode ignores it. Also limits the GPU's frame queue to 1 (lowest delay).
  bool init(ID3D11Device* dev, Mode mode, int w, int h, const RECT& place, bool vsync, bool excludeFromCapture, std::string& err);
  bool pump();                                   // handle window messages; false once the user asked to quit
  bool present(ID3D11DeviceContext* ctx, ID3D11Texture2D* rgba8);   // false = Present failed; lastHr() says why (the caller checks the GPU)
  HRESULT lastHr() const { return hr_; }
  void setTitle(const std::wstring& t);
  bool takeToggle() { bool t = toggle_; toggle_ = false; return t; }     // Ctrl+Alt+F9 pressed since the last call
  bool takeOsdToggle() { bool t = osdToggle_; osdToggle_ = false; return t; }   // Ctrl+Alt+F8: show / hide the on-screen display
  // live controls, Ctrl+Alt+ PageUp / PageDown / Home / End
  int takeMultStep() { int v = multStep_; multStep_ = 0; return v; }
  bool takeHudToggle() { bool t = hudToggle_; hudToggle_ = false; return t; }
  bool takeLimitCycle() { bool t = limitCycle_; limitCycle_ = false; return t; }
  bool clientRectOnScreen(RECT& r) const;        // where the picture is on the desktop (for placing the on-screen display)
  bool tearing() const { return tearing_; }
  HWND hwnd() const { return hwnd_; }

 private:
  static LRESULT CALLBACK wndProc(HWND, UINT, WPARAM, LPARAM);
  LRESULT handle(HWND, UINT, WPARAM, LPARAM);

  HWND hwnd_ = nullptr;
  Mode mode_ = Mode::Window;
  ComPtr<IDXGISwapChain1> sc_;
  bool vsync_ = false, tearing_ = false, quit_ = false, toggle_ = false, osdToggle_ = false, hotkeys_ = false;
  bool hudToggle_ = false, limitCycle_ = false;
  int multStep_ = 0;
  HRESULT hr_ = S_OK;
};

}  // namespace ae
