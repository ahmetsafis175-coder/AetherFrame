// capture_dxgi.h -- screen capture with DXGI Desktop Duplication (DXGI 1.2, Windows 8+). Normally the captured image stays on the GPU:
// it is copied straight into the engine's input texture (same device), never touching system memory.
// Bridge mode (laptops with two graphics cards, e.g. Intel + NVIDIA "Optimus"): the monitor belongs to one card but the work is done on
// the other, so each frame goes card A -> system memory -> card B (about 2-4 ms at 1080p, about 8 MB per frame).
// Works for windowed and borderless-windowed games; exclusive-fullscreen games are not duplicated by Windows.
#pragma once
#include <windows.h>
#include <d3d11.h>
#include <dxgi1_2.h>

#include <string>

#include "com_ptr.h"

namespace ae {

class DesktopCapture {
 public:
  enum class Result { Frame, Timeout, Lost, Error };

  // adapter/outputIndex must be the adapter the D3D11 device was created on.
  // bridge = true: `dev` is a capture-only device on the card that owns the monitor, and acquire() receives the context of ANOTHER
  // device (the one that does the work) whose textures it fills through system memory.
  bool init(ID3D11Device* dev, IDXGIAdapter1* adapter, int outputIndex, std::string& err, bool bridge = false);
  bool bridged() const { return bridge_; }
  bool recreate(std::string& err);
  int width() const { return w_; }
  int height() const { return h_; }
  RECT desktopRect() const { return rect_; }       // position of the captured monitor on the virtual desktop

  // Waits up to timeoutMs for a new desktop image and copies it into dst (B8G8R8A8_UNORM). Without `crop` dst is width() x height();
  // with `crop` (relative to the monitor's top-left corner) only that part is copied and dst must be exactly that size.
  // presentQpc receives the QueryPerformanceCounter time at which Windows composed that image.
  Result acquire(ID3D11DeviceContext* ctx, ID3D11Texture2D* dst, unsigned timeoutMs, long long* presentQpc, const RECT* crop = nullptr);
  // plain-language reason for the last Result::Error ("the desktop image is 3840x2160 but ...", an HRESULT ...)
  const std::string& lastError() const { return lastError_; }
  // true when the last Result::Error means the GPU itself is gone (the caller then asks the backend for the reason)
  bool deviceGone() const { return deviceGone_; }

 private:
  ComPtr<ID3D11Device> dev_;
  ComPtr<IDXGIAdapter1> adapter_;
  ComPtr<IDXGIOutputDuplication> dup_;
  ComPtr<ID3D11DeviceContext> capCtx_;          // bridge mode: context of the capture device
  ComPtr<ID3D11Texture2D> stage_;               // bridge mode: CPU-readable copy of the captured region
  UINT stageW_ = 0, stageH_ = 0;
  DXGI_FORMAT stageFmt_ = DXGI_FORMAT_UNKNOWN;
  bool bridge_ = false;
  int output_ = 0, w_ = 0, h_ = 0;
  RECT rect_ = {};
  std::string lastError_;
  bool deviceGone_ = false;
};

}  // namespace ae
