#include "capture_dxgi.h"

#include <cstdio>

#include "log.h"

namespace ae {

static std::string hex(HRESULT hr) {
  char b[16];
  std::snprintf(b, sizeof b, "0x%08X", (unsigned)hr);
  return b;
}

bool DesktopCapture::init(ID3D11Device* dev, IDXGIAdapter1* adapter, int outputIndex, std::string& err, bool bridge) {
  dev_ = ComPtr<ID3D11Device>::share(dev);
  adapter_ = ComPtr<IDXGIAdapter1>::share(adapter);
  output_ = outputIndex;
  bridge_ = bridge;
  stage_.reset();
  stageW_ = stageH_ = 0;
  if (bridge_) dev_->GetImmediateContext(capCtx_.put());
  return recreate(err);
}

bool DesktopCapture::recreate(std::string& err) {
  dup_.reset();
  ComPtr<IDXGIOutput> out;
  HRESULT hr = adapter_->EnumOutputs((UINT)output_, out.put());
  if (FAILED(hr)) { err = "monitor " + std::to_string(output_) + " does not exist on this GPU (EnumOutputs " + hex(hr) + "). If the monitor is wired to another GPU, choose that adapter with --adapter."; return false; }
  DXGI_OUTPUT_DESC od = {};
  out->GetDesc(&od);
  rect_ = od.DesktopCoordinates;
  ComPtr<IDXGIOutput1> out1;
  if (FAILED(out.as(out1))) { err = "IDXGIOutput1 not available (Windows 8 or later is required)"; return false; }
  hr = out1->DuplicateOutput(dev_.get(), dup_.put());
  if (FAILED(hr)) {
    if (hr == DXGI_ERROR_NOT_CURRENTLY_AVAILABLE) err = "DuplicateOutput: too many applications are already duplicating the desktop (" + hex(hr) + ")";
    else if (hr == E_ACCESSDENIED) err = "DuplicateOutput: access denied (secure desktop / protected content) (" + hex(hr) + ")";
    else if (hr == DXGI_ERROR_UNSUPPORTED) err = "DuplicateOutput: not supported on this output (" + hex(hr) + ")";
    else err = "DuplicateOutput failed " + hex(hr);
    return false;
  }
  DXGI_OUTDUPL_DESC dd = {};
  dup_->GetDesc(&dd);
  w_ = (int)dd.ModeDesc.Width;
  h_ = (int)dd.ModeDesc.Height;
  logf("desktop duplication started: output %d, %dx%d, format %d, rotation %d, image %s", output_, w_, h_, (int)dd.ModeDesc.Format, (int)dd.Rotation,
       dd.DesktopImageInSystemMemory ? "in system memory (slow path)" : "on the GPU");
  return true;
}

DesktopCapture::Result DesktopCapture::acquire(ID3D11DeviceContext* ctx, ID3D11Texture2D* dst, unsigned timeoutMs, long long* presentQpc, const RECT* crop) {
  if (!dup_) return Result::Lost;
  deviceGone_ = false;
  DXGI_OUTDUPL_FRAME_INFO info = {};
  ComPtr<IDXGIResource> res;
  HRESULT hr = dup_->AcquireNextFrame(timeoutMs, &info, res.put());
  if (hr == DXGI_ERROR_WAIT_TIMEOUT) return Result::Timeout;
  if (hr == DXGI_ERROR_ACCESS_LOST) return Result::Lost;     // mode change, UAC prompt, fullscreen switch ...
  if (FAILED(hr)) {
    lastError_ = "AcquireNextFrame failed " + hex(hr);
    deviceGone_ = hr == (HRESULT)0x887A0005 || hr == (HRESULT)0x887A0007;      // DEVICE_REMOVED / DEVICE_RESET
    return Result::Error;
  }
  Result r = Result::Timeout;
  if (info.LastPresentTime.QuadPart != 0) {                   // 0 means only the mouse pointer moved
    ComPtr<ID3D11Texture2D> t;
    if (SUCCEEDED(res.as(t))) {
      // CopyResource needs identical size and format; check instead of trusting (HDR, rotated or odd modes give something else)
      D3D11_TEXTURE2D_DESC sd = {}, dd = {};
      t->GetDesc(&sd);
      dst->GetDesc(&dd);
      const bool cropOk = !crop || (crop->left >= 0 && crop->top >= 0 && crop->right <= (LONG)sd.Width && crop->bottom <= (LONG)sd.Height &&
                                    crop->right - crop->left == (LONG)dd.Width && crop->bottom - crop->top == (LONG)dd.Height);
      if (sd.Format != dd.Format || (!crop && (sd.Width != dd.Width || sd.Height != dd.Height)) || !cropOk) {
        char b[256];
        std::snprintf(b, sizeof b, "the desktop image is %ux%u (format %d) but the program expected %ux%u (format %d)%s: rotated, HDR or changed display mode",
                      (unsigned)sd.Width, (unsigned)sd.Height, (int)sd.Format, (unsigned)dd.Width, (unsigned)dd.Height, (int)dd.Format, crop ? " inside the chosen window area" : "");
        lastError_ = b;
        r = Result::Error;
      } else {
        if (bridge_) {
          // card A (owns the monitor) -> staging texture -> system memory -> card B (does the work)
          if (!stage_ || stageW_ != dd.Width || stageH_ != dd.Height || stageFmt_ != sd.Format) {
            D3D11_TEXTURE2D_DESC st = {};
            st.Width = dd.Width; st.Height = dd.Height; st.MipLevels = 1; st.ArraySize = 1; st.Format = sd.Format;
            st.SampleDesc.Count = 1; st.Usage = D3D11_USAGE_STAGING; st.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            const HRESULT sh = dev_->CreateTexture2D(&st, nullptr, stage_.put());
            if (FAILED(sh)) {
              lastError_ = "cannot create the staging texture for the graphics-card bridge " + hex(sh);
              dup_->ReleaseFrame();
              return Result::Error;
            }
            stageW_ = dd.Width; stageH_ = dd.Height; stageFmt_ = sd.Format;
          }
          if (crop) {
            D3D11_BOX box = {};
            box.left = (UINT)crop->left; box.top = (UINT)crop->top; box.right = (UINT)crop->right; box.bottom = (UINT)crop->bottom;
            box.front = 0; box.back = 1;
            capCtx_->CopySubresourceRegion(stage_.get(), 0, 0, 0, 0, t.get(), 0, &box);
          } else {
            capCtx_->CopyResource(stage_.get(), t.get());
          }
          D3D11_MAPPED_SUBRESOURCE m = {};
          const HRESULT mh = capCtx_->Map(stage_.get(), 0, D3D11_MAP_READ, 0, &m);
          if (FAILED(mh)) {
            lastError_ = "cannot read the captured frame for the graphics-card bridge " + hex(mh);
            deviceGone_ = mh == (HRESULT)0x887A0005 || mh == (HRESULT)0x887A0007;
            dup_->ReleaseFrame();
            return Result::Error;
          }
          ctx->UpdateSubresource(dst, 0, nullptr, m.pData, m.RowPitch, 0);      // the runtime copies the data before returning
          capCtx_->Unmap(stage_.get(), 0);
        } else if (crop) {
          D3D11_BOX box = {};
          box.left = (UINT)crop->left; box.top = (UINT)crop->top; box.right = (UINT)crop->right; box.bottom = (UINT)crop->bottom;
          box.front = 0; box.back = 1;
          ctx->CopySubresourceRegion(dst, 0, 0, 0, 0, t.get(), 0, &box);
        } else {
          ctx->CopyResource(dst, t.get());
        }
        if (presentQpc) *presentQpc = info.LastPresentTime.QuadPart;
        r = Result::Frame;
      }
    } else {
      lastError_ = "the desktop image is not a Direct3D 11 texture";
      r = Result::Error;
    }
  }
  dup_->ReleaseFrame();
  return r;
}

}  // namespace ae
