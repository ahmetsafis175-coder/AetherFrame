// d3d11_backend.h -- runs the AETHERFRAME compute kernels on any Direct3D 11 GPU (feature level 11_0: NVIDIA, AMD, Intel).
// The HLSL (shaders/aether_kernels.hlsl) is compiled at start-up with d3dcompiler_47.dll, one compute shader per kernel.
#pragma once
#include <windows.h>
#include <d3d11.h>
#include <dxgi1_2.h>

#include <map>
#include <string>
#include <utility>
#include <vector>

#include "../engine/backend.h"
#include "com_ptr.h"

namespace ae {

class D3D11Backend : public Backend {
 public:
  // adapter may be null (default adapter). shaderDir empty = use the HLSL embedded in the exe; otherwise a folder holding
  // aether_kernels.hlsl and aether_tables.hlsli. Set useWarp first to run on Microsoft's software renderer (no GPU needed).
  bool useWarp = false;
  bool init(IDXGIAdapter1* adapter, const std::string& shaderDir, bool debugLayer, std::string& err);

  ID3D11Device* device() const { return dev_.get(); }
  ID3D11DeviceContext* context() const { return ctx_.get(); }
  ID3D11Texture2D* nativeTex(Tex t) const { return tex_[t].tex.get(); }
  void copyIn(Tex dst, ID3D11Texture2D* src) { ctx_->CopyResource(tex_[dst].tex.get(), src); }   // same size and format
  const std::string& featureLevelName() const { return flName_; }
  // Frees every texture and buffer created so far (their handles become invalid) so the host can build a new Engine, e.g. when the
  // automatic quality control picks another Flow Scale. Destroy the old Engine / Upscaler objects first. Compiled shaders stay.
  void releaseResources();
  unsigned long long allocatedBytes() const { return bytes_; }       // GPU memory taken by the textures and buffers created so far
  // 0 = no limit. newTex / newBuf throw a plain-language error instead of allocating past this many bytes.
  void setBudgetBytes(unsigned long long b) { limit_ = b; }
  // Throws std::runtime_error with a plain-language reason when the GPU was reset, removed or hung (Windows "TDR").
  // Cheap: call it after anything that can fail silently (presenting, a long frame).
  void checkDevice();

  // ---- Backend ----
  Tex newTex(int w, int h, Fmt fmt) override;
  Buf newBuf(int nInts) override;
  void dispatch(K k, const Bind& b, const Params& p) override;
  bool hasKernel(K k) const override { return cs_[(int)k].get() != nullptr; }
  void upload(Tex t, const void* src, int rowBytes) override;
  void download(Tex t, void* dst, int rowBytes) override;
  void finish() override;
  void beginStage(const char* name) override;
  void endStage() override;
  void beginFrameTiming() override;
  void endFrameTiming() override;
  bool stageTimes(std::vector<std::pair<std::string, double>>& out) override;

 private:
  struct Tx {
    ComPtr<ID3D11Texture2D> tex;
    ComPtr<ID3D11ShaderResourceView> srv;
    ComPtr<ID3D11UnorderedAccessView> uav;
    int w = 0, h = 0;
    Fmt fmt = Fmt::F32x4;
  };
  struct Bf { ComPtr<ID3D11Buffer> buf; ComPtr<ID3D11UnorderedAccessView> uav; int n = 0; };
  struct StageQ { std::string name; ComPtr<ID3D11Query> a, b; };

  bool compileAll(const std::string& dir, std::string& err);
  // waits until the GPU has produced the query result; throws if the GPU stops answering (reset / hang) instead of spinning forever
  void waitData(ID3D11Asynchronous* q, void* data, UINT size);

  ComPtr<ID3D11Device> dev_;
  ComPtr<ID3D11DeviceContext> ctx_;
  ComPtr<ID3D11Buffer> cb_;
  ComPtr<ID3D11ComputeShader> cs_[(int)K::COUNT];
  std::vector<Tx> tex_;
  std::vector<Bf> buf_;
  std::string flName_;
  unsigned long long bytes_ = 0, limit_ = 0;
  void reserveBytes(unsigned long long more) const;

  bool timing_ = false;
  ComPtr<ID3D11Query> disjoint_;
  std::vector<StageQ> stageQ_;
  std::vector<std::pair<std::string, double>> lastStages_;
};

}  // namespace ae
