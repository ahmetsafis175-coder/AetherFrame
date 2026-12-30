// plugins.h -- effects added by the user: one HLSL compute shader per file in %LOCALAPPDATA%\AETHERFRAME\plugins, run on every
// frame just before it is shown. A plugin that does not compile is reported and ignored; it never stops the program.
//
//   Texture2D<float4>   Input  : register(t0);   RWTexture2D<float4> Output : register(u0);
//   cbuffer Frame : register(b0) { uint2 Size; uint2 Pad; };
//   [numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID)
#pragma once
#include <windows.h>
#include <d3d11.h>

#include <string>
#include <vector>

#include "com_ptr.h"

namespace ae {

std::wstring pluginDirW();                       // created on first use, together with the example plugins
std::vector<std::string> listPlugins();          // file names (*.hlsl), sorted

class Plugin {
 public:
  bool load(ID3D11Device* dev, const std::string& file, std::string& err);    // a file name from listPlugins()
  // returns the processed texture (same size and format as `in`), or `in` itself when something is missing
  ID3D11Texture2D* run(ID3D11DeviceContext* ctx, ID3D11Texture2D* in);

 private:
  ComPtr<ID3D11Device> dev_;
  ComPtr<ID3D11ComputeShader> cs_;
  ComPtr<ID3D11Buffer> cb_;
  ComPtr<ID3D11Texture2D> in_, out_;
  ComPtr<ID3D11ShaderResourceView> srv_;
  ComPtr<ID3D11UnorderedAccessView> uav_;
  UINT w_ = 0, h_ = 0;
};

}  // namespace ae
