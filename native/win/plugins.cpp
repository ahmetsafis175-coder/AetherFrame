#include "plugins.h"

#include <d3dcompiler.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>

#include "log.h"

namespace ae {
namespace {

const char* kHeader =
    "// AETHERFRAME plugin: edit me, or copy me to a new .hlsl file in this folder.\n"
    "Texture2D<float4> Input : register(t0);\n"
    "RWTexture2D<float4> Output : register(u0);\n"
    "cbuffer Frame : register(b0) { uint2 Size; uint2 Pad; };\n"
    "[numthreads(8, 8, 1)]\n"
    "void main(uint3 id : SV_DispatchThreadID) {\n"
    "  if (id.x >= Size.x || id.y >= Size.y) return;\n"
    "  float4 c = Input.Load(int3(id.xy, 0));\n";

struct Example { const wchar_t* name; const char* body; };
const Example kExamples[] = {
    {L"vivid_colors.hlsl", "  float y = dot(c.rgb, float3(0.299, 0.587, 0.114));\n  Output[id.xy] = float4(saturate(y + (c.rgb - y) * 1.25), 1);\n}\n"},
    {L"night_eyes.hlsl", "  // warmer picture with less blue\n  Output[id.xy] = float4(c.r, c.g * 0.94, c.b * 0.75, 1);\n}\n"},
    {L"lift_shadows.hlsl", "  // makes dark places easier to see\n  Output[id.xy] = float4(pow(saturate(c.rgb), 0.8), 1);\n}\n"},
};

}  // namespace

std::wstring pluginDirW() {
  const std::wstring dir = dataDirW() + L"\\plugins";
  if (CreateDirectoryW(dir.c_str(), nullptr)) {                 // only when the folder is new: deleted examples stay deleted
    for (const Example& e : kExamples) {
      std::ofstream f(std::filesystem::path(dir + L"\\" + e.name), std::ios::binary);
      f << kHeader << e.body;
    }
  }
  return dir;
}

std::vector<std::string> listPlugins() {
  std::vector<std::string> v;
  std::error_code ec;
  for (std::filesystem::directory_iterator it(std::filesystem::path(pluginDirW()), ec), end; !ec && it != end; it.increment(ec))
    if (it->path().extension() == L".hlsl") v.push_back(it->path().filename().u8string());
  std::sort(v.begin(), v.end());
  return v;
}

bool Plugin::load(ID3D11Device* dev, const std::string& file, std::string& err) {
  cs_.reset();
  if (file.empty() || file.find_first_of("\\/:") != std::string::npos) { err = "a plugin is a file name inside the plugins folder"; return false; }
  std::ifstream f(std::filesystem::path(pluginDirW()) / std::filesystem::u8path(file), std::ios::binary);
  if (!f) { err = "cannot open the plugin " + file; return false; }
  std::ostringstream ss;
  ss << f.rdbuf();
  const std::string src = ss.str();
  HMODULE dll = LoadLibraryW(L"d3dcompiler_47.dll");
  if (!dll) { err = "d3dcompiler_47.dll not found"; return false; }
  pD3DCompile compile = reinterpret_cast<pD3DCompile>(reinterpret_cast<void*>(GetProcAddress(dll, "D3DCompile")));
  if (!compile) { err = "D3DCompile not found"; return false; }
  ComPtr<ID3DBlob> code, msg;
  // no include handler: a plugin cannot pull in other files
  const HRESULT hr = compile(src.data(), src.size(), file.c_str(), nullptr, nullptr, "main", "cs_5_0", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, code.put(), msg.put());
  if (FAILED(hr)) { err = msg ? std::string((const char*)msg->GetBufferPointer()) : "compile failed"; return false; }
  dev_ = ComPtr<ID3D11Device>::share(dev);
  if (FAILED(dev->CreateComputeShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, cs_.put()))) { err = "CreateComputeShader failed"; return false; }
  w_ = h_ = 0;
  return true;
}

ID3D11Texture2D* Plugin::run(ID3D11DeviceContext* ctx, ID3D11Texture2D* in) {
  if (!cs_) return in;
  D3D11_TEXTURE2D_DESC d = {};
  in->GetDesc(&d);
  if (d.Width != w_ || d.Height != h_) {
    D3D11_TEXTURE2D_DESC t = d;
    t.Usage = D3D11_USAGE_DEFAULT; t.CPUAccessFlags = 0; t.MiscFlags = 0; t.MipLevels = 1; t.ArraySize = 1;
    t.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    D3D11_BUFFER_DESC b = {};
    b.ByteWidth = 16; b.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    const UINT size[4] = {d.Width, d.Height, 0, 0};
    D3D11_SUBRESOURCE_DATA init = {size, 0, 0};
    bool ok = SUCCEEDED(dev_->CreateTexture2D(&t, nullptr, in_.put())) && SUCCEEDED(dev_->CreateShaderResourceView(in_.get(), nullptr, srv_.put()));
    t.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
    ok = ok && SUCCEEDED(dev_->CreateTexture2D(&t, nullptr, out_.put())) && SUCCEEDED(dev_->CreateUnorderedAccessView(out_.get(), nullptr, uav_.put())) &&
         SUCCEEDED(dev_->CreateBuffer(&b, &init, cb_.put()));
    if (!ok) { logf("plugin: cannot create its textures (%ux%u); switched off", d.Width, d.Height); cs_.reset(); return in; }
    w_ = d.Width; h_ = d.Height;
  }
  ctx->CopyResource(in_.get(), in);
  ID3D11UnorderedAccessView* none[5] = {};
  ctx->CSSetUnorderedAccessViews(0, 5, none, nullptr);
  ID3D11ShaderResourceView* noSrv[5] = {};
  ctx->CSSetShaderResources(0, 5, noSrv);
  ID3D11Buffer* cb = cb_.get();
  ID3D11ShaderResourceView* srv = srv_.get();
  ID3D11UnorderedAccessView* uav = uav_.get();
  ctx->CSSetConstantBuffers(0, 1, &cb);
  ctx->CSSetShaderResources(0, 1, &srv);
  ctx->CSSetUnorderedAccessViews(0, 1, &uav, nullptr);
  ctx->CSSetShader(cs_.get(), nullptr, 0);
  ctx->Dispatch((w_ + 7) / 8, (h_ + 7) / 8, 1);
  ctx->CSSetUnorderedAccessViews(0, 1, none, nullptr);
  ctx->CSSetShaderResources(0, 1, noSrv);
  return out_.get();
}

}  // namespace ae
