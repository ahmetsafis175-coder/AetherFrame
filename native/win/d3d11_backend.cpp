#include "d3d11_backend.h"

#include <functional>

#include "embedded_shaders.h"
#include "log.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ae {
namespace {

typedef HRESULT(WINAPI* PFN_D3DCompile_)(LPCVOID, SIZE_T, LPCSTR, const void*, void*, LPCSTR, LPCSTR, UINT, UINT, ID3DBlob**, ID3DBlob**);

std::string hex(HRESULT hr) {
  char b[16];
  std::snprintf(b, sizeof b, "0x%08X", (unsigned)hr);
  return b;
}

bool readFile(const std::string& path, std::string& out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  std::stringstream ss;
  ss << f.rdbuf();
  out = ss.str();
  return true;
}

// D3DCompile without an include handler cannot resolve #include, so the (single) include level is expanded here.
// load(name, text) fetches a source either from the embedded copies (default) or from a folder (--shaders DIR).
typedef std::function<bool(const std::string&, std::string&)> Loader;

bool expandIncludes(const Loader& load, const std::string& file, int depth, std::string& out, std::string& err) {
  if (depth > 4) { err = "include nesting too deep"; return false; }
  std::string text;
  if (!load(file, text)) { err = "cannot find shader source " + file; return false; }
  std::istringstream in(text);
  std::string line;
  while (std::getline(in, line)) {
    size_t i = line.find_first_not_of(" \t");
    if (i != std::string::npos && line.compare(i, 8, "#include") == 0) {
      size_t a = line.find('"', i), b = a == std::string::npos ? a : line.find('"', a + 1);
      if (a == std::string::npos || b == std::string::npos) { err = "malformed #include in " + file; return false; }
      if (!expandIncludes(load, line.substr(a + 1, b - a - 1), depth + 1, out, err)) return false;
      out += "\n";
    } else {
      out += line;
      out += "\n";
    }
  }
  return true;
}

// ---- compiled-shader cache: the DXBC byte code does not depend on the GPU, so it is kept in %LOCALAPPDATA% and the 24 shaders are only
// compiled on the first start (or after the program changes). Anything odd about a cached file -> it is simply compiled again.
unsigned long long fnv1a(const void* data, size_t n, unsigned long long h = 1469598103934665603ULL) {
  const unsigned char* p = (const unsigned char*)data;
  for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ULL; }
  return h;
}

bool readBin(const std::wstring& path, std::vector<char>& out) {
  FILE* f = _wfopen(path.c_str(), L"rb");
  if (!f) return false;
  std::fseek(f, 0, SEEK_END);
  const long n = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  bool ok = n > 0 && n < (64L << 20);
  if (ok) { out.resize((size_t)n); ok = std::fread(out.data(), 1, (size_t)n, f) == (size_t)n; }
  std::fclose(f);
  return ok;
}

void writeBin(const std::wstring& path, const void* data, size_t n) {
  const std::wstring tmp = path + L".tmp";                 // write aside and rename: a crash never leaves a half file that would be loaded later
  FILE* f = _wfopen(tmp.c_str(), L"wb");
  if (!f) return;
  const bool ok = std::fwrite(data, 1, n, f) == n;
  std::fclose(f);
  if (!ok || !MoveFileExW(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING)) DeleteFileW(tmp.c_str());
}

std::wstring widenAscii(const std::string& s) { return std::wstring(s.begin(), s.end()); }

const char* removedReason(HRESULT r) {
  switch ((unsigned)r) {
    case 0x887A0006u: return "the GPU hung: one frame took too long and the driver reset it (Windows TDR)";
    case 0x887A0005u: return "the GPU was removed, or its driver was updated or crashed";
    case 0x887A0007u: return "the GPU was reset after an error";
    case 0x887A0020u: return "internal driver error";
    case 0x887A0001u: return "the driver rejected a call (invalid call)";
    default: return "unknown reason";
  }
}

DXGI_FORMAT dxgiFormat(Fmt f) {
  switch (f) {
    case Fmt::F32x4: return DXGI_FORMAT_R32G32B32A32_FLOAT;
    case Fmt::BGRA8: return DXGI_FORMAT_B8G8R8A8_UNORM;
    default: return DXGI_FORMAT_R8G8B8A8_UNORM;
  }
}

}  // namespace

bool D3D11Backend::init(IDXGIAdapter1* adapter, const std::string& shaderDir, bool debugLayer, std::string& err) {
  const D3D_FEATURE_LEVEL want[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
  D3D_FEATURE_LEVEL got = D3D_FEATURE_LEVEL_11_0;
  HRESULT hr = E_FAIL;
  for (int attempt = 0; attempt < 3 && FAILED(hr); attempt++) {
    UINT flags = (debugLayer && attempt == 0) ? D3D11_CREATE_DEVICE_DEBUG : 0;
    // attempt 2: old runtimes reject the 11_1 entry in the list with E_INVALIDARG, so ask for 11_0 only
    const D3D_DRIVER_TYPE dt = useWarp ? D3D_DRIVER_TYPE_WARP : (adapter ? D3D_DRIVER_TYPE_UNKNOWN : D3D_DRIVER_TYPE_HARDWARE);
    hr = D3D11CreateDevice(useWarp ? nullptr : adapter, dt, nullptr, flags,
                           attempt == 2 ? want + 1 : want, attempt == 2 ? 1 : 2, D3D11_SDK_VERSION, dev_.put(), &got, ctx_.put());
  }
  if (FAILED(hr)) { err = "D3D11CreateDevice failed (" + hex(hr) + "): the GPU or driver does not support Direct3D 11 feature level 11_0"; return false; }
  flName_ = got == D3D_FEATURE_LEVEL_11_1 ? "11_1" : "11_0";
  logf("Direct3D 11 device created, feature level %s%s", flName_.c_str(), useWarp ? " (WARP software renderer)" : "");

  // The kernels use RGBA32F textures as typed UAVs (write) and RGBA8 as the output UAV.
  const DXGI_FORMAT needStore[] = {DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM};
  for (DXGI_FORMAT f : needStore) {
    D3D11_FEATURE_DATA_FORMAT_SUPPORT2 s2 = {f, 0};
    if (FAILED(dev_->CheckFeatureSupport(D3D11_FEATURE_FORMAT_SUPPORT2, &s2, sizeof s2)) || !(s2.OutFormatSupport2 & D3D11_FORMAT_SUPPORT2_UAV_TYPED_STORE)) {
      err = "this GPU/driver cannot write DXGI format " + std::to_string((int)f) + " through a UAV (typed UAV store)";
      return false;
    }
  }
  logf("typed UAV store supported for RGBA32F and RGBA8");

  D3D11_BUFFER_DESC cbd = {};
  cbd.ByteWidth = sizeof(Params);
  cbd.Usage = D3D11_USAGE_DYNAMIC;
  cbd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
  cbd.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
  hr = dev_->CreateBuffer(&cbd, nullptr, cb_.put());
  if (FAILED(hr)) { err = "CreateBuffer(constants) failed " + hex(hr); return false; }
  return compileAll(shaderDir, err);
}

bool D3D11Backend::compileAll(const std::string& dir, std::string& err) {
  HMODULE dll = LoadLibraryW(L"d3dcompiler_47.dll");
  if (!dll) { err = "d3dcompiler_47.dll not found (it ships with Windows 8.1 and later; install the DirectX runtime on Windows 7)"; return false; }
  PFN_D3DCompile_ compile = (PFN_D3DCompile_)GetProcAddress(dll, "D3DCompile");
  if (!compile) { err = "D3DCompile not exported by d3dcompiler_47.dll"; return false; }
  Loader load = [&](const std::string& name, std::string& text) {
    if (!dir.empty()) return readFile(dir + "\\" + name, text);     // --shaders DIR: use files on disk (for experiments)
    for (int i = 0; i < kEmbeddedCount; i++)
      if (name == kEmbedded[i].name) { text.assign(kEmbedded[i].data, kEmbedded[i].size); return true; }
    return false;
  };
  std::string src;
  if (!expandIncludes(load, "aether_kernels.hlsl", 0, src, err)) return false;
  // the optional ai_* kernels (aether_ai.hlsl) are compiled as "main source + AI source": a problem in that file can only cost those four kernels
  std::string srcAi, aiErr;
  if (expandIncludes(load, "aether_ai.hlsl", 0, srcAi, aiErr)) srcAi = src + "\n" + srcAi;
  else { srcAi.clear(); logf("AI upscaler source not found (%s); the AI mode will fall back to Lanczos", aiErr.c_str()); }
  const char* names[] = {
#define X(n) #n,
      AE_KERNEL_LIST(X)
#undef X
  };
  const UINT kOptLevel3 = 1u << 15, kStrict = 1u << 11;
  const std::wstring cacheDir = dataDirW() + L"\\shadercache";
  CreateDirectoryW(cacheDir.c_str(), nullptr);
  const unsigned long long srcHash = fnv1a(src.data(), src.size(), fnv1a("cs_5_0 O3 strict", 16));
  const unsigned long long aiHash = fnv1a(srcAi.data(), srcAi.size(), fnv1a("cs_5_0 O3 strict", 16));
  char hx[24], hxAi[24];
  std::snprintf(hx, sizeof hx, "%016llx", srcHash);
  std::snprintf(hxAi, sizeof hxAi, "%016llx", aiHash);
  int fromCache = 0, compiled = 0, optionalMissing = 0;
  const ULONGLONG tStart = GetTickCount64();
  for (int k = 0; k < (int)K::COUNT; k++) {
    std::string entry = std::string("CS_") + names[k];
    const bool optional = std::strncmp(names[k], "ai_", 3) == 0;      // optional kernel: failing to build it must never stop the program
    if (optional && srcAi.empty()) { optionalMissing++; continue; }
    const std::string& kSrc = optional ? srcAi : src;
    const std::wstring cacheFile = cacheDir + L"\\" + widenAscii(optional ? hxAi : hx) + L"_" + widenAscii(entry) + L".dxbc";
    std::vector<char> blob;
    if (readBin(cacheFile, blob) && blob.size() >= 32 && std::memcmp(blob.data(), "DXBC", 4) == 0 &&
        SUCCEEDED(dev_->CreateComputeShader(blob.data(), blob.size(), nullptr, cs_[k].put()))) {
      fromCache++;
      continue;
    }
    ID3DBlob *code = nullptr, *msg = nullptr;
    HRESULT hr = compile(kSrc.data(), kSrc.size(), optional ? "aether_ai.hlsl" : "aether_kernels.hlsl", nullptr, nullptr, entry.c_str(), "cs_5_0", kOptLevel3 | kStrict, 0, &code, &msg);
    if (FAILED(hr) || !code) {
      std::string why;
      if (msg) why.assign((const char*)msg->GetBufferPointer(), msg->GetBufferSize());
      if (msg) msg->Release();
      if (optional) {
        optionalMissing++;
        if (why.size() > 600) why.resize(600);
        logf("optional kernel %s could not be compiled (the AI upscale mode will fall back to Lanczos): %s", entry.c_str(), why.c_str());
        continue;
      }
      err = "HLSL compile error in " + entry + ":\n" + why;
      return false;
    }
    if (msg) msg->Release();
    hr = dev_->CreateComputeShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, cs_[k].put());
    if (SUCCEEDED(hr)) writeBin(cacheFile, code->GetBufferPointer(), code->GetBufferSize());
    code->Release();
    if (FAILED(hr)) {
      if (optional) { optionalMissing++; logf("optional kernel %s: CreateComputeShader failed (%s); the AI upscale mode will fall back to Lanczos", entry.c_str(), hex(hr).c_str()); continue; }
      err = "CreateComputeShader failed for " + entry + " (" + hex(hr) + ")";
      return false;
    }
    compiled++;
  }
  logf("shaders ready: %d compiled, %d loaded from the cache, %d optional unavailable, %llu ms", compiled, fromCache, optionalMissing, (unsigned long long)(GetTickCount64() - tStart));
  return true;
}

void D3D11Backend::releaseResources() {
  if (ctx_) { ctx_->ClearState(); ctx_->Flush(); }
  tex_.clear();
  buf_.clear();
  stageQ_.clear();
  bytes_ = 0;
}

void D3D11Backend::reserveBytes(unsigned long long more) const {
  if (!limit_ || bytes_ + more <= limit_) return;
  throw std::runtime_error("not enough graphics memory: this needs more than the " + std::to_string(limit_ >> 20) +
                           " MB budget. Lower the Flow Scale or the upscaling, or raise --vram-percent / --vram-cap-mb.");
}

Tex D3D11Backend::newTex(int w, int h, Fmt fmt) {
  const unsigned long long size = (unsigned long long)w * (unsigned long long)h * (fmt == Fmt::F32x4 ? 16u : 4u);
  reserveBytes(size);
  Tx t;
  t.w = w; t.h = h; t.fmt = fmt;
  D3D11_TEXTURE2D_DESC d = {};
  d.Width = w; d.Height = h; d.MipLevels = 1; d.ArraySize = 1;
  d.Format = dxgiFormat(fmt);
  d.SampleDesc.Count = 1;
  d.Usage = D3D11_USAGE_DEFAULT;
  d.BindFlags = D3D11_BIND_SHADER_RESOURCE | (fmt == Fmt::BGRA8 ? 0 : D3D11_BIND_UNORDERED_ACCESS);
  HRESULT hr = dev_->CreateTexture2D(&d, nullptr, t.tex.put());
  if (FAILED(hr)) throw std::runtime_error("CreateTexture2D " + std::to_string(w) + "x" + std::to_string(h) + " failed " + hex(hr));
  hr = dev_->CreateShaderResourceView(t.tex.get(), nullptr, t.srv.put());
  if (FAILED(hr)) throw std::runtime_error("CreateShaderResourceView failed " + hex(hr));
  if (d.BindFlags & D3D11_BIND_UNORDERED_ACCESS) {
    hr = dev_->CreateUnorderedAccessView(t.tex.get(), nullptr, t.uav.put());
    if (FAILED(hr)) throw std::runtime_error("CreateUnorderedAccessView failed " + hex(hr));
  }
  bytes_ += size;
  tex_.push_back(std::move(t));
  return (Tex)tex_.size() - 1;
}

Buf D3D11Backend::newBuf(int nInts) {
  reserveBytes((unsigned long long)nInts * 4u);
  Bf b;
  b.n = nInts;
  D3D11_BUFFER_DESC d = {};
  d.ByteWidth = (UINT)nInts * 4;
  d.Usage = D3D11_USAGE_DEFAULT;
  d.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
  d.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
  d.StructureByteStride = 4;
  HRESULT hr = dev_->CreateBuffer(&d, nullptr, b.buf.put());
  if (FAILED(hr)) throw std::runtime_error("CreateBuffer(structured) failed " + hex(hr));
  D3D11_UNORDERED_ACCESS_VIEW_DESC u = {};
  u.Format = DXGI_FORMAT_UNKNOWN;
  u.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
  u.Buffer.FirstElement = 0;
  u.Buffer.NumElements = (UINT)nInts;
  hr = dev_->CreateUnorderedAccessView(b.buf.get(), &u, b.uav.put());
  if (FAILED(hr)) throw std::runtime_error("CreateUnorderedAccessView(buffer) failed " + hex(hr));
  bytes_ += (unsigned long long)nInts * 4u;
  buf_.push_back(std::move(b));
  return (Buf)buf_.size() - 1;
}

void D3D11Backend::dispatch(K k, const Bind& b, const Params& p) {
  if (!cs_[(int)k].get()) throw std::runtime_error(std::string("kernel not available on this machine: ") + kernelName(k));
  ID3D11UnorderedAccessView* none[5] = {};
  ctx_->CSSetUnorderedAccessViews(0, 5, none, nullptr);          // a texture may not be bound for reading and writing at once

  D3D11_MAPPED_SUBRESOURCE m;
  const HRESULT mapHr = ctx_->Map(cb_.get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &m);
  if (FAILED(mapHr)) {                                          // never run a kernel with stale constants
    checkDevice();
    throw std::runtime_error("cannot update the shader constants (Map " + hex(mapHr) + ")");
  }
  std::memcpy(m.pData, &p, sizeof(Params));
  ctx_->Unmap(cb_.get(), 0);
  ID3D11Buffer* cb = cb_.get();
  ctx_->CSSetConstantBuffers(0, 1, &cb);

  ID3D11ShaderResourceView* srv[5];
  for (int i = 0; i < 5; i++) srv[i] = b.t[i] >= 0 ? tex_[b.t[i]].srv.get() : nullptr;
  ctx_->CSSetShaderResources(0, 5, srv);

  ID3D11UnorderedAccessView* uav[5];
  uav[0] = b.u[0] >= 0 ? tex_[b.u[0]].uav.get() : nullptr;
  uav[1] = b.u[1] >= 0 ? tex_[b.u[1]].uav.get() : nullptr;
  for (int i = 0; i < 3; i++) uav[2 + i] = b.b[i] >= 0 ? buf_[b.b[i]].uav.get() : nullptr;
  ctx_->CSSetUnorderedAccessViews(0, 5, uav, nullptr);

  ctx_->CSSetShader(cs_[(int)k].get(), nullptr, 0);
  ctx_->Dispatch((UINT)((p.dim[0] + 7) / 8), (UINT)((p.dim[1] + 7) / 8), 1);
}

void D3D11Backend::upload(Tex t, const void* src, int rowBytes) {
  ctx_->UpdateSubresource(tex_[t].tex.get(), 0, nullptr, src, (UINT)rowBytes, 0);
}

void D3D11Backend::download(Tex t, void* dst, int rowBytes) {
  Tx& x = tex_[t];
  D3D11_TEXTURE2D_DESC d = {};
  x.tex->GetDesc(&d);
  d.Usage = D3D11_USAGE_STAGING;
  d.BindFlags = 0;
  d.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
  d.MiscFlags = 0;
  ComPtr<ID3D11Texture2D> st;
  if (FAILED(dev_->CreateTexture2D(&d, nullptr, st.put()))) { checkDevice(); throw std::runtime_error("cannot create staging texture"); }
  ctx_->CopyResource(st.get(), x.tex.get());
  D3D11_MAPPED_SUBRESOURCE m;
  if (FAILED(ctx_->Map(st.get(), 0, D3D11_MAP_READ, 0, &m))) { checkDevice(); throw std::runtime_error("Map(staging) failed"); }
  const int bpp = x.fmt == Fmt::F32x4 ? 16 : 4;
  for (int y = 0; y < x.h; y++) std::memcpy((unsigned char*)dst + (size_t)y * rowBytes, (const unsigned char*)m.pData + (size_t)y * m.RowPitch, (size_t)x.w * bpp);
  ctx_->Unmap(st.get(), 0);
}

void D3D11Backend::checkDevice() {
  if (!dev_) return;
  const HRESULT r = dev_->GetDeviceRemovedReason();
  if (r == S_OK) return;
  const std::string m = std::string("the graphics card stopped (") + hex(r) + "): " + removedReason(r);
  logf("GPU LOST: %s", m.c_str());
  throw std::runtime_error(m);
}

void D3D11Backend::waitData(ID3D11Asynchronous* q, void* data, UINT size) {
  const ULONGLONG t0 = GetTickCount64();
  for (int spin = 0;; spin++) {
    const HRESULT hr = ctx_->GetData(q, data, size, 0);
    if (hr != S_FALSE) {                                       // S_OK: here; an error: the device is gone, which checkDevice reports
      if (FAILED(hr)) checkDevice();
      return;
    }
    if (GetTickCount64() - t0 > 15000) {
      checkDevice();
      throw std::runtime_error("the graphics card did not answer for 15 seconds");
    }
    if (spin < 200) Sleep(0); else Sleep(1);
  }
}

void D3D11Backend::finish() {
  D3D11_QUERY_DESC qd = {D3D11_QUERY_EVENT, 0};
  ComPtr<ID3D11Query> q;
  if (FAILED(dev_->CreateQuery(&qd, q.put()))) { ctx_->Flush(); checkDevice(); return; }
  ctx_->End(q.get());
  ctx_->Flush();
  BOOL done = FALSE;
  waitData(q.get(), &done, sizeof done);
  checkDevice();
}

// ---- GPU timestamps (only recorded between beginFrameTiming/endFrameTiming) ----------------------------------------------
void D3D11Backend::beginFrameTiming() {
  D3D11_QUERY_DESC qd = {D3D11_QUERY_TIMESTAMP_DISJOINT, 0};
  stageQ_.clear();
  if (FAILED(dev_->CreateQuery(&qd, disjoint_.put()))) { timing_ = false; return; }
  ctx_->Begin(disjoint_.get());
  timing_ = true;
}
void D3D11Backend::beginStage(const char* name) {
  if (!timing_) return;
  D3D11_QUERY_DESC qd = {D3D11_QUERY_TIMESTAMP, 0};
  StageQ s;
  s.name = name;
  if (FAILED(dev_->CreateQuery(&qd, s.a.put()))) return;
  ctx_->End(s.a.get());
  stageQ_.push_back(std::move(s));
}
void D3D11Backend::endStage() {
  if (!timing_ || stageQ_.empty() || stageQ_.back().b) return;
  D3D11_QUERY_DESC qd = {D3D11_QUERY_TIMESTAMP, 0};
  if (SUCCEEDED(dev_->CreateQuery(&qd, stageQ_.back().b.put()))) ctx_->End(stageQ_.back().b.get());
}
void D3D11Backend::endFrameTiming() {
  if (!timing_) return;
  timing_ = false;
  ctx_->End(disjoint_.get());
  ctx_->Flush();
  D3D11_QUERY_DATA_TIMESTAMP_DISJOINT dj = {};
  waitData(disjoint_.get(), &dj, sizeof dj);
  lastStages_.clear();
  if (dj.Disjoint || dj.Frequency == 0) return;           // clock changed during the frame: the numbers would be meaningless
  for (StageQ& s : stageQ_) {
    if (!s.a || !s.b) continue;
    UINT64 t0 = 0, t1 = 0;
    waitData(s.a.get(), &t0, sizeof t0);
    waitData(s.b.get(), &t1, sizeof t1);
    const double ms = (double)(t1 - t0) * 1000.0 / (double)dj.Frequency;
    bool merged = false;
    for (auto& e : lastStages_)
      if (e.first == s.name) { e.second += ms; merged = true; break; }
    if (!merged) lastStages_.push_back({s.name, ms});
  }
}
bool D3D11Backend::stageTimes(std::vector<std::pair<std::string, double>>& out) {
  out = lastStages_;
  return !lastStages_.empty();
}

}  // namespace ae
