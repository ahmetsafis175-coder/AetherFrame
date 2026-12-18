// Minimal COM smart pointer (no dependency on WRL / ATL, so MSVC and MinGW builds are identical).
#pragma once
#include <windows.h>

template <class T>
class ComPtr {
 public:
  ComPtr() = default;
  static ComPtr share(T* p) { ComPtr c; c.p_ = p; if (p) p->AddRef(); return c; }   // new reference to an existing object
  ComPtr(const ComPtr& o) : p_(o.p_) { if (p_) p_->AddRef(); }
  ComPtr(ComPtr&& o) noexcept : p_(o.p_) { o.p_ = nullptr; }
  ComPtr& operator=(const ComPtr& o) {
    if (this != &o) { reset(); p_ = o.p_; if (p_) p_->AddRef(); }
    return *this;
  }
  ComPtr& operator=(ComPtr&& o) noexcept {
    if (this != &o) { reset(); p_ = o.p_; o.p_ = nullptr; }
    return *this;
  }
  ~ComPtr() { reset(); }
  void reset() { if (p_) { p_->Release(); p_ = nullptr; } }
  T* get() const { return p_; }
  T* operator->() const { return p_; }
  T** put() { reset(); return &p_; }                // for out-parameters: releases the old pointer first
  explicit operator bool() const { return p_ != nullptr; }
  template <class U>
  HRESULT as(ComPtr<U>& out) const { return p_->QueryInterface(__uuidof(U), (void**)out.put()); }

 private:
  T* p_ = nullptr;
};
