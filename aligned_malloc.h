#pragma once
#include <cstdlib>
#include <iostream>

// ============================ 64B 对齐分配 ============================
static void* aligned_malloc64(std::size_t bytes) {
#if defined(_MSC_VER)
  return _aligned_malloc(bytes, 64);
#elif (_POSIX_C_SOURCE >= 200112L) || defined(_ISOC11_SOURCE)
  std::size_t m = (bytes + 63u) & ~std::size_t(63u);
  #if defined(_ISOC11_SOURCE)
    return aligned_alloc(64, m);
  #else
    void* p=nullptr;
    if (posix_memalign(&p, 64, m)!=0) return nullptr;
    return p;
  #endif
#else
  void* base = std::malloc(bytes + 64 + sizeof(void*));
  if (!base) return nullptr;
  void* aligned = reinterpret_cast<void*>(
      (reinterpret_cast<std::uintptr_t>(base) + 64 + sizeof(void*)) & ~(std::uintptr_t(63)));
  *(reinterpret_cast<void**>(aligned) - 1) = base;
  return aligned;
#endif
}
static void aligned_free64(void* p) {
#if defined(_MSC_VER)
  _aligned_free(p);
#elif (_POSIX_C_SOURCE >= 200112L) || defined(_ISOC11_SOURCE)
  std::free(p);
#else
  if (p){ void* base = *(reinterpret_cast<void**>(p) - 1); std::free(base); }
#endif
}

template<typename T>
struct AlignedBuffer {
  T* ptr = nullptr;
  std::size_t bytes = 0;
  AlignedBuffer() = default;
  explicit AlignedBuffer(std::size_t n_bytes){ allocate(n_bytes); }
  ~AlignedBuffer(){ clear(); }
  void allocate(std::size_t n_bytes){
    clear();
    bytes = (n_bytes + 63u) & ~std::size_t(63u);
    ptr = reinterpret_cast<T*>(aligned_malloc64(bytes));
    if (!ptr) { std::cerr << "aligned_malloc64 failed\n"; std::abort(); }
  }
  void clear(){ if (ptr){ aligned_free64(ptr); ptr=nullptr; bytes=0; } }
  T* data(){ return ptr; }
  const T* data() const { return ptr; }
};

