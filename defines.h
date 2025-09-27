#pragma once
#if defined(__AVX2__)
  #include <immintrin.h>
  #define LVQ_USE_AVX2 1
#elif defined(__aarch64__)
  #include <arm_neon.h>
  #define LVQ_USE_NEON 1
#endif

// ============================ Prefetch（可编译期开关） ============================
#ifndef LVQ_PREFETCH
#  define LVQ_PREFETCH 1
#endif
#ifndef LVQ_PDIST
#  define LVQ_PDIST 2
#endif
#if LVQ_PREFETCH
  #if defined(__AVX2__)
    #define PREFETCH_T0(ptr) _mm_prefetch(reinterpret_cast<const char*>(ptr), _MM_HINT_T0)
  #else
    #define PREFETCH_T0(ptr) __builtin_prefetch((ptr), 0, 3)
  #endif
#else
  #define PREFETCH_T0(ptr) ((void)0)
#endif

// ============================ AVX2 宽度选择（128/256） ============================
#ifndef LVQ_AVX2_WIDE
#  define LVQ_AVX2_WIDE 0 // 0: __m128 ；1: __m256（算术阶段更宽；解码仍用 128-bit，代码更简洁）
#endif

