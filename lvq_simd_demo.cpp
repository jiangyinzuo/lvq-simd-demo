// lvq_b1_templated_microbatch.cpp
// LVQ build + search（scalar / plain-SIMD / turbo32-SIMD + K 路 micro-batch）
// - 模板化 DistMetric（L2/IP）、B1（4/8）、K（1/2/3/...）
// - Turbo32：B1=4 -> 32D/16B（low/high nibble）；B1=8 -> 32D/32B（逐字节）
// - 64B 对齐 stride + prefetch（可开关）；AVX2 宽度切换（__m128 / __m256）；NEON 支持
//
// 构建：
//   x86 128-bit：g++ -O3 -mavx2 -mfma -std=c++17 lvq_b1_templated_microbatch.cpp -o lvq_demo
//   x86 256-bit：g++ -O3 -mavx2 -mfma -std=c++17 -DLVQ_AVX2_WIDE=1 lvq_b1_templated_microbatch.cpp -o lvq_demo
//   ARM NEON ： g++ -O3 -march=armv8-a+simd -std=c++17 lvq_b1_templated_microbatch.cpp -o lvq_demo
//
// 运行示例：
//   ./lvq_demo --metric=l2 --B1=4 --K=1  --n=200000 --d=128 --k=10 --access=seq   --queries=200
//   ./lvq_demo --metric=l2 --B1=4 --K=4  --n=200000 --d=128 --k=10 --access=graph --queries=200
//   ./lvq_demo --metric=ip --B1=8 --K=2  --n=200000 --d=128 --k=10 --access=seq   --queries=200

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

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

// ============================ 参数 & 计时 ============================
enum class DistMetric { L2, IP };

struct Args {
  DistMetric metric = DistMetric::L2; // enum class
  std::size_t n = 100000;
  int d = 128;      // Turbo32 要求 32 的倍数
  int B1 = 4;       // 4 或 8
  int K  = 1;       // micro-batch 路数：1/2/3/4...
  int k = 10;
  std::string access = "seq"; // "seq" / "graph"
  int queries = 100;
  int seed = 42;
};

static Args parse_args(int argc, char** argv){
  Args a;
  for (int i=1;i<argc;i++){
    std::string s(argv[i]);
    auto eat=[&](const char* key)->std::string{
      std::string ks(key);
      if (s.rfind(ks,0)==0){ auto p=s.find('='); if (p!=std::string::npos) return s.substr(p+1); }
      return {};
    };
    if (s.rfind("--metric=",0)==0){
      std::string m=eat("--metric=");
      a.metric = (m=="ip")?DistMetric::IP:DistMetric::L2;
    } else if (s.rfind("--n=",0)==0) a.n=std::stoull(eat("--n="));
    else if (s.rfind("--d=",0)==0) a.d=std::stoi(eat("--d="));
    else if (s.rfind("--B1=",0)==0) a.B1=std::stoi(eat("--B1="));
    else if (s.rfind("--K=",0)==0)  a.K =std::stoi(eat("--K="));
    else if (s.rfind("--k=",0)==0) a.k=std::stoi(eat("--k="));
    else if (s.rfind("--access=",0)==0) a.access=eat("--access=");
    else if (s.rfind("--queries=",0)==0) a.queries=std::stoi(eat("--queries="));
    else if (s.rfind("--seed=",0)==0) a.seed=std::stoi(eat("--seed="));
  }
  if (a.B1!=4 && a.B1!=8){
    std::cerr<<"[Warn] B1 must be 4 or 8; fallback to 4.\n";
    a.B1=4;
  }
  if (a.K < 1) a.K = 1;
  return a;
}

struct Timer {
  std::chrono::high_resolution_clock::time_point t0;
  void tic(){ t0 = std::chrono::high_resolution_clock::now(); }
  double toc_ms() const {
    auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double,std::milli>(t1-t0).count();
  }
};

// ============================ 数据生成（两簇 + 微噪查询） ============================
static void make_data(std::size_t n, int d, std::vector<float>& X, std::vector<float>& Q, int nq, int seed){
  std::mt19937 rng(seed);
  std::normal_distribution<float> g1(0.f,1.f), g2(3.f,1.2f), noise(0.f,0.05f);
  X.resize(n*d);
  for (std::size_t i=0;i<n;i++){
    bool c = (i&1)==0;
    for (int j=0;j<d;j++) X[i*d+j] = c ? g1(rng) : g2(rng);
  }
  Q.resize(nq*d);
  std::uniform_int_distribution<std::size_t> uni(0,n-1);
  for (int qi=0;qi<nq;qi++){
    std::size_t idx = uni(rng);
    for (int j=0;j<d;j++) Q[qi*d+j] = X[idx*d+j] + noise(rng);
  }
}

// ============================ 索引/存储（与 B1、度量独立；通过模板函数驱动） ============================
struct EncPlain {
  AlignedBuffer<std::uint8_t> storage;
  std::size_t stride_bytes = 0;
  std::vector<float> l, delta;  // per-vector scale
};
struct EncTurbo32 {
  AlignedBuffer<std::uint8_t> storage;
  std::size_t stride_bytes = 0;
  std::vector<float> l, delta;
};
struct GlobalMean { std::vector<float> mu; };

struct LVQIndex {
  std::size_t n=0; int d=0; DistMetric metric=DistMetric::L2;
  GlobalMean gm;
  EncPlain   plain;
  EncTurbo32 turbo;
  const std::uint8_t* plain_row(std::size_t i) const { return plain.storage.data() + i*plain.stride_bytes; }
  const std::uint8_t* turbo_row(std::size_t i) const { return turbo.storage.data() + i*turbo.stride_bytes; }
};

static GlobalMean fit_global_mean(const std::vector<float>& X, std::size_t n, int d){
  GlobalMean gm; gm.mu.assign(d,0.f);
  for (std::size_t i=0;i<n;i++){
    const float* x=&X[i*d];
    for (int j=0;j<d;j++) gm.mu[j]+=x[j];
  }
  for (int j=0;j<d;j++) gm.mu[j]/=float(n);
  return gm;
}

// ============================ 编码器（模板化 B1：4/8） ============================
// Plain：B1=4 两维一字节；B1=8 一维一字节
template<int B1>
static inline void encode_plain(const float* x_c, int d, float& l, float& delta, std::uint8_t* out){
  static_assert(B1==4 || B1==8, "B1 must be 4 or 8");
  float lo=x_c[0], hi=x_c[0];
  for (int j=1;j<d;j++){ lo=std::min(lo,x_c[j]); hi=std::max(hi,x_c[j]); }
  constexpr int levels = (1<<B1)-1;
  l=lo; float span=std::max(hi-lo,1e-12f); delta=span/float(levels);

  if constexpr (B1==4){
    for (int j=0;j<d;j+=2){
      int c0 = int(lrintf((x_c[j]  -l)/delta)); c0 = std::min(levels,std::max(0,c0));
      int c1 = int(lrintf((x_c[j+1]-l)/delta)); c1 = std::min(levels,std::max(0,c1));
      out[j>>1] = std::uint8_t((c0&0x0F) | ((c1&0x0F)<<4));
    }
  } else { // B1==8
    for (int j=0;j<d;j++){
      int c = int(lrintf((x_c[j]-l)/delta)); c = std::min(levels,std::max(0,c));
      out[j] = std::uint8_t(c);
    }
  }
}

// Turbo32：B1=4 -> 32D/16B；B1=8 -> 32D/32B
template<int B1>
static inline void encode_turbo32(const float* x_c, int d, float& l, float& delta, std::uint8_t* out){
  static_assert(B1==4 || B1==8, "B1 must be 4 or 8");
  float lo=x_c[0], hi=x_c[0];
  for (int j=1;j<d;j++){ lo=std::min(lo,x_c[j]); hi=std::max(hi,x_c[j]); }
  constexpr int levels=(1<<B1)-1;
  l=lo; float span=std::max(hi-lo,1e-12f); delta=span/float(levels);

  static thread_local std::vector<std::uint8_t> tmp;
  tmp.resize(d);
  for (int j=0;j<d;j++){
    int c=int(lrintf((x_c[j]-l)/delta)); c=std::min(levels,std::max(0,c));
    tmp[j]=std::uint8_t(c);
  }
  if constexpr (B1==4){
    for (int off=0; off<d; off+=32){
      std::uint8_t* w = out + (off>>1); // 16B per 32D
      for (int i=0;i<16;i++){
        std::uint8_t lo4 = tmp[off+i]    & 0x0F;
        std::uint8_t hi4 = tmp[off+i+16] & 0x0F;
        w[i] = std::uint8_t(lo4 | (hi4<<4));
      }
    }
  } else { // B1==8
    for (int off=0; off<d; off+=32){
      std::memcpy(out + off, &tmp[off], 32);
    }
  }
}

// ============================ 构建（模板化 B1） ============================
template<int B1>
static LVQIndex build_lvq(const std::vector<float>& X, std::size_t n, int d, DistMetric metric){
  static_assert(B1==4 || B1==8, "B1 must be 4 or 8");
  LVQIndex idx; idx.n=n; idx.d=d; idx.metric=metric;
  idx.gm = fit_global_mean(X,n,d);

  // bytes_per_vec：B1=4 -> d/2；B1=8 -> d
  const std::size_t bytes_per_vec = (B1==4) ? std::size_t(d/2) : std::size_t(d);
  const std::size_t stride = (bytes_per_vec + 63u) & ~std::size_t(63u);

  idx.plain.stride_bytes = stride;
  idx.plain.storage.allocate(n * stride);
  idx.plain.l.resize(n); idx.plain.delta.resize(n);

  idx.turbo.stride_bytes = stride;
  idx.turbo.storage.allocate(n * stride);
  idx.turbo.l.resize(n); idx.turbo.delta.resize(n);

  std::vector<float> xc(d);
  for (std::size_t i=0;i<n;i++){
    const float* x=&X[i*d];
    for (int j=0;j<d;j++) xc[j] = x[j] - idx.gm.mu[j];
    encode_plain  <B1>(xc.data(), d, idx.plain.l[i], idx.plain.delta[i],  const_cast<std::uint8_t*>(idx.plain_row(i)));
    encode_turbo32<B1>(xc.data(), d, idx.turbo.l[i], idx.turbo.delta[i], const_cast<std::uint8_t*>(idx.turbo_row(i)));
  }
  return idx;
}

// ============================ 标量距离核（模板化 M, B1） ============================
template<DistMetric M, int B1>
static inline float dist_scalar_plain(const LVQIndex& idx, const float* q_c, std::size_t vid){
  static_assert(B1==4 || B1==8, "B1 must be 4 or 8");
  const int d=idx.d;
  const float l=idx.plain.l[vid], delta=idx.plain.delta[vid];
  const std::uint8_t* p = idx.plain_row(vid);
  float acc=0.f;
  if constexpr (B1==4){
    for (int j=0;j<d;j+=2){
      std::uint8_t b = p[j>>1];
      int c0 =  b      & 0x0F;
      int c1 = (b>>4)  & 0x0F;
      float x0 = l + delta*float(c0);
      float x1 = l + delta*float(c1);
      if constexpr (M==DistMetric::IP){ acc += q_c[j]*x0 + q_c[j+1]*x1; }
      else { float t=q_c[j]-x0; acc+=t*t; t=q_c[j+1]-x1; acc+=t*t; }
    }
  } else {
    for (int j=0;j<d;j++){
      float x = l + delta*float(p[j]);
      if constexpr (M==DistMetric::IP) acc += q_c[j]*x;
      else { float t=q_c[j]-x; acc+=t*t; }
    }
  }
  if constexpr (M==DistMetric::IP) return -acc; else return acc;
}

template<DistMetric M, int B1>
static inline float dist_scalar_turbo32(const LVQIndex& idx, const float* q_c, std::size_t vid){
  static_assert(B1==4 || B1==8, "B1 must be 4 or 8");
  const int d=idx.d;
  const float l=idx.turbo.l[vid], delta=idx.turbo.delta[vid];
  const std::uint8_t* base = idx.turbo_row(vid);
  float acc=0.f;
  if constexpr (B1==4){
    for (int off=0; off<d; off+=32){
      const std::uint8_t* b = base + (off>>1); // 16B
      for (int i=0;i<16;i++){ int c=b[i] & 0x0F; float x=l+delta*float(c);
        if constexpr (M==DistMetric::IP) acc+=q_c[off+i]*x; else { float t=q_c[off+i]-x; acc+=t*t; } }
      for (int i=0;i<16;i++){ int c=(b[i]>>4)&0x0F; float x=l+delta*float(c);
        if constexpr (M==DistMetric::IP) acc+=q_c[off+16+i]*x; else { float t=q_c[off+16+i]-x; acc+=t*t; } }
    }
  } else { // B1=8：32D/32B
    for (int off=0; off<d; off+=32){
      const std::uint8_t* b = base + off;
      for (int i=0;i<32;i++){ float x=l+delta*float(b[i]);
        if constexpr (M==DistMetric::IP) acc+=q_c[off+i]*x; else { float t=q_c[off+i]-x; acc+=t*t; } }
    }
  }
  if constexpr (M==DistMetric::IP) return -acc; else return acc;
}

// ============================ SIMD 核（AVX2/NEON，模板化 M, B1） ============================
#if LVQ_USE_AVX2
static inline __m128 fmadd_ps(__m128 a, __m128 b, __m128 c){
#if defined(__FMA__)
  return _mm_fmadd_ps(a,b,c);
#else
  return _mm_add_ps(_mm_mul_ps(a,b),c);
#endif
}
#if LVQ_AVX2_WIDE
static inline __m256 fmadd_ps(__m256 a, __m256 b, __m256 c){
#if defined(__FMA__)
  return _mm256_fmadd_ps(a,b,c);
#else
  return _mm256_add_ps(_mm256_mul_ps(a,b),c);
#endif
}
static inline __m256 mm256_set_m128(__m128 hi, __m128 lo){
  __m256 z = _mm256_castps128_ps256(lo);
  return _mm256_insertf128_ps(z, hi, 1);
}
static inline float hsum256_ps(__m256 v){
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v,1);
  __m128 s  = _mm_add_ps(lo,hi);
  s = _mm_add_ps(s, _mm_movehl_ps(s,s));
  return _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s,s,1)));
}
#endif

// 16D 砖（B1=4/8 共享）
template<DistMetric M, int B1>
static inline float avx2_plain_16(const float* q_c, const std::uint8_t* pack, float l, float dlt){
  static_assert(B1==4 || B1==8, "B1 must be 4 or 8");
  __m128 vL=_mm_set1_ps(l), vD=_mm_set1_ps(dlt);
  __m128 cf0,cf1,cf2,cf3;
  if constexpr (B1==4){
    __m128i pk = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(pack)); // 8B
    __m128i lo = _mm_and_si128(pk, _mm_set1_epi8(0x0F));
    __m128i hi = _mm_and_si128(_mm_srli_epi16(pk,4), _mm_set1_epi8(0x0F));
    __m128i u8 = _mm_unpacklo_epi8(lo,hi);
    __m128i u16_lo=_mm_unpacklo_epi8(u8,_mm_setzero_si128());
    __m128i u16_hi=_mm_unpackhi_epi8(u8,_mm_setzero_si128());
    cf0=_mm_cvtepi32_ps(_mm_unpacklo_epi16(u16_lo,_mm_setzero_si128()));
    cf1=_mm_cvtepi32_ps(_mm_unpackhi_epi16(u16_lo,_mm_setzero_si128()));
    cf2=_mm_cvtepi32_ps(_mm_unpacklo_epi16(u16_hi,_mm_setzero_si128()));
    cf3=_mm_cvtepi32_ps(_mm_unpackhi_epi16(u16_hi,_mm_setzero_si128()));
  } else {
    __m128i u8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pack)); // 16B
    __m128i u16_lo=_mm_unpacklo_epi8(u8,_mm_setzero_si128());
    __m128i u16_hi=_mm_unpackhi_epi8(u8,_mm_setzero_si128());
    cf0=_mm_cvtepi32_ps(_mm_unpacklo_epi16(u16_lo,_mm_setzero_si128()));
    cf1=_mm_cvtepi32_ps(_mm_unpackhi_epi16(u16_lo,_mm_setzero_si128()));
    cf2=_mm_cvtepi32_ps(_mm_unpacklo_epi16(u16_hi,_mm_setzero_si128()));
    cf3=_mm_cvtepi32_ps(_mm_unpackhi_epi16(u16_hi,_mm_setzero_si128()));
  }
  __m128 x0=fmadd_ps(cf0,vD,vL), x1=fmadd_ps(cf1,vD,vL), x2=fmadd_ps(cf2,vD,vL), x3=fmadd_ps(cf3,vD,vL);

#if LVQ_AVX2_WIDE
  __m256 Xlo=mm256_set_m128(x1,x0), Xhi=mm256_set_m128(x3,x2);
  __m256 qlo=_mm256_loadu_ps(q_c), qhi=_mm256_loadu_ps(q_c+8);
  if constexpr (M==DistMetric::IP) return -hsum256_ps(_mm256_add_ps(_mm256_mul_ps(qlo,Xlo),_mm256_mul_ps(qhi,Xhi)));
  else {
    __m256 d0=_mm256_sub_ps(qlo,Xlo), d1=_mm256_sub_ps(qhi,Xhi);
    return hsum256_ps(_mm256_add_ps(_mm256_mul_ps(d0,d0),_mm256_mul_ps(d1,d1)));
  }
#else
  __m128 q0=_mm_loadu_ps(q_c+0), q1=_mm_loadu_ps(q_c+4), q2=_mm_loadu_ps(q_c+8), q3=_mm_loadu_ps(q_c+12);
  __m128 acc=_mm_setzero_ps();
  if constexpr (M==DistMetric::IP){
    acc=fmadd_ps(q0,x0,acc); acc=fmadd_ps(q1,x1,acc); acc=fmadd_ps(q2,x2,acc); acc=fmadd_ps(q3,x3,acc);
    __m128 t1=_mm_add_ps(acc,_mm_movehl_ps(acc,acc)), t2=_mm_add_ss(t1,_mm_shuffle_ps(t1,t1,1));
    return -_mm_cvtss_f32(t2);
  } else {
    __m128 d0=_mm_sub_ps(q0,x0); acc=fmadd_ps(d0,d0,acc);
    __m128 d1=_mm_sub_ps(q1,x1); acc=fmadd_ps(d1,d1,acc);
    __m128 d2=_mm_sub_ps(q2,x2); acc=fmadd_ps(d2,d2,acc);
    __m128 d3=_mm_sub_ps(q3,x3); acc=fmadd_ps(d3,d3,acc);
    __m128 t1=_mm_add_ps(acc,_mm_movehl_ps(acc,acc)), t2=_mm_add_ss(t1,_mm_shuffle_ps(t1,t1,1));
    return _mm_cvtss_f32(t2);
  }
#endif
}

// Turbo32：一次 32D（内部两次 16D）
template<DistMetric M, int B1>
static inline float avx2_turbo32(const float* q_c, const std::uint8_t* blk, float l, float dlt){
  static_assert(B1==4 || B1==8, "B1 must be 4 or 8");
  if constexpr (B1==4){
    float part0 = avx2_plain_16<M,4>(q_c+0 , blk      , l, dlt);
    __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk));
    __m128i hi = _mm_srli_epi16(v,4);
    alignas(16) std::uint8_t tmp[16];
    _mm_storeu_si128(reinterpret_cast<__m128i*>(tmp), hi);
    float part1 = avx2_plain_16<M,4>(q_c+16, tmp      , l, dlt);
    return part0 + part1;
  } else {
    return avx2_plain_16<M,8>(q_c+0 , blk+0 , l, dlt)
         + avx2_plain_16<M,8>(q_c+16, blk+16, l, dlt);
  }
}
#endif // AVX2

#if LVQ_USE_NEON
static inline float hsumq_f32(float32x4_t v){
  float32x2_t s = vadd_f32(vget_low_f32(v), vget_high_f32(v));
  return vget_lane_f32(s,0)+vget_lane_f32(s,1);
}

// NEON 16D 砖（B1=4/8 模板）
template<DistMetric M, int B1>
static inline float neon_plain_16(const float* q_c, const std::uint8_t* pack, float l, float dlt){
  static_assert(B1==4 || B1==8, "B1 must be 4 or 8");
  float32x4_t vL=vdupq_n_f32(l), vD=vdupq_n_f32(dlt);
  float32x4_t cf0,cf1,cf2,cf3;
  if constexpr (B1==4){
    uint8x8_t pk=vld1_u8(pack);
    uint8x8_t lo=vand_u8(pk,vdup_n_u8(0x0F));
    uint8x8_t hi=vshr_n_u8(pk,4); hi=vand_u8(hi,vdup_n_u8(0x0F));
    uint8x16_t u8=vcombine_u8(vzip1_u8(lo,hi),vzip2_u8(lo,hi));
    uint16x8_t u16_lo=vmovl_u8(vget_low_u8(u8)), u16_hi=vmovl_u8(vget_high_u8(u8));
    uint32x4_t u32_0=vmovl_u16(vget_low_u16(u16_lo)), u32_1=vmovl_u16(vget_high_u16(u16_lo));
    uint32x4_t u32_2=vmovl_u16(vget_low_u16(u16_hi)), u32_3=vmovl_u16(vget_high_u16(u16_hi));
    cf0=vcvtq_f32_u32(u32_0); cf1=vcvtq_f32_u32(u32_1); cf2=vcvtq_f32_u32(u32_2); cf3=vcvtq_f32_u32(u32_3);
  } else {
    uint8x16_t u8=vld1q_u8(pack);
    uint16x8_t u16_lo=vmovl_u8(vget_low_u8(u8)), u16_hi=vmovl_u8(vget_high_u8(u8));
    uint32x4_t u32_0=vmovl_u16(vget_low_u16(u16_lo)), u32_1=vmovl_u16(vget_high_u16(u16_lo));
    uint32x4_t u32_2=vmovl_u16(vget_low_u16(u16_hi)), u32_3=vmovl_u16(vget_high_u16(u16_hi));
    cf0=vcvtq_f32_u32(u32_0); cf1=vcvtq_f32_u32(u32_1); cf2=vcvtq_f32_u32(u32_2); cf3=vcvtq_f32_u32(u32_3);
  }
  float32x4_t x0=vfmaq_f32(vL,cf0,vD), x1=vfmaq_f32(vL,cf1,vD), x2=vfmaq_f32(vL,cf2,vD), x3=vfmaq_f32(vL,cf3,vD);
  float32x4_t q0=vld1q_f32(q_c+0), q1=vld1q_f32(q_c+4), q2=vld1q_f32(q_c+8), q3=vld1q_f32(q_c+12);
  float32x4_t acc=vdupq_n_f32(0.f);
  if constexpr (M==DistMetric::IP){
    acc=vfmaq_f32(acc,q0,x0); acc=vfmaq_f32(acc,q1,x1); acc=vfmaq_f32(acc,q2,x2); acc=vfmaq_f32(acc,q3,x3);
    return -hsumq_f32(acc);
  } else {
    float32x4_t d0=vsubq_f32(q0,x0); acc=vfmaq_f32(acc,d0,d0);
    float32x4_t d1=vsubq_f32(q1,x1); acc=vfmaq_f32(acc,d1,d1);
    float32x4_t d2=vsubq_f32(q2,x2); acc=vfmaq_f32(acc,d2,d2);
    float32x4_t d3=vsubq_f32(q3,x3); acc=vfmaq_f32(acc,d3,d3);
    return hsumq_f32(acc);
  }
}

template<DistMetric M, int B1>
static inline float neon_turbo32(const float* q_c, const std::uint8_t* blk, float l, float dlt){
  if constexpr (B1==4){
    float part0 = neon_plain_16<M,4>(q_c+0 , blk      , l, dlt);
    uint8x16_t v=vld1q_u8(blk); v=vshrq_n_u8(v,4);
    alignas(16) std::uint8_t tmp[16]; vst1q_u8(tmp,v);
    float part1 = neon_plain_16<M,4>(q_c+16, tmp      , l, dlt);
    return part0 + part1;
  } else {
    return neon_plain_16<M,8>(q_c+0 , blk+0 , l, dlt)
         + neon_plain_16<M,8>(q_c+16, blk+16, l, dlt);
  }
}
#endif // NEON

// ============================ TopK ============================
struct TopK {
  int k;
  std::vector<std::pair<float,std::size_t>> heap;
  explicit TopK(int kk):k(kk){ heap.reserve(k); }
  void push(float dist, std::size_t id){
    if ((int)heap.size()<k){ heap.emplace_back(dist,id); if ((int)heap.size()==k) std::make_heap(heap.begin(),heap.end()); }
    else if (dist < heap.front().first){ std::pop_heap(heap.begin(),heap.end()); heap.back()={dist,id}; std::push_heap(heap.begin(),heap.end()); }
  }
  std::vector<std::size_t> result_ids(){
    std::sort(heap.begin(), heap.end());
    std::vector<std::size_t> ids; ids.reserve(heap.size());
    for (auto& p: heap) ids.push_back(p.second);
    return ids;
  }
};

// ============================ MicroBatch（K 路，模板化） ============================
// 说明：MicroBatch 不关心 idx；它只做“给定 q 的一个 block，同时累加 K 个候选”的工作。
// TURBO32=false => 使用 *plain* 16D 砖；TURBO32=true => 使用 *turbo32* 32D 砖。
template<DistMetric M, int B1, int K>
struct MicroBatch {
  static_assert(B1==4 || B1==8, "B1 must be 4 or 8");
  float acc[K];
  inline void init() { for (int r=0;r<K;r++) acc[r]=0.f; }

  template<bool TURBO32>
  inline void consume_block(const float* q_blk,
                            const std::uint8_t* base[K],
                            const float l[K], const float delta[K],
                            int blkBytes) {
    #pragma unroll
    for (int r=0; r<K; ++r) {
      float part;
#if LVQ_USE_AVX2
      if constexpr (TURBO32) {
        part = (B1==4) ? avx2_turbo32<M,4>(q_blk, base[r], l[r], delta[r])
                       : avx2_turbo32<M,8>(q_blk, base[r], l[r], delta[r]);
      } else {
        part = (B1==4) ? avx2_plain_16<M,4>(q_blk, base[r], l[r], delta[r])
                       : avx2_plain_16<M,8>(q_blk, base[r], l[r], delta[r]);
      }
#elif LVQ_USE_NEON
      if constexpr (TURBO32) {
        part = (B1==4) ? neon_turbo32<M,4>(q_blk, base[r], l[r], delta[r])
                       : neon_turbo32<M,8>(q_blk, base[r], l[r], delta[r]);
      } else {
        part = (B1==4) ? neon_plain_16<M,4>(q_blk, base[r], l[r], delta[r])
                       : neon_plain_16<M,8>(q_blk, base[r], l[r], delta[r]);
      }
#else
      // fallback：可接入标量 16D/32D 版本（此处略，通常不会走到）
      part = 0.f;
#endif
      acc[r] += part;
    }
#if LVQ_PREFETCH
    // 预取每一路候选的“下一个 block”
    #pragma unroll
    for (int r=0; r<K; ++r) {
      PREFETCH_T0(base[r] + LVQ_PDIST * blkBytes);
    }
#endif
  }
};

// ============================ 单向量距离（K=1 兼容，K>1 启用微批） ============================

// —— 顺序访问 + plain ——（每 16D 一块）
template<DistMetric M, int B1, int K>
static std::vector<std::size_t>
search_seq_plain_mb(const LVQIndex& idx, const float* q, int k) {
  static_assert(B1==4 || B1==8, "B1 must be 4 or 8");
  std::vector<float> q_c(idx.d);
  for (int j=0;j<idx.d;j++) q_c[j] = q[j] - idx.gm.mu[j];

  TopK tk(k);
  const int blkBytes = (B1==4) ? 8 : 16; // 每 16D 一块
  for (std::size_t i=0; i<idx.n; i += K) {
    // 组装一组 K 个候选（尾巴不足 K 时重复最后一个 id，保证编译期展开的安全）
    std::size_t id[K];
    for (int r=0;r<K;r++) id[r] = (i+r<idx.n)? (i+r) : (idx.n-1);

    float l[K], delta[K];
    const std::uint8_t* base[K];
    for (int r=0;r<K;r++){
      l[r]     = idx.plain.l[id[r]];
      delta[r] = idx.plain.delta[id[r]];
      base[r]  = idx.plain_row(id[r]);
      PREFETCH_T0(base[r]); // 行首预取
    }

    MicroBatch<M,B1,K> mb; mb.init();
    for (int off=0; off<idx.d; off+=16) {
      const float* q_blk = q_c.data() + off;
      const std::uint8_t* b[K];
      for (int r=0;r<K;r++) b[r] = base[r] + ((B1==4)? (off/2) : off);
      mb.template consume_block<false /*plain16*/>(q_blk, b, l, delta, blkBytes);
    }
    for (int r=0;r<K;r++) tk.push(mb.acc[r], id[r]);
  }
  return tk.result_ids();
}

// —— 顺序访问 + turbo32 ——（每 32D 一块）
template<DistMetric M, int B1, int K>
static std::vector<std::size_t>
search_seq_turbo_mb(const LVQIndex& idx, const float* q, int k) {
  static_assert(B1==4 || B1==8, "B1 must be 4 or 8");
  std::vector<float> q_c(idx.d);
  for (int j=0;j<idx.d;j++) q_c[j] = q[j] - idx.gm.mu[j];

  TopK tk(k);
  const int blkBytes = (B1==4) ? 16 : 32; // 每 32D 一块
  for (std::size_t i=0; i<idx.n; i += K) {
    std::size_t id[K];
    for (int r=0;r<K;r++) id[r] = (i+r<idx.n)? (i+r) : (idx.n-1);

    float l[K], delta[K];
    const std::uint8_t* base[K];
    for (int r=0;r<K;r++){
      l[r]     = idx.turbo.l[id[r]];
      delta[r] = idx.turbo.delta[id[r]];
      base[r]  = idx.turbo_row(id[r]);
      PREFETCH_T0(base[r]); // 行首预取
    }

    MicroBatch<M,B1,K> mb; mb.init();
    for (int off=0; off<idx.d; off+=32) {
      const float* q_blk = q_c.data() + off;
      const std::uint8_t* b[K];
      for (int r=0;r<K;r++) b[r] = base[r] + ((B1==4)? (off>>1) : off);
      mb.template consume_block<true /*turbo32*/>(q_blk, b, l, delta, blkBytes);
    }
    for (int r=0;r<K;r++) tk.push(mb.acc[r], id[r]);
  }
  return tk.result_ids();
}

// —— 随机访问（graph-like） + plain/turbo ——
// 思路：提前生成随机 id_list；按步长 K 取一组，其他与顺序类似
template<DistMetric M, int B1, int K, bool TURBO32>
static std::vector<std::size_t>
search_graph_mb(const LVQIndex& idx, const float* q, int k, const std::vector<std::size_t>& id_list) {
  static_assert(B1==4 || B1==8, "B1 must be 4 or 8");
  std::vector<float> q_c(idx.d);
  for (int j=0;j<idx.d;j++) q_c[j] = q[j] - idx.gm.mu[j];

  TopK tk(k);
  const int blkBytes = TURBO32 ? ((B1==4)?16:32) : ((B1==4)?8:16);

  for (std::size_t t=0; t<id_list.size(); t += K) {
    std::size_t id[K];
    for (int r=0;r<K;r++) id[r] = (t+r<id_list.size())? id_list[t+r] : id_list.back();

    float l[K], delta[K];
    const std::uint8_t* base[K];
    for (int r=0;r<K;r++){
      if constexpr (TURBO32) {
        l[r]     = idx.turbo.l[id[r]];
        delta[r] = idx.turbo.delta[id[r]];
        base[r]  = idx.turbo_row(id[r]);
      } else {
        l[r]     = idx.plain.l[id[r]];
        delta[r] = idx.plain.delta[id[r]];
        base[r]  = idx.plain_row(id[r]);
      }
      PREFETCH_T0(base[r]); // 行首预取
    }

    MicroBatch<M,B1,K> mb; mb.init();
    if constexpr (TURBO32) {
      for (int off=0; off<idx.d; off+=32) {
        const float* q_blk = q_c.data() + off;
        const std::uint8_t* b[K];
        for (int r=0;r<K;r++) b[r] = base[r] + ((B1==4)? (off>>1) : off);
        mb.template consume_block<true>(q_blk, b, l, delta, blkBytes);
      }
    } else {
      for (int off=0; off<idx.d; off+=16) {
        const float* q_blk = q_c.data() + off;
        const std::uint8_t* b[K];
        for (int r=0;r<K;r++) b[r] = base[r] + ((B1==4)? (off/2) : off);
        mb.template consume_block<false>(q_blk, b, l, delta, blkBytes);
      }
    }
    for (int r=0;r<K;r++) tk.push(mb.acc[r], id[r]);
  }
  return tk.result_ids();
}

// ============================ 旧的 K=1 标量/单路 SIMD（保留作为对照） ============================
template<DistMetric M, int B1>
static std::vector<std::size_t> search_seq_scalar(const LVQIndex& idx, const float* q, int k){
  std::vector<float> q_c(idx.d);
  for (int j=0;j<idx.d;j++) q_c[j] = q[j] - idx.gm.mu[j];
  TopK tk(k);
  for (std::size_t i=0;i<idx.n;i++){
    float dist = dist_scalar_plain<M,B1>(idx, q_c.data(), i); // baseline 用 plain 解码
    tk.push(dist, i);
  }
  return tk.result_ids();
}

// ============================ Main：运行时参数 -> 模板实例 ============================
int main(int argc, char** argv){
  std::ios::sync_with_stdio(false);
  std::cin.tie(nullptr);

  Args args = parse_args(argc, argv);
  std::cout << "Config: n="<<args.n<<" d="<<args.d<<" B1="<<args.B1<<" K="<<args.K
            <<" metric="<<(args.metric==DistMetric::IP?"ip":"l2")
            <<" k="<<args.k<<" access="<<args.access<<" queries="<<args.queries
#if LVQ_USE_AVX2
            <<" avx2="<<1<<" wide="<<(LVQ_AVX2_WIDE?256:128)
#else
            <<" avx2="<<0
#endif
            <<" prefetch="<<(LVQ_PREFETCH?1:0)<<" pdist="<<LVQ_PDIST<<"\n";

  if ((args.d % 32) != 0) {
    std::cerr << "[Warning] d is not multiple of 32; turbo32 assumes multiples of 32.\n";
  }

  // 生成数据
  std::vector<float> X, Q;
  make_data(args.n, args.d, X, Q, args.queries, args.seed);

  // 随机 id 列表（模拟图搜索的随机访问）
  std::vector<std::size_t> id_list(args.n);
  std::iota(id_list.begin(), id_list.end(), 0);
  std::mt19937 rng(args.seed+1);
  std::shuffle(id_list.begin(), id_list.end(), rng);

  Timer t;

  auto run_all = [&](auto metric_tag, auto b1_tag, int K){
    constexpr DistMetric M = decltype(metric_tag)::value;
    constexpr int B1 = decltype(b1_tag)::value;

    // 构建（encode）
    t.tic();
    LVQIndex idx = build_lvq<B1>(X, args.n, args.d, M);
    std::cout << "Build (encode) time: " << t.toc_ms() << " ms\n";

    auto run_one_query = [&](const float* q){
      // 标量基线（不随 K 改变）
      (void)search_seq_scalar<M,B1>(idx, q, args.k);

      if (args.access=="seq"){
        // plain + K
        if      (K==1) (void)search_seq_plain_mb<M,B1,1>(idx, q, args.k);
        else if (K==2) (void)search_seq_plain_mb<M,B1,2>(idx, q, args.k);
        else if (K==3) (void)search_seq_plain_mb<M,B1,3>(idx, q, args.k);
        else if (K==4) (void)search_seq_plain_mb<M,B1,4>(idx, q, args.k);
        else           (void)search_seq_plain_mb<M,B1,1>(idx, q, args.k); // fallback

        // turbo + K
        if      (K==1) (void)search_seq_turbo_mb<M,B1,1>(idx, q, args.k);
        else if (K==2) (void)search_seq_turbo_mb<M,B1,2>(idx, q, args.k);
        else if (K==3) (void)search_seq_turbo_mb<M,B1,3>(idx, q, args.k);
        else if (K==4) (void)search_seq_turbo_mb<M,B1,4>(idx, q, args.k);
        else           (void)search_seq_turbo_mb<M,B1,1>(idx, q, args.k);
      } else {
        // graph-like + plain/turbo
        if      (K==1) (void)search_graph_mb<M,B1,1,false>(idx, q, args.k, id_list);
        else if (K==2) (void)search_graph_mb<M,B1,2,false>(idx, q, args.k, id_list);
        else if (K==3) (void)search_graph_mb<M,B1,3,false>(idx, q, args.k, id_list);
        else if (K==4) (void)search_graph_mb<M,B1,4,false>(idx, q, args.k, id_list);
        else           (void)search_graph_mb<M,B1,1,false>(idx, q, args.k, id_list);

        if      (K==1) (void)search_graph_mb<M,B1,1,true >(idx, q, args.k, id_list);
        else if (K==2) (void)search_graph_mb<M,B1,2,true >(idx, q, args.k, id_list);
        else if (K==3) (void)search_graph_mb<M,B1,3,true >(idx, q, args.k, id_list);
        else if (K==4) (void)search_graph_mb<M,B1,4,true >(idx, q, args.k, id_list);
        else           (void)search_graph_mb<M,B1,1,true >(idx, q, args.k, id_list);
      }
    };

    // 实测：分别计时 scalar / plain(K) / turbo(K)
    auto bench = [&](const char* tag, auto fn){
      t.tic();
      for (int qi=0; qi<args.queries; ++qi) fn(&Q[qi * idx.d]);
      std::cout << tag << " time: " << t.toc_ms() << " ms\n";
    };

    bench("Search (scalar, baseline)", [&](const float* q){
      (void)search_seq_scalar<M,B1>(idx, q, args.k);
    });

    if (args.access=="seq"){
      bench(("Search (plain,  seq, K="+std::to_string(K)+")").c_str(), [&](const float* q){
        if      (K==1) (void)search_seq_plain_mb<M,B1,1>(idx, q, args.k);
        else if (K==2) (void)search_seq_plain_mb<M,B1,2>(idx, q, args.k);
        else if (K==3) (void)search_seq_plain_mb<M,B1,3>(idx, q, args.k);
        else if (K==4) (void)search_seq_plain_mb<M,B1,4>(idx, q, args.k);
        else           (void)search_seq_plain_mb<M,B1,1>(idx, q, args.k);
      });
      bench(("Search (turbo, seq, K="+std::to_string(K)+")").c_str(), [&](const float* q){
        if      (K==1) (void)search_seq_turbo_mb<M,B1,1>(idx, q, args.k);
        else if (K==2) (void)search_seq_turbo_mb<M,B1,2>(idx, q, args.k);
        else if (K==3) (void)search_seq_turbo_mb<M,B1,3>(idx, q, args.k);
        else if (K==4) (void)search_seq_turbo_mb<M,B1,4>(idx, q, args.k);
        else           (void)search_seq_turbo_mb<M,B1,1>(idx, q, args.k);
      });
    } else {
      bench(("Search (plain,  graph, K="+std::to_string(K)+")").c_str(), [&](const float* q){
        if      (K==1) (void)search_graph_mb<M,B1,1,false>(idx, q, args.k, id_list);
        else if (K==2) (void)search_graph_mb<M,B1,2,false>(idx, q, args.k, id_list);
        else if (K==3) (void)search_graph_mb<M,B1,3,false>(idx, q, args.k, id_list);
        else if (K==4) (void)search_graph_mb<M,B1,4,false>(idx, q, args.k, id_list);
        else           (void)search_graph_mb<M,B1,1,false>(idx, q, args.k, id_list);
      });
      bench(("Search (turbo, graph, K="+std::to_string(K)+")").c_str(), [&](const float* q){
        if      (K==1) (void)search_graph_mb<M,B1,1,true >(idx, q, args.k, id_list);
        else if (K==2) (void)search_graph_mb<M,B1,2,true >(idx, q, args.k, id_list);
        else if (K==3) (void)search_graph_mb<M,B1,3,true >(idx, q, args.k, id_list);
        else if (K==4) (void)search_graph_mb<M,B1,4,true >(idx, q, args.k, id_list);
        else           (void)search_graph_mb<M,B1,1,true >(idx, q, args.k, id_list);
      });
    }

    std::size_t mem_plain = idx.plain.storage.bytes + idx.plain.l.size()*sizeof(float) + idx.plain.delta.size()*sizeof(float);
    std::size_t mem_turbo = idx.turbo.storage.bytes + idx.turbo.l.size()*sizeof(float) + idx.turbo.delta.size()*sizeof(float);
    std::cout << "Mem (plain): " << (mem_plain/1e6) << " MB, Mem (turbo): " << (mem_turbo/1e6) << " MB\n";

    std::cout << "\n[TODO hooks]\n"
              << " - Multi-Means LVQ: 训练多个中心，保存 center_id；查询时预计算 (q - mu_m)。\n"
              << " - Stage-2 LVQ: 残差码 (B2)，delta2=delta/(1<<B2)；在 SIMD 核中增加第2项累加。\n";
  };

  // 运行时到编译期实例的派发（两层 if），再把 K 作为普通整数传入小型 switch
  if (args.metric==DistMetric::IP) {
    if (args.B1==8) run_all(std::integral_constant<DistMetric,DistMetric::IP>{},
                            std::integral_constant<int,8>{}, args.K);
    else            run_all(std::integral_constant<DistMetric,DistMetric::IP>{},
                            std::integral_constant<int,4>{}, args.K);
  } else {
    if (args.B1==8) run_all(std::integral_constant<DistMetric,DistMetric::L2>{},
                            std::integral_constant<int,8>{}, args.K);
    else            run_all(std::integral_constant<DistMetric,DistMetric::L2>{},
                            std::integral_constant<int,4>{}, args.K);
  }

  return 0;
}

