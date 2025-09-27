// lvq_turbo32_prefetch.cpp
// LVQ build + search (scalar / plain-SIMD / turbo32-SIMD) with 64B-aligned storage (stride)
// and software prefetch in the hot loops.
// Turbo layout: 32D per 16B block (low 4b -> dims 0..15, high 4b -> dims 16..31).
// Global-mean LVQ (B1=4). Stubs for Multi-Means LVQ and Stage-2 LVQ.
// Simulates sequential and graph-like random ID access (still brute-force).
//
// x86 (AVX2+FMA): g++ -O3 -mavx2 -mfma -std=c++17 lvq_turbo32_prefetch.cpp -o lvq_demo
// x86 (AVX2 only): g++ -O3 -mavx2 -std=c++17 lvq_turbo32_prefetch.cpp -o lvq_demo
// ARM64 (NEON):   g++ -O3 -march=armv8-a+simd -std=c++17 lvq_turbo32_prefetch.cpp -o lvq_demo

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

// ============================ Prefetch helpers ============================
#ifndef LVQ_PREFETCH
#  define LVQ_PREFETCH 1
#endif

#ifndef LVQ_PDIST
#  define LVQ_PDIST 2
#endif

#if LVQ_PREFETCH
  #if defined(__AVX2__)
    #include <immintrin.h>
    #define PREFETCH_T0(ptr) _mm_prefetch(reinterpret_cast<const char*>(ptr), _MM_HINT_T0)
  #else
    // GCC/Clang/ARM: 读预取，最高本地性
    #define PREFETCH_T0(ptr) __builtin_prefetch((ptr), 0, 3)
  #endif
#else
  // 关闭预取时编译为空操作
  #define PREFETCH_T0(ptr) ((void)0)
#endif

// ============================ Aligned buffer ==============================
static void* aligned_malloc64(std::size_t bytes) {
#if defined(_MSC_VER)
  return _aligned_malloc(bytes, 64);
#elif (_POSIX_C_SOURCE >= 200112L) || defined(_ISOC11_SOURCE)
  // C11 aligned_alloc requires size to be multiple of alignment; we ensure that at call sites.
  std::size_t m = (bytes + 63u) & ~std::size_t(63u);
  #if defined(_ISOC11_SOURCE)
    return aligned_alloc(64, m);
  #else
    void* p=nullptr;
    if (posix_memalign(&p, 64, m)!=0) return nullptr;
    return p;
  #endif
#else
  // Fallback: over-allocate and align manually
  void* base = std::malloc(bytes + 64 + sizeof(void*));
  if (!base) return nullptr;
  void* aligned = reinterpret_cast<void*>((reinterpret_cast<std::uintptr_t>(base) + 64 + sizeof(void*)) & ~(std::uintptr_t(63)));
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

// ============================ Args & Timer ================================
struct Args {
  std::string metric = "l2"; // "l2" or "ip"
  std::size_t n = 100000;
  int d = 128;               // multiple of 32 for turbo32 SIMD
  int B1 = 4;
  int k = 10;
  std::string access = "seq"; // "seq" or "graph"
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
    if (s.rfind("--metric=",0)==0) a.metric=eat("--metric=");
    else if (s.rfind("--n=",0)==0) a.n=std::stoull(eat("--n="));
    else if (s.rfind("--d=",0)==0) a.d=std::stoi(eat("--d="));
    else if (s.rfind("--B1=",0)==0) a.B1=std::stoi(eat("--B1="));
    else if (s.rfind("--k=",0)==0) a.k=std::stoi(eat("--k="));
    else if (s.rfind("--access=",0)==0) a.access=eat("--access=");
    else if (s.rfind("--queries=",0)==0) a.queries=std::stoi(eat("--queries="));
    else if (s.rfind("--seed=",0)==0) a.seed=std::stoi(eat("--seed="));
  }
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

enum class Metric { L2, IP };
static Metric parse_metric(const std::string& m){ return (m=="ip")?Metric::IP:Metric::L2; }

// ============================ Data gen ===================================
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

// ============================ LVQ build (B1 only) ========================
struct GlobalMean { std::vector<float> mu; };
static GlobalMean fit_global_mean(const std::vector<float>& X, std::size_t n, int d){
  GlobalMean gm; gm.mu.assign(d,0.f);
  for (std::size_t i=0;i<n;i++){
    const float* x=&X[i*d];
    for (int j=0;j<d;j++) gm.mu[j]+=x[j];
  }
  for (int j=0;j<d;j++) gm.mu[j]/=float(n);
  return gm;
}

// TODO: Multi-Means LVQ (not implemented)
struct MultiMeansLVQ {};

// Plain (two 4-bit/byte): storage with 64B stride.
struct EncPlain {
  AlignedBuffer<std::uint8_t> storage;
  std::size_t stride_bytes = 0; // >= d/2, aligned to 64B
  std::vector<float> l, delta;
};

// Turbo32 (32D/16B block): storage with 64B stride (same bytes_per_vec as plain).
struct EncTurbo32 {
  AlignedBuffer<std::uint8_t> storage;
  std::size_t stride_bytes = 0; // >= d/2, aligned to 64B
  std::vector<float> l, delta;
};

static inline void encode_vector_B1_4bit_plain(const float* x_c, int d, float& l, float& delta, std::uint8_t* out_bytes){
  float lo=x_c[0], hi=x_c[0];
  for (int j=1;j<d;j++){ lo=std::min(lo,x_c[j]); hi=std::max(hi,x_c[j]); }
  l=lo; float span=std::max(hi-lo,1e-12f); delta=span/15.f;
  for (int j=0;j<d;j+=2){
    int c0 = (int)lrintf((x_c[j]  -l)/delta); c0=std::min(15,std::max(0,c0));
    int c1 = (int)lrintf((x_c[j+1]-l)/delta); c1=std::min(15,std::max(0,c1));
    out_bytes[j>>1] = std::uint8_t((c0&0x0F) | ((c1&0x0F)<<4));
  }
}

static inline void pack32_to_16bytes_turbo(const std::uint8_t* c4_32, std::uint8_t* out16){
  for (int i=0;i<16;i++){
    std::uint8_t lo = c4_32[i]    & 0x0F;
    std::uint8_t hi = c4_32[i+16] & 0x0F;
    out16[i] = std::uint8_t(lo | (hi<<4));
  }
}

static inline void encode_vector_B1_4bit_turbo32(const float* x_c, int d, float& l, float& delta, std::uint8_t* out_bytes){
  float lo=x_c[0], hi=x_c[0];
  for (int j=1;j<d;j++){ lo=std::min(lo,x_c[j]); hi=std::max(hi,x_c[j]); }
  l=lo; float span=std::max(hi-lo,1e-12f); delta=span/15.f;

  static thread_local std::vector<std::uint8_t> tmp;
  tmp.resize(d);
  for (int j=0;j<d;j++){
    int c = (int)lrintf((x_c[j]-l)/delta); c=std::min(15,std::max(0,c));
    tmp[j]=std::uint8_t(c);
  }
  for (int off=0; off<d; off+=32){
    pack32_to_16bytes_turbo(&tmp[off], &out_bytes[(off>>1)]);
  }
}

struct LVQIndex {
  std::size_t n=0; int d=0; int B1=4; Metric metric=Metric::L2;
  GlobalMean gm;
  // MultiMeansLVQ mm; // TODO
  EncPlain   plain;
  EncTurbo32 turbo;
  // Stage-2 residuals TODO

  // helpers to get row pointers with stride
  const std::uint8_t* plain_row(std::size_t i) const { return plain.storage.data() + i*plain.stride_bytes; }
  const std::uint8_t* turbo_row(std::size_t i) const { return turbo.storage.data() + i*turbo.stride_bytes; }
};

static LVQIndex build_lvq(const std::vector<float>& X, std::size_t n, int d, int B1, Metric metric){
  (void)B1; // fixed 4-bit demo
  LVQIndex idx; idx.n=n; idx.d=d; idx.metric=metric;
  idx.gm = fit_global_mean(X,n,d);

  const std::size_t bytes_per_vec = std::size_t(d/2);
  const std::size_t stride = (bytes_per_vec + 63u) & ~std::size_t(63u); // 64B multiple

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

    encode_vector_B1_4bit_plain   (xc.data(), d, idx.plain.l[i], idx.plain.delta[i],
                                    const_cast<std::uint8_t*>(idx.plain_row(i)));
    encode_vector_B1_4bit_turbo32 (xc.data(), d, idx.turbo.l[i], idx.turbo.delta[i],
                                    const_cast<std::uint8_t*>(idx.turbo_row(i)));
  }
  return idx;
}

// ============================ Scalar baselines ===========================
static inline float dist_scalar_plain(const LVQIndex& idx, const float* q_c, std::size_t vid){
  const float l=idx.plain.l[vid], delta=idx.plain.delta[vid];
  const std::uint8_t* pk = idx.plain_row(vid);
  float acc_ip=0.f, acc_l2=0.f;
  for (int j=0;j<idx.d;j+=2){
    std::uint8_t b = pk[j>>1];
    int c0 =  b      & 0x0F;
    int c1 = (b>>4)  & 0x0F;
    float x0 = l + delta*float(c0);
    float x1 = l + delta*float(c1);
    if (idx.metric==Metric::IP){ acc_ip += q_c[j]*x0 + q_c[j+1]*x1; }
    else { float t=q_c[j]-x0; acc_l2+=t*t; t=q_c[j+1]-x1; acc_l2+=t*t; }
  }
  return (idx.metric==Metric::IP)? -acc_ip : acc_l2;
}

static inline float dist_scalar_turbo32(const LVQIndex& idx, const float* q_c, std::size_t vid){
  const float l=idx.turbo.l[vid], delta=idx.turbo.delta[vid];
  const std::uint8_t* blk = idx.turbo_row(vid);
  float acc_ip=0.f, acc_l2=0.f;
  for (int off=0; off<idx.d; off+=32){
    const std::uint8_t* b = blk + (off>>1);
    for (int i=0;i<16;i++){
      int c =  b[i] & 0x0F; float x=l+delta*float(c);
      if (idx.metric==Metric::IP) acc_ip += q_c[off+i]*x; else { float t=q_c[off+i]-x; acc_l2+=t*t; }
    }
    for (int i=0;i<16;i++){
      int c = (b[i]>>4)&0x0F; float x=l+delta*float(c);
      if (idx.metric==Metric::IP) acc_ip += q_c[off+16+i]*x; else { float t=q_c[off+16+i]-x; acc_l2+=t*t; }
    }
  }
  return (idx.metric==Metric::IP)? -acc_ip : acc_l2;
}

// ============================ SIMD kernels ===============================
#if LVQ_USE_AVX2
static inline __m128 fmadd_ps(__m128 a, __m128 b, __m128 c){
#if defined(__FMA__)
  return _mm_fmadd_ps(a,b,c);
#else
  return _mm_add_ps(_mm_mul_ps(a,b),c);
#endif
}
static inline float dist_avx2_plain_16(const float* q_c, const std::uint8_t* pack8,
                                       float l, float delta, Metric metric){
  __m128 vL=_mm_set1_ps(l), vD=_mm_set1_ps(delta);
  __m128i pk = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(pack8));
  __m128i lo = _mm_and_si128(pk, _mm_set1_epi8(0x0F));
  __m128i hi = _mm_and_si128(_mm_srli_epi16(pk,4), _mm_set1_epi8(0x0F));
  __m128i u8 = _mm_unpacklo_epi8(lo,hi);
  __m128i u16_lo=_mm_unpacklo_epi8(u8,_mm_setzero_si128());
  __m128i u16_hi=_mm_unpackhi_epi8(u8,_mm_setzero_si128());
  __m128 cf0=_mm_cvtepi32_ps(_mm_unpacklo_epi16(u16_lo,_mm_setzero_si128()));
  __m128 cf1=_mm_cvtepi32_ps(_mm_unpackhi_epi16(u16_lo,_mm_setzero_si128()));
  __m128 cf2=_mm_cvtepi32_ps(_mm_unpacklo_epi16(u16_hi,_mm_setzero_si128()));
  __m128 cf3=_mm_cvtepi32_ps(_mm_unpackhi_epi16(u16_hi,_mm_setzero_si128()));
  __m128 x0=fmadd_ps(cf0,vD,vL), x1=fmadd_ps(cf1,vD,vL), x2=fmadd_ps(cf2,vD,vL), x3=fmadd_ps(cf3,vD,vL);
  __m128 q0=_mm_loadu_ps(q_c+0), q1=_mm_loadu_ps(q_c+4), q2=_mm_loadu_ps(q_c+8), q3=_mm_loadu_ps(q_c+12);
  __m128 acc=_mm_setzero_ps();
  if (metric==Metric::IP){
    acc=fmadd_ps(q0,x0,acc); acc=fmadd_ps(q1,x1,acc); acc=fmadd_ps(q2,x2,acc); acc=fmadd_ps(q3,x3,acc);
    __m128 t1=_mm_add_ps(acc,_mm_movehl_ps(acc,acc)); __m128 t2=_mm_add_ss(t1,_mm_shuffle_ps(t1,t1,1));
    return -_mm_cvtss_f32(t2);
  } else {
    __m128 d0=_mm_sub_ps(q0,x0); acc=fmadd_ps(d0,d0,acc);
    __m128 d1=_mm_sub_ps(q1,x1); acc=fmadd_ps(d1,d1,acc);
    __m128 d2=_mm_sub_ps(q2,x2); acc=fmadd_ps(d2,d2,acc);
    __m128 d3=_mm_sub_ps(q3,x3); acc=fmadd_ps(d3,d3,acc);
    __m128 t1=_mm_add_ps(acc,_mm_movehl_ps(acc,acc)); __m128 t2=_mm_add_ss(t1,_mm_shuffle_ps(t1,t1,1));
    return _mm_cvtss_f32(t2);
  }
}
static inline float dist_avx2_turbo_32(const float* q_c, const std::uint8_t* blk16,
                                       float l, float delta, Metric metric){
  __m128 vL=_mm_set1_ps(l), vD=_mm_set1_ps(delta), acc=_mm_setzero_ps();
  __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk16));
  // low nibble
  __m128i u8=_mm_and_si128(v,_mm_set1_epi8(0x0F));
  __m128i u16_lo=_mm_unpacklo_epi8(u8,_mm_setzero_si128());
  __m128i u16_hi=_mm_unpackhi_epi8(u8,_mm_setzero_si128());
  __m128 cf0=_mm_cvtepi32_ps(_mm_unpacklo_epi16(u16_lo,_mm_setzero_si128()));
  __m128 cf1=_mm_cvtepi32_ps(_mm_unpackhi_epi16(u16_lo,_mm_setzero_si128()));
  __m128 cf2=_mm_cvtepi32_ps(_mm_unpacklo_epi16(u16_hi,_mm_setzero_si128()));
  __m128 cf3=_mm_cvtepi32_ps(_mm_unpackhi_epi16(u16_hi,_mm_setzero_si128()));
  __m128 x0=fmadd_ps(cf0,vD,vL), x1=fmadd_ps(cf1,vD,vL), x2=fmadd_ps(cf2,vD,vL), x3=fmadd_ps(cf3,vD,vL);
  __m128 q0=_mm_loadu_ps(q_c+0), q1=_mm_loadu_ps(q_c+4), q2=_mm_loadu_ps(q_c+8), q3=_mm_loadu_ps(q_c+12);
  if (metric==Metric::IP){ acc=_mm_add_ps(acc,_mm_mul_ps(q0,x0)); acc=_mm_add_ps(acc,_mm_mul_ps(q1,x1));
                           acc=_mm_add_ps(acc,_mm_mul_ps(q2,x2)); acc=_mm_add_ps(acc,_mm_mul_ps(q3,x3)); }
  else { __m128 d0=_mm_sub_ps(q0,x0); acc=_mm_add_ps(acc,_mm_mul_ps(d0,d0));
         __m128 d1=_mm_sub_ps(q1,x1); acc=_mm_add_ps(acc,_mm_mul_ps(d1,d1));
         __m128 d2=_mm_sub_ps(q2,x2); acc=_mm_add_ps(acc,_mm_mul_ps(d2,d2));
         __m128 d3=_mm_sub_ps(q3,x3); acc=_mm_add_ps(acc,_mm_mul_ps(d3,d3)); }
  // high nibble
  v = _mm_srli_epi16(v,4);
  u8=_mm_and_si128(v,_mm_set1_epi8(0x0F));
  u16_lo=_mm_unpacklo_epi8(u8,_mm_setzero_si128());
  u16_hi=_mm_unpackhi_epi8(u8,_mm_setzero_si128());
  cf0=_mm_cvtepi32_ps(_mm_unpacklo_epi16(u16_lo,_mm_setzero_si128()));
  cf1=_mm_cvtepi32_ps(_mm_unpackhi_epi16(u16_lo,_mm_setzero_si128()));
  cf2=_mm_cvtepi32_ps(_mm_unpacklo_epi16(u16_hi,_mm_setzero_si128()));
  cf3=_mm_cvtepi32_ps(_mm_unpackhi_epi16(u16_hi,_mm_setzero_si128()));
  x0=fmadd_ps(cf0,vD,vL); x1=fmadd_ps(cf1,vD,vL); x2=fmadd_ps(cf2,vD,vL); x3=fmadd_ps(cf3,vD,vL);
  q0=_mm_loadu_ps(q_c+16+0); q1=_mm_loadu_ps(q_c+16+4); q2=_mm_loadu_ps(q_c+16+8); q3=_mm_loadu_ps(q_c+16+12);
  if (metric==Metric::IP){ acc=_mm_add_ps(acc,_mm_mul_ps(q0,x0)); acc=_mm_add_ps(acc,_mm_mul_ps(q1,x1));
                           acc=_mm_add_ps(acc,_mm_mul_ps(q2,x2)); acc=_mm_add_ps(acc,_mm_mul_ps(q3,x3)); }
  else { __m128 d0=_mm_sub_ps(q0,x0); acc=_mm_add_ps(acc,_mm_mul_ps(d0,d0));
         __m128 d1=_mm_sub_ps(q1,x1); acc=_mm_add_ps(acc,_mm_mul_ps(d1,d1));
         __m128 d2=_mm_sub_ps(q2,x2); acc=_mm_add_ps(acc,_mm_mul_ps(d2,d2));
         __m128 d3=_mm_sub_ps(q3,x3); acc=_mm_add_ps(acc,_mm_mul_ps(d3,d3)); }

  __m128 t1=_mm_add_ps(acc,_mm_movehl_ps(acc,acc)); __m128 t2=_mm_add_ss(t1,_mm_shuffle_ps(t1,t1,1));
  float out=_mm_cvtss_f32(t2);
  return (metric==Metric::IP)? -out : out;
}
#endif

#if LVQ_USE_NEON
static inline float hsumq_f32(float32x4_t v){
  float32x2_t s = vadd_f32(vget_low_f32(v), vget_high_f32(v));
  return vget_lane_f32(s,0)+vget_lane_f32(s,1);
}
static inline float dist_neon_plain_16(const float* q_c, const std::uint8_t* pack8,
                                       float l, float delta, Metric metric){
  uint8x8_t pk=vld1_u8(pack8);
  uint8x8_t lo=vand_u8(pk,vdup_n_u8(0x0F));
  uint8x8_t hi=vshr_n_u8(pk,4); hi=vand_u8(hi,vdup_n_u8(0x0F));
  uint8x16_t u8=vcombine_u8(vzip1_u8(lo,hi),vzip2_u8(lo,hi));
  uint16x8_t u16_lo=vmovl_u8(vget_low_u8(u8)), u16_hi=vmovl_u8(vget_high_u8(u8));
  uint32x4_t u32_0=vmovl_u16(vget_low_u16(u16_lo)), u32_1=vmovl_u16(vget_high_u16(u16_lo));
  uint32x4_t u32_2=vmovl_u16(vget_low_u16(u16_hi)), u32_3=vmovl_u16(vget_high_u16(u16_hi));
  float32x4_t cf0=vcvtq_f32_u32(u32_0), cf1=vcvtq_f32_u32(u32_1), cf2=vcvtq_f32_u32(u32_2), cf3=vcvtq_f32_u32(u32_3);
  const float32x4_t vL=vdupq_n_f32(l), vD=vdupq_n_f32(delta);
  float32x4_t x0=vfmaq_f32(vL,cf0,vD), x1=vfmaq_f32(vL,cf1,vD), x2=vfmaq_f32(vL,cf2,vD), x3=vfmaq_f32(vL,cf3,vD);
  float32x4_t q0=vld1q_f32(q_c+0), q1=vld1q_f32(q_c+4), q2=vld1q_f32(q_c+8), q3=vld1q_f32(q_c+12);
  float32x4_t acc=vdupq_n_f32(0.f);
  if (metric==Metric::IP){
    acc=vfmaq_f32(acc,q0,x0); acc=vfmaq_f32(acc,q1,x1); acc=vfmaq_f32(acc,q2,x2); acc=vfmaq_f32(acc,q3,x3);
    return -hsumq_f32(acc);
  }else{
    float32x4_t d0=vsubq_f32(q0,x0); acc=vfmaq_f32(acc,d0,d0);
    float32x4_t d1=vsubq_f32(q1,x1); acc=vfmaq_f32(acc,d1,d1);
    float32x4_t d2=vsubq_f32(q2,x2); acc=vfmaq_f32(acc,d2,d2);
    float32x4_t d3=vsubq_f32(q3,x3); acc=vfmaq_f32(acc,d3,d3);
    return hsumq_f32(acc);
  }
}
static inline float dist_neon_turbo_32(const float* q_c, const std::uint8_t* blk16,
                                       float l, float delta, Metric metric){
  uint8x16_t v=vld1q_u8(blk16);
  uint8x16_t u8=vandq_u8(v,vdupq_n_u8(0x0F));
  uint16x8_t u16_lo=vmovl_u8(vget_low_u8(u8)), u16_hi=vmovl_u8(vget_high_u8(u8));
  uint32x4_t u32_0=vmovl_u16(vget_low_u16(u16_lo)), u32_1=vmovl_u16(vget_high_u16(u16_lo));
  uint32x4_t u32_2=vmovl_u16(vget_low_u16(u16_hi)), u32_3=vmovl_u16(vget_high_u16(u16_hi));
  float32x4_t cf0=vcvtq_f32_u32(u32_0), cf1=vcvtq_f32_u32(u32_1), cf2=vcvtq_f32_u32(u32_2), cf3=vcvtq_f32_u32(u32_3);
  const float32x4_t vL=vdupq_n_f32(l), vD=vdupq_n_f32(delta);
  float32x4_t x0=vfmaq_f32(vL,cf0,vD), x1=vfmaq_f32(vL,cf1,vD), x2=vfmaq_f32(vL,cf2,vD), x3=vfmaq_f32(vL,cf3,vD);
  float32x4_t q0=vld1q_f32(q_c+0), q1=vld1q_f32(q_c+4), q2=vld1q_f32(q_c+8), q3=vld1q_f32(q_c+12);
  float32x4_t acc=vdupq_n_f32(0.f);
  if (metric==Metric::IP){
    acc=vfmaq_f32(acc,q0,x0); acc=vfmaq_f32(acc,q1,x1); acc=vfmaq_f32(acc,q2,x2); acc=vfmaq_f32(acc,q3,x3);
  } else {
    float32x4_t d0=vsubq_f32(q0,x0); acc=vfmaq_f32(acc,d0,d0);
    float32x4_t d1=vsubq_f32(q1,x1); acc=vfmaq_f32(acc,d1,d1);
    float32x4_t d2=vsubq_f32(q2,x2); acc=vfmaq_f32(acc,d2,d2);
    float32x4_t d3=vsubq_f32(q3,x3); acc=vfmaq_f32(acc,d3,d3);
  }
  v=vshrq_n_u8(v,4); u8=vandq_u8(v,vdupq_n_u8(0x0F));
  u16_lo=vmovl_u8(vget_low_u8(u8)); u16_hi=vmovl_u8(vget_high_u8(u8));
  u32_0=vmovl_u16(vget_low_u16(u16_lo)); u32_1=vmovl_u16(vget_high_u16(u16_lo));
  u32_2=vmovl_u16(vget_low_u16(u16_hi)); u32_3=vmovl_u16(vget_high_u16(u16_hi));
  cf0=vcvtq_f32_u32(u32_0); cf1=vcvtq_f32_u32(u32_1); cf2=vcvtq_f32_u32(u32_2); cf3=vcvtq_f32_u32(u32_3);
  x0=vfmaq_f32(vL,cf0,vD); x1=vfmaq_f32(vL,cf1,vD); x2=vfmaq_f32(vL,cf2,vD); x3=vfmaq_f32(vL,cf3,vD);
  q0=vld1q_f32(q_c+16+0); q1=vld1q_f32(q_c+16+4); q2=vld1q_f32(q_c+16+8); q3=vld1q_f32(q_c+16+12);
  if (metric==Metric::IP){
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
#endif

// ============================ TopK ======================================
struct TopK {
  int k;
  std::vector<std::pair<float,std::size_t>> heap; // max-heap by distance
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

// ============================ Search (+prefetch) =========================
// PDIST: prefetch blocks ahead by PDIST*32 dims (turbo) or PDIST*16 dims (plain half-bytes)
static constexpr int PDIST = LVQ_PDIST;

static inline float dist_one_plain_prefetch(const LVQIndex& idx, const float* q_c, std::size_t vid){
#if LVQ_USE_AVX2 || LVQ_USE_NEON
  float acc=0.f; int d=idx.d;
  const std::uint8_t* base = idx.plain_row(vid);
  const float l=idx.plain.l[vid], delta=idx.plain.delta[vid];
  // prefetch l/delta next (sequential)
  PREFETCH_T0(&idx.plain.l[vid+1 < idx.n ? vid+1 : vid]);
  PREFETCH_T0(&idx.plain.delta[vid+1 < idx.n ? vid+1 : vid]);

  // 每 16 维，8 字节
  for (int j=0; j<d; j+=16){
    // 预取将来要用的块
    int jp = j + PDIST*16;
    if (jp < d) PREFETCH_T0(base + (jp/2));
    // 计算本块
  #if defined(LVQ_USE_AVX2)
    acc += dist_avx2_plain_16(q_c + j, base + (j/2), l, delta, idx.metric);
  #elif defined(LVQ_USE_NEON)
    acc += dist_neon_plain_16(q_c + j, base + (j/2), l, delta, idx.metric);
  #else
    // never hit
    std::uint8_t p = *(base + (j/2)); (void)p;
  #endif
  }
  return acc;
#else
  return dist_scalar_plain(idx,q_c,vid);
#endif
}

static inline float dist_one_turbo32_prefetch(const LVQIndex& idx, const float* q_c, std::size_t vid){
#if LVQ_USE_AVX2 || LVQ_USE_NEON
  float acc=0.f; int d=idx.d;
  const std::uint8_t* base = idx.turbo_row(vid);
  const float l=idx.turbo.l[vid], delta=idx.turbo.delta[vid];
  PREFETCH_T0(&idx.turbo.l[vid+1 < idx.n ? vid+1 : vid]);
  PREFETCH_T0(&idx.turbo.delta[vid+1 < idx.n ? vid+1 : vid]);

  // 每 32 维，16 字节块
  for (int j=0; j<d; j+=32){
    int jp = j + PDIST*32;
    if (jp < d) PREFETCH_T0(base + (jp>>1));
  #if defined(LVQ_USE_AVX2)
    acc += dist_avx2_turbo_32(q_c + j, base + (j>>1), l, delta, idx.metric);
  #elif defined(LVQ_USE_NEON)
    acc += dist_neon_turbo_32(q_c + j, base + (j>>1), l, delta, idx.metric);
  #endif
  }
  return acc;
#else
  return dist_scalar_turbo32(idx,q_c,vid);
#endif
}

static std::vector<std::size_t> search_seq(const LVQIndex& idx, const float* q, int k, const std::string& mode){
  std::vector<float> q_c(idx.d);
  for (int j=0;j<idx.d;j++) q_c[j] = q[j] - idx.gm.mu[j];

  TopK tk(k);
  for (std::size_t i=0;i<idx.n;i++){
    // 预取下一条向量的首块（行对齐 + 固定 stride，prefetch 更有效）
    if (i+1 < idx.n) {
      if (mode=="plain") PREFETCH_T0(idx.plain_row(i+1));
      else if (mode=="turbo") PREFETCH_T0(idx.turbo_row(i+1));
    }
    float dist=0.f;
    if      (mode=="scalar") dist = dist_scalar_plain(idx, q_c.data(), i);
    else if (mode=="plain")  dist = dist_one_plain_prefetch(idx, q_c.data(), i);
    else                     dist = dist_one_turbo32_prefetch(idx, q_c.data(), i);
    tk.push(dist, i);
  }
  return tk.result_ids();
}

static std::vector<std::size_t> search_graph_ids(const LVQIndex& idx, const float* q, int k,
                                                 const std::vector<std::size_t>& id_list,
                                                 const std::string& mode){
  std::vector<float> q_c(idx.d);
  for (int j=0;j<idx.d;j++) q_c[j] = q[j] - idx.gm.mu[j];
  TopK tk(k);

  // 对于随机访问，我们仍然在块循环内做 PDIST 预取；同时，
  // 可以对 id_list[i+1] 的首块做 best-effort 预取（可能命中，也可能错位）。
  for (std::size_t t=0; t<id_list.size(); t++){
    std::size_t id = id_list[t];
    if (t+1 < id_list.size()) {
      if (mode=="plain") PREFETCH_T0(idx.plain_row(id_list[t+1]));
      else if (mode=="turbo") PREFETCH_T0(idx.turbo_row(id_list[t+1]));
    }
    float dist=0.f;
    if      (mode=="scalar") dist = dist_scalar_plain(idx, q_c.data(), id);
    else if (mode=="plain")  dist = dist_one_plain_prefetch(idx, q_c.data(), id);
    else                     dist = dist_one_turbo32_prefetch(idx, q_c.data(), id);
    tk.push(dist, id);
  }
  return tk.result_ids();
}

// ============================ Main ======================================
int main(int argc, char** argv){
  std::ios::sync_with_stdio(false);
  std::cin.tie(nullptr);

  Args args = parse_args(argc, argv);
  Metric metric = parse_metric(args.metric);
  std::cout << "Config: n="<<args.n<<" d="<<args.d<<" B1="<<args.B1
            <<" metric="<<args.metric<<" k="<<args.k
            <<" access="<<args.access<<" queries="<<args.queries<<"\n";
  if ((args.d % 32) != 0) {
    std::cerr << "[Warning] d is not multiple of 32; turbo32 SIMD path assumes multiples of 32.\n";
  }

  // Data
  std::vector<float> X, Q;
  make_data(args.n, args.d, X, Q, args.queries, args.seed);

  // Build
  Timer t;
  t.tic();
  LVQIndex idx = build_lvq(X, args.n, args.d, args.B1, metric);
  double build_ms = t.toc_ms();
  std::cout << "Build (encode) time: " << build_ms << " ms\n";

  // Graph id list (random order)
  std::vector<std::size_t> id_list(idx.n);
  std::iota(id_list.begin(), id_list.end(), 0);
  std::mt19937 rng(args.seed+1);
  std::shuffle(id_list.begin(), id_list.end(), rng);

  auto run_mode = [&](const std::string& mode){
    t.tic();
    for (int qi=0; qi<args.queries; ++qi) {
      const float* q = &Q[qi * idx.d];
      if (args.access=="seq") (void)search_seq(idx, q, args.k, mode);
      else                    (void)search_graph_ids(idx, q, args.k, id_list, mode);
    }
    double ms = t.toc_ms();
    std::cout << "Search ("<<mode<<", "<<args.access<<") time: " << ms << " ms\n";
  };

  run_mode("scalar"); // baseline (scalar + plain layout)
  run_mode("plain");  // plain-SIMD (+prefetch)
  run_mode("turbo");  // turbo32-SIMD (+prefetch)

  // Rough memory footprints
  std::size_t mem_plain = idx.plain.storage.bytes + idx.plain.l.size()*sizeof(float) + idx.plain.delta.size()*sizeof(float);
  std::size_t mem_turbo = idx.turbo.storage.bytes + idx.turbo.l.size()*sizeof(float) + idx.turbo.delta.size()*sizeof(float);
  std::cout << "Mem (plain): " << (mem_plain/1e6) << " MB, Mem (turbo): " << (mem_turbo/1e6) << " MB\n";

  std::cout << "\n[TODO hooks]\n"
            << " - Multi-Means LVQ: train M centers, store center_id; precompute (q - mu_m) per query.\n"
            << " - Stage-2 LVQ: residual codes (B2), delta2=delta/(1<<B2); add second FMA term in kernels.\n";
  return 0;
}

