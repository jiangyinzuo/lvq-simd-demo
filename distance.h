#pragma once
#include "lvq_index.h"
#include "defines.h"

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
// ---------- FMA/hsum helpers ----------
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
  return _mm256_add_ps(_mm256_mul_ps(a,b),_mm256_add_ps(c,_mm256_setzero_ps())); // 保守写法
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

// ---------- 16D 砖（B1=4/8），一次处理单个数据向量，内部会加载 q ----------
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
    __m128i u8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pack)); // 16B（逐字节）
    __m128i u16_lo=_mm_unpacklo_epi8(u8,_mm_setzero_si128());
    __m128i u16_hi=_mm_unpackhi_epi8(u8,_mm_setzero_si128());
    cf0=_mm_cvtepi32_ps(_mm_unpacklo_epi16(u16_lo,_mm_setzero_si128()));
    cf1=_mm_cvtepi32_ps(_mm_unpackhi_epi16(u16_lo,_mm_setzero_si128()));
    cf2=_mm_cvtepi32_ps(_mm_unpacklo_epi16(u16_hi,_mm_setzero_si128()));
    cf3=_mm_cvtepi32_ps(_mm_unpackhi_epi16(u16_hi,_mm_setzero_si128()));
  }
  __m128 x0=fmadd_ps(cf0,_mm_set1_ps(dlt),_mm_set1_ps(l));
  __m128 x1=fmadd_ps(cf1,_mm_set1_ps(dlt),_mm_set1_ps(l));
  __m128 x2=fmadd_ps(cf2,_mm_set1_ps(dlt),_mm_set1_ps(l));
  __m128 x3=fmadd_ps(cf3,_mm_set1_ps(dlt),_mm_set1_ps(l));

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

// ---------- Turbo32：一次 32D（复用两次 16D 砖） ----------
template<DistMetric M, int B1>
static inline float avx2_turbo32(const float* q_c, const std::uint8_t* blk, float l, float dlt){
  static_assert(B1==4 || B1==8, "B1 must be 4 or 8");
  if constexpr (B1==4){
    float part0 = avx2_plain_16<M,4>(q_c+0 , blk      , l, dlt);
    // 高 nibble：右移半字节
    __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk));
    __m128i hi = _mm_srli_epi16(v,4);
    alignas(16) std::uint8_t tmp[16];
    _mm_storeu_si128(reinterpret_cast<__m128i*>(tmp), hi);
    float part1 = avx2_plain_16<M,4>(q_c+16, tmp      , l, dlt);
    return part0 + part1;
  } else { // B1==8：32B 连续 -> 两次 16B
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

// ---------- NEON 16D 砖（B1=4/8） ----------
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
    uint32x4_t u32_2=vmovl_u16(vget_low_u16(u16_hi)), u32x4_t u32_3=vmovl_u16(vget_high_u16(u16_hi));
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

// ============================ 单向量距离（带预取，模板化 M,B1） ============================
template<DistMetric M, int B1>
static inline float dist_one_plain_prefetch(const LVQIndex& idx, const float* q_c, std::size_t vid){
  const int d=idx.d;
  const std::uint8_t* base = idx.plain_row(vid);
  const float l=idx.plain.l[vid], delta=idx.plain.delta[vid];
  PREFETCH_T0(&idx.plain.l[vid+1 < idx.n ? vid+1 : vid]);
  PREFETCH_T0(&idx.plain.delta[vid+1 < idx.n ? vid+1 : vid]);
#if LVQ_USE_AVX2 || LVQ_USE_NEON
  float acc=0.f;
  for (int j=0;j<d;j+=16){
    if constexpr (B1==4){
      int jp=j+LVQ_PDIST*16; if (jp<d) PREFETCH_T0(base + (jp/2));
    #if LVQ_USE_AVX2
      acc += avx2_plain_16<M,4>(q_c+j, base+(j/2), l, delta);
    #elif LVQ_USE_NEON
      acc += neon_plain_16<M,4>(q_c+j, base+(j/2), l, delta);
    #endif
    } else { // B1==8
      int jp=j+LVQ_PDIST*16; if (jp<d) PREFETCH_T0(base + jp);
    #if LVQ_USE_AVX2
      acc += avx2_plain_16<M,8>(q_c+j, base+j, l, delta);
    #elif LVQ_USE_NEON
      acc += neon_plain_16<M,8>(q_c+j, base+j, l, delta);
    #endif
    }
  }
  return acc;
#else
  return dist_scalar_plain<M,B1>(idx,q_c,vid);
#endif
}

template<DistMetric M, int B1>
static inline float dist_one_turbo32_prefetch(const LVQIndex& idx, const float* q_c, std::size_t vid){
  const int d=idx.d;
  const std::uint8_t* base = idx.turbo_row(vid);
  const float l=idx.turbo.l[vid], delta=idx.turbo.delta[vid];
  PREFETCH_T0(&idx.turbo.l[vid+1 < idx.n ? vid+1 : vid]);
  PREFETCH_T0(&idx.turbo.delta[vid+1 < idx.n ? vid+1 : vid]);
#if LVQ_USE_AVX2 || LVQ_USE_NEON
  float acc=0.f;
  for (int j=0;j<d;j+=32){
    if constexpr (B1==4){
      int jp=j+LVQ_PDIST*32; if (jp<d) PREFETCH_T0(base + (jp>>1));
    #if LVQ_USE_AVX2
      acc += avx2_turbo32<M,4>(q_c+j, base+(j>>1), l, delta);
    #elif LVQ_USE_NEON
      acc += neon_turbo32<M,4>(q_c+j, base+(j>>1), l, delta);
    #endif
    } else { // B1==8
      int jp=j+LVQ_PDIST*32; if (jp<d) PREFETCH_T0(base + jp);
    #if LVQ_USE_AVX2
      acc += avx2_turbo32<M,8>(q_c+j, base+j, l, delta);
    #elif LVQ_USE_NEON
      acc += neon_turbo32<M,8>(q_c+j, base+j, l, delta);
    #endif
    }
  }
  return acc;
#else
  return dist_scalar_turbo32<M,B1>(idx,q_c,vid);
#endif
}

// ============================ AVX2 micro-batch：一个 q 对多个 x（寄存器复用） ============================
// 说明：下面两个函数是“每 16D/32D”累加一次的微批（micro-batch）核，支持编译期 MB 大小。
// 仅在 AVX2 下实现（NEON 下默认回退到单向量路径）。
#if LVQ_USE_AVX2
template<DistMetric M, int B1, int MB>
static inline void avx2_plain_mb_step16(const float* q_c,
                                        const std::uint8_t* const pk[MB],
                                        const float l[MB], const float dlt[MB],
                                        float acc[MB]){
  static_assert(MB>=2 && MB<=8, "MB in [2,8]");
  // 预载 16D 的查询寄存器
  __m128 q0=_mm_loadu_ps(q_c+0), q1=_mm_loadu_ps(q_c+4),
         q2=_mm_loadu_ps(q_c+8), q3=_mm_loadu_ps(q_c+12);

  // 对 MB 个向量逐一解码 + 与同一查询块做 IP/L2
#pragma unroll
  for (int m=0;m<MB;m++){
    // 解码该数据向量的 16D
    __m128 vL=_mm_set1_ps(l[m]), vD=_mm_set1_ps(dlt[m]);
    __m128 cf0,cf1,cf2,cf3;
    if constexpr (B1==4){
      __m128i pk8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(pk[m]));
      __m128i lo  = _mm_and_si128(pk8, _mm_set1_epi8(0x0F));
      __m128i hi  = _mm_and_si128(_mm_srli_epi16(pk8,4), _mm_set1_epi8(0x0F));
      __m128i u8  = _mm_unpacklo_epi8(lo,hi);
      __m128i u16_lo=_mm_unpacklo_epi8(u8,_mm_setzero_si128());
      __m128i u16_hi=_mm_unpackhi_epi8(u8,_mm_setzero_si128());
      cf0=_mm_cvtepi32_ps(_mm_unpacklo_epi16(u16_lo,_mm_setzero_si128()));
      cf1=_mm_cvtepi32_ps(_mm_unpackhi_epi16(u16_lo,_mm_setzero_si128()));
      cf2=_mm_cvtepi32_ps(_mm_unpacklo_epi16(u16_hi,_mm_setzero_si128()));
      cf3=_mm_cvtepi32_ps(_mm_unpackhi_epi16(u16_hi,_mm_setzero_si128()));
    } else {
      __m128i u8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pk[m]));
      __m128i u16_lo=_mm_unpacklo_epi8(u8,_mm_setzero_si128());
      __m128i u16_hi=_mm_unpackhi_epi8(u8,_mm_setzero_si128());
      cf0=_mm_cvtepi32_ps(_mm_unpacklo_epi16(u16_lo,_mm_setzero_si128()));
      cf1=_mm_cvtepi32_ps(_mm_unpackhi_epi16(u16_lo,_mm_setzero_si128()));
      cf2=_mm_cvtepi32_ps(_mm_unpacklo_epi16(u16_hi,_mm_setzero_si128()));
      cf3=_mm_cvtepi32_ps(_mm_unpackhi_epi16(u16_hi,_mm_setzero_si128()));
    }
    __m128 x0=fmadd_ps(cf0,vD,vL), x1=fmadd_ps(cf1,vD,vL), x2=fmadd_ps(cf2,vD,vL), x3=fmadd_ps(cf3,vD,vL);
    if constexpr (M==DistMetric::IP){
      __m128 accm = _mm_setzero_ps();
      accm=fmadd_ps(q0,x0,accm); accm=fmadd_ps(q1,x1,accm); accm=fmadd_ps(q2,x2,accm); accm=fmadd_ps(q3,x3,accm);
      __m128 t1=_mm_add_ps(accm,_mm_movehl_ps(accm,accm)), t2=_mm_add_ss(t1,_mm_shuffle_ps(t1,t1,1));
      acc[m] -= _mm_cvtss_f32(t2);
    }else{
      __m128 a=_mm_setzero_ps();
      __m128 d0=_mm_sub_ps(q0,x0); a=fmadd_ps(d0,d0,a);
      __m128 d1=_mm_sub_ps(q1,x1); a=fmadd_ps(d1,d1,a);
      __m128 d2=_mm_sub_ps(q2,x2); a=fmadd_ps(d2,d2,a);
      __m128 d3=_mm_sub_ps(q3,x3); a=fmadd_ps(d3,d3,a);
      __m128 t1=_mm_add_ps(a,_mm_movehl_ps(a,a)), t2=_mm_add_ss(t1,_mm_shuffle_ps(t1,t1,1));
      acc[m] += _mm_cvtss_f32(t2);
    }
  }
}

// Turbo32：每步 32D，内部两次 16D 的 plain_mb_step16
template<DistMetric M, int B1, int MB>
static inline void avx2_turbo_mb_step32(const float* q_c,
                                        const std::uint8_t* const blk[MB],
                                        const float l[MB], const float dlt[MB],
                                        float acc[MB]){
  static_assert(MB>=2 && MB<=8, "MB in [2,8]");
  // 低 16D
  {
    const std::uint8_t* pk16[MB];
#pragma unroll
    for (int m=0;m<MB;m++) pk16[m] = blk[m];
    avx2_plain_mb_step16<M,(B1==4?4:8),MB>(q_c+0, pk16, l, dlt, acc);
  }
  // 高 16D
  {
    const std::uint8_t* pk16[MB];
#pragma unroll
    for (int m=0;m<MB;m++){
      if constexpr (B1==4){
        // 高 nibble 右移
        // 这里为避免额外拷贝，我们直接在 16B 上做逻辑右移，并用一个对齐的临时缓冲。
        __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk[m]));
        v = _mm_srli_epi16(v,4);
        alignas(16) static thread_local std::uint8_t tmp[8][16];
        _mm_storeu_si128(reinterpret_cast<__m128i*>(tmp[m]), v);
        pk16[m] = tmp[m];
      }else{
        pk16[m] = blk[m] + 16;
      }
    }
    avx2_plain_mb_step16<M,(B1==4?4:8),MB>(q_c+16, pk16, l, dlt, acc);
  }
}
#endif // LVQ_USE_AVX2

