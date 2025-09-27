#pragma once
#include <cstring>
#include <vector>
#include <cstdint>
#include <cmath>
#include "aligned_malloc.h"

enum class DistMetric { L2, IP };
// ============================ 索引/存储（B1 与度量独立于结构体，走模板化函数） ============================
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
