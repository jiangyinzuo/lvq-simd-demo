#pragma once
#include "lvq_index.h"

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
