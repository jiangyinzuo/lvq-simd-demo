#pragma once

#include <algorithm>
#include "defines.h"
#include "distance.h"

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

// ============================ 顺序/随机搜索（单向量） ============================
template<DistMetric M, int B1>
static std::vector<std::size_t> search_seq(const LVQIndex& idx, const float* q, int k, const std::string& mode){
  std::vector<float> q_c(idx.d);
  for (int j=0;j<idx.d;j++) q_c[j] = q[j] - idx.gm.mu[j];
  TopK tk(k);
  for (std::size_t i=0;i<idx.n;i++){
    if (i+1 < idx.n) {
      if (mode=="plain") PREFETCH_T0(idx.plain_row(i+1));
      else if (mode=="turbo") PREFETCH_T0(idx.turbo_row(i+1));
    }
    float dist=0.f;
    if      (mode=="scalar") dist = dist_scalar_plain<M,B1>(idx, q_c.data(), i); // baseline 用 plain 解码
    else if (mode=="plain")  dist = dist_one_plain_prefetch<M,B1>(idx, q_c.data(), i);
    else                     dist = dist_one_turbo32_prefetch<M,B1>(idx, q_c.data(), i);
    tk.push(dist, i);
  }
  return tk.result_ids();
}

template<DistMetric M, int B1>
static std::vector<std::size_t> search_graph_ids(const LVQIndex& idx, const float* q, int k,
                                                 const std::vector<std::size_t>& id_list,
                                                 const std::string& mode){
  std::vector<float> q_c(idx.d);
  for (int j=0;j<idx.d;j++) q_c[j] = q[j] - idx.gm.mu[j];
  TopK tk(k);
  for (std::size_t t=0; t<id_list.size(); t++){
    std::size_t id = id_list[t];
    if (t+1 < id_list.size()) {
      if (mode=="plain") PREFETCH_T0(idx.plain_row(id_list[t+1]));
      else if (mode=="turbo") PREFETCH_T0(idx.turbo_row(id_list[t+1]));
    }
    float dist=0.f;
    if      (mode=="scalar") dist = dist_scalar_plain<M,B1>(idx, q_c.data(), id);
    else if (mode=="plain")  dist = dist_one_plain_prefetch<M,B1>(idx, q_c.data(), id);
    else                     dist = dist_one_turbo32_prefetch<M,B1>(idx, q_c.data(), id);
    tk.push(dist, id);
  }
  return tk.result_ids();
}

// ============================ 顺序/随机搜索（micro-batch：一个 q 对多个 x） ============================
// 新增两种模式：
//   - "plainmb"  ：按 16D 步长使用 plain 存储解码 + AVX2 micro-batch（查询寄存器复用）
//   - "turbomb"  ：按 32D 步长使用 turbo32 存储解码 + AVX2 micro-batch
// 说明：仅在 AVX2 下走 micro-batch 快路径；NEON/无SIMD 时退化为单向量路径。

#if LVQ_USE_AVX2
template<DistMetric M, int B1, int MB>
static inline void accumulate_mb_plain(const LVQIndex& idx, const float* q_c,
                                       const std::size_t ids[MB], float acc[MB]){
  const int d=idx.d;
  const std::uint8_t* base[MB];
  float l[MB], dlt[MB];
#pragma unroll
  for (int m=0;m<MB;m++){
    base[m] = idx.plain_row(ids[m]);
    l[m]    = idx.plain.l[ids[m]];
    dlt[m]  = idx.plain.delta[ids[m]];
  }
  // 逐 16D 复用查询寄存器
  for (int j=0;j<d;j+=16){
#pragma unroll
    for (int m=0;m<MB;m++){
      int jp=j+LVQ_PDIST*16; if (jp<d) PREFETCH_T0(base[m] + (B1==4 ? (jp/2) : jp));
    }
    std::uint8_t const* pk[MB];
#pragma unroll
    for (int m=0;m<MB;m++) pk[m] = base[m] + (B1==4 ? (j/2) : j);
    avx2_plain_mb_step16<M,B1,MB>(q_c+j, pk, l, dlt, acc);
  }
}

template<DistMetric M, int B1, int MB>
static inline void accumulate_mb_turbo(const LVQIndex& idx, const float* q_c,
                                       const std::size_t ids[MB], float acc[MB]){
  const int d=idx.d;
  const std::uint8_t* base[MB];
  float l[MB], dlt[MB];
#pragma unroll
  for (int m=0;m<MB;m++){
    base[m] = idx.turbo_row(ids[m]);
    l[m]    = idx.turbo.l[ids[m]];
    dlt[m]  = idx.turbo.delta[ids[m]];
  }
  // 逐 32D 复用查询寄存器
  for (int j=0;j<d;j+=32){
#pragma unroll
    for (int m=0;m<MB;m++){
      int jp=j+LVQ_PDIST*32; if (jp<d) PREFETCH_T0(base[m] + (B1==4 ? (jp>>1) : jp));
    }
    std::uint8_t const* blk[MB];
#pragma unroll
    for (int m=0;m<MB;m++) blk[m] = base[m] + (B1==4 ? (j>>1) : j);
    avx2_turbo_mb_step32<M,B1,MB>(q_c+j, blk, l, dlt, acc);
  }
}
#endif // LVQ_USE_AVX2

template<DistMetric M, int B1, int MB>
static std::vector<std::size_t> search_seq_mb(const LVQIndex& idx, const float* q, int k, const std::string& mode){
  std::vector<float> q_c(idx.d);
  for (int j=0;j<idx.d;j++) q_c[j] = q[j] - idx.gm.mu[j];

  TopK tk(k);
#if LVQ_USE_AVX2
  // 每批 MB 个 id
  std::size_t i=0;
  for (; i+MB<=idx.n; i+=MB){
    std::size_t ids[MB];
#pragma unroll
    for (int m=0;m<MB;m++) ids[m]=i+m;
    float acc[MB]={0};
    if (mode=="plainmb")      accumulate_mb_plain<M,B1,MB>(idx, q_c.data(), ids, acc);
    else /*"turbomb"*/        accumulate_mb_turbo<M,B1,MB>(idx, q_c.data(), ids, acc);
#pragma unroll
    for (int m=0;m<MB;m++) tk.push(acc[m], ids[m]);
  }
  // 尾巴处理
  for (; i<idx.n; ++i){
    float dist = (mode=="plainmb")
               ? dist_one_plain_prefetch<M,B1>(idx, q_c.data(), i)
               : dist_one_turbo32_prefetch<M,B1>(idx, q_c.data(), i);
    tk.push(dist, i);
  }
#else
  // 非 AVX2 平台回退
  for (std::size_t i2=0;i2<idx.n;i2++){
    float dist = (mode=="plainmb")
               ? dist_one_plain_prefetch<M,B1>(idx, q_c.data(), i2)
               : dist_one_turbo32_prefetch<M,B1>(idx, q_c.data(), i2);
    tk.push(dist, i2);
  }
#endif
  return tk.result_ids();
}

template<DistMetric M, int B1, int MB>
static std::vector<std::size_t> search_graph_ids_mb(const LVQIndex& idx, const float* q, int k,
                                                    const std::vector<std::size_t>& id_list,
                                                    const std::string& mode){
  std::vector<float> q_c(idx.d);
  for (int j=0;j<idx.d;j++) q_c[j] = q[j] - idx.gm.mu[j];
  TopK tk(k);
#if LVQ_USE_AVX2
  std::size_t t=0, N=id_list.size();
  for (; t+MB<=N; t+=MB){
    std::size_t ids[MB];
#pragma unroll
    for (int m=0;m<MB;m++){
      ids[m]=id_list[t+m];
      // 预取下一批头部
      if (t+MB<N){
        if (mode=="plainmb") PREFETCH_T0(idx.plain_row(id_list[t+MB]));
        else                 PREFETCH_T0(idx.turbo_row(id_list[t+MB]));
      }
    }
    float acc[MB]={0};
    if (mode=="plainmb")      accumulate_mb_plain<M,B1,MB>(idx, q_c.data(), ids, acc);
    else /*"turbomb"*/        accumulate_mb_turbo<M,B1,MB>(idx, q_c.data(), ids, acc);
#pragma unroll
    for (int m=0;m<MB;m++) tk.push(acc[m], ids[m]);
  }
  for (; t<N; ++t){
    std::size_t id = id_list[t];
    float dist = (mode=="plainmb")
               ? dist_one_plain_prefetch<M,B1>(idx, q_c.data(), id)
               : dist_one_turbo32_prefetch<M,B1>(idx, q_c.data(), id);
    tk.push(dist, id);
  }
#else
  for (std::size_t id: id_list){
    float dist = (mode=="plainmb")
               ? dist_one_plain_prefetch<M,B1>(idx, q_c.data(), id)
               : dist_one_turbo32_prefetch<M,B1>(idx, q_c.data(), id);
    tk.push(dist, id);
  }
#endif
  return tk.result_ids();
}

