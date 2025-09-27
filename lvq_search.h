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


// ============================ 顺序/随机搜索（模板化 M,B1） ============================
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
