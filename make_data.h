#pragma once
#include <random>
// ============================ 数据生成（两簇 + 微噪查询） ============================
void make_data(std::size_t n, int d, std::vector<float>& X, std::vector<float>& Q, int nq, int seed){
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
