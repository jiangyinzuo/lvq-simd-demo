// lvq_b1_templated.cpp
// LVQ build + search（scalar / plain-SIMD / turbo32-SIMD）
// - 模板化距离 DistMetric（L2/IP）与码长 B1（4/8），编译期静态分派，零运行时分支
// - Turbo32：B1=4 -> 32D/16B（low/high nibble）；B1=8 -> 32D/32B（逐字节）
// - 64B 对齐 stride + prefetch（可开关）；AVX2 宽度切换（__m128 / __m256）；NEON 支持
//
// 编译：
//   x86 128-bit：g++ -O3 -mavx2 -mfma -std=c++17 lvq_b1_templated.cpp -o lvq_demo
//   x86 256-bit：g++ -O3 -mavx2 -mfma -std=c++17 -DLVQ_AVX2_WIDE=1 lvq_b1_templated.cpp -o lvq_demo
//   ARM NEON ： g++ -O3 -march=armv8-a+simd -std=c++17 lvq_b1_templated.cpp -o lvq_demo
//
// 运行示例：
//   ./lvq_demo --metric=l2 --B1=4 --n=200000 --d=128 --k=10 --access=seq --queries=200
//   ./lvq_demo --metric=ip --B1=8 --n=200000 --d=128 --k=10 --access=graph --queries=200

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include "defines.h"
#include "make_data.h"
#include "lvq_index.h"
#include "lvq_build.h"
#include "lvq_search.h"

// ============================ 参数 & 计时 ============================

struct Args {
  DistMetric metric = DistMetric::L2; // enum class
  std::size_t n = 100000;
  int d = 128;      // Turbo32 要求 32 的倍数
  int B1 = 4;       // 4 或 8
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
    else if (s.rfind("--k=",0)==0) a.k=std::stoi(eat("--k="));
    else if (s.rfind("--access=",0)==0) a.access=eat("--access=");
    else if (s.rfind("--queries=",0)==0) a.queries=std::stoi(eat("--queries="));
    else if (s.rfind("--seed=",0)==0) a.seed=std::stoi(eat("--seed="));
  }
  if (a.B1!=4 && a.B1!=8){
    std::cerr<<"[Warn] B1 must be 4 or 8; fallback to 4.\n";
    a.B1=4;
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

// ============================ Main：运行时参数 -> 模板实例 ============================
int main(int argc, char** argv){
  std::ios::sync_with_stdio(false);
  std::cin.tie(nullptr);

  Args args = parse_args(argc, argv);
  std::cout << "Config: n="<<args.n<<" d="<<args.d<<" B1="<<args.B1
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

  auto run_all = [&](auto metric_tag, auto b1_tag){
    constexpr DistMetric M = decltype(metric_tag)::value;
    constexpr int B1 = decltype(b1_tag)::value;

    // 构建（encode）
    t.tic();
    LVQIndex idx = build_lvq<B1>(X, args.n, args.d, M);
    std::cout << "Build (encode) time: " << t.toc_ms() << " ms\n";

    auto run_mode = [&](const std::string& mode){
      t.tic();
      for (int qi=0; qi<args.queries; ++qi) {
        const float* q = &Q[qi * idx.d];
        if (args.access=="seq") {
          (void)search_seq<M,B1>(idx, q, args.k, mode);
        } else {
          (void)search_graph_ids<M,B1>(idx, q, args.k, id_list, mode);
        }
      }
      std::cout << "Search ("<<mode<<", "<<args.access<<") time: " << t.toc_ms() << " ms\n";
    };

    run_mode("scalar");
    run_mode("plain");
    run_mode("turbo");

    std::size_t mem_plain = idx.plain.storage.bytes + idx.plain.l.size()*sizeof(float) + idx.plain.delta.size()*sizeof(float);
    std::size_t mem_turbo = idx.turbo.storage.bytes + idx.turbo.l.size()*sizeof(float) + idx.turbo.delta.size()*sizeof(float);
    std::cout << "Mem (plain): " << (mem_plain/1e6) << " MB, Mem (turbo): " << (mem_turbo/1e6) << " MB\n";

    std::cout << "\n[TODO hooks]\n"
              << " - Multi-Means LVQ: 训练多个中心，保存 center_id；查询时预计算 (q - mu_m)。\n"
              << " - Stage-2 LVQ: 残差码 (B2)，delta2=delta/(1<<B2)；在 SIMD 核中增加第2项累加。\n";
  };

  // 运行时到编译期实例的派发（仅两层 if，不产生热路径分支）
  if (args.metric==DistMetric::IP) {
    if (args.B1==8) run_all(std::integral_constant<DistMetric,DistMetric::IP>{},
                            std::integral_constant<int,8>{});
    else            run_all(std::integral_constant<DistMetric,DistMetric::IP>{},
                            std::integral_constant<int,4>{});
  } else {
    if (args.B1==8) run_all(std::integral_constant<DistMetric,DistMetric::L2>{},
                            std::integral_constant<int,8>{});
    else            run_all(std::integral_constant<DistMetric,DistMetric::L2>{},
                            std::integral_constant<int,4>{});
  }

  return 0;
}

