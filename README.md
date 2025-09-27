Locally-Adaptive Quantization for Streaming Vector Search

```bash
# Linux/x86-64 + AVX2
# -funroll-loops可以有性能提升
g++ -O3 -mavx2 -mfma -funroll-loops -std=c++17 -DLVQ_PREFETCH=0 lvq_simd_demo.cpp -o lvq_demo
g++ -O3 -mavx2 -mfma -funroll-loops -std=c++17 -DLVQ_PDIST=3 -DLVQ_AVX2_WIDE=1 lvq_simd_demo.cpp -o lvq_demo

# Linux/ARMv8 + NEON
g++ -O3 -march=armv8-a+simd -std=c++17 lvq_simd_demo.cpp -o lvq_demo

# 运行参数： --metric=[l2|ip] --n=100000 --d=128 --B1=4 --k=10 --access=[seq|graph] --queries=200
./lvq_demo --metric=l2 --n=200000 --d=128 --B1=4 --K=2 --k=10 --access=graph --queries=200
```
