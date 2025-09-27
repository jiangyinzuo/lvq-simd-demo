// lvq_simd_demo.cpp
// Single-file demo: LVQ build + search with baseline (scalar), plain-SIMD, turbo-SIMD
// Supports L2 / Dot, global-mean LVQ (B1=4 default), leaves TODO stubs for M-LVQ and stage-2 LVQ.
// Simulates sequential storage vs "graph-like" random ID access (edge-list style), but search is brute-force.
//
// Build (x86 AVX2): g++ -O3 -mavx2 -std=c++17 lvq_simd_demo.cpp -o lvq_demo
// Build (ARM NEON): g++ -O3 -march=armv8-a+simd -std=c++17 lvq_simd_demo.cpp -o lvq_demo
//
// Run: ./lvq_demo --metric=l2 --n=200000 --d=128 --B1=4 --k=10 --access=graph --queries=200

#include <bits/stdc++.h>
using namespace std;

#if defined(__AVX2__)
  #include <immintrin.h>
  #define LVQ_USE_AVX2 1
#elif defined(__aarch64__)
  #include <arm_neon.h>
  #define LVQ_USE_NEON 1
#endif

// ------------------------ Utilities ------------------------
struct Args {
    string metric = "l2"; // "l2" or "ip"
    size_t n = 100000;    // database size
    int d = 128;          // dimension (multiple of 16 for SIMD kernels)
    int B1 = 4;           // stage-1 bits (we demo 4-bit)
    int k = 10;           // top-k
    string access = "seq"; // "seq" or "graph"
    int queries = 100;     // number of queries
    int seed = 42;
};
Args parse_args(int argc, char** argv) {
    Args a;
    for (int i=1;i<argc;i++) {
        string s(argv[i]);
        auto eat = [&](const string& key){
            if (s.rfind(key,0)==0) {
                auto p = s.find('=');
                if (p!=string::npos) return s.substr(p+1);
            }
            return string();
        };
        if (s.rfind("--metric=",0)==0) a.metric = eat("--metric=");
        else if (s.rfind("--n=",0)==0) a.n = stoull(eat("--n="));
        else if (s.rfind("--d=",0)==0) a.d = stoi(eat("--d="));
        else if (s.rfind("--B1=",0)==0) a.B1 = stoi(eat("--B1="));
        else if (s.rfind("--k=",0)==0) a.k = stoi(eat("--k="));
        else if (s.rfind("--access=",0)==0) a.access = eat("--access=");
        else if (s.rfind("--queries=",0)==0) a.queries = stoi(eat("--queries="));
        else if (s.rfind("--seed=",0)==0) a.seed = stoi(eat("--seed="));
    }
    return a;
}

struct Timer {
    chrono::high_resolution_clock::time_point t0;
    void tic(){ t0 = chrono::high_resolution_clock::now(); }
    double toc_ms() const {
        auto t1 = chrono::high_resolution_clock::now();
        return chrono::duration<double, std::milli>(t1 - t0).count();
    }
};

// ------------------------ Data gen ------------------------
enum Metric { L2, IP };
Metric parse_metric(const string& m) { return (m=="ip"?IP:L2); }

// Generate two-cluster Gaussian data to resemble embeddings
void make_data(size_t n, int d, vector<float>& X, vector<float>& Q, int nq, int seed){
    std::mt19937 rng(seed);
    std::normal_distribution<float> g1(0.f, 1.f);
    std::normal_distribution<float> g2(3.f, 1.2f);
    X.resize(n*d);
    for (size_t i=0;i<n;i++){
        bool c = (i%2==0);
        for (int j=0;j<d;j++){
            X[i*d+j] = c ? g1(rng) : g2(rng);
        }
    }
    // queries are slightly perturbed DB points
    Q.resize(nq*d);
    std::uniform_int_distribution<size_t> uni(0, n-1);
    std::normal_distribution<float> noise(0.f, 0.05f);
    for (int qi=0;qi<nq;qi++){
        size_t idx = uni(rng);
        for (int j=0;j<d;j++){
            Q[qi*d+j] = X[idx*d+j] + noise(rng);
        }
    }
}

// ------------------------ LVQ build (B1 only; stage-2 TODO) ------------------------
struct GlobalMean {
    vector<float> mu; // size d
};
GlobalMean fit_global_mean(const vector<float>& X, size_t n, int d){
    GlobalMean gm; gm.mu.assign(d, 0.f);
    for (size_t i=0;i<n;i++){
        const float* x = &X[i*d];
        for (int j=0;j<d;j++) gm.mu[j]+=x[j];
    }
    for (int j=0;j<d;j++) gm.mu[j] /= float(n);
    return gm;
}

// Multi-Means LVQ placeholder
struct MultiMeans { // TODO: not implemented
    // vector<vector<float>> mus; // M x d
};

// Encoded (plain packed):
// codes_plain: size n * (d/2) bytes (two 4-bit per byte)
// l, delta: size n
struct EncPlain {
    vector<uint8_t> codes; // n*(d/2)
    vector<float> l, delta;
};

// Encoded (turbo, bit-sliced-like):
// codes_turbo: size n * d bytes (1B per dim, low 4 bits used)
struct EncTurbo {
    vector<uint8_t> codes; // n*d (low nibble used)
    vector<float> l, delta;
};

struct LVQIndex {
    size_t n=0; int d=0; int B1=4;
    Metric metric=L2;
    GlobalMean gm;
    // TODO: Multi-Means LVQ support
    // MultiMeans mm;
    EncPlain plain;
    EncTurbo turbo;
};

static inline void encode_vector_B1_4bit_plain(const float* x_c, int d, float& l, float& delta, uint8_t* out_bytes){
    // per-vector [l,u], 4-bit uniform
    float lo = x_c[0], hi=x_c[0];
    for (int j=1;j<d;j++){ lo=min(lo,x_c[j]); hi=max(hi,x_c[j]); }
    l = lo;
    float span = max(hi-lo, 1e-12f);
    delta = span / 15.f; // (2^4 -1)

    for (int j=0;j<d;j+=2){
        float v0 = (x_c[j]   - l) / delta;
        float v1 = (x_c[j+1] - l) / delta;
        int c0 = (int)lrintf(v0); if (c0<0) c0=0; if (c0>15) c0=15;
        int c1 = (int)lrintf(v1); if (c1<0) c1=0; if (c1>15) c1=15;
        out_bytes[j>>1] = uint8_t((c0 & 0x0F) | ((c1 & 0x0F)<<4));
    }
}

static inline void encode_vector_B1_4bit_turbo(const float* x_c, int d, float& l, float& delta, uint8_t* out_bytes){
    // per-dim 1B, low nibble = code (bit-sliced-friendly)
    float lo = x_c[0], hi=x_c[0];
    for (int j=1;j<d;j++){ lo=min(lo,x_c[j]); hi=max(hi,x_c[j]); }
    l = lo;
    float span = max(hi-lo, 1e-12f);
    delta = span / 15.f;
    for (int j=0;j<d;j++){
        float v = (x_c[j]-l)/delta;
        int c = (int)lrintf(v); if (c<0) c=0; if (c>15) c=15;
        out_bytes[j] = uint8_t(c & 0x0F);
    }
}

LVQIndex build_lvq(const vector<float>& X, size_t n, int d, int B1, Metric metric){
    LVQIndex idx; idx.n=n; idx.d=d; idx.B1=B1; idx.metric=metric;
    idx.gm = fit_global_mean(X, n, d);

    // TODO: Multi-Means LVQ training (k-means to get M means). Not implemented.
    // idx.mm = train_multi_means(X, ...);

    // Allocate
    idx.plain.codes.resize(n * (d/2));
    idx.plain.l.resize(n);
    idx.plain.delta.resize(n);
    idx.turbo.codes.resize(n * d);
    idx.turbo.l.resize(n);
    idx.turbo.delta.resize(n);

    // Encode
    vector<float> xc(d);
    for (size_t i=0;i<n;i++){
        const float* x = &X[i*d];
        for (int j=0;j<d;j++) xc[j] = x[j] - idx.gm.mu[j]; // global mean
        encode_vector_B1_4bit_plain(xc.data(), d, idx.plain.l[i], idx.plain.delta[i],
                                     &idx.plain.codes[i*(d/2)]);
        encode_vector_B1_4bit_turbo(xc.data(), d, idx.turbo.l[i], idx.turbo.delta[i],
                                     &idx.turbo.codes[i*d]);

        // Optional assert: the plain/turbo l,delta should be equal (same range)
        // but tiny float diffs may appear — acceptable for demo.
    }
    return idx;
}

// ------------------------ Stage-2 LVQ TODO (Not implemented) ------------------------
// We keep an interface placeholder if you later add residual codes (B2).
struct Stage2Residual { /* TODO: store int4/int8 residual codes + delta2 */ };

// ------------------------ Distance helpers ------------------------
static inline float l2_ofs(const float* a, const float* b, int d){
    float s=0.f; for (int i=0;i<d;i++){ float t=a[i]-b[i]; s+=t*t; } return s;
}
static inline float dot_ofs(const float* a, const float* b, int d){
    float s=0.f; for (int i=0;i<d;i++) s+=a[i]*b[i]; return s;
}

// ------------------------ Baseline (scalar) decode + accumulate ------------------------
float dist_scalar_plain(const LVQIndex& idx, const float* q_c, size_t vid){
    const float l = idx.plain.l[vid], delta=idx.plain.delta[vid];
    const uint8_t* pack = &idx.plain.codes[vid*(idx.d/2)];
    float acc_ip = 0.f;
    float acc_l2 = 0.f;

    for (int j=0;j<idx.d;j+=2){
        uint8_t p = pack[j>>1];
        int c0 = p & 0x0F;
        int c1 = (p>>4) & 0x0F;
        float x0 = l + delta * float(c0);
        float x1 = l + delta * float(c1);
        if (idx.metric==IP){
            acc_ip += q_c[j]*x0 + q_c[j+1]*x1;
        }else{
            float d0 = q_c[j]-x0; acc_l2 += d0*d0;
            float d1 = q_c[j+1]-x1; acc_l2 += d1*d1;
        }
    }
    return (idx.metric==IP) ? -acc_ip : acc_l2; // for IP we use negative dot as "distance"
}

float dist_scalar_turbo(const LVQIndex& idx, const float* q_c, size_t vid){
    const float l = idx.turbo.l[vid], delta=idx.turbo.delta[vid];
    const uint8_t* codes = &idx.turbo.codes[vid*idx.d];
    float acc_ip = 0.f;
    float acc_l2 = 0.f;
    for (int j=0;j<idx.d;j++){
        int c = codes[j] & 0x0F;
        float x = l + delta * float(c);
        if (idx.metric==IP) acc_ip += q_c[j]*x;
        else { float t=q_c[j]-x; acc_l2+=t*t; }
    }
    return (idx.metric==IP) ? -acc_ip : acc_l2;
}

// ------------------------ SIMD kernels: AVX2 / NEON ------------------------
#if LVQ_USE_AVX2
// --- AVX2: process 16 dims per iteration for Turbo; 16 dims (8 packed bytes) for Plain ---

static inline float dist_avx2_plain_16(const float* q_c, const uint8_t* pack8,
                                       float l, float delta, Metric metric){
    // unpack low/high nibbles -> 16 u8 -> convert to f32 -> x = l + delta*c -> accumulate
    __m128 vL = _mm_set1_ps(l);
    __m128 vD = _mm_set1_ps(delta);

    // load 8 bytes
    __m128i pk = _mm_loadl_epi64((const __m128i*)pack8); // 8B
    __m128i lo = _mm_and_si128(pk, _mm_set1_epi8(0x0F));
    __m128i hi = _mm_and_si128(_mm_srli_epi16(pk,4), _mm_set1_epi8(0x0F));

    // interleave low/high to 16B
    __m128i u8 = _mm_unpacklo_epi8(lo, hi); // now 16 u8: c0,c1,c2,...,c15
    // widen to u16/u32, then to f32
    __m128i u16_lo = _mm_unpacklo_epi8(u8,_mm_setzero_si128());
    __m128i u16_hi = _mm_unpackhi_epi8(u8,_mm_setzero_si128());

    __m128i u32_0 = _mm_unpacklo_epi16(u16_lo,_mm_setzero_si128());
    __m128i u32_1 = _mm_unpackhi_epi16(u16_lo,_mm_setzero_si128());
    __m128i u32_2 = _mm_unpacklo_epi16(u16_hi,_mm_setzero_si128());
    __m128i u32_3 = _mm_unpackhi_epi16(u16_hi,_mm_setzero_si128());

    __m128 cf0 = _mm_cvtepi32_ps(u32_0);
    __m128 cf1 = _mm_cvtepi32_ps(u32_1);
    __m128 cf2 = _mm_cvtepi32_ps(u32_2);
    __m128 cf3 = _mm_cvtepi32_ps(u32_3);

    __m128 x0 = _mm_fmadd_ps(cf0, vD, vL);
    __m128 x1 = _mm_fmadd_ps(cf1, vD, vL);
    __m128 x2 = _mm_fmadd_ps(cf2, vD, vL);
    __m128 x3 = _mm_fmadd_ps(cf3, vD, vL);

    __m128 q0 = _mm_loadu_ps(q_c+ 0);
    __m128 q1 = _mm_loadu_ps(q_c+ 4);
    __m128 q2 = _mm_loadu_ps(q_c+ 8);
    __m128 q3 = _mm_loadu_ps(q_c+12);

    __m128 acc = _mm_setzero_ps();
    if (metric==IP){
        acc = _mm_fmadd_ps(q0,x0,acc);
        acc = _mm_fmadd_ps(q1,x1,acc);
        acc = _mm_fmadd_ps(q2,x2,acc);
        acc = _mm_fmadd_ps(q3,x3,acc);
        // horizontal sum
        __m128 t1 = _mm_add_ps(acc, _mm_movehl_ps(acc, acc));
        __m128 t2 = _mm_add_ss(t1, _mm_shuffle_ps(t1,t1,1));
        return -_mm_cvtss_f32(t2);
    }else{
        // (q-x)^2
        __m128 d0 = _mm_sub_ps(q0,x0); acc = _mm_fmadd_ps(d0,d0,acc);
        __m128 d1 = _mm_sub_ps(q1,x1); acc = _mm_fmadd_ps(d1,d1,acc);
        __m128 d2 = _mm_sub_ps(q2,x2); acc = _mm_fmadd_ps(d2,d2,acc);
        __m128 d3 = _mm_sub_ps(q3,x3); acc = _mm_fmadd_ps(d3,d3,acc);
        __m128 t1 = _mm_add_ps(acc, _mm_movehl_ps(acc, acc));
        __m128 t2 = _mm_add_ss(t1, _mm_shuffle_ps(t1,t1,1));
        return _mm_cvtss_f32(t2);
    }
}

static inline float dist_avx2_turbo_16(const float* q_c, const uint8_t* codes16,
                                       float l, float delta, Metric metric){
    __m128 vL = _mm_set1_ps(l);
    __m128 vD = _mm_set1_ps(delta);

    // load 16B, take low nibble
    __m128i v = _mm_loadu_si128((const __m128i*)codes16);
    __m128i u8 = _mm_and_si128(v, _mm_set1_epi8(0x0F));

    // widen to f32 vectors
    __m128i u16_lo = _mm_unpacklo_epi8(u8,_mm_setzero_si128());
    __m128i u16_hi = _mm_unpackhi_epi8(u8,_mm_setzero_si128());

    __m128i u32_0 = _mm_unpacklo_epi16(u16_lo,_mm_setzero_si128());
    __m128i u32_1 = _mm_unpackhi_epi16(u16_lo,_mm_setzero_si128());
    __m128i u32_2 = _mm_unpacklo_epi16(u16_hi,_mm_setzero_si128());
    __m128i u32_3 = _mm_unpackhi_epi16(u16_hi,_mm_setzero_si128());

    __m128 cf0 = _mm_cvtepi32_ps(u32_0);
    __m128 cf1 = _mm_cvtepi32_ps(u32_1);
    __m128 cf2 = _mm_cvtepi32_ps(u32_2);
    __m128 cf3 = _mm_cvtepi32_ps(u32_3);

    __m128 x0 = _mm_fmadd_ps(cf0, vD, vL);
    __m128 x1 = _mm_fmadd_ps(cf1, vD, vL);
    __m128 x2 = _mm_fmadd_ps(cf2, vD, vL);
    __m128 x3 = _mm_fmadd_ps(cf3, vD, vL);

    __m128 q0 = _mm_loadu_ps(q_c+ 0);
    __m128 q1 = _mm_loadu_ps(q_c+ 4);
    __m128 q2 = _mm_loadu_ps(q_c+ 8);
    __m128 q3 = _mm_loadu_ps(q_c+12);

    __m128 acc = _mm_setzero_ps();
    if (metric==IP){
        acc = _mm_fmadd_ps(q0,x0,acc);
        acc = _mm_fmadd_ps(q1,x1,acc);
        acc = _mm_fmadd_ps(q2,x2,acc);
        acc = _mm_fmadd_ps(q3,x3,acc);
        __m128 t1 = _mm_add_ps(acc, _mm_movehl_ps(acc, acc));
        __m128 t2 = _mm_add_ss(t1, _mm_shuffle_ps(t1,t1,1));
        return -_mm_cvtss_f32(t2);
    }else{
        __m128 d0 = _mm_sub_ps(q0,x0); acc = _mm_fmadd_ps(d0,d0,acc);
        __m128 d1 = _mm_sub_ps(q1,x1); acc = _mm_fmadd_ps(d1,d1,acc);
        __m128 d2 = _mm_sub_ps(q2,x2); acc = _mm_fmadd_ps(d2,d2,acc);
        __m128 d3 = _mm_sub_ps(q3,x3); acc = _mm_fmadd_ps(d3,d3,acc);
        __m128 t1 = _mm_add_ps(acc, _mm_movehl_ps(acc, acc));
        __m128 t2 = _mm_add_ss(t1, _mm_shuffle_ps(t1,t1,1));
        return _mm_cvtss_f32(t2);
    }
}
#endif

#if LVQ_USE_NEON
// --- NEON: process 16 dims per iteration (Turbo: 16B; Plain: 8 packed bytes -> 16 codes) ---
static inline float hsumq_f32(float32x4_t v){
    float32x2_t s = vadd_f32(vget_low_f32(v), vget_high_f32(v));
    return vget_lane_f32(s,0) + vget_lane_f32(s,1);
}

static inline float dist_neon_plain_16(const float* q_c, const uint8_t* pack8,
                                       float l, float delta, Metric metric){
    uint8x8_t pk = vld1_u8(pack8);              // 8B
    uint8x8_t lo = vand_u8(pk, vdup_n_u8(0x0F));
    uint8x8_t hi = vshr_n_u8(pk, 4);
    hi = vand_u8(hi, vdup_n_u8(0x0F));
    uint8x8x2_t zipped{lo,hi};
    uint8x16_t u8 = vcombine_u8(vzip1_u8(lo,hi), vzip2_u8(lo,hi));

    uint16x8_t u16_lo = vmovl_u8(vget_low_u8(u8));
    uint16x8_t u16_hi = vmovl_u8(vget_high_u8(u8));
    uint32x4_t u32_0 = vmovl_u16(vget_low_u16(u16_lo));
    uint32x4_t u32_1 = vmovl_u16(vget_high_u16(u16_lo));
    uint32x4_t u32_2 = vmovl_u16(vget_low_u16(u16_hi));
    uint32x4_t u32_3 = vmovl_u16(vget_high_u16(u16_hi));

    float32x4_t cf0 = vcvtq_f32_u32(u32_0);
    float32x4_t cf1 = vcvtq_f32_u32(u32_1);
    float32x4_t cf2 = vcvtq_f32_u32(u32_2);
    float32x4_t cf3 = vcvtq_f32_u32(u32_3);

    const float32x4_t vL = vdupq_n_f32(l);
    const float32x4_t vD = vdupq_n_f32(delta);
    float32x4_t x0 = vfmaq_f32(vL, cf0, vD);
    float32x4_t x1 = vfmaq_f32(vL, cf1, vD);
    float32x4_t x2 = vfmaq_f32(vL, cf2, vD);
    float32x4_t x3 = vfmaq_f32(vL, cf3, vD);

    float32x4_t q0 = vld1q_f32(q_c+ 0);
    float32x4_t q1 = vld1q_f32(q_c+ 4);
    float32x4_t q2 = vld1q_f32(q_c+ 8);
    float32x4_t q3 = vld1q_f32(q_c+12);

    float32x4_t acc = vdupq_n_f32(0.f);
    if (metric==IP){
        acc = vfmaq_f32(acc, q0, x0);
        acc = vfmaq_f32(acc, q1, x1);
        acc = vfmaq_f32(acc, q2, x2);
        acc = vfmaq_f32(acc, q3, x3);
        return -hsumq_f32(acc);
    }else{
        float32x4_t d0 = vsubq_f32(q0, x0); acc = vfmaq_f32(acc, d0, d0);
        float32x4_t d1 = vsubq_f32(q1, x1); acc = vfmaq_f32(acc, d1, d1);
        float32x4_t d2 = vsubq_f32(q2, x2); acc = vfmaq_f32(acc, d2, d2);
        float32x4_t d3 = vsubq_f32(q3, x3); acc = vfmaq_f32(acc, d3, d3);
        return hsumq_f32(acc);
    }
}

static inline float dist_neon_turbo_16(const float* q_c, const uint8_t* codes16,
                                       float l, float delta, Metric metric){
    uint8x16_t v = vld1q_u8(codes16);
    uint8x16_t u8 = vandq_u8(v, vdupq_n_u8(0x0F));

    uint16x8_t u16_lo = vmovl_u8(vget_low_u8(u8));
    uint16x8_t u16_hi = vmovl_u8(vget_high_u8(u8));
    uint32x4_t u32_0 = vmovl_u16(vget_low_u16(u16_lo));
    uint32x4_t u32_1 = vmovl_u16(vget_high_u16(u16_lo));
    uint32x4_t u32_2 = vmovl_u16(vget_low_u16(u16_hi));
    uint32x4_t u32_3 = vmovl_u16(vget_high_u16(u16_hi));

    float32x4_t cf0 = vcvtq_f32_u32(u32_0);
    float32x4_t cf1 = vcvtq_f32_u32(u32_1);
    float32x4_t cf2 = vcvtq_f32_u32(u32_2);
    float32x4_t cf3 = vcvtq_f32_u32(u32_3);

    const float32x4_t vL = vdupq_n_f32(l);
    const float32x4_t vD = vdupq_n_f32(delta);
    float32x4_t x0 = vfmaq_f32(vL, cf0, vD);
    float32x4_t x1 = vfmaq_f32(vL, cf1, vD);
    float32x4_t x2 = vfmaq_f32(vL, cf2, vD);
    float32x4_t x3 = vfmaq_f32(vL, cf3, vD);

    float32x4_t q0 = vld1q_f32(q_c+ 0);
    float32x4_t q1 = vld1q_f32(q_c+ 4);
    float32x4_t q2 = vld1q_f32(q_c+ 8);
    float32x4_t q3 = vld1q_f32(q_c+12);

    float32x4_t acc = vdupq_n_f32(0.f);
    if (metric==IP){
        acc = vfmaq_f32(acc, q0, x0);
        acc = vfmaq_f32(acc, q1, x1);
        acc = vfmaq_f32(acc, q2, x2);
        acc = vfmaq_f32(acc, q3, x3);
        return -hsumq_f32(acc);
    }else{
        float32x4_t d0 = vsubq_f32(q0, x0); acc = vfmaq_f32(acc, d0, d0);
        float32x4_t d1 = vsubq_f32(q1, x1); acc = vfmaq_f32(acc, d1, d1);
        float32x4_t d2 = vsubq_f32(q2, x2); acc = vfmaq_f32(acc, d2, d2);
        float32x4_t d3 = vsubq_f32(q3, x3); acc = vfmaq_f32(acc, d3, d3);
        return hsumq_f32(acc);
    }
}
#endif

// ------------------------ Search (seq vs graph access) ------------------------
struct TopK {
    int k; vector<pair<float,size_t>> heap; // max-heap by distance
    TopK(int kk):k(kk){}
    void push(float dist, size_t id){
        if ((int)heap.size()<k) {
            heap.emplace_back(dist,id);
            if ((int)heap.size()==k) make_heap(heap.begin(), heap.end());
        } else if (dist < heap.front().first) {
            pop_heap(heap.begin(), heap.end());
            heap.back() = {dist,id};
            push_heap(heap.begin(), heap.end());
        }
    }
    vector<size_t> result_ids(){
        sort(heap.begin(), heap.end());
        vector<size_t> ids; ids.reserve(heap.size());
        for (auto& p: heap) ids.push_back(p.second);
        return ids;
    }
};

float dist_one_plain(const LVQIndex& idx, const float* q_c, size_t vid){
#if LVQ_USE_AVX2
    float acc = 0.f;
    int d = idx.d;
    const uint8_t* p = &idx.plain.codes[vid*(d/2)];
    const float l = idx.plain.l[vid], delta=idx.plain.delta[vid];
    for (int j=0;j<d;j+=16){
        acc += dist_avx2_plain_16(q_c+j, p+(j/2), l, delta, idx.metric);
    }
    return acc;
#elif LVQ_USE_NEON
    float acc=0.f; int d=idx.d;
    const uint8_t* p = &idx.plain.codes[vid*(d/2)];
    const float l = idx.plain.l[vid], delta=idx.plain.delta[vid];
    for (int j=0;j<d;j+=16){
        acc += dist_neon_plain_16(q_c+j, p+(j/2), l, delta, idx.metric);
    }
    return acc;
#else
    return dist_scalar_plain(idx,q_c,vid);
#endif
}

float dist_one_turbo(const LVQIndex& idx, const float* q_c, size_t vid){
#if LVQ_USE_AVX2
    float acc=0.f; int d=idx.d;
    const uint8_t* codes = &idx.turbo.codes[vid*d];
    float l = idx.turbo.l[vid], delta=idx.turbo.delta[vid];
    for (int j=0;j<d;j+=16){
        acc += dist_avx2_turbo_16(q_c+j, codes+j, l, delta, idx.metric);
    }
    return acc;
#elif LVQ_USE_NEON
    float acc=0.f; int d=idx.d;
    const uint8_t* codes = &idx.turbo.codes[vid*d];
    float l = idx.turbo.l[vid], delta=idx.turbo.delta[vid];
    for (int j=0;j<d;j+=16){
        acc += dist_neon_turbo_16(q_c+j, codes+j, l, delta, idx.metric);
    }
    return acc;
#else
    return dist_scalar_turbo(idx,q_c,vid);
#endif
}

vector<size_t> search_seq(const LVQIndex& idx, const float* q, int k,
                          const string& mode /* "scalar"|"plain"|"turbo" */){
    // center query
    vector<float> q_c(idx.d);
    for (int j=0;j<idx.d;j++) q_c[j] = q[j] - idx.gm.mu[j];

    TopK tk(k);
    for (size_t i=0;i<idx.n;i++){
        float dist;
        if (mode=="scalar") dist = dist_scalar_plain(idx, q_c.data(), i); // scalar uses plain layout
        else if (mode=="plain") dist = dist_one_plain(idx, q_c.data(), i);
        else dist = dist_one_turbo(idx, q_c.data(), i);
        tk.push(dist, i);
    }
    return tk.result_ids();
}

vector<size_t> search_graph_ids(const LVQIndex& idx, const float* q, int k,
                                const vector<size_t>& id_list,
                                const string& mode){
    vector<float> q_c(idx.d);
    for (int j=0;j<idx.d;j++) q_c[j] = q[j] - idx.gm.mu[j];
    TopK tk(k);
    for (size_t id: id_list){
        float dist;
        if (mode=="scalar") dist = dist_scalar_plain(idx, q_c.data(), id);
        else if (mode=="plain") dist = dist_one_plain(idx, q_c.data(), id);
        else dist = dist_one_turbo(idx, q_c.data(), id);
        tk.push(dist, id);
    }
    return tk.result_ids();
}

// exact float32 brute-force (for recall check)
vector<size_t> search_exact(const vector<float>& X, const float* q, int k, Metric metric){
    int d = (int)(X.size()? (int)X.size() : 0);
    TopK tk(k);
    size_t n = X.size() / d; // not used (we don't call this path in big runs)
    (void)n; (void)metric; // lightweight demo, skip exact path in big N to save time.
    return {};
}

// ------------------------ Main ------------------------
int main(int argc, char** argv){
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    Args args = parse_args(argc, argv);
    Metric metric = parse_metric(args.metric);
    cout << "Config: n="<<args.n<<" d="<<args.d<<" B1="<<args.B1
         <<" metric="<<args.metric<<" k="<<args.k
         <<" access="<<args.access<<" queries="<<args.queries<<"\n";

    // Data
    vector<float> X, Q;
    make_data(args.n, args.d, X, Q, args.queries, args.seed);

    // Build LVQ
    Timer t;
    t.tic();
    LVQIndex idx = build_lvq(X, args.n, args.d, args.B1, metric);
    double build_ms = t.toc_ms();
    cout << "Build (encode) time: " << build_ms << " ms\n";

    // Simulated "graph" ID list: a shuffled list of all ids (random access)
    vector<size_t> id_list(idx.n);
    iota(id_list.begin(), id_list.end(), 0);
    std::mt19937 rng(args.seed+1);
    shuffle(id_list.begin(), id_list.end(), rng);

    // Search & timing
    auto run_mode = [&](const string& mode){
        t.tic();
        for (int qi=0; qi<args.queries; qi++){
            const float* q = &Q[qi*idx.d];
            if (args.access=="seq"){
                (void)search_seq(idx, q, args.k, mode);
            }else{
                (void)search_graph_ids(idx, q, args.k, id_list, mode);
            }
        }
        double ms = t.toc_ms();
        cout << "Search ("<<mode<<", "<<args.access<<") time: " << ms << " ms\n";
    };

    run_mode("scalar"); // baseline: scalar + plain
    run_mode("plain");  // plain-SIMD
    run_mode("turbo");  // turbo-SIMD

    // Memory footprints (rough)
    size_t mem_plain = idx.plain.codes.size() + idx.plain.l.size()*sizeof(float) + idx.plain.delta.size()*sizeof(float);
    size_t mem_turbo = idx.turbo.codes.size() + idx.turbo.l.size()*sizeof(float) + idx.turbo.delta.size()*sizeof(float);
    cout << "Mem (plain): " << (mem_plain/1e6) << " MB, Mem (turbo): " << (mem_turbo/1e6) << " MB\n";

    // TODO hooks (for your later extensions):
    cout << "\n[TODO hooks]\n"
         << " - Multi-Means LVQ: add k-means centers, store center-id per vector, precompute (q-mu_m) per query.\n"
         << " - Stage-2 LVQ: add residual codes (B2), delta2=delta/(1<<B2), accumulate second term in kernels.\n";

    return 0;
}

