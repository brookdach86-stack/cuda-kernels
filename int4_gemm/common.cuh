#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#define CHECK_CUDA(expr)                                                                     \
    do                                                                                       \
    {                                                                                        \
        cudaError_t _st = (expr);                                                            \
        if (_st != cudaSuccess)                                                              \
        {                                                                                    \
            fprintf(stderr, "%s:%d CUDA %s\n", __FILE__, __LINE__, cudaGetErrorString(_st)); \
            exit(1);                                                                         \
        }                                                                                    \
    } while (0)

constexpr int GROUP_SIZE = 128;
constexpr int WARMUP = 10;
constexpr int REPS = 50;

struct Timer
{
    cudaEvent_t a, b;
    float ms = 0.0f;
    Timer()
    {
        CHECK_CUDA(cudaEventCreate(&a));
        CHECK_CUDA(cudaEventCreate(&b));
    }
    ~Timer()
    {
        cudaEventDestroy(a);
        cudaEventDestroy(b);
    }
    void start() { CHECK_CUDA(cudaEventRecord(a)); }
    void stop()
    {
        CHECK_CUDA(cudaEventRecord(b));
        CHECK_CUDA(cudaEventSynchronize(b));
        CHECK_CUDA(cudaEventElapsedTime(&ms, a, b));
    }
};

inline float to_half_roundtrip(float x)
{
    return __half2float(__float2half_rn(x));
}

inline void quantize_pack_int4(const float *w, int N, int K,
                               unsigned char *packed, float *scales, float *wref)
{
    const int G = K / GROUP_SIZE;
    memset(packed, 0, (size_t)N * (K / 2));
    for (int n = 0; n < N; ++n)
    {
        const float *row = w + (size_t)n * K;
        unsigned char *prow = packed + (size_t)n * (K / 2);
        float *srow = scales + (size_t)n * G;
        float *rrow = wref + (size_t)n * K;
        for (int g = 0; g < G; ++g)
        {
            float amax = 0.0f;
            for (int k = g * GROUP_SIZE; k < (g + 1) * GROUP_SIZE; ++k)
                amax = fmaxf(amax, fabsf(row[k]));
            float s = (amax > 0.0f) ? (amax / 7.0f) : 1e-8f;
            srow[g] = s;
            for (int k = g * GROUP_SIZE; k < (g + 1) * GROUP_SIZE; ++k)
            {
                int q = (int)lrintf(row[k] / s);
                if (q > 7)
                    q = 7;
                if (q < -8)
                    q = -8;
                rrow[k] = (float)q * s;
                unsigned int u = (unsigned int)(q + 8);
                int idx = k >> 1;
                if (k & 1)
                    prow[idx] = (unsigned char)(prow[idx] | (unsigned char)(u << 4));
                else
                    prow[idx] = (unsigned char)u;
            }
        }
    }
}

inline void cpu_gemm_ref(const float *A, const float *W, float *C, int M, int N, int K)
{
    for (int m = 0; m < M; ++m)
    {
        for (int n = 0; n < N; ++n)
        {
            double acc = 0.0;
            const float *arow = A + (size_t)m * K;
            const float *wrow = W + (size_t)n * K;
            for (int k = 0; k < K; ++k)
                acc += (double)arow[k] * (double)wrow[k];
            C[(size_t)m * N + n] = (float)acc;
        }
    }
}

inline void fill_inputs(float *A, float *W, int M, int N, int K, unsigned seed)
{
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> da(-1.0f, 1.0f);
    std::uniform_real_distribution<float> dw(-0.5f, 0.5f);
    for (size_t i = 0; i < (size_t)M * K; ++i)
        A[i] = to_half_roundtrip(da(gen));
    for (size_t i = 0; i < (size_t)N * K; ++i)
        W[i] = dw(gen);
}

inline float max_abs_diff(const float *x, const float *y, size_t n)
{
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i)
        mx = fmaxf(mx, fabsf(x[i] - y[i]));
    return mx;
}

inline float max_abs(const float *x, size_t n)
{
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i)
        mx = fmaxf(mx, fabsf(x[i]));
    return mx;
}

// 从一个 uint32（8 个 nibble）里取第 t 个值，并还原成 fp32
// packed8: 8 个连续 int4 权重打包成的 1 个 uint32
// scale:   这 8 个权重共用的 scale（必须落在同一个 GROUP_SIZE 内）
// t:       0..7，取第几个
__device__ __forceinline__ float dequant_nibble(unsigned int packed8, float scale, int t)
{
    int q = (packed8 >> (4 * t)) & 0xF;
    return (float)(q - 8) * scale;
}

// 把 8 个 nibble 一次解包写进 shared（dst 按 stride 排列）
__device__ __forceinline__ void dequant8_store(unsigned int packed8, float scale,
                                               float *dst, int stride)
{
    for (int t = 0; t < 8; ++t)
        dst[t * stride] = dequant_nibble(packed8, scale, t);
}