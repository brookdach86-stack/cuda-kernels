#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>
#include <cuda_fp16.h>

static inline float to_half_roundtrip(float x)
{
    return __half2float(__float2half_rn(x));
}

static void quantize_dequant(const float *w, int rows, int K, int gs,
                             float *wref, float *scales)
{
    const int G = K / gs;
    for (int r = 0; r < rows; ++r)
    {
        const float *row = w + (size_t)r * K;
        float *rr = wref + (size_t)r * K;
        float *sr = scales + (size_t)r * G;
        for (int g = 0; g < G; ++g)
        {
            float amax = 0.0f;
            for (int k = g * gs; k < (g + 1) * gs; ++k)
                amax = fmaxf(amax, fabsf(row[k]));
            float s = (amax > 0.0f) ? (amax / 7.0f) : 1e-8f;
            sr[g] = s;
            for (int k = g * gs; k < (g + 1) * gs; ++k)
            {
                int q = (int)lrintf(row[k] / s);
                if (q > 7)
                    q = 7;
                if (q < -8)
                    q = -8;
                rr[k] = (float)q * s;
            }
        }
    }
}

static void gemm_ref(const float *A, const float *W, float *C, int M, int N, int K)
{
    for (int m = 0; m < M; ++m)
    {
        for (int n = 0; n < N; ++n)
        {
            double acc = 0.0;
            const float *ar = A + (size_t)m * K;
            const float *wr = W + (size_t)n * K;
            for (int k = 0; k < K; ++k)
                acc += (double)ar[k] * (double)wr[k];
            C[(size_t)m * N + n] = (float)acc;
        }
    }
}

static void fill_uniform(float *A, float *W, int M, int N, int K, unsigned seed)
{
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> da(-1.0f, 1.0f);
    std::uniform_real_distribution<float> dw(-0.5f, 0.5f);
    for (size_t i = 0; i < (size_t)M * K; ++i)
        A[i] = to_half_roundtrip(da(gen));
    for (size_t i = 0; i < (size_t)N * K; ++i)
        W[i] = dw(gen);
}

static void fill_outlier(float *A, float *W, int M, int N, int K, unsigned seed, float amp,
                         std::vector<unsigned char> &is_out)
{
    fill_uniform(A, W, M, N, K, seed);
    is_out.assign((size_t)N * K, 0);
    std::mt19937 gen(seed + 7);
    std::uniform_int_distribution<int> idx(0, (int)((size_t)N * K) - 1);
    size_t cnt = (size_t)N * K / 100;
    for (size_t i = 0; i < cnt; ++i)
    {
        int j = idx(gen);
        W[j] *= amp;
        is_out[j] = 1;
    }
}

static float max_abs_diff(const float *x, const float *y, size_t n)
{
    float m = 0.0f;
    for (size_t i = 0; i < n; ++i)
        m = fmaxf(m, fabsf(x[i] - y[i]));
    return m;
}

static float max_abs(const float *x, size_t n)
{
    float m = 0.0f;
    for (size_t i = 0; i < n; ++i)
        m = fmaxf(m, fabsf(x[i]));
    return m;
}

static void measure(const char *mode, int gs, const char *dist,
                    float *A, float *W, int M, int N, int K, FILE *out)
{
    float *Aref = (float *)malloc((size_t)M * K * sizeof(float));
    float *Wref = (float *)malloc((size_t)N * K * sizeof(float));
    float *Asc = (float *)malloc((size_t)M * (K / gs) * sizeof(float));
    float *Wsc = (float *)malloc((size_t)N * (K / gs) * sizeof(float));
    float *Cq = (float *)malloc((size_t)M * N * sizeof(float));
    float *Cfp = (float *)malloc((size_t)M * N * sizeof(float));

    const float *A_use = A;
    const float *W_use = W;

    if (strcmp(mode, "W4A4") == 0)
    {
        quantize_dequant(A, M, K, gs, Aref, Asc);
        A_use = Aref;
    }
    quantize_dequant(W, N, K, gs, Wref, Wsc);
    W_use = Wref;

    gemm_ref(A_use, W_use, Cq, M, N, K);
    gemm_ref(A, W, Cfp, M, N, K);

    float md = max_abs_diff(Cq, Cfp, (size_t)M * N);
    float ma = max_abs(Cfp, (size_t)M * N);
    float rel = (ma > 0.0f) ? (100.0f * md / ma) : 0.0f;

    printf("%-8s  gs=%-4d  %-8s  max|diff|=%.4e  rel=%.2f%%\n", mode, gs, dist, md, rel);
    fprintf(out, "%s,%d,%s,%d,%d,%d,%.4e,%.2f\n", mode, gs, dist, M, N, K, md, rel);

    free(Aref);
    free(Wref);
    free(Asc);
    free(Wsc);
    free(Cq);
    free(Cfp);
}

int main()
{
    const int M = 512, N = 512, K = 512;
    float *A = (float *)malloc((size_t)M * K * sizeof(float));
    float *W = (float *)malloc((size_t)N * K * sizeof(float));

    FILE *out = fopen("precision_scan.csv", "w");
    fprintf(out, "mode,group_size,dist,M,N,K,max_diff,rel_pct\n");

    printf("== Q1+Q2: group_size x mode (uniform) ==\n");
    const int gs_list[] = {32, 64, 128, 256};
    for (int gs : gs_list)
    {
        fill_uniform(A, W, M, N, K, 2026);
        measure("W4A16", gs, "uniform", A, W, M, N, K, out);
        measure("W4A4", gs, "uniform", A, W, M, N, K, out);
    }

    printf("== Q3: outlier 对同 group 正常权重的污染 (W4A16, gs=128) ==\n");
    printf("       amp=1 即 uniform 基准；amp 越大 outlier 越强\n");
    FILE *out2 = fopen("outlier_scan.csv", "w");
    fprintf(out2, "amp,max_normal,mean_normal,mean_normal_rel_pct,mean_out,max_out,mean_all\n");
    const float amp_list[] = {1.0f, 2.0f, 4.0f, 8.0f, 16.0f};
    for (float amp : amp_list)
    {
        std::vector<unsigned char> is_out;
        fill_outlier(A, W, M, N, K, 2026, amp, is_out);

        float *Wref = (float *)malloc((size_t)N * K * sizeof(float));
        float *Wsc = (float *)malloc((size_t)N * (K / 128) * sizeof(float));
        quantize_dequant(W, N, K, 128, Wref, Wsc);

        float max_all = 0.0f, max_normal = 0.0f, max_out = 0.0f;
        double sum_all = 0.0, sum_normal = 0.0, sum_out = 0.0;
        size_t n_normal = 0, n_out = 0;
        for (size_t i = 0; i < (size_t)N * K; ++i)
        {
            float e = fabsf(Wref[i] - W[i]);
            max_all = fmaxf(max_all, e);
            sum_all += e;
            if (is_out[i])
            {
                max_out = fmaxf(max_out, e);
                sum_out += e;
                ++n_out;
            }
            else
            {
                max_normal = fmaxf(max_normal, e);
                sum_normal += e;
                ++n_normal;
            }
        }
        double mean_all = sum_all / ((size_t)N * K);
        double mean_normal = sum_normal / n_normal;
        double mean_out = sum_out / n_out;

        printf("amp=%-4g  W量化误差 | 全部 max=%.4e mean=%.4e | 正常99%% max=%.4e mean=%.4e | outlier1%% max=%.4e mean=%.4e\n",
               amp, max_all, mean_all, max_normal, mean_normal, max_out, mean_out);
        fprintf(out2, "%g,%.4e,%.4e,%.2f,%.4e,%.4e,%.4e\n",
                amp, max_normal, mean_normal, 100.0 * mean_normal / 0.5, mean_out, max_out, mean_all);

        free(Wref);
        free(Wsc);
    }
    fclose(out2);

    fclose(out);
    free(A);
    free(W);
    return 0;
}