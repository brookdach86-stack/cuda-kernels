// @Author: Wain (brookdach86-stack@users.noreply.github.com)
// @GitHub: https://github.com/brookdach86-stack
// @Note: 本代码为原创，转载请注明来源。
//
// int4 反解「教具」：不跑 GPU，只打印数字，让你看着数据把 TODO 2 那 3 行吃透。
// 编译运行：build.bat dequant_demo

#include "common.cuh"

int main()
{
    const int N = 1, K = 128;
    float *w = (float *)calloc((size_t)N * K, sizeof(float));
    float wref[128] = {0};
    unsigned char *packed = (unsigned char *)calloc((size_t)N * (K / 2), 1);
    float *scales = (float *)calloc((size_t)N * (K / GROUP_SIZE), sizeof(float));

    // 手挑 8 个权重，方便肉眼验证（其余 120 个保持 0，不影响本组 amax）
    w[0] = 0.35f;
    w[1] = -0.21f;
    w[2] = 0.07f;
    w[3] = -0.49f;
    w[4] = 0.14f;
    w[5] = -0.28f;
    w[6] = 0.42f;
    w[7] = -0.07f;

    quantize_pack_int4(w, N, K, packed, scales, wref);

    float s = scales[0];
    printf("group 0 的 scale = amax/7 = 0.49/7 = %.4f\n\n", s);

    printf("先看「打包」：8 个权重 -> 4 个字节\n");
    printf("  k |   原始 w | q=round(w/s) | q+8 (存进字节的值)\n");
    printf(" ---+----------+--------------+------------------\n");
    for (int k = 0; k < 8; ++k)
    {
        int q = (int)lrintf(w[k] / s);
        printf(" %2d | %8.3f | %12d | %17d\n", k, w[k], q, q + 8);
    }

    printf("\n字节长这样（1 字节 = 8 bit = 高4位 + 低4位）：\n");
    for (int b = 0; b < 4; ++b)
    {
        unsigned char byte = packed[b];
        printf("  字节[%d] = 0x%02X  =  二进制 ", b, byte);
        for (int bit = 7; bit >= 0; --bit)
        {
            printf("%d", (byte >> bit) & 1);
            if (bit == 4)
                printf(" | "); // 高4位 | 低4位 的分界线
        }
        printf("   -> 高4位=%2d  低4位=%2d\n", (byte >> 4) & 0xF, byte & 0xF);
    }

    printf("\n现在用 v1.cu 里 TODO 2 的三行反解，逐个还原：\n");
    printf("  k | byte=Wpack[k/2] | k奇偶 | q=(byte&0xF)或(byte>>4) | (q-8)*s | 原始 w\n");
    printf(" ---+-----------------+-------+------------------------+--------+----------\n");
    for (int k = 0; k < 8; ++k)
    {
        unsigned char byte = packed[k >> 1];
        int q = (k & 1) ? ((byte >> 4) & 0xF) : (byte & 0xF);
        float val = (float)(q - 8) * s;
        printf(" %2d |      0x%02X       |  %s  |          %2d            | %7.3f | %8.3f\n",
               k, byte, (k & 1) ? "奇 " : "偶 ", q, val, w[k]);
    }

    printf("\n结论：奇数位走 byte>>4（高4位），偶数位走 byte&0xF（低4位），减 8 扳回偏移，乘 scale 还原大小。\n");
    return 0;
}