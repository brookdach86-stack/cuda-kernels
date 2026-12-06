import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

kernels = ['k1', 'k2', 'k3', 'k4', 'k5', 'k6', 'k7', 'k8', 'cuBLAS']
tflops_1024 = [8.4, 6.9, 9.8, 13.3, 23.3, 18.1, 23.2, 21.6, 28.9]
tflops_8192 = [2.1, 5.5, 6.5, 11.4, 20.1, 14.7, 19.9, 19.5, 33.8]

fig, ax = plt.subplots(figsize=(10, 3.8))
ax.plot(kernels, tflops_1024, marker='o', linewidth=2, label='1024^3')
ax.plot(kernels, tflops_8192, marker='s', linestyle='--', linewidth=2, label='8192^3')
ax.set_xlabel('Kernel')
ax.set_ylabel('TFLOPS (FP16)')
ax.set_title('GEMM k1-k8 iteration TFLOPS (RTX 5060 Laptop, sm_120)')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()

outdir = r'D:\gpgpu-systems\cuda-kernels\figures'
os.makedirs(outdir, exist_ok=True)
out = os.path.join(outdir, 'fig6_gemm_tflops_k8_v2.png')
plt.savefig(out, dpi=150, bbox_inches='tight')
print('saved', out)