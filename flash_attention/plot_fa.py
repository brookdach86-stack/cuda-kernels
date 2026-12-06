import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

versions = ['v0\nscalar tiling', 'v1\nQK^T WMMA only', 'v2\nS+O full WMMA']
latency_ms = [0.121, 0.574, 0.043]
colors = ['#4C72B0', '#C44E52', '#55A868']

fig, ax = plt.subplots(figsize=(10, 3.8))
bars = ax.bar(versions, latency_ms, color=colors, width=0.55, edgecolor='black', linewidth=0.8)

for bar, val in zip(bars, latency_ms):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.012,
            f'{val:.3f} ms', ha='center', va='bottom', fontsize=11, fontweight='bold')

ax.annotate('4.7x regression\n(O scalar, half block idle)',
            xy=(1.275, 0.50), xytext=(1.36, 0.36),
            fontsize=9.5, color='#C44E52', ha='left',
            arrowprops=dict(arrowstyle='->', color='#C44E52', lw=1.4))
ax.annotate('2.8x faster than v0',
            xy=(2, 0.075), xytext=(2.0, 0.20),
            fontsize=9.5, color='#55A868', ha='center',
            arrowprops=dict(arrowstyle='->', color='#55A868', lw=1.4))

ax.set_ylabel('Latency (ms)')
ax.set_title('FlashAttention CUDA v0-v2 (S=256, D=64, M=1024; RTX 5060 Laptop sm_120)')
ax.set_ylim(0, 0.66)
ax.grid(True, axis='y', alpha=0.3)
plt.tight_layout()

outdir = r'D:\gpgpu-systems\cuda-kernels\figures'
os.makedirs(outdir, exist_ok=True)
out = os.path.join(outdir, 'fig7_flashattention_v0v2.png')
plt.savefig(out, dpi=150, bbox_inches='tight')
print('saved', out)