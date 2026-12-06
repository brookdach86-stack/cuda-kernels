# @Author: Wain (brookdach86-stack@users.noreply.github.com)
# @GitHub: https://github.com/brookdach86-stack
# @Note: 基于 README 中 Nsight Compute 实测数据生成展示图表

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(FIG_DIR, exist_ok=True)

C_V0 = "#B0BEC5"
C_MID = "#4C72B0"
C_BEST = "#2E7D32"
C_WARN = "#DD8452"

plt.rcParams.update({
    "font.family": ["Microsoft YaHei", "DejaVu Sans"],
    "font.size": 12.5,
    "axes.unicode_minus": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})


# ---------------------------------------------------------------
# 图 1：Reduce V0->V7 演进（latency + bandwidth）
# ---------------------------------------------------------------
vers = ["V4", "V5", "V6", "V7"]
lat = [0.545, 0.498, 0.449, 0.592]
tech = ["warp 内免同步", "warp shuffle", "两阶段规约\n消除 atomic", "float4 向量化"]

fig, ax = plt.subplots(figsize=(10, 3.8))
colors = [C_MID, C_MID, C_BEST, C_WARN]
bars = ax.bar(vers, lat, color=colors, width=0.55)
bars[2].set_edgecolor("black")
bars[2].set_linewidth(1.8)
for b, v in zip(bars, lat):
    ax.text(b.get_x() + b.get_width()/2, v + 0.008, f"{v:.3f} ms", ha="center", va="bottom",
            fontweight="bold", fontsize=11.5)
ax.set_xticks(range(len(vers)))
ax.set_xticklabels([f"{v}\n{t}" for v, t in zip(vers, tech)], fontsize=11)
ax.set_ylabel("Latency (ms)")
ax.set_title("Reduce V0->V7: N = 16M on RTX 5060 Laptop", fontweight="bold", fontsize=13.5)
ax.set_ylim(0, 0.75)
ax.text(0.35, 0.94, "V6 最快 0.449 ms（-17.6% vs V4）\nV7 float4 反而变慢：memory-bound 下对齐开销吃掉向量化收益",
        transform=ax.transAxes, fontsize=10.5, color="#B71C1C", va="top",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFEBEE", ec="#B71C1C", alpha=0.9))
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig1_reduce_evolution_v2.png"), bbox_inches="tight")
plt.close(fig)


# ---------------------------------------------------------------
# 图 2：Softmax V0->V2（latency + occupancy/DRAM）
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))

svers = ["v0\nper-thread", "v1\nonline", "v2\nwarp-online"]
slat = [5.245, 3.946, 1.240]
b = axes[0].bar(svers, slat, color=[C_V0, C_MID, C_BEST], width=0.55)
b[2].set_edgecolor("black")
b[2].set_linewidth(1.8)
for bar, v in zip(b, slat):
    axes[0].text(bar.get_x() + bar.get_width()/2, v + 0.08, f"{v:.2f} ms",
                 ha="center", va="bottom", fontweight="bold", fontsize=11.5)
axes[0].set_ylabel("Latency (ms)")
axes[0].set_title("Softmax Latency (8192 x 4096)", fontweight="bold", fontsize=13)
axes[0].set_ylim(0, 6.4)
axes[0].annotate("6x faster", xy=(2, 1.78), xytext=(2, 3.0),
                 arrowprops=dict(arrowstyle="->", color=C_BEST, lw=1.8, shrinkA=1, shrinkB=1),
                 fontsize=12, color=C_BEST, fontweight="bold", ha="center", va="bottom")

x = [0, 1, 2]
width = 0.35
axes[1].bar([i - width/2 for i in x], [23.71, 23.38, 84.73], width, label="Occupancy %",
            color=C_MID)
axes[1].bar([i + width/2 for i in x], [18.57, 17.59, 77.51], width, label="DRAM %",
            color=C_WARN)
axes[1].set_xticks(x)
axes[1].set_xticklabels(["v0", "v1", "v2"])
axes[1].set_ylabel("Utilization (%)")
axes[1].set_title("Occupancy vs DRAM (v2 真正带宽受限)", fontweight="bold", fontsize=13)
axes[1].legend(fontsize=10.5, frameon=False, loc="upper left")
axes[1].set_ylim(0, 100)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig2_softmax_v2.png"), bbox_inches="tight")
plt.close(fig)


# ---------------------------------------------------------------
# 图 3：GEMM V1->V4 vs cuBLAS（三尺寸 speedup）
# ---------------------------------------------------------------
sizes = ["1024^3", "4096^3", "8192^3"]
v1 = [18.5, 12.4, 18.9]
v2 = [21.2, 20.2, 30.8]
v3 = [32.3, 47.3, 76.7]
v4 = [22.9, 20.0, 30.5]

fig, ax = plt.subplots(figsize=(10, 3.6))
x = range(len(sizes))
w = 0.2
ax.bar([i - 1.5*w for i in x], v1, w, label="v1 naive", color=C_V0)
ax.bar([i - 0.5*w for i in x], v2, w, label="v2 smem", color="#90A4AE")
ax.bar([i + 0.5*w for i in x], v3, w, label="v3 reg-tile", color=C_BEST)
ax.bar([i + 1.5*w for i in x], v4, w, label="v4 double-buf", color=C_WARN)
ax.axhline(100, color="red", linestyle="--", linewidth=1.5, label="cuBLAS FP32")
ax.set_xticks(list(x))
ax.set_xticklabels(sizes)
ax.set_ylabel("% of cuBLAS FP32")
ax.set_title("GEMM: Handwritten vs cuBLAS (RTX 5060 Laptop)", fontweight="bold", fontsize=13.5)
ax.set_ylim(0, 130)
ax.legend(fontsize=10.5, frameon=False, ncol=5, loc="upper left", bbox_to_anchor=(0.0, 1.0))
ax.annotate("v3 register tiling\n随 size 扩大优势", xy=(2.1, 77.5), xytext=(2.1, 84),
            arrowprops=dict(arrowstyle="->", color=C_BEST, lw=1.5, shrinkA=1, shrinkB=1),
            fontsize=11, color=C_BEST, fontweight="bold", ha="center", va="bottom")
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig3_gemm_v4.png"), bbox_inches="tight")
plt.close(fig)


# ---------------------------------------------------------------
# 图 4：INT4 GEMM (W4A16) v0->v3 演进 + multi-stage 负结果
# ---------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))

# 左：v0->v3 latency @ 1024^3（对数坐标，31x 跨度）
vers = ["v0\nnaive", "v1\nsmem", "v2\nvec+pad", "v3\ns4 mma"]
lat = [5.342, 0.935, 0.411, 0.171]
colors = [C_V0, C_MID, "#90A4AE", C_BEST]
b = axes[0].bar(vers, lat, color=colors, width=0.55)
b[3].set_edgecolor("black")
b[3].set_linewidth(1.8)
for bar, v in zip(b, lat):
    if abs(v - 0.171) < 1e-9:
        continue
    axes[0].text(bar.get_x() + bar.get_width()/2, v * 1.15, f"{v:.3f} ms",
                 ha="center", va="bottom", fontweight="bold", fontsize=11)
axes[0].set_yscale("log")
axes[0].set_ylabel("Latency (ms, log)")
axes[0].set_title("INT4 GEMM v0->v3 (1024^3, RTX 5060 Laptop)", fontweight="bold", fontsize=13)
axes[0].set_ylim(0.1, 8)
axes[0].annotate("0.171 ms\n31x faster (v0->v3)", xy=(3, 0.175), xytext=(3, 0.34),
                 arrowprops=dict(arrowstyle="->", color=C_BEST, lw=1.5, shrinkA=1, shrinkB=1),
                 fontsize=11.5, color=C_BEST, fontweight="bold", ha="center", va="bottom")
axes[0].text(0.97, 0.95, "v3 代价：A 也被量化\n误差 6.47% -> 8.87%",
             transform=axes[0].transAxes, fontsize=10, color="#B71C1C", va="top", ha="right",
             bbox=dict(boxstyle="round,pad=0.3", fc="#FFEBEE", ec="#B71C1C", alpha=0.9))

# 右：v3 多 stage 实验 @ 512^3 —— 全部持平或负收益
exps = ["base\n(global)", "swizzle", "shared\nrelay", "cp.async\nmulti-stage"]
ms = [0.025, 0.032, 0.026, 0.027]
ecol = [C_BEST, C_WARN, C_MID, C_WARN]
b2 = axes[1].bar(exps, ms, color=ecol, width=0.55)
b2[0].set_edgecolor("black")
b2[0].set_linewidth(1.8)
for bar, v in zip(b2, ms):
    axes[1].text(bar.get_x() + bar.get_width()/2, v + 0.0011, f"{v:.3f}",
                 ha="center", va="bottom", fontweight="bold", fontsize=11)
axes[1].set_ylabel("Latency (ms)")
axes[1].set_title("v3 优化尝试 (512^3)：无收益", fontweight="bold", fontsize=13)
axes[1].set_ylim(0, 0.05)
axes[1].text(0.5, 0.95, "K=8192: base 0.396 vs multi-stage 0.393  (~噪声)\n"
                        "int4 数据量仅 fp32 的 1/8，访存不是瓶颈 -> 藏延迟无效",
             transform=axes[1].transAxes, fontsize=9.5, color="#37474F", va="top", ha="center",
             bbox=dict(boxstyle="round,pad=0.3", fc="#ECEFF1", ec="#90A4AE", alpha=0.9))

fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig4_int4_gemm_v3.png"), bbox_inches="tight")
plt.close(fig)


# ---------------------------------------------------------------
# 图 0：架构图
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(12.6, 5.6))
ax.set_xlim(0, 12.6)
ax.set_ylim(0, 5.6)
ax.axis("off")


def box(x, y, w, h, text, fc, ec, fs=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.15",
                                facecolor=fc, edgecolor=ec, linewidth=1.5))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs, fontweight="bold")


def arrow(x1, y1, x2, y2, color="#555555"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=15,
                                 linewidth=1.5, color=color))


box(0.2, 1.3, 1.9, 2.2, "Memory\nHierarchy\n\nHBM -> L2 -> L1\n-> Shared -> Reg", "#ECEFF1", "#90A4AE", fs=10)
arrow(2.1, 2.4, 2.55, 2.4)

ax.add_patch(FancyBboxPatch((2.55, 0.35), 9.75, 4.0,
                            boxstyle="round,pad=0.08,rounding_size=0.18",
                            facecolor="#FAFCFF", edgecolor=C_MID, linewidth=1.7, alpha=0.5))
ax.text(2.75, 4.15, "Kernel Iteration Chain (V0 -> final, each step Nsight Compute verified)",
        fontsize=11, fontweight="bold", color=C_MID)

box(2.7, 2.85, 2.0, 1.0, "Vector Add\nGrid-Stride\n\nblockIdx*blockDim\n+threadIdx", "#E3F2FD", C_MID, fs=10)
box(2.7, 1.55, 2.0, 1.0, "Registers\n\n65536 regs/SM\nspill -> local mem", "#FFF3E0", C_WARN, fs=10)
box(2.7, 0.55, 2.0, 0.85, "Shared Mem\nBank Conflict\n\npadding / swizzle", "#F3E5F5", "#7B1FA2", fs=10)

box(5.0, 2.85, 2.05, 1.0, "Warp Primitives\n\nshfl / vote / match\n32-thread lockstep", "#E8F5E9", C_BEST, fs=10)
box(5.0, 1.55, 2.05, 1.0, "Reduce V0->V7\n\npartial + reduce\n0.449 ms @ 16M", "#E8F5E9", C_BEST, fs=10)
box(5.0, 0.55, 2.05, 0.85, "Softmax V0->V2\n\nonline + warp\n6x faster", "#E8F5E9", C_BEST, fs=10)

box(7.35, 2.85, 2.05, 1.0, "RMSNorm V0->V2\n\nwarp reduction\n5x faster", "#FFF8E1", "#F9A825", fs=10)
box(7.35, 1.55, 2.05, 1.0, "GEMM V1->V4\n\nsmem -> reg tile\n76.7% cuBLAS @8192", "#FFF8E1", "#F9A825", fs=10)
box(7.35, 0.55, 2.05, 0.85, "WMMA Tensor Core\n\nk1->k5\n57.8% cuBLAS @8192", "#FFEBEE", "#C62828", fs=10)

arrow(9.45, 2.4, 10.15, 2.4)
box(10.2, 1.6, 1.55, 1.6, "Nsight\nCompute\n\nbottleneck\nper step", "#EDE7F6", "#5E35B1", fs=10)

ax.text(6.3, 5.32, "CUDA Kernel Implementations", ha="center", va="center",
        fontsize=18, fontweight="bold", color="#263238")
ax.text(6.3, 4.95, "from vector add to Tensor Core WMMA, all on a single RTX 5060 Laptop",
        ha="center", va="center", fontsize=11, color="#546E7A", style="italic")

fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig0_architecture_v3.png"), bbox_inches="tight", dpi=170)
plt.close(fig)


# ---------------------------------------------------------------
# 图 5：INT4 outlier 污染（正常权重量化误差 vs outlier 幅度）
# ---------------------------------------------------------------
amp = ["1", "2", "4", "8", "16"]
mean_normal = [0.01759, 0.02259, 0.03792, 0.06821, 0.13518]
max_normal = [0.0357, 0.1338, 0.4978, 0.4993, 0.5000]

fig, ax = plt.subplots(figsize=(9, 3.8))
bars = ax.bar(range(len(amp)), mean_normal, color=C_WARN, width=0.55)
for b, v in zip(bars, mean_normal):
    ax.text(b.get_x() + b.get_width()/2, v + 0.004, f"{v:.4f}", ha="center", va="bottom",
            fontweight="bold", fontsize=11)
ax.set_xticks(range(len(amp)))
ax.set_xticklabels([f"{a}x" for a in amp], fontsize=11.5)
ax.set_xlabel("outlier 幅度（1% 权重被放大 N 倍）", fontsize=11)
ax.set_ylabel("正常 99% 权重 mean 误差", color=C_WARN, fontsize=11)
ax.set_ylim(0, 0.16)
ax.tick_params(axis="y", labelcolor=C_WARN)

ax2 = ax.twinx()
ax2.plot(range(len(amp)), max_normal, color=C_BEST, marker="o", lw=2)
for x, v in zip(range(len(amp)), max_normal):
    ax2.text(x, v + 0.015, f"{v:.3f}", ha="center", va="bottom", color=C_BEST, fontsize=10.5, fontweight="bold")
ax2.set_ylabel("正常 99% 权重 max 误差（封顶 0.5）", color=C_BEST, fontsize=11)
ax2.set_ylim(0, 0.62)
ax2.tick_params(axis="y", labelcolor=C_BEST)

ax.set_title("INT4 outlier 污染：1% 的 outlier 让同 group 正常权重误差线性放大", fontweight="bold", fontsize=13)
ax.text(0.02, 0.92, "amp 16× → mean 误差 7.7×（0.0176 → 0.1352）\nmax 误差封顶 0.5 = W 满幅（正常权重被量化成 0）",
        transform=ax.transAxes, fontsize=10.5, color="#B71C1C", va="top",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFEBEE", ec="#B71C1C", alpha=0.9))
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig5_outlier_pollution.png"), bbox_inches="tight")
plt.close(fig)

print("已生成:")
for f in sorted(os.listdir(FIG_DIR)):
    print(f"  {f}  ({os.path.getsize(os.path.join(FIG_DIR, f))} bytes)")