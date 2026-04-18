"""第三章 方法设计 + 第四章前半 实验设计 图表 (fig01-fig06)"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from pathlib import Path

plt.rcParams.update({
    "font.family": "Noto Sans CJK JP",
    "font.size": 11,
    "axes.unicode_minus": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    
    "axes.grid": False,
})

OUT = Path("/home/siton02/md0/crf/wfw/figures")
OUT.mkdir(exist_ok=True)
# Color palette
C = {
    "blue": "#4472C4", "orange": "#ED7D31", "green": "#70AD47",
    "red": "#C0504D", "purple": "#7030A0", "teal": "#00B0F0",
    "gray": "#A5A5A5", "gold": "#FFC000", "dark": "#2F2F2F",
}

def draw_box(ax, xy, w, h, text, color, fontsize=9, textcolor="white", alpha=1.0):
    box = FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.05",
                         facecolor=color, edgecolor="white", linewidth=1.5, alpha=alpha)
    ax.add_patch(box)
    ax.text(xy[0]+w/2, xy[1]+h/2, text, ha="center", va="center",
            fontsize=fontsize, color=textcolor, fontweight="bold", wrap=True)

def draw_arrow(ax, start, end, color="#555555", style="-|>", lw=1.5):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle=style, color=color, lw=lw))

# ============================================================
# fig01: MMRCA 系统架构图
# ============================================================
print("Drawing fig01_system_architecture...")
fig, ax = plt.subplots(figsize=(14.2, 8.2))
ax.set_xlim(0, 15.2)
ax.set_ylim(0, 8.6)
ax.axis("off")

# Column labels
for x, label in [
    (1.5, "输入模态"),
    (4.3, "特征编码"),
    (7.7, "多模态融合"),
    (10.3, "图传播建模"),
    (13.5, "任务输出"),
]:
    ax.text(x, 8.0, label, ha="center", va="center", fontsize=11, color=C["dark"], fontweight="bold")

# Inputs
input_boxes = [
    ("性能指标\nMetrics", C["blue"], (0.35, 5.8)),
    ("系统日志\nLogs", C["green"], (0.35, 3.65)),
    ("分布式追踪\nTraces", C["orange"], (0.35, 1.5)),
]
for text, color, (x, y) in input_boxes:
    draw_box(ax, (x, y), 2.15, 1.2, text, color, fontsize=10)

# Encoders
encoder_boxes = [
    ("指标编码器\nMetric Encoder", (3.05, 5.8)),
    ("日志编码器\nLog Encoder", (3.05, 3.65)),
    ("追踪编码器\nTrace Encoder", (3.05, 1.5)),
]
for (text, (x, y)), (_, _, (sx, sy)) in zip(encoder_boxes, input_boxes):
    draw_box(ax, (x, y), 2.25, 1.2, text, "#5B9BD5", fontsize=9.4)
    draw_arrow(ax, (sx + 2.15, sy + 0.6), (x, y + 0.6))

# Fusion block
fusion_xy = (6.05, 3.3)
fusion_w, fusion_h = 2.7, 2.9
draw_box(
    ax,
    fusion_xy,
    fusion_w,
    fusion_h,
    "跨模态注意力\n融合模块\n\nCross-Modal\nAttention Fusion",
    C["purple"],
    fontsize=10,
)
fusion_targets = [(fusion_xy[0], 5.95), (fusion_xy[0], 5.2), (fusion_xy[0], 4.45)]
for (_, (x, y)), (tx, ty) in zip(encoder_boxes, fusion_targets):
    draw_arrow(ax, (x + 2.25, y + 0.6), (tx, ty))

# GAT block
gat_xy = (9.1, 1.25)
gat_w, gat_h = 2.35, 1.9
draw_box(
    ax,
    gat_xy,
    gat_w,
    gat_h,
    "图注意力网络\nGAT\n\n服务依赖图传播",
    C["teal"],
    fontsize=10,
)
draw_arrow(
    ax,
    (fusion_xy[0] + fusion_w, fusion_xy[1] + 0.55),
    (gat_xy[0], gat_xy[1] + gat_h - 0.35),
    color=C["teal"],
)

# Service graph input
graph_xy = (6.15, 0.7)
draw_box(ax, graph_xy, 2.0, 0.9, "服务依赖图\nService Graph", C["gray"], fontsize=9, textcolor=C["dark"])
draw_arrow(ax, (graph_xy[0] + 2.0, graph_xy[1] + 0.45), (gat_xy[0], gat_xy[1] + 0.55), color="#666666")

# Output heads
ft_xy = (12.15, 4.8)
draw_box(ax, ft_xy, 2.5, 1.55, "故障类型分类\nFault Type\nClassification", C["red"], fontsize=10)
draw_arrow(ax, (fusion_xy[0] + fusion_w, fusion_xy[1] + 1.95), (ft_xy[0], ft_xy[1] + 0.78), color=C["purple"])

rc_xy = (12.15, 1.45)
draw_box(ax, rc_xy, 2.5, 1.55, "根因服务定位\nRoot Cause\nLocalization", C["gold"], fontsize=10, textcolor=C["dark"])
draw_arrow(ax, (gat_xy[0] + gat_w, gat_xy[1] + gat_h / 2), (rc_xy[0], rc_xy[1] + 0.78), color=C["teal"])

ax.set_title("MMRCA系统整体架构图", fontsize=16, fontweight="bold", pad=18)
fig.savefig(OUT / "fig01_system_architecture.png", bbox_inches="tight")
plt.close()

# ============================================================
# fig02: 跨模态注意力融合机制
# ============================================================
print("Drawing fig02_cross_modal_attention...")
fig, ax = plt.subplots(figsize=(12, 7))
ax.set_xlim(0, 12); ax.set_ylim(0, 7); ax.axis("off")

# Three modality representations
positions = {"M": (1, 5.5), "L": (1, 3.5), "T": (1, 1.5)}
colors_m = {"M": C["blue"], "L": C["green"], "T": C["orange"]}
labels = {"M": "指标特征 $H_m$", "L": "日志特征 $H_l$", "T": "追踪特征 $H_t$"}

for key, (x, y) in positions.items():
    draw_box(ax, (x, y), 1.8, 1.0, labels[key], colors_m[key], fontsize=9)

# Cross-modal attention arrows (6 directions)
attention_pairs = [
    ("M", "L", "Q:M, K/V:L"), ("M", "T", "Q:M, K/V:T"),
    ("L", "M", "Q:L, K/V:M"), ("L", "T", "Q:L, K/V:T"),
    ("T", "M", "Q:T, K/V:M"), ("T", "L", "Q:T, K/V:L"),
]

# Cross attention boxes
for i, (src, dst, label) in enumerate(attention_pairs):
    bx = 4.0 + (i % 2) * 1.8
    by = 5.5 - (i // 2) * 2.0
    draw_box(ax, (bx, by), 1.6, 0.8, f"Cross\nAttn", "#8DB4E2", fontsize=7, textcolor=C["dark"])
    sx, sy = positions[src]
    ax.annotate("", xy=(bx, by+0.4), xytext=(sx+1.8, sy+0.5),
                arrowprops=dict(arrowstyle="->", color=colors_m[src], lw=1, alpha=0.7))

# Gated fusion
draw_box(ax, (8.5, 2.5), 2.0, 2.0, "门控融合\nGated\nFusion\n\n$g_m H_m + g_l H_l + g_t H_t$",
         C["purple"], fontsize=8)

for i in range(3):
    ax.annotate("", xy=(8.5, 3.5), xytext=(4.0 + 1.8, 5.9 - i*2.0),
                arrowprops=dict(arrowstyle="->", color="#666", lw=1, alpha=0.6))

# Output
draw_box(ax, (8.5, 0.3), 2.0, 1.0, "融合表示 $H_{fused}$", "#2E75B6", fontsize=10)
draw_arrow(ax, (9.5, 2.5), (9.5, 1.3))

ax.set_title("跨模态注意力融合机制", fontsize=16, fontweight="bold", pad=15)
fig.savefig(f"{OUT}/fig02_cross_modal_attention.png")
plt.close()

# ============================================================
# fig03: 多模态特征提取流程
# ============================================================
print("Drawing fig03_feature_extraction_pipeline...")
fig, axes = plt.subplots(1, 3, figsize=(16, 6))

pipelines = [
    ("性能指标特征提取", C["blue"], [
        "simple_metrics.csv\n(11服务×8指标类型)",
        "按inject_time切分\n正常期 / 故障期",
        "统计特征计算\n变化率·Z-score·方差比\n最大偏差·趋势斜率",
        "输出: (11, 40)\n每服务40维特征",
    ]),
    ("日志特征提取", C["green"], [
        "logts.csv + cluster_info.json\n(日志模板计数时序)",
        "模板→服务映射\n按服务聚合日志量",
        "特征计算\n日志量变化·Z-score\n熵变化·模板变化统计",
        "输出: (11, 8)\n每服务8维特征",
    ]),
    ("追踪特征提取", C["orange"], [
        "traces.csv / tracets_*.csv\n(spanID, 延迟, 状态码)",
        "服务名映射\n构建服务调用邻接矩阵",
        "特征计算\n延迟变化·错误率变化\nP99偏移·调用量变化",
        "输出: (11, 10)\n每服务10维特征\n+ 邻接矩阵 (11×11)",
    ]),
]

for ax, (title, color, steps) in zip(axes, pipelines):
    ax.set_xlim(0, 4); ax.set_ylim(-0.5, len(steps)*2.2 + 0.5)
    ax.axis("off")
    ax.set_title(title, fontsize=13, fontweight="bold", color=color, pad=10)

    for i, step in enumerate(steps):
        y = (len(steps) - 1 - i) * 2.2
        alpha = 0.3 + 0.2 * i
        box = FancyBboxPatch((0.2, y), 3.6, 1.6, boxstyle="round,pad=0.1",
                             facecolor=color, alpha=alpha, edgecolor=color, linewidth=1.5)
        ax.add_patch(box)
        ax.text(2.0, y + 0.8, step, ha="center", va="center", fontsize=8,
                color="white" if alpha > 0.5 else C["dark"])
        if i < len(steps) - 1:
            ax.annotate("", xy=(2.0, y), xytext=(2.0, y + 2.2 - 1.6 - 0.15),
                        arrowprops=dict(arrowstyle="->", color=color, lw=2))

fig.suptitle("多模态特征提取流程", fontsize=16, fontweight="bold", y=1.02)
plt.tight_layout()
fig.savefig(f"{OUT}/fig03_feature_extraction_pipeline.png")
plt.close()

# ============================================================
# fig04: 服务依赖拓扑图 (Online Boutique)
# ============================================================
print("Drawing fig04_service_topology...")
fig, ax = plt.subplots(figsize=(11, 8))
ax.set_xlim(-1, 11); ax.set_ylim(-1, 10); ax.axis("off")

nodes = {
    "frontend":       (5, 8.5, C["blue"]),
    "adservice":      (0.5, 6, C["gray"]),
    "productcatalog": (2.5, 5.5, C["green"]),
    "currency":       (5, 5.5, C["orange"]),
    "recommendation": (7.5, 5.5, C["purple"]),
    "cart":           (9.5, 6, C["teal"]),
    "checkout":       (5, 2.5, C["red"]),
    "shipping":       (1.5, 2.5, C["gray"]),
    "payment":        (3, 0.5, C["gold"]),
    "email":          (7, 0.5, C["green"]),
    "redis":          (9.5, 3, C["red"]),
}

for name, (x, y, color) in nodes.items():
    circle = plt.Circle((x, y), 0.55, color=color, zorder=5, alpha=0.85)
    ax.add_patch(circle)
    ax.text(x, y, name, ha="center", va="center", fontsize=7,
            fontweight="bold", color="white", zorder=6)

edges = [
    ("frontend", "adservice"), ("frontend", "productcatalog"),
    ("frontend", "currency"), ("frontend", "recommendation"),
    ("frontend", "cart"), ("frontend", "checkout"),
    ("recommendation", "productcatalog"),
    ("checkout", "currency"), ("checkout", "productcatalog"),
    ("checkout", "payment"), ("checkout", "email"),
    ("checkout", "shipping"),
    ("cart", "redis"),
]

for src, dst in edges:
    sx, sy, _ = nodes[src]
    dx, dy, _ = nodes[dst]
    ax.annotate("", xy=(dx, dy), xytext=(sx, sy),
                arrowprops=dict(arrowstyle="-|>", color="#666", lw=1.5,
                                connectionstyle="arc3,rad=0.1"))

# Legend: target services
target_svcs = ["checkout", "currency", "email", "productcatalog", "recommendation"]
for name, (x, y, color) in nodes.items():
    if name in target_svcs:
        ring = plt.Circle((x, y), 0.65, fill=False, edgecolor="red",
                           linewidth=2.5, linestyle="--", zorder=4)
        ax.add_patch(ring)

ax.plot([], [], 'o', color=C["blue"], markersize=10, label="微服务节点")
ax.plot([], [], 'o', color="white", markeredgecolor="red", markeredgewidth=2,
        markersize=10, linestyle="--", label="可注入故障的目标服务")
ax.legend(loc="lower left", fontsize=10, framealpha=0.9)
ax.set_title("Online Boutique 微服务调用拓扑图", fontsize=15, fontweight="bold", pad=15)
fig.savefig(f"{OUT}/fig04_service_topology.png")
plt.close()

# ============================================================
# fig05: 数据集规模对比
# ============================================================
print("Drawing fig05_dataset_overview...")
fig, ax = plt.subplots(figsize=(10, 5.5))

datasets = ["RE2-OB\n(Online Boutique)", "RE2-SS\n(Sock Shop)", "RE3-OB\n(Online Boutique)"]
categories = ["故障案例数", "目标服务数", "故障类型数", "数据模态数"]
data = np.array([
    [91, 90, 30],   # 案例数
    [5, 5, 4],      # 目标服务
    [6, 6, 5],      # 故障类型
    [3, 2, 3],      # 模态数
])

x = np.arange(len(datasets))
width = 0.18
colors = [C["blue"], C["green"], C["orange"], C["purple"]]
for i, (cat, color) in enumerate(zip(categories, colors)):
    bars = ax.bar(x + i*width - 1.5*width, data[i], width, label=cat, color=color, alpha=0.85)
    for bar, val in zip(bars, data[i]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                str(val), ha="center", va="bottom", fontsize=9, fontweight="bold")

ax.set_xticks(x); ax.set_xticklabels(datasets, fontsize=11)
ax.set_ylabel("数量", fontsize=12)
ax.legend(fontsize=10, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12))
ax.set_title("实验数据集规模对比", fontsize=15, fontweight="bold", pad=30)
ax.set_ylim(0, 105)
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(f"{OUT}/fig05_dataset_overview.png")
plt.close()

# ============================================================
# fig06: 各模态数据维度与规模统计
# ============================================================
print("Drawing fig06_data_modality_stats...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

# Left: Metrics category pie chart (RE2-OB)
cats = ["CPU\n(48)", "内存\n(107)", "网络\n(120)", "磁盘IO\n(47)", "Istio服务网格\n(95)", "其他\n(11)"]
sizes = [48, 107, 120, 47, 95, 11]
colors_pie = [C["red"], C["blue"], C["green"], C["orange"], C["purple"], C["gray"]]
wedges, texts, autotexts = ax1.pie(sizes, labels=cats, colors=colors_pie, autopct="%1.0f%%",
                                    startangle=90, pctdistance=0.78, textprops={"fontsize": 9})
for t in autotexts:
    t.set_fontsize(8)
ax1.set_title("RE2-OB 性能指标类别分布\n(共428维)", fontsize=13, fontweight="bold")

# Right: Modality scale comparison
modalities = ["Metrics\n(性能指标)", "Logs\n(系统日志)", "Traces\n(分布式追踪)"]
re2ob_rows = [1441, 171322, 391997]
re2ob_cols = [417, 9, 11]

x = np.arange(3)
bars1 = ax2.bar(x - 0.2, re2ob_rows, 0.35, label="行数(样本量)", color=C["blue"], alpha=0.85)
ax2_twin = ax2.twinx()
bars2 = ax2_twin.bar(x + 0.2, re2ob_cols, 0.35, label="列数(特征维度)", color=C["orange"], alpha=0.85)

ax2.set_xticks(x); ax2.set_xticklabels(modalities, fontsize=10)
ax2.set_ylabel("行数", fontsize=11, color=C["blue"])
ax2_twin.set_ylabel("列数", fontsize=11, color=C["orange"])
ax2.set_title("RE2-OB 各模态数据规模\n(单个故障案例)", fontsize=13, fontweight="bold")
ax2.spines[["top"]].set_visible(False)
ax2_twin.spines[["top"]].set_visible(False)

# Add value labels
for bar in bars1:
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
             f"{int(bar.get_height()):,}", ha="center", va="bottom", fontsize=8, color=C["blue"])
for bar in bars2:
    ax2_twin.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                  str(int(bar.get_height())), ha="center", va="bottom", fontsize=8, color=C["orange"])

lines1, labels1 = ax2.get_legend_handles_labels()
lines2, labels2 = ax2_twin.get_legend_handles_labels()
ax2.legend(lines1+lines2, labels1+labels2, fontsize=9, loc="upper left")

plt.tight_layout()
fig.savefig(f"{OUT}/fig06_data_modality_stats.png")
plt.close()

print("Part 1 done: fig01-fig06")
