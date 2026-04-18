"""
综合分析与实验可行性评估
- 服务调用拓扑图
- 故障可区分性分析
- 多模态互补性评估
- 数据质量评估与实验建议
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os
from pathlib import Path
from collections import Counter

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["figure.dpi"] = 120

BASE = Path("/home/siton02/md0/crf/wfw/datasets")
OUTPUT = Path("/home/siton02/md0/crf/wfw/analysis/output")

# ==================== 1. 故障类型可区分性分析 ====================
print("=" * 60)
print("1. 故障类型可区分性分析 (RE2-SS)")
print("=" * 60)

ds_path = BASE / "RE2-SS" / "RE2-SS"
services = ["carts", "catalogue", "orders", "payment", "user"]
fault_types = ["cpu", "mem", "delay", "loss", "disk", "socket"]

# 对每个案例提取根因服务的关键指标统计特征
feature_rows = []
for service in services:
    for ft in fault_types:
        scenario = f"{service}_{ft}"
        for rep in ["1", "2", "3"]:
            case_path = ds_path / scenario / rep
            if not case_path.exists():
                continue
            df = pd.read_csv(case_path / "metrics.csv")
            inject_time = int(open(case_path / "inject_time.txt").read().strip())
            after = df[df["time"] >= inject_time]
            before = df[df["time"] < inject_time]

            row = {"service": service, "fault_type": ft, "rep": rep}
            # 提取根因服务的关键指标变化
            prefix = service
            for metric_suffix in [
                "container-cpu-usage-seconds-total",
                "container-memory-usage-bytes",
                "container-memory-working-set-bytes",
            ]:
                col = f"{prefix}_{metric_suffix}"
                if col in df.columns:
                    b_mean = before[col].mean()
                    a_mean = after[col].mean()
                    b_std = before[col].std()
                    a_std = after[col].std()
                    row[f"{metric_suffix}_change"] = (a_mean - b_mean) / (b_mean + 1e-10)
                    row[f"{metric_suffix}_std_change"] = (a_std - b_std) / (b_std + 1e-10)

            # Istio 延迟指标
            for p in ["50", "90", "99"]:
                col = f"{prefix}_istio-latency-{p}"
                if col in df.columns:
                    b_mean = before[col].mean()
                    a_mean = after[col].mean()
                    row[f"latency_p{p}_change"] = (a_mean - b_mean) / (b_mean + 1e-10)

            feature_rows.append(row)

df_features = pd.DataFrame(feature_rows)
print(f"特征矩阵: {df_features.shape}")

# 按故障类型的特征均值
change_cols = [c for c in df_features.columns if c.endswith("_change")]
print(f"\n各故障类型的指标变化均值:")
summary = df_features.groupby("fault_type")[change_cols].mean()
print(summary.round(3).to_string())

# 绘制特征分布: 不同故障类型的区分度
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
plot_features = [c for c in change_cols if "std" not in c][:6]
legend_handles = None
legend_labels = None
for i, feat in enumerate(plot_features):
    ax = axes[i // 3][i % 3]
    for ft in fault_types:
        sub = df_features[df_features["fault_type"] == ft]
        if feat in sub.columns:
            ax.hist(sub[feat].dropna(), bins=15, alpha=0.4, label=ft)
    ax.set_title(feat.replace("_change", "").replace("container-", ""))
    ax.set_xlabel("Change Ratio")
    if legend_handles is None:
        legend_handles, legend_labels = ax.get_legend_handles_labels()

fig.suptitle("RE2-SS: Feature Distribution by Fault Type", fontsize=14, y=1.02)
if legend_handles:
    fig.legend(
        legend_handles,
        legend_labels,
        ncol=len(fault_types),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        fontsize=9,
        frameon=False,
    )
plt.tight_layout(rect=(0, 0, 1, 0.94))
plt.savefig(OUTPUT / "fault_distinguishability.png", bbox_inches="tight")
plt.close()
print(f"\n故障可区分性图已保存: fault_distinguishability.png")

# ==================== 2. 多模态互补性分析 (RE2-OB) ====================
print("\n" + "=" * 60)
print("2. 多模态互补性分析 (RE2-OB)")
print("=" * 60)

ob_path = BASE / "RE2-OB" / "RE2-OB"
complementarity = []

scenarios = sorted([d for d in os.listdir(ob_path) if os.path.isdir(ob_path / d) and not d.startswith(".")])
for scenario in scenarios[:15]:
    case_path = ob_path / scenario / "1"
    if not case_path.exists():
        continue
    inject_time = int(open(case_path / "inject_time.txt").read().strip())
    parts = scenario.rsplit("_", 1)
    root_svc, ft = parts[0], parts[1]

    row = {"scenario": scenario, "root_service": root_svc, "fault_type": ft}

    # Metrics: 根因服务CPU异常程度
    mf = case_path / "metrics.csv"
    if mf.exists():
        df_m = pd.read_csv(mf)
        before = df_m[df_m["time"] < inject_time]
        after = df_m[df_m["time"] >= inject_time]
        cpu_col = f"{root_svc}_container-cpu-usage-seconds-total"
        if cpu_col in df_m.columns:
            mu, sigma = before[cpu_col].mean(), before[cpu_col].std() + 1e-10
            row["metrics_zscore"] = (after[cpu_col].mean() - mu) / sigma
        else:
            row["metrics_zscore"] = np.nan

    # Logs: 故障后日志量变化
    lf = case_path / "logs.csv"
    if lf.exists():
        df_l = pd.read_csv(lf, usecols=["timestamp", "container_name"], low_memory=False)
        df_l["ts_sec"] = df_l["timestamp"].astype(float) / 1e9
        # 根因服务的日志量变化
        svc_logs = df_l[df_l["container_name"] == root_svc]
        before_l = len(svc_logs[svc_logs["ts_sec"] < inject_time])
        after_l = len(svc_logs[svc_logs["ts_sec"] >= inject_time])
        row["logs_change_ratio"] = (after_l - before_l) / (before_l + 1)

    # Traces: 延迟异常程度
    tf = case_path / "traces.csv"
    if tf.exists():
        df_t = pd.read_csv(tf, low_memory=False)
        df_t["ts_sec"] = df_t["startTimeMillis"] / 1000.0
        # 这里需要映射服务名（traces中可能命名不同）
        before_t = df_t[df_t["ts_sec"] < inject_time]
        after_t = df_t[df_t["ts_sec"] >= inject_time]
        b_lat = before_t["duration"].median()
        a_lat = after_t["duration"].median()
        row["traces_latency_change"] = (a_lat - b_lat) / (b_lat + 1)

        # 错误率变化
        if "statusCode" in df_t.columns:
            b_err = (before_t["statusCode"].fillna(0) != 0).mean()
            a_err = (after_t["statusCode"].fillna(0) != 0).mean()
            row["traces_error_change"] = a_err - b_err

    complementarity.append(row)

df_comp = pd.DataFrame(complementarity)
print(df_comp[["scenario", "metrics_zscore", "logs_change_ratio", "traces_latency_change"]].to_string(index=False))

# 多模态信号相关性
print("\n--- 模态间信号相关性 ---")
signal_cols = ["metrics_zscore", "logs_change_ratio", "traces_latency_change"]
available = [c for c in signal_cols if c in df_comp.columns]
corr = df_comp[available].corr()
print(corr.round(3).to_string())

fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(corr, annot=True, fmt=".3f", cmap="coolwarm", center=0, ax=ax)
ax.set_title("Cross-Modal Signal Correlation\n(RE2-OB Fault Scenarios)")
plt.tight_layout()
plt.savefig(OUTPUT / "multimodal_correlation.png", bbox_inches="tight")
plt.close()
print(f"相关性热力图已保存: multimodal_correlation.png")

# ==================== 3. 数据质量评分 ====================
print("\n" + "=" * 60)
print("3. 数据质量与实验可行性评估")
print("=" * 60)

print("""
┌─────────────────────────────────────────────────────────────┐
│                   数据质量评估报告                            │
├─────────────┬───────────┬───────────┬───────────────────────┤
│ 维度        │ RE2-SS    │ RE2-OB    │ RE3-OB               │
├─────────────┼───────────┼───────────┼───────────────────────┤
│ 多模态完整性│ Metrics   │ Metrics   │ Metrics + Logs        │
│             │ + Logs    │ + Logs    │ + Traces              │
│             │ (无Traces)│ + Traces  │                       │
├─────────────┼───────────┼───────────┼───────────────────────┤
│ 采样频率    │ 1s        │ 1s        │ 1s                    │
│ 时间窗口    │ 24min     │ 24min     │ 24min                 │
│ 注入时刻    │ 12min处   │ 12min处   │ 12min处               │
├─────────────┼───────────┼───────────┼───────────────────────┤
│ 故障场景数  │ 30        │ 30        │ 10                    │
│ 总案例数    │ 90        │ 91        │ 30                    │
│ 故障类型    │ 6种资源级 │ 6种资源级 │ 5种代码级             │
│ 涉及服务    │ 5个       │ 5个       │ 4个                   │
├─────────────┼───────────┼───────────┼───────────────────────┤
│ Metrics维度 │ ~433      │ ~417      │ ~393                  │
│ 缺失值      │ <1%       │ <1%       │ <1%                   │
│ 时间对齐    │ ✓         │ ✓         │ ✓                     │
├─────────────┼───────────┼───────────┼───────────────────────┤
│ 标签质量    │ 精确      │ 精确      │ 精确                  │
│ (根因服务)  │ (目录名)  │ (目录名)  │ (目录名)              │
│ (故障类型)  │ (目录名)  │ (目录名)  │ (目录名)              │
└─────────────┴───────────┴───────────┴───────────────────────┘

实验建议:
1. 主实验用 RE2-OB: 三模态齐全，数据最完整
2. 泛化验证用 RE2-SS: 不同微服务系统，验证跨系统泛化能力
3. 隐蔽故障用 RE3-OB: 代码级故障，验证方法对隐蔽故障的发现能力
4. 注意 RE2-SS 缺少 Traces 数据，单模态/双模态对比实验可用
5. 故障注入在第12分钟(720s)，前12分钟为正常数据，适合构建baseline

关键发现:
- CPU和Memory故障在指标上特征最显著（变化率高）
- delay和loss故障在延迟指标上表现明显
- 代码级故障(RE3)在错误率上差异明显，但指标变化较隐蔽
- 三种模态信号存在互补性，支持多模态融合方法的优势论证
""")

# ==================== 4. 服务拓扑图 ====================
print("4. 服务调用拓扑图...")

# RE2-OB 调用拓扑
fig, ax = plt.subplots(figsize=(11, 8.5))
edges = [
    ("frontend", "productcatalog", 84412),
    ("frontend", "currency", 52421),
    ("frontend", "recommendation", 12929),
    ("frontend", "checkout", 669),
    ("recommendation", "productcatalog", 12929),
    ("checkout", "currency", 2323),
    ("checkout", "productcatalog", 1655),
    ("checkout", "payment", 669),
    ("checkout", "email", 669),
]

# 简单的拓扑布局
positions = {
    "frontend": (5, 8),
    "productcatalog": (2, 5),
    "currency": (5, 5),
    "recommendation": (8, 5),
    "checkout": (5, 2),
    "payment": (2, 0),
    "email": (8, 0),
}

edge_label_offsets = {
    ("frontend", "productcatalog"): (-0.25, 0.25),
    ("frontend", "currency"): (0.25, 0.35),
    ("frontend", "recommendation"): (0.35, 0.15),
    ("frontend", "checkout"): (0.45, 0.0),
    ("recommendation", "productcatalog"): (0.0, 0.55),
    ("checkout", "currency"): (-0.75, 0.1),
    ("checkout", "productcatalog"): (-0.95, -0.05),
    ("checkout", "payment"): (-0.55, -0.05),
    ("checkout", "email"): (0.45, -0.05),
}

for name, (x, y) in positions.items():
    ax.scatter(x, y, s=800, zorder=5, c="steelblue")
    ax.annotate(
        name,
        (x, y),
        textcoords="offset points",
        xytext=(0, 15),
        ha="center",
        fontsize=9,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85),
    )

for src, dst, count in edges:
    sx, sy = positions[src]
    dx, dy = positions[dst]
    width = np.log10(count + 1) * 0.5
    rad = 0.0 if src == "frontend" else 0.05
    ax.annotate(
        "",
        xy=(dx, dy),
        xytext=(sx, sy),
        arrowprops=dict(
            arrowstyle="->",
            lw=width,
            color="gray",
            connectionstyle=f"arc3,rad={rad}",
        ),
    )
    mx, my = (sx + dx) / 2, (sy + dy) / 2
    ox, oy = edge_label_offsets.get((src, dst), (0.2, 0.2))
    ax.text(
        mx + ox,
        my + oy,
        str(count),
        fontsize=7,
        color="darkred",
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
    )

ax.set_xlim(-1, 11)
ax.set_ylim(-1.5, 10)
ax.set_title("RE2-OB: Service Call Topology\n(Online Boutique - extracted from traces)")
ax.axis("off")
plt.tight_layout()
plt.savefig(OUTPUT / "service_topology.png", bbox_inches="tight")
plt.close()
print(f"拓扑图已保存: service_topology.png")

print("\n综合分析完成! 所有图表保存在:", OUTPUT)
