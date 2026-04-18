"""第五章 实验结果与分析 图表 (fig10-fig19)"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import json
import seaborn as sns
import pandas as pd
from pathlib import Path

plt.rcParams.update({
    "font.family": "Noto Sans CJK JP",
    "font.size": 11,
    "axes.unicode_minus": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    
})

OUT = Path("/home/siton02/md0/crf/wfw/figures")
OUT.mkdir(exist_ok=True)
BASE = Path("/home/siton02/md0/crf/wfw/datasets")
RE2OB = BASE / "RE2-OB" / "RE2-OB"
RE2SS = BASE / "RE2-SS" / "RE2-SS"
RE3OB = BASE / "RE3-OB" / "RE3-OB"
C = {
    "blue": "#4472C4", "orange": "#ED7D31", "green": "#70AD47",
    "red": "#C0504D", "purple": "#7030A0", "teal": "#00B0F0",
    "gray": "#A5A5A5", "gold": "#FFC000", "dark": "#333333",
}

# Load results
with open("/home/siton02/md0/crf/wfw/results/re2ob_results.json") as f:
    main_results = json.load(f)
with open("/home/siton02/md0/crf/wfw/results/ablation_results.json") as f:
    ablation_results = json.load(f)


def compute_multimodal_correlation(limit=15):
    rows = []
    scenarios = sorted(d.name for d in RE2OB.iterdir() if d.is_dir())[:limit]
    for scenario in scenarios:
        case_path = RE2OB / scenario / "1"
        if not case_path.exists():
            continue

        inject_time = int((case_path / "inject_time.txt").read_text().strip())
        root_svc, fault_type = scenario.rsplit("_", 1)
        row = {"scenario": scenario, "root_service": root_svc, "fault_type": fault_type}

        mf = case_path / "metrics.csv"
        if mf.exists():
            df_m = pd.read_csv(mf)
            before = df_m[df_m["time"] < inject_time]
            after = df_m[df_m["time"] >= inject_time]
            cpu_col = f"{root_svc}_container-cpu-usage-seconds-total"
            if cpu_col in df_m.columns:
                mu = before[cpu_col].mean()
                sigma = before[cpu_col].std() + 1e-10
                row["metrics_zscore"] = (after[cpu_col].mean() - mu) / sigma

        lf = case_path / "logs.csv"
        if lf.exists():
            df_l = pd.read_csv(lf, usecols=["timestamp", "container_name"], low_memory=False)
            df_l["ts_sec"] = df_l["timestamp"].astype(float) / 1e9
            svc_logs = df_l[df_l["container_name"] == root_svc]
            before_l = len(svc_logs[svc_logs["ts_sec"] < inject_time])
            after_l = len(svc_logs[svc_logs["ts_sec"] >= inject_time])
            row["logs_change_ratio"] = (after_l - before_l) / (before_l + 1)

        tf = case_path / "traces.csv"
        if tf.exists():
            df_t = pd.read_csv(tf, low_memory=False)
            df_t["ts_sec"] = df_t["startTimeMillis"] / 1000.0
            before_t = df_t[df_t["ts_sec"] < inject_time]
            after_t = df_t[df_t["ts_sec"] >= inject_time]
            b_lat = before_t["duration"].median()
            a_lat = after_t["duration"].median()
            row["traces_latency_change"] = (a_lat - b_lat) / (b_lat + 1)

        rows.append(row)

    df = pd.DataFrame(rows)
    signal_cols = ["metrics_zscore", "logs_change_ratio", "traces_latency_change"]
    return df[signal_cols].corr()


def compute_metrics_change_summary():
    services = ["carts", "catalogue", "orders", "payment", "user"]
    fault_types = ["cpu", "delay", "disk", "loss", "mem", "socket"]
    feature_rows = []

    for service in services:
        for fault_type in fault_types:
            scenario = f"{service}_{fault_type}"
            for rep in ["1", "2", "3"]:
                case_path = RE2SS / scenario / rep
                if not case_path.exists():
                    continue

                df = pd.read_csv(case_path / "metrics.csv")
                inject_time = int((case_path / "inject_time.txt").read_text().strip())
                before = df[df["time"] < inject_time]
                after = df[df["time"] >= inject_time]
                row = {"service": service, "fault_type": fault_type, "rep": rep}

                for metric_suffix in [
                    "container-cpu-usage-seconds-total",
                    "container-memory-usage-bytes",
                ]:
                    col = f"{service}_{metric_suffix}"
                    if col in df.columns:
                        b_mean = before[col].mean()
                        a_mean = after[col].mean()
                        row[f"{metric_suffix}_change"] = (a_mean - b_mean) / (b_mean + 1e-10)

                for p in ["50", "99"]:
                    col = f"{service}_istio-latency-{p}"
                    if col in df.columns:
                        b_mean = before[col].mean()
                        a_mean = after[col].mean()
                        row[f"latency_p{p}_change"] = (a_mean - b_mean) / (b_mean + 1e-10)

                feature_rows.append(row)

    df = pd.DataFrame(feature_rows)
    return df.groupby("fault_type").mean(numeric_only=True)


def compute_re3_error_rates():
    rows = []
    scenarios = sorted(d.name for d in RE3OB.iterdir() if d.is_dir())
    for scenario in scenarios:
        case_path = RE3OB / scenario / "1"
        tf = case_path / "traces.csv"
        if not tf.exists():
            continue

        df_t = pd.read_csv(tf, low_memory=False)
        inject_time = int((case_path / "inject_time.txt").read_text().strip())
        df_t["ts_sec"] = df_t["startTimeMillis"] / 1000.0
        after = df_t[df_t["ts_sec"] >= inject_time]
        error_spans = after[after["statusCode"] != 0] if "statusCode" in after.columns else pd.DataFrame()
        service, fault_code = scenario.rsplit("_", 1)
        rows.append(
            {
                "scenario": scenario,
                "service": service,
                "fault_code": fault_code,
                "error_rate": len(error_spans) / (len(after) + 1) * 100,
            }
        )

    return pd.DataFrame(rows)

# ============================================================
# fig10: 主实验根因定位对比
# ============================================================
print("Drawing fig10_main_results_bar...")
methods = ["RandomWalk", "MetricsOnly", "LogsOnly", "TracesOnly",
           "ConcatFusion-MLP", "ConcatFusion-GNN", "MMRCA-NoGNN", "MMRCA"]
short_names = ["RandomWalk\n(无监督)", "Metrics\nOnly", "Logs\nOnly", "Traces\nOnly",
               "Concat\nMLP", "Concat\nGNN", "MMRCA\nNoGNN", "MMRCA\n(本文)"]
bar_colors = [C["gray"], C["blue"], C["green"], C["orange"],
              C["teal"], C["purple"], C["gold"], C["red"]]

fig, ax = plt.subplots(figsize=(14, 6))
x = np.arange(len(methods))
width = 0.25

metrics_to_plot = [("A@1", -width, "A@1 (%)"), ("A@3", 0, "A@3 (%)"), ("A@5", width, "A@5 (%)")]
group_colors = [C["blue"], C["orange"], C["green"]]

for (metric, offset, label), gc in zip(metrics_to_plot, group_colors):
    vals = []
    errs = []
    for m in methods:
        r = main_results[m]
        vals.append(r["avg"][metric])
        errs.append(r["std"].get(metric, 0))
    bars = ax.bar(x + offset, vals, width, yerr=errs, label=label, color=gc,
                  alpha=0.85, capsize=3, error_kw={"linewidth": 1})

ax.set_xticks(x)
ax.set_xticklabels(short_names, fontsize=9)
ax.set_ylabel("准确率 (%)", fontsize=12)
ax.set_ylim(0, 115)
ax.legend(fontsize=10, ncol=3, loc="upper left")
ax.set_title("RE2-OB 根因服务定位准确率对比", fontsize=15, fontweight="bold")
ax.spines[["top", "right"]].set_visible(False)
ax.axhline(y=100, color="#ddd", linewidth=0.5)
fig.savefig(OUT / "fig10_main_results_bar.png", bbox_inches="tight")
plt.close()

# ============================================================
# fig11: 故障类型分类准确率对比
# ============================================================
print("Drawing fig11_ft_accuracy_comparison...")
fig, ax = plt.subplots(figsize=(12, 5.5))

ft_methods = ["MetricsOnly", "LogsOnly", "TracesOnly",
              "ConcatFusion-MLP", "ConcatFusion-GNN", "MMRCA-NoGNN", "MMRCA"]
ft_short = ["Metrics\nOnly", "Logs\nOnly", "Traces\nOnly",
            "Concat\nMLP", "Concat\nGNN", "MMRCA\nNoGNN", "MMRCA\n(本文)"]
ft_colors = [C["blue"], C["green"], C["orange"], C["teal"], C["purple"], C["gold"], C["red"]]

x = np.arange(len(ft_methods))
ft_acc_vals = [main_results[m]["avg"]["FT_Acc"] for m in ft_methods]
ft_acc_errs = [main_results[m]["std"]["FT_Acc"] for m in ft_methods]
ft_f1_vals = [main_results[m]["avg"]["FT_F1"] for m in ft_methods]
ft_f1_errs = [main_results[m]["std"]["FT_F1"] for m in ft_methods]

bars1 = ax.bar(x - 0.18, ft_acc_vals, 0.32, yerr=ft_acc_errs, label="FT Accuracy (%)",
               color=ft_colors, alpha=0.85, capsize=3, edgecolor="white", linewidth=1)
bars2 = ax.bar(x + 0.18, ft_f1_vals, 0.32, yerr=ft_f1_errs, label="FT Macro-F1 (%)",
               color=ft_colors, alpha=0.45, capsize=3, edgecolor=ft_colors, linewidth=1.5,
               hatch="//")

for bar, val in zip(bars1, ft_acc_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
            f"{val:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

ax.set_xticks(x); ax.set_xticklabels(ft_short, fontsize=9)
ax.set_ylabel("准确率 (%)", fontsize=12)
ax.set_ylim(0, 105)
ax.legend(fontsize=10, ncol=2)
ax.set_title("RE2-OB 故障类型分类准确率对比", fontsize=15, fontweight="bold")
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(OUT / "fig11_ft_accuracy_comparison.png", bbox_inches="tight")
plt.close()

# ============================================================
# fig12: 模态消融实验
# ============================================================
print("Drawing fig12_modality_ablation...")
fig, ax = plt.subplots(figsize=(11, 6))

combos = ["M", "L", "T", "M+L", "M+T", "L+T", "M+L+T"]
combo_labels = ["仅指标\n(M)", "仅日志\n(L)", "仅追踪\n(T)",
                "指标+日志\n(M+L)", "指标+追踪\n(M+T)", "日志+追踪\n(L+T)",
                "三模态\n(M+L+T)"]

# Collect data
combo_sources = {
    "M": main_results["MetricsOnly"]["avg"],
    "L": main_results["LogsOnly"]["avg"],
    "T": main_results["TracesOnly"]["avg"],
    "M+L": ablation_results["ablation"]["M+L"]["avg"],
    "M+T": ablation_results["ablation"]["M+T"]["avg"],
    "L+T": ablation_results["ablation"]["L+T"]["avg"],
    "M+L+T": main_results["MMRCA"]["avg"],
}
a1_vals = [combo_sources[c]["A@1"] for c in combos]
ft_vals = [combo_sources[c]["FT_Acc"] for c in combos]
combo_colors = [C["blue"], C["green"], C["orange"], "#5BA3CF", "#B87333", "#7BC47B", C["red"]]

x = np.arange(len(combos))
bars1 = ax.bar(x - 0.18, a1_vals, 0.32, label="A@1 (根因定位)", color=combo_colors, alpha=0.85,
               edgecolor="white", linewidth=1)
bars2 = ax.bar(x + 0.18, ft_vals, 0.32, label="FT_Acc (类型分类)", color=combo_colors, alpha=0.45,
               hatch="//", edgecolor=combo_colors, linewidth=1.5)

for bar, val in zip(bars1, a1_vals):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1,
            f"{val:.1f}", ha="center", fontsize=8, fontweight="bold")
for bar, val in zip(bars2, ft_vals):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1,
            f"{val:.1f}", ha="center", fontsize=8)

ax.set_xticks(x); ax.set_xticklabels(combo_labels, fontsize=9)
ax.set_ylabel("准确率 (%)", fontsize=12)
ax.set_ylim(0, 115)
ax.legend(fontsize=10, ncol=2)
ax.set_title("模态消融实验: 不同模态组合的定位与分类性能", fontsize=14, fontweight="bold")
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(OUT / "fig12_modality_ablation.png", bbox_inches="tight")
plt.close()

# ============================================================
# fig13: 各故障类型定位准确率 (雷达图)
# ============================================================
print("Drawing fig13_per_fault_type...")
fig = plt.figure(figsize=(13, 5.5))
ax1 = fig.add_subplot(121)

# Left: bar chart
fault_types = ["cpu", "delay", "disk", "loss", "mem", "socket"]
fault_labels = ["CPU\n压力", "网络\n延迟", "磁盘\nIO", "网络\n丢包", "内存\n泄漏", "Socket\n异常"]
per_fault_type = ablation_results["per_fault_type"]
per_ft_acc = [per_fault_type[ft] for ft in fault_types]
ft_colors = [C["red"], C["orange"], C["purple"], C["teal"], C["blue"], C["green"]]

bars = ax1.bar(fault_labels, per_ft_acc, color=ft_colors, alpha=0.85, edgecolor="white", linewidth=1.5)
for bar, val in zip(bars, per_ft_acc):
    ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1,
             f"{val:.1f}%", ha="center", fontsize=10, fontweight="bold")
ax1.set_ylim(0, 115)
ax1.set_ylabel("A@1 准确率 (%)", fontsize=12)
ax1.set_title("MMRCA各故障类型定位准确率", fontsize=13, fontweight="bold")
ax1.spines[["top", "right"]].set_visible(False)
ax1.axhline(y=100, color="#ccc", linewidth=0.8, linestyle="--")

# Right: radar chart
angles = np.linspace(0, 2*np.pi, len(fault_types), endpoint=False).tolist()
angles += angles[:1]

ax2 = fig.add_subplot(122, polar=True)
vals_radar = per_ft_acc + [per_ft_acc[0]]
ax2.fill(angles, vals_radar, color=C["red"], alpha=0.2)
ax2.plot(angles, vals_radar, color=C["red"], linewidth=2, marker="o", markersize=6)
ax2.set_xticks(angles[:-1])
ax2.set_xticklabels(fault_labels, fontsize=9)
ax2.set_ylim(0, 110)
ax2.set_title("故障类型雷达图", fontsize=13, fontweight="bold", pad=20)

plt.tight_layout()
fig.savefig(OUT / "fig13_per_fault_type.png", bbox_inches="tight")
plt.close()

# ============================================================
# fig14: 故障传播热力图
# ============================================================
print("Drawing fig14_fault_propagation_heatmap...")
# Recompute from data
services = ["carts", "catalogue", "orders", "payment", "user"]
prop_matrix = np.zeros((5, 5))

for i, root_svc in enumerate(services):
    case_path = RE2SS / f"{root_svc}_cpu" / "1"
    if not case_path.exists():
        continue
    df = pd.read_csv(case_path / "metrics.csv")
    inject_time = int(open(case_path / "inject_time.txt").read().strip())
    before = df[df["time"] < inject_time]
    after = df[df["time"] >= inject_time]
    for j, obs_svc in enumerate(services):
        col = f"{obs_svc}_container-cpu-usage-seconds-total"
        if col in df.columns:
            mu = before[col].mean()
            sigma = before[col].std() + 1e-10
            prop_matrix[i, j] = (after[col].mean() - mu) / sigma

fig, ax = plt.subplots(figsize=(8, 6.5))
svc_labels = ["carts", "catalogue", "orders", "payment", "user"]
sns.heatmap(prop_matrix, annot=True, fmt=".1f", cmap="YlOrRd",
            xticklabels=svc_labels, yticklabels=svc_labels, ax=ax,
            cbar_kws={"label": "异常Z-score"}, linewidths=0.5, linecolor="white")
ax.set_xlabel("观测服务", fontsize=12)
ax.set_ylabel("根因服务", fontsize=12)
ax.set_title("CPU故障传播热力图\n(行=故障注入服务, 列=观测服务的CPU异常程度)",
             fontsize=13, fontweight="bold")
fig.savefig(OUT / "fig14_fault_propagation_heatmap.png", bbox_inches="tight")
plt.close()

# ============================================================
# fig15: 多模态信号相关性
# ============================================================
print("Drawing fig15_multimodal_correlation...")
corr_matrix = compute_multimodal_correlation().values
fig, ax = plt.subplots(figsize=(6.5, 5.5))
modal_labels = ["性能指标\n(Metrics)", "系统日志\n(Logs)", "分布式追踪\n(Traces)"]
sns.heatmap(corr_matrix, annot=True, fmt=".3f", cmap="coolwarm", center=0,
            xticklabels=modal_labels, yticklabels=modal_labels, ax=ax,
            vmin=-1, vmax=1, linewidths=1, linecolor="white",
            cbar_kws={"label": "Pearson相关系数"})
ax.set_title("多模态故障信号相关性\n(RE2-OB 15个故障场景)", fontsize=13, fontweight="bold")
fig.savefig(OUT / "fig15_multimodal_correlation.png", bbox_inches="tight")
plt.close()

# ============================================================
# fig16: 不同故障类型的指标变化热力图
# ============================================================
print("Drawing fig16_metrics_change_heatmap...")
metric_cats = ["CPU使用率\n变化倍数", "内存使用量\n变化倍数", "P50延迟\n变化倍数", "P99延迟\n变化倍数"]
ft_names = ["cpu", "delay", "disk", "loss", "mem", "socket"]
change_summary = compute_metrics_change_summary().reindex(ft_names)
data_arr = change_summary[
    [
        "container-cpu-usage-seconds-total_change",
        "container-memory-usage-bytes_change",
        "latency_p50_change",
        "latency_p99_change",
    ]
].to_numpy()

fig, ax = plt.subplots(figsize=(9, 6))
sns.heatmap(data_arr, annot=True, fmt=".1f", cmap="RdYlBu_r", center=0,
            xticklabels=metric_cats, yticklabels=[f.upper() for f in ft_names],
            ax=ax, linewidths=0.5, linecolor="white",
            cbar_kws={"label": "变化倍数"})
ax.set_xlabel("指标类别", fontsize=12)
ax.set_ylabel("故障类型", fontsize=12)
ax.set_title("不同故障类型的关键指标变化倍数\n(故障后均值/故障前均值 - 1)",
             fontsize=13, fontweight="bold")
fig.savefig(OUT / "fig16_metrics_change_heatmap.png", bbox_inches="tight")
plt.close()

# ============================================================
# fig17: RE3-OB代码级故障错误率
# ============================================================
print("Drawing fig17_re3_error_rate...")
df_re3 = compute_re3_error_rates()
label_map = {
    "adservice": "ad",
    "cartservice": "cart",
    "currencyservice": "currency",
    "emailservice": "email",
}
re3_scenarios = [f"{label_map.get(svc, svc)}\n{fault}" for svc, fault in zip(df_re3["service"], df_re3["fault_code"])]
re3_err_rates = df_re3["error_rate"].tolist()

fig, ax = plt.subplots(figsize=(12, 5))
service_colors = {
    "adservice": C["orange"],
    "cartservice": C["teal"],
    "currencyservice": C["red"],
    "emailservice": C["green"],
}
colors = [service_colors[svc] for svc in df_re3["service"]]
bars = ax.bar(re3_scenarios, re3_err_rates, color=colors, alpha=0.85, edgecolor="white", linewidth=1)
for bar, val in zip(bars, re3_err_rates):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
            f"{val:.1f}%", ha="center", fontsize=9, fontweight="bold")

ax.set_ylabel("故障注入后错误率 (%)", fontsize=12)
ax.set_title("RE3-OB 代码级故障: 各场景追踪数据错误率", fontsize=14, fontweight="bold")
ax.spines[["top", "right"]].set_visible(False)
ax.set_ylim(0, 34)

# Highlight highest error-rate scenario
max_idx = int(df_re3["error_rate"].idxmax())
max_x = list(df_re3.index).index(max_idx)
max_y = df_re3.loc[max_idx, "error_rate"]
ax.annotate(
    "错误率最高的代码级故障场景",
    xy=(max_x, max_y),
    xytext=(6.0, 31.2),
    textcoords="data",
    fontsize=10,
    color=C["red"],
    fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C["red"], alpha=0.9),
    arrowprops=dict(arrowstyle="->", color=C["red"], lw=1.5),
)
fig.savefig(OUT / "fig17_re3_error_rate.png", bbox_inches="tight")
plt.close()

# ============================================================
# fig18: 泛化实验对比
# ============================================================
print("Drawing fig18_generalization_results...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

# Left: A@1 comparison
datasets_exp = ["RE2-OB\n(资源级故障)", "RE3-OB\n(代码级故障)"]
mmrca_a1 = [
    main_results["MMRCA"]["avg"]["A@1"],
    ablation_results["generalization"]["MMRCA-RE3"]["avg"]["A@1"],
]
metrics_a1 = [
    main_results["MetricsOnly"]["avg"]["A@1"],
    ablation_results["generalization"]["MetricsOnly-RE3"]["avg"]["A@1"],
]
x = np.arange(2)
ax1.bar(x-0.15, mmrca_a1, 0.28, label="MMRCA (本文)", color=C["red"], alpha=0.85)
ax1.bar(x+0.15, metrics_a1, 0.28, label="MetricsOnly", color=C["blue"], alpha=0.85)
for i in range(2):
    ax1.text(i-0.15, mmrca_a1[i]+1, f"{mmrca_a1[i]:.1f}%", ha="center", fontsize=10, fontweight="bold")
    ax1.text(i+0.15, metrics_a1[i]+1, f"{metrics_a1[i]:.1f}%", ha="center", fontsize=10)
ax1.set_xticks(x); ax1.set_xticklabels(datasets_exp, fontsize=11)
ax1.set_ylim(0, 115); ax1.set_ylabel("A@1 (%)", fontsize=12)
ax1.set_title("根因定位准确率", fontsize=13, fontweight="bold")
ax1.legend(fontsize=10); ax1.spines[["top", "right"]].set_visible(False)

# Right: FT_Acc comparison
mmrca_ft = [
    main_results["MMRCA"]["avg"]["FT_Acc"],
    ablation_results["generalization"]["MMRCA-RE3"]["avg"]["FT_Acc"],
]
metrics_ft = [
    main_results["MetricsOnly"]["avg"]["FT_Acc"],
    ablation_results["generalization"]["MetricsOnly-RE3"]["avg"]["FT_Acc"],
]
ax2.bar(x-0.15, mmrca_ft, 0.28, label="MMRCA (本文)", color=C["red"], alpha=0.85)
ax2.bar(x+0.15, metrics_ft, 0.28, label="MetricsOnly", color=C["blue"], alpha=0.85)
for i in range(2):
    ax2.text(i-0.15, mmrca_ft[i]+1, f"{mmrca_ft[i]:.1f}%", ha="center", fontsize=10, fontweight="bold")
    ax2.text(i+0.15, metrics_ft[i]+1, f"{metrics_ft[i]:.1f}%", ha="center", fontsize=10)
ax2.set_xticks(x); ax2.set_xticklabels(datasets_exp, fontsize=11)
ax2.set_ylim(0, 100); ax2.set_ylabel("FT_Acc (%)", fontsize=12)
ax2.set_title("故障类型分类准确率", fontsize=13, fontweight="bold")
ax2.legend(fontsize=10); ax2.spines[["top", "right"]].set_visible(False)

fig.suptitle("跨数据集泛化实验对比", fontsize=15, fontweight="bold", y=1.03)
plt.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(OUT / "fig18_generalization_results.png", bbox_inches="tight")
plt.close()

# ============================================================
# fig19: 综合性能雷达图
# ============================================================
print("Drawing fig19_comprehensive_radar...")
fig = plt.figure(figsize=(10, 8))

# 5 dimensions
dims = ["A@1", "A@3", "MRR×100", "FT_Acc", "FT_F1"]
angles = np.linspace(0, 2*np.pi, len(dims), endpoint=False).tolist()
angles += angles[:1]

methods_radar = {
    "MetricsOnly": (
        [
            main_results["MetricsOnly"]["avg"]["A@1"],
            main_results["MetricsOnly"]["avg"]["A@3"],
            main_results["MetricsOnly"]["avg"]["MRR"] * 100,
            main_results["MetricsOnly"]["avg"]["FT_Acc"],
            main_results["MetricsOnly"]["avg"]["FT_F1"],
        ],
        C["blue"],
    ),
    "ConcatFusion-MLP": (
        [
            main_results["ConcatFusion-MLP"]["avg"]["A@1"],
            main_results["ConcatFusion-MLP"]["avg"]["A@3"],
            main_results["ConcatFusion-MLP"]["avg"]["MRR"] * 100,
            main_results["ConcatFusion-MLP"]["avg"]["FT_Acc"],
            main_results["ConcatFusion-MLP"]["avg"]["FT_F1"],
        ],
        C["teal"],
    ),
    "ConcatFusion-GNN": (
        [
            main_results["ConcatFusion-GNN"]["avg"]["A@1"],
            main_results["ConcatFusion-GNN"]["avg"]["A@3"],
            main_results["ConcatFusion-GNN"]["avg"]["MRR"] * 100,
            main_results["ConcatFusion-GNN"]["avg"]["FT_Acc"],
            main_results["ConcatFusion-GNN"]["avg"]["FT_F1"],
        ],
        C["purple"],
    ),
    "MMRCA-NoGNN": (
        [
            main_results["MMRCA-NoGNN"]["avg"]["A@1"],
            main_results["MMRCA-NoGNN"]["avg"]["A@3"],
            main_results["MMRCA-NoGNN"]["avg"]["MRR"] * 100,
            main_results["MMRCA-NoGNN"]["avg"]["FT_Acc"],
            main_results["MMRCA-NoGNN"]["avg"]["FT_F1"],
        ],
        C["gold"],
    ),
    "MMRCA (本文)": (
        [
            main_results["MMRCA"]["avg"]["A@1"],
            main_results["MMRCA"]["avg"]["A@3"],
            main_results["MMRCA"]["avg"]["MRR"] * 100,
            main_results["MMRCA"]["avg"]["FT_Acc"],
            main_results["MMRCA"]["avg"]["FT_F1"],
        ],
        C["red"],
    ),
}

ax = fig.add_subplot(111, polar=True)
for method_name, (vals, color) in methods_radar.items():
    vals_plot = vals + [vals[0]]
    ax.fill(angles, vals_plot, color=color, alpha=0.08)
    ax.plot(angles, vals_plot, color=color, linewidth=2, marker="o",
            markersize=5, label=method_name)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(dims, fontsize=11)
ax.set_ylim(0, 110)
ax.set_title("各方法综合性能对比雷达图", fontsize=15, fontweight="bold", pad=25)
ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=9)
plt.tight_layout()
fig.savefig(OUT / "fig19_comprehensive_radar.png", bbox_inches="tight")
plt.close()

print("Part 3 done: fig10-fig19")
print(f"\nAll figures saved to: {OUT}/")
