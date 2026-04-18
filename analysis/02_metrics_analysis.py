"""
Metrics 模态深度分析
- 故障前后指标变化对比
- 不同故障类型的指标特征差异
- 跨服务故障传播可视化
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os
from pathlib import Path

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["figure.dpi"] = 120

BASE = Path("/home/siton02/md0/crf/wfw/datasets")
OUTPUT = Path("/home/siton02/md0/crf/wfw/analysis/output")
OUTPUT.mkdir(exist_ok=True)

# ==================== 1. 故障前后CPU指标变化 (RE2-SS) ====================
print("1. 分析故障前后指标变化...")

ds_path = BASE / "RE2-SS" / "RE2-SS"
fault_types = ["cpu", "mem", "delay", "loss", "disk", "socket"]
services = ["carts", "catalogue", "orders", "payment", "user"]

# 收集每种故障类型下，根因服务的关键指标变化
results = []
for service in services:
    for ft in fault_types:
        scenario = f"{service}_{ft}"
        case_path = ds_path / scenario / "1"
        if not case_path.exists():
            continue
        df = pd.read_csv(case_path / "metrics.csv")
        inject_time = int(open(case_path / "inject_time.txt").read().strip())

        # 找注入前后的数据
        before = df[df["time"] < inject_time]
        after = df[df["time"] >= inject_time]

        if len(before) == 0 or len(after) == 0:
            continue

        # 找该服务的CPU使用率列
        cpu_col = f"{service}_container-cpu-usage-seconds-total"
        mem_col = f"{service}_container-memory-usage-bytes"

        for col_name, col_label in [(cpu_col, "cpu_usage"), (mem_col, "mem_usage")]:
            if col_name in df.columns:
                before_mean = before[col_name].mean()
                after_mean = after[col_name].mean()
                change_ratio = (after_mean - before_mean) / (before_mean + 1e-10)
                results.append({
                    "service": service,
                    "fault_type": ft,
                    "metric": col_label,
                    "before_mean": before_mean,
                    "after_mean": after_mean,
                    "change_ratio": change_ratio,
                })

df_change = pd.DataFrame(results)
print(f"  收集到 {len(df_change)} 条变化记录")

# 绘制热力图: 故障类型 vs 指标变化
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
for idx, metric in enumerate(["cpu_usage", "mem_usage"]):
    sub = df_change[df_change["metric"] == metric]
    pivot = sub.pivot_table(index="service", columns="fault_type", values="change_ratio", aggfunc="mean")
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="RdYlBu_r", center=0, ax=axes[idx])
    axes[idx].set_title(f"Change Ratio of {metric}\n(after_injection / before_injection - 1)")
    axes[idx].set_ylabel("Root Cause Service")
    axes[idx].set_xlabel("Fault Type")
plt.tight_layout()
plt.savefig(OUTPUT / "metrics_fault_change_heatmap.png", bbox_inches="tight")
plt.close()
print(f"  热力图已保存: metrics_fault_change_heatmap.png")

# ==================== 2. 时序对比: 注入前后 ====================
print("\n2. 单案例时序分析...")

case_path = ds_path / "carts_cpu" / "1"
df = pd.read_csv(case_path / "metrics.csv")
inject_time = int(open(case_path / "inject_time.txt").read().strip())

fig, axes = plt.subplots(3, 2, figsize=(16, 12))
target_cols = [
    ("carts_container-cpu-usage-seconds-total", "Carts CPU Usage"),
    ("carts_container-memory-usage-bytes", "Carts Memory Usage"),
    ("front-end_container-cpu-usage-seconds-total", "Frontend CPU Usage"),
    ("orders_container-cpu-usage-seconds-total", "Orders CPU Usage"),
    ("carts_istio-latency-90", "Carts Istio P90 Latency"),
    ("front-end_istio-latency-90", "Frontend Istio P90 Latency"),
]

for i, (col, title) in enumerate(target_cols):
    ax = axes[i // 2][i % 2]
    if col in df.columns:
        ax.plot(df["time"] - df["time"].iloc[0], df[col], linewidth=0.8)
        inject_rel = inject_time - df["time"].iloc[0]
        ax.axvline(x=inject_rel, color="red", linestyle="--", alpha=0.8, label="Fault Injection")
        ax.set_title(title)
        ax.set_xlabel("Time (s)")
        ax.legend(fontsize=8)
    else:
        ax.set_title(f"{title} (N/A)")

fig.suptitle("RE2-SS: carts_cpu Fault - Metrics Timeline", fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig(OUTPUT / "metrics_timeseries_carts_cpu.png", bbox_inches="tight")
plt.close()
print(f"  时序图已保存: metrics_timeseries_carts_cpu.png")

# ==================== 3. 故障传播分析 ====================
print("\n3. 故障传播分析 - 各服务指标异常程度...")

# 对每个故障场景，计算所有服务的CPU异常程度(z-score)
propagation_data = []
for service in services:
    case_path = ds_path / f"{service}_cpu" / "1"
    if not case_path.exists():
        continue
    df = pd.read_csv(case_path / "metrics.csv")
    inject_time = int(open(case_path / "inject_time.txt").read().strip())
    before = df[df["time"] < inject_time]
    after = df[df["time"] >= inject_time]

    for svc in services:
        col = f"{svc}_container-cpu-usage-seconds-total"
        if col not in df.columns:
            continue
        mu = before[col].mean()
        sigma = before[col].std() + 1e-10
        anomaly_score = (after[col].mean() - mu) / sigma
        propagation_data.append({
            "root_cause": service,
            "observed_service": svc,
            "anomaly_zscore": anomaly_score,
        })

df_prop = pd.DataFrame(propagation_data)
pivot = df_prop.pivot_table(index="root_cause", columns="observed_service", values="anomaly_zscore")

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(pivot, annot=True, fmt=".1f", cmap="YlOrRd", ax=ax)
ax.set_title("Fault Propagation: CPU Anomaly Z-Score\n(Row=Root Cause, Col=Observed Service)")
ax.set_xlabel("Observed Service")
ax.set_ylabel("Root Cause Service")
plt.tight_layout()
plt.savefig(OUTPUT / "fault_propagation_heatmap.png", bbox_inches="tight")
plt.close()
print(f"  传播热力图已保存: fault_propagation_heatmap.png")

# ==================== 4. 跨数据集指标维度对比 ====================
print("\n4. 跨数据集指标维度对比...")

datasets_info = {
    "RE2-SS": BASE / "RE2-SS" / "RE2-SS",
    "RE2-OB": BASE / "RE2-OB" / "RE2-OB",
    "RE3-OB": BASE / "RE3-OB" / "RE3-OB",
}

dim_comparison = []
for ds_name, ds_p in datasets_info.items():
    scenarios = sorted([d for d in os.listdir(ds_p) if os.path.isdir(ds_p / d) and not d.startswith(".")])
    for scenario in scenarios[:3]:  # 取前3个
        case_path = ds_p / scenario / "1"
        mf = case_path / "metrics.csv"
        if mf.exists():
            df = pd.read_csv(mf, nrows=5)
            cols = [c for c in df.columns if c != "time"]
            cats = {"CPU": 0, "Memory": 0, "Network": 0, "Disk": 0, "Istio": 0, "Other": 0}
            for c in cols:
                cl = c.lower()
                if "cpu" in cl: cats["CPU"] += 1
                elif "mem" in cl: cats["Memory"] += 1
                elif "network" in cl or "transmit" in cl or "receive" in cl: cats["Network"] += 1
                elif "disk" in cl or "blkio" in cl or "fs-" in cl: cats["Disk"] += 1
                elif "istio" in cl: cats["Istio"] += 1
                else: cats["Other"] += 1
            cats["dataset"] = ds_name
            cats["scenario"] = scenario
            cats["total"] = len(cols)
            dim_comparison.append(cats)

df_dim = pd.DataFrame(dim_comparison)
print(df_dim.groupby("dataset")[["total", "CPU", "Memory", "Network", "Disk", "Istio", "Other"]].mean().round(1).to_string())
df_dim.to_csv(OUTPUT / "metrics_dimension_comparison.csv", index=False)

print("\nMetrics 分析完成!")
