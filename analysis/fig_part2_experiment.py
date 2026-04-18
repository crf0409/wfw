"""第四章后半 实验数据图表 (fig07-fig09)"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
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
DATA = Path("/home/siton02/md0/crf/wfw/datasets/RE2-OB/RE2-OB")
C = {
    "blue": "#4472C4", "orange": "#ED7D31", "green": "#70AD47",
    "red": "#C0504D", "purple": "#7030A0", "teal": "#00B0F0",
    "gray": "#A5A5A5", "gold": "#FFC000",
}

# ============================================================
# fig07: 故障注入时序示意
# ============================================================
print("Drawing fig07_fault_injection_timeline...")
case_path = DATA / "checkoutservice_cpu" / "1"
df = pd.read_csv(case_path / "simple_metrics.csv")
inject_time = int(open(case_path / "inject_time.txt").read().strip())
t = (df["time"] - df["time"].iloc[0]) / 60  # minutes
inject_min = (inject_time - df["time"].iloc[0]) / 60

fig, ax = plt.subplots(figsize=(12, 4.5))

# Plot a few key metrics
metrics_to_plot = [
    ("checkoutservice_cpu", "Checkout CPU", C["red"]),
    ("frontend_cpu", "Frontend CPU", C["blue"]),
    ("currencyservice_cpu", "Currency CPU", C["orange"]),
]
for col, label, color in metrics_to_plot:
    if col in df.columns:
        vals = df[col].values
        baseline = df.loc[df["time"] < inject_time, col]
        vals_norm = (vals - baseline.mean()) / (baseline.std() + 1e-10)
        ax.plot(t, vals_norm, label=label, color=color, alpha=0.8, linewidth=1.2)

# Injection line and shading
ax.axvline(x=inject_min, color="red", linestyle="--", linewidth=2, alpha=0.8)
ax.axvspan(0, inject_min, alpha=0.08, color=C["green"], label="正常运行期")
ax.axvspan(inject_min, t.iloc[-1], alpha=0.08, color=C["red"], label="故障注入期")
ax.text(inject_min/2, ax.get_ylim()[1]*0.9, "正常期\n(12分钟)", ha="center", fontsize=11, color=C["green"])
ax.text(inject_min + (t.iloc[-1]-inject_min)/2, ax.get_ylim()[1]*0.9,
        "故障期\n(12分钟)", ha="center", fontsize=11, color=C["red"])
ax.text(inject_min, ax.get_ylim()[1]*1.02, "故障注入\n时刻", ha="center",
        fontsize=10, color="red", fontweight="bold")

ax.set_xlabel("时间 (分钟)", fontsize=12)
ax.set_ylabel("标准化指标值 (Z-score)", fontsize=12)
ax.set_title("故障注入实验时序示意 (checkoutservice CPU故障)", fontsize=14, fontweight="bold")
ax.legend(fontsize=9, ncol=5, loc="upper left")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
fig.savefig(OUT / "fig07_fault_injection_timeline.png", bbox_inches="tight")
plt.close()

# ============================================================
# fig08: 故障前后关键指标变化 (6子图)
# ============================================================
print("Drawing fig08_metrics_before_after...")
# Use RE2-SS carts_cpu for variety
ss_path = Path("/home/siton02/md0/crf/wfw/datasets/RE2-SS/RE2-SS/carts_cpu/1")
df = pd.read_csv(ss_path / "metrics.csv")
inject_time = int(open(ss_path / "inject_time.txt").read().strip())
t = df["time"] - df["time"].iloc[0]
inject_rel = inject_time - df["time"].iloc[0]

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
target_cols = [
    ("carts_container-cpu-usage-seconds-total", "Carts CPU使用率", C["red"]),
    ("carts_container-memory-usage-bytes", "Carts 内存使用量", C["blue"]),
    ("front-end_container-cpu-usage-seconds-total", "Frontend CPU使用率", C["green"]),
    ("orders_container-cpu-usage-seconds-total", "Orders CPU使用率", C["orange"]),
    ("carts_istio-latency-90", "Carts P90延迟", C["purple"]),
    ("front-end_istio-latency-90", "Frontend P90延迟", C["teal"]),
]

for idx, (col, title, color) in enumerate(target_cols):
    ax = axes[idx // 3][idx % 3]
    if col in df.columns:
        ax.plot(t, df[col], color=color, linewidth=0.8, alpha=0.9)
        ax.axvline(x=inject_rel, color="red", linestyle="--", linewidth=1.5, alpha=0.7)
        ax.fill_betweenx([df[col].min(), df[col].max()], inject_rel, t.iloc[-1],
                         alpha=0.06, color="red")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("时间 (秒)", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)

fig.suptitle("RE2-SS carts_cpu故障: 各服务关键指标时序变化", fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(OUT / "fig08_metrics_before_after.png", bbox_inches="tight")
plt.close()

# ============================================================
# fig09: 故障前后延迟分布变化
# ============================================================
print("Drawing fig09_latency_distribution...")
trace_path = DATA / "checkoutservice_cpu" / "1"
df_t = pd.read_csv(trace_path / "traces.csv", low_memory=False)
inject_time = int(open(trace_path / "inject_time.txt").read().strip())
df_t["ts_sec"] = df_t["startTimeMillis"] / 1000.0
before = df_t[df_t["ts_sec"] < inject_time]
after = df_t[df_t["ts_sec"] >= inject_time]

services = df_t["serviceName"].value_counts().head(6).index.tolist()
fig, axes = plt.subplots(2, 3, figsize=(16, 9))

for idx, svc in enumerate(services):
    ax = axes[idx // 3][idx % 3]
    b = before[before["serviceName"] == svc]["duration"] / 1000
    a = after[after["serviceName"] == svc]["duration"] / 1000

    clip_val = b.quantile(0.99) * 3 if len(b) > 0 else 100
    if len(b) > 0:
        ax.hist(b.clip(upper=clip_val), bins=50, alpha=0.6, color=C["blue"],
                density=True, label="故障前")
    if len(a) > 0:
        ax.hist(a.clip(upper=clip_val), bins=50, alpha=0.6, color=C["red"],
                density=True, label="故障后")

    ax.set_title(svc, fontsize=11, fontweight="bold")
    ax.set_xlabel("延迟 (ms)", fontsize=9)
    ax.set_ylabel("密度", fontsize=9)
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)

fig.suptitle("RE2-OB checkoutservice_cpu: 故障前后各服务延迟分布变化",
             fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(OUT / "fig09_latency_distribution.png", bbox_inches="tight")
plt.close()

print("Part 2 done: fig07-fig09")
