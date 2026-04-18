"""
Logs + Traces 模态深度分析
- 日志分布与异常模式
- 追踪数据中的服务调用图
- 故障前后延迟分布变化
- 多模态数据时间对齐分析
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
OUTPUT.mkdir(exist_ok=True)

# ==================== 1. 日志分析 (RE2-OB) ====================
print("=" * 60)
print("1. 日志模态分析 (RE2-OB)")
print("=" * 60)

ob_path = BASE / "RE2-OB" / "RE2-OB"

# 收集多个场景的日志统计
log_stats = []
scenarios = sorted([d for d in os.listdir(ob_path) if os.path.isdir(ob_path / d) and not d.startswith(".")])

for scenario in scenarios[:10]:
    case_path = ob_path / scenario / "1"
    log_file = case_path / "logs.csv"
    if not log_file.exists():
        continue
    df_l = pd.read_csv(log_file, low_memory=False)
    inject_time = int(open(case_path / "inject_time.txt").read().strip())

    parts = scenario.rsplit("_", 1)
    root_svc, fault_type = parts[0], parts[1]

    total_logs = len(df_l)
    # 基于时间戳判断故障前后
    if "timestamp" in df_l.columns:
        df_l["ts_sec"] = df_l["timestamp"].astype(float) / 1e9
        before_count = len(df_l[df_l["ts_sec"] < inject_time])
        after_count = len(df_l[df_l["ts_sec"] >= inject_time])
    else:
        before_count = total_logs // 2
        after_count = total_logs - before_count

    log_stats.append({
        "scenario": scenario,
        "root_service": root_svc,
        "fault_type": fault_type,
        "total_logs": total_logs,
        "before_injection": before_count,
        "after_injection": after_count,
        "ratio_after_before": after_count / (before_count + 1),
        "n_services": df_l["container_name"].nunique() if "container_name" in df_l.columns else 0,
    })

df_log_stats = pd.DataFrame(log_stats)
print(df_log_stats.to_string(index=False))
print(f"\n日志量变化: 故障注入后/前 比例 = {df_log_stats['ratio_after_before'].mean():.2f} (平均)")

# 单案例日志级别/模板分析
print("\n--- 单案例日志详情 (checkoutservice_cpu) ---")
case_path = ob_path / "checkoutservice_cpu" / "1"
df_l = pd.read_csv(case_path / "logs.csv", low_memory=False)
print(f"日志总量: {len(df_l)}")
if "level" in df_l.columns:
    print(f"日志级别分布:\n{df_l['level'].value_counts().to_string()}")
if "log_template" in df_l.columns:
    print(f"\nTop 10 日志模板:\n{df_l['log_template'].value_counts().head(10).to_string()}")
if "container_name" in df_l.columns:
    print(f"\n各服务日志量:\n{df_l['container_name'].value_counts().to_string()}")

# ==================== 2. 追踪数据分析 (RE2-OB) ====================
print("\n" + "=" * 60)
print("2. 追踪数据分析 (RE2-OB)")
print("=" * 60)

case_path = ob_path / "checkoutservice_cpu" / "1"
df_t = pd.read_csv(case_path / "traces.csv", low_memory=False)
inject_time = int(open(case_path / "inject_time.txt").read().strip())

print(f"总span数: {len(df_t)}")
print(f"唯一trace数: {df_t['traceID'].nunique()}")
print(f"平均每trace的span数: {len(df_t) / df_t['traceID'].nunique():.1f}")

# 服务调用关系提取
print("\n--- 服务调用关系 ---")
# 构建 spanID -> serviceName 映射
span_svc = dict(zip(df_t["spanID"], df_t["serviceName"]))
calls = []
for _, row in df_t.iterrows():
    parent = row.get("parentSpanID")
    if pd.notna(parent) and parent in span_svc:
        caller = span_svc[parent]
        callee = row["serviceName"]
        if caller != callee:
            calls.append((caller, callee))

call_counts = Counter(calls)
print("服务调用边 (caller -> callee): count")
for (caller, callee), count in call_counts.most_common(20):
    print(f"  {caller} -> {callee}: {count}")

# 延迟分布分析
print("\n--- 故障前后延迟分布 ---")
df_t["ts_sec"] = df_t["startTimeMillis"] / 1000.0
before_traces = df_t[df_t["ts_sec"] < inject_time]
after_traces = df_t[df_t["ts_sec"] >= inject_time]

print(f"故障前 span数: {len(before_traces)}, 故障后 span数: {len(after_traces)}")

for svc in df_t["serviceName"].unique():
    b = before_traces[before_traces["serviceName"] == svc]["duration"]
    a = after_traces[after_traces["serviceName"] == svc]["duration"]
    if len(b) > 0 and len(a) > 0:
        print(f"  {svc}: before_p50={b.median():.0f}us, after_p50={a.median():.0f}us, "
              f"before_p99={b.quantile(0.99):.0f}us, after_p99={a.quantile(0.99):.0f}us")

# 绘图: 故障前后延迟分布
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
for i, svc in enumerate(df_t["serviceName"].unique()[:6]):
    ax = axes[i // 3][i % 3]
    b = before_traces[before_traces["serviceName"] == svc]["duration"] / 1000  # 转ms
    a = after_traces[after_traces["serviceName"] == svc]["duration"] / 1000
    if len(b) > 0:
        ax.hist(b.clip(upper=b.quantile(0.99)), bins=50, alpha=0.5, label="Before", density=True)
    if len(a) > 0:
        ax.hist(a.clip(upper=a.quantile(0.99)), bins=50, alpha=0.5, label="After", density=True, color="red")
    ax.set_title(f"{svc}")
    ax.set_xlabel("Duration (ms)")
    ax.legend()

fig.suptitle("RE2-OB checkoutservice_cpu: Latency Distribution Before/After Fault", fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig(OUTPUT / "traces_latency_distribution.png", bbox_inches="tight")
plt.close()
print(f"\n延迟分布图已保存: traces_latency_distribution.png")

# ==================== 3. RE3-OB 代码级故障追踪分析 ====================
print("\n" + "=" * 60)
print("3. RE3-OB 代码级故障追踪分析")
print("=" * 60)

re3_path = BASE / "RE3-OB" / "RE3-OB"
re3_scenarios = sorted([d for d in os.listdir(re3_path) if os.path.isdir(re3_path / d) and not d.startswith(".")])

trace_stats = []
for scenario in re3_scenarios:
    case_path = re3_path / scenario / "1"
    tf = case_path / "traces.csv"
    if not tf.exists():
        continue
    df_t = pd.read_csv(tf, low_memory=False)
    inject_time = int(open(case_path / "inject_time.txt").read().strip())
    df_t["ts_sec"] = df_t["startTimeMillis"] / 1000.0
    after = df_t[df_t["ts_sec"] >= inject_time]

    # 错误状态码统计
    error_spans = after[after["statusCode"] != 0] if "statusCode" in after.columns else pd.DataFrame()

    parts = scenario.rsplit("_", 1)
    trace_stats.append({
        "scenario": scenario,
        "root_service": parts[0],
        "fault_code": parts[1],
        "total_spans": len(df_t),
        "after_spans": len(after),
        "error_spans": len(error_spans),
        "error_rate": len(error_spans) / (len(after) + 1) * 100,
        "unique_traces": df_t["traceID"].nunique(),
        "unique_error_codes": error_spans["statusCode"].nunique() if len(error_spans) > 0 else 0,
    })

df_trace_stats = pd.DataFrame(trace_stats)
print(df_trace_stats.to_string(index=False))

# 错误率对比图
fig, ax = plt.subplots(figsize=(12, 5))
df_trace_stats.plot.bar(x="scenario", y="error_rate", ax=ax, color="coral", legend=False)
ax.set_title("RE3-OB: Post-Injection Error Rate by Scenario")
ax.set_ylabel("Error Rate (%)")
ax.set_xlabel("Fault Scenario")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(OUTPUT / "re3_error_rate_by_scenario.png", bbox_inches="tight")
plt.close()
print(f"\n错误率图已保存: re3_error_rate_by_scenario.png")

# ==================== 4. 多模态时间对齐检查 ====================
print("\n" + "=" * 60)
print("4. 多模态数据时间对齐检查")
print("=" * 60)

for ds_name, ds_p in [("RE2-OB", ob_path), ("RE3-OB", re3_path)]:
    scenarios = sorted([d for d in os.listdir(ds_p) if os.path.isdir(ds_p / d) and not d.startswith(".")])[:3]
    for scenario in scenarios:
        case_path = ds_p / scenario / "1"
        inject_time = int(open(case_path / "inject_time.txt").read().strip())
        print(f"\n[{ds_name}/{scenario}] inject_time={inject_time}")

        # Metrics time range
        mf = case_path / "metrics.csv"
        if mf.exists():
            df_m = pd.read_csv(mf, usecols=["time"], nrows=2)
            df_m_last = pd.read_csv(mf, usecols=["time"])
            print(f"  Metrics: {df_m['time'].iloc[0]} ~ {df_m_last['time'].iloc[-1]} "
                  f"(inject at +{inject_time - df_m['time'].iloc[0]}s)")

        # Traces time range
        tf = case_path / "traces.csv"
        if tf.exists():
            df_t = pd.read_csv(tf, usecols=["startTimeMillis"])
            t_min = df_t["startTimeMillis"].min() / 1000
            t_max = df_t["startTimeMillis"].max() / 1000
            print(f"  Traces: {t_min:.0f} ~ {t_max:.0f} (inject at +{inject_time - t_min:.0f}s)")

        # Logs time range
        lf = case_path / "logs.csv"
        if lf.exists():
            df_l = pd.read_csv(lf, usecols=["timestamp"], nrows=100000)
            l_min = df_l["timestamp"].min() / 1e9
            l_max = df_l["timestamp"].max() / 1e9
            print(f"  Logs:   {l_min:.0f} ~ {l_max:.0f} (inject at +{inject_time - l_min:.0f}s)")

print("\n\nLogs + Traces 分析完成!")
