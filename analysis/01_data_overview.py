"""
数据集总体概览分析
- 各数据集规模统计
- 各模态数据维度与样本量
- 缺失值分析
"""
import pandas as pd
import numpy as np
import os
import json
from pathlib import Path

BASE = Path("/home/siton02/md0/crf/wfw/datasets")
OUTPUT = Path("/home/siton02/md0/crf/wfw/analysis/output")
OUTPUT.mkdir(exist_ok=True)

DATASETS = {
    "RE2-SS": BASE / "RE2-SS" / "RE2-SS",
    "RE2-OB": BASE / "RE2-OB" / "RE2-OB",
    "RE3-OB": BASE / "RE3-OB" / "RE3-OB",
}

# ==================== 1. 数据集整体概览 ====================
print("=" * 70)
print("1. 数据集整体概览")
print("=" * 70)

for ds_name, ds_path in DATASETS.items():
    scenarios = sorted([d for d in os.listdir(ds_path) if os.path.isdir(ds_path / d) and not d.startswith(".")])
    print(f"\n{'=' * 50}")
    print(f"数据集: {ds_name}")
    print(f"故障场景数: {len(scenarios)}")
    print(f"场景列表: {scenarios}")

    # 从目录名提取服务和故障类型
    services = set()
    fault_types = set()
    for s in scenarios:
        parts = s.rsplit("_", 1)
        services.add(parts[0])
        fault_types.add(parts[1])
    print(f"涉及服务: {sorted(services)}")
    print(f"故障类型: {sorted(fault_types)}")

    # 每个场景的重复实验次数
    repeats = [len([r for r in os.listdir(ds_path / s) if os.path.isdir(ds_path / s / r)]) for s in scenarios]
    print(f"每场景重复次数: {repeats[0]} (共 {sum(repeats)} 个案例)")

# ==================== 2. 单个案例数据详情 ====================
print("\n" + "=" * 70)
print("2. 各模态数据详情（取每个数据集第一个案例分析）")
print("=" * 70)

summary_rows = []

for ds_name, ds_path in DATASETS.items():
    scenario = sorted([d for d in os.listdir(ds_path) if not d.startswith(".")])[0]
    case_path = ds_path / scenario / "1"
    print(f"\n--- {ds_name} / {scenario} / 1 ---")
    print(f"文件列表: {os.listdir(case_path)}")

    # Metrics
    metrics_file = case_path / "metrics.csv"
    if metrics_file.exists():
        df_m = pd.read_csv(metrics_file)
        print(f"\n[Metrics] shape: {df_m.shape}")
        print(f"  时间跨度: {df_m['time'].iloc[-1] - df_m['time'].iloc[0]} 秒")
        print(f"  采样间隔: ~{(df_m['time'].iloc[-1] - df_m['time'].iloc[0]) / len(df_m):.1f} 秒")
        print(f"  指标列数: {df_m.shape[1] - 1}")
        missing_pct = df_m.isnull().sum().sum() / (df_m.shape[0] * df_m.shape[1]) * 100
        print(f"  缺失值比例: {missing_pct:.2f}%")

        # 按类别统计指标
        col_names = [c for c in df_m.columns if c != "time"]
        categories = {}
        for c in col_names:
            if "cpu" in c.lower():
                categories.setdefault("CPU", []).append(c)
            elif "memory" in c.lower() or "mem" in c.lower():
                categories.setdefault("Memory", []).append(c)
            elif "network" in c.lower() or "transmit" in c.lower() or "receive" in c.lower():
                categories.setdefault("Network", []).append(c)
            elif "disk" in c.lower() or "blkio" in c.lower() or "fs-" in c.lower():
                categories.setdefault("Disk/IO", []).append(c)
            elif "istio" in c.lower():
                categories.setdefault("Istio(服务网格)", []).append(c)
            elif "socket" in c.lower():
                categories.setdefault("Socket", []).append(c)
            elif "node" in c.lower():
                categories.setdefault("Node(节点)", []).append(c)
            else:
                categories.setdefault("其他", []).append(c)
        print(f"  指标类别分布:")
        for cat, cols in sorted(categories.items()):
            print(f"    {cat}: {len(cols)} 个指标")

        summary_rows.append({
            "数据集": ds_name, "模态": "Metrics",
            "行数": df_m.shape[0], "列数": df_m.shape[1] - 1,
            "缺失值%": f"{missing_pct:.2f}"
        })

    # Logs
    logs_file = case_path / "logs.csv"
    if logs_file.exists():
        df_l = pd.read_csv(logs_file, low_memory=False)
        print(f"\n[Logs] shape: {df_l.shape}")
        print(f"  列名: {list(df_l.columns)}")
        if "container_name" in df_l.columns:
            print(f"  服务分布:\n{df_l['container_name'].value_counts().to_string()}")
        elif "level" in df_l.columns:
            print(f"  日志级别分布:\n{df_l['level'].value_counts().to_string()}")
        missing_pct_l = df_l.isnull().sum().sum() / (df_l.shape[0] * df_l.shape[1]) * 100
        print(f"  缺失值比例: {missing_pct_l:.2f}%")

        summary_rows.append({
            "数据集": ds_name, "模态": "Logs",
            "行数": df_l.shape[0], "列数": df_l.shape[1],
            "缺失值%": f"{missing_pct_l:.2f}"
        })

    # Traces
    traces_file = case_path / "traces.csv"
    if traces_file.exists():
        df_t = pd.read_csv(traces_file, low_memory=False)
        print(f"\n[Traces] shape: {df_t.shape}")
        print(f"  列名: {list(df_t.columns)}")
        print(f"  唯一trace数: {df_t['traceID'].nunique()}")
        print(f"  唯一span数: {df_t['spanID'].nunique()}")
        print(f"  服务分布:\n{df_t['serviceName'].value_counts().to_string()}")
        if "statusCode" in df_t.columns:
            print(f"  状态码分布:\n{df_t['statusCode'].value_counts().head(10).to_string()}")
        missing_pct_t = df_t.isnull().sum().sum() / (df_t.shape[0] * df_t.shape[1]) * 100
        print(f"  缺失值比例: {missing_pct_t:.2f}%")

        summary_rows.append({
            "数据集": ds_name, "模态": "Traces",
            "行数": df_t.shape[0], "列数": df_t.shape[1],
            "缺失值%": f"{missing_pct_t:.2f}"
        })

    # inject_time
    inject_file = case_path / "inject_time.txt"
    if inject_file.exists():
        inject_time = open(inject_file).read().strip()
        print(f"\n[故障注入时间] {inject_time}")

# ==================== 3. 汇总表 ====================
print("\n" + "=" * 70)
print("3. 各模态数据规模汇总")
print("=" * 70)
df_summary = pd.DataFrame(summary_rows)
print(df_summary.to_string(index=False))
df_summary.to_csv(OUTPUT / "data_overview.csv", index=False)
print(f"\n汇总表已保存: {OUTPUT / 'data_overview.csv'}")
