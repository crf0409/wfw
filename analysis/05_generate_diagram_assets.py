"""
Generate reusable diagram assets for the multimodal fault datasets.

Outputs:
- analysis/output/dataset_structure.dot / .svg
- analysis/output/multimodal_pipeline.dot / .svg
- analysis/output/re2ob_service_architecture.dot / .svg
- analysis/output/diagram_brief.md
"""

from __future__ import annotations

import csv
import os
import subprocess
from collections import Counter
from pathlib import Path
from textwrap import dedent

import pandas as pd

BASE = Path("/home/siton02/md0/crf/wfw/datasets")
OUTPUT = Path("/home/siton02/md0/crf/wfw/analysis/output")
OUTPUT.mkdir(exist_ok=True)

DATASETS = {
    "RE2-SS": BASE / "RE2-SS" / "RE2-SS",
    "RE2-OB": BASE / "RE2-OB" / "RE2-OB",
    "RE3-OB": BASE / "RE3-OB" / "RE3-OB",
}


def csv_shape(path: Path) -> tuple[int, int]:
    with path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        rows = sum(1 for _ in reader)
    return rows, len(header)


def list_scenarios(ds_path: Path) -> list[str]:
    return sorted(d.name for d in ds_path.iterdir() if d.is_dir() and not d.name.startswith("."))


def list_case_dirs(scenario_path: Path) -> list[str]:
    return sorted(d.name for d in scenario_path.iterdir() if d.is_dir() and not d.name.startswith("."))


def first_standard_case(ds_path: Path) -> Path:
    scenario = list_scenarios(ds_path)[0]
    scenario_path = ds_path / scenario
    case_dirs = list_case_dirs(scenario_path)
    case_name = "1" if "1" in case_dirs else case_dirs[0]
    return scenario_path / case_name


def collect_dataset_summary() -> list[dict[str, object]]:
    summaries: list[dict[str, object]] = []
    for name, path in DATASETS.items():
        scenarios = list_scenarios(path)
        services = sorted({s.rsplit("_", 1)[0] for s in scenarios})
        fault_types = sorted({s.rsplit("_", 1)[1] for s in scenarios})
        case_counts = {scenario: len(list_case_dirs(path / scenario)) for scenario in scenarios}
        total_cases = sum(case_counts.values())
        extra_cases = {
            scenario: list_case_dirs(path / scenario)
            for scenario in scenarios
            if sorted(list_case_dirs(path / scenario)) != ["1", "2", "3"]
        }

        case_path = first_standard_case(path)
        sample_shapes = {}
        for filename in [
            "metrics.csv",
            "logs.csv",
            "traces.csv",
            "simple_metrics.csv",
            "logts.csv",
            "tracets_lat.csv",
            "tracets_err.csv",
        ]:
            file_path = case_path / filename
            if file_path.exists():
                sample_shapes[filename] = csv_shape(file_path)

        summaries.append(
            {
                "name": name,
                "path": path,
                "scenarios": scenarios,
                "services": services,
                "fault_types": fault_types,
                "total_cases": total_cases,
                "case_counts": case_counts,
                "extra_cases": extra_cases,
                "sample_case": case_path.relative_to(BASE).as_posix(),
                "sample_shapes": sample_shapes,
            }
        )
    return summaries


def extract_re2ob_edges() -> tuple[list[tuple[str, str, int]], list[str]]:
    trace_file = DATASETS["RE2-OB"] / "checkoutservice_cpu" / "1" / "traces.csv"
    df = pd.read_csv(trace_file, usecols=["spanID", "parentSpanID", "serviceName"], low_memory=False)
    span_service = dict(zip(df["spanID"], df["serviceName"]))

    counter: Counter[tuple[str, str]] = Counter()
    for row in df.itertuples(index=False):
        parent = row.parentSpanID
        if pd.notna(parent) and parent in span_service:
            caller = span_service[parent]
            callee = row.serviceName
            if caller != callee:
                counter[(caller, callee)] += 1

    edges = [(caller, callee, count) for (caller, callee), count in counter.most_common()]
    services = sorted(df["serviceName"].dropna().unique().tolist())
    return edges, services


def write_file(path: Path, content: str) -> None:
    path.write_text(content.strip() + "\n", encoding="utf-8")


def render_dot(dot_path: Path) -> Path:
    svg_path = dot_path.with_suffix(".svg")
    subprocess.run(["dot", "-Tsvg", str(dot_path), "-o", str(svg_path)], check=True)
    return svg_path


def build_dataset_structure_dot(summaries: list[dict[str, object]]) -> str:
    cluster_colors = {
        "RE2-SS": "#F3F8EF",
        "RE2-OB": "#EEF6FB",
        "RE3-OB": "#FBF3EA",
    }

    lines = [
        "digraph dataset_structure {",
        '  graph [rankdir=TB, pad=0.4, nodesep=0.4, ranksep=0.7, bgcolor="white"];',
        '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#334155", fillcolor="white"];',
        '  edge [color="#64748B", arrowsize=0.8, penwidth=1.2];',
        '  root [label="Fault Dataset Collection\\n3 datasets | 211 cases | 24 min per case | 1 Hz metrics", fillcolor="#E2E8F0", shape=folder];',
    ]

    for summary in summaries:
        name = str(summary["name"])
        services = ", ".join(summary["services"])
        faults = ", ".join(summary["fault_types"])
        extra_cases = summary["extra_cases"]
        extra_note = ""
        if extra_cases:
            extra_note = "\\nextra case folder: multi-source-data"

        sample_shapes = summary["sample_shapes"]
        metrics_shape = sample_shapes.get("metrics.csv")
        logs_shape = sample_shapes.get("logs.csv")
        traces_shape = sample_shapes.get("traces.csv")
        sample_case_label = "/".join(summary["sample_case"].split("/")[-2:])

        raw_lines = []
        if metrics_shape:
            raw_lines.append(f"metrics.csv ({metrics_shape[0]} x {metrics_shape[1]})")
        if logs_shape:
            raw_lines.append(f"logs.csv ({logs_shape[0]} x {logs_shape[1]})")
        if traces_shape:
            raw_lines.append(f"traces.csv ({traces_shape[0]} x {traces_shape[1]})")

        derived = []
        for name_part in ["simple_metrics.csv", "logts.csv", "tracets_lat.csv", "tracets_err.csv"]:
            if name_part in sample_shapes:
                derived.append(name_part)

        metadata = ["inject_time.txt"]
        if (BASE / summary["sample_case"] / "cluster_info.json").exists():
            metadata.append("cluster_info.json")
        if any((BASE / summary["sample_case"] / pod).exists() for pod in ["pod-node-1.csv", "pod-node-2.csv"]):
            metadata.append("pod-node-*.csv")
        if (BASE / summary["sample_case"] / "metrics.png").exists():
            metadata.append("metrics.png")

        safe_name = name.replace("-", "_")
        lines.extend(
            [
                f'  subgraph cluster_{safe_name} {{',
                f'    label="{name}";',
                f'    color="#CBD5E1";',
                f'    style="rounded,filled";',
                f'    fillcolor="{cluster_colors[name]}";',
                f'    {safe_name}_meta [label="{name}\\nscenarios: {len(summary["scenarios"])}\\nservices: {len(summary["services"])}\\nfaults: {len(summary["fault_types"])}\\ntotal cases: {summary["total_cases"]}{extra_note}", shape=folder, fillcolor="white"];',
                f'    {safe_name}_scenario [label="Scenario folder\\n<service>_<fault>\\nservices: {services}\\nfaults: {faults}", fillcolor="#FFFFFF"];',
                f'    {safe_name}_case [label="Case folder\\n1 / 2 / 3\\nsample: {sample_case_label}", fillcolor="#FFFFFF"];',
                f'    {safe_name}_raw [label="Primary files\\n' + "\\n".join(raw_lines) + '", fillcolor="#FFFFFF"];',
                f'    {safe_name}_derived [label="Derived views\\n' + "\\n".join(derived or ["none"]) + '", fillcolor="#FFFFFF"];',
                f'    {safe_name}_meta_files [label="Metadata / helpers\\n' + "\\n".join(metadata) + '", fillcolor="#FFFFFF"];',
                f'    {safe_name}_meta -> {safe_name}_scenario -> {safe_name}_case;',
                f'    {safe_name}_case -> {safe_name}_raw;',
                f'    {safe_name}_case -> {safe_name}_derived;',
                f'    {safe_name}_case -> {safe_name}_meta_files;',
                "  }",
                f'  root -> {safe_name}_meta;',
            ]
        )

    lines.append("}")
    return "\n".join(lines)


def build_multimodal_pipeline_dot() -> str:
    return dedent(
        """
        digraph multimodal_pipeline {
          graph [rankdir=LR, pad=0.4, nodesep=0.55, ranksep=0.85, bgcolor="white"];
          node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#334155", fillcolor="white"];
          edge [color="#64748B", arrowsize=0.8, penwidth=1.2];

          subgraph cluster_inputs {
            label="Per-case inputs";
            color="#CBD5E1";
            style="rounded,filled";
            fillcolor="#F8FAFC";
            metrics [label="metrics.csv\\nwide time series\\n1 Hz, 24 min, 393-433 metrics", fillcolor="#DBEAFE"];
            logs [label="logs.csv\\nevent table\\ntimestamp, container, message", fillcolor="#DCFCE7"];
            traces [label="traces.csv\\nspan table\\ntraceID, spanID, service, duration", fillcolor="#FCE7F3"];
            inject [label="inject_time.txt\\nfault split point\\n~12 min", fillcolor="#FEF3C7"];
            clusterinfo [label="cluster_info.json\\nlog template dictionary\\n(RE2-SS / RE2-OB)", fillcolor="#FEF3C7"];
          }

          subgraph cluster_processing {
            label="Preprocess and alignment";
            color="#CBD5E1";
            style="rounded,filled";
            fillcolor="#F8FAFC";
            split [label="Pre / post injection split", fillcolor="#E2E8F0"];
            simple [label="simple_metrics.csv\\nservice-level compact metrics", fillcolor="#E2E8F0"];
            logts [label="logts.csv\\nlog template counts over time", fillcolor="#E2E8F0"];
            tracelat [label="tracets_lat.csv\\noperation latency counts", fillcolor="#E2E8F0"];
            traceerr [label="tracets_err.csv\\noperation error counts", fillcolor="#E2E8F0"];
            labels [label="Directory label\\nroot service + fault type", fillcolor="#E2E8F0"];
          }

          subgraph cluster_analysis {
            label="Analysis tasks";
            color="#CBD5E1";
            style="rounded,filled";
            fillcolor="#F8FAFC";
            metric_change [label="Metric change / anomaly\\nheatmaps, propagation, distinguishability", fillcolor="#F1F5F9"];
            latency [label="Latency / error shift\\nbefore vs after fault", fillcolor="#F1F5F9"];
            logging [label="Log volume / template pattern\\nservice distribution", fillcolor="#F1F5F9"];
            crossmodal [label="Cross-modal correlation\\nmetrics + logs + traces", fillcolor="#F1F5F9"];
          }

          subgraph cluster_outputs {
            label="Outputs";
            color="#CBD5E1";
            style="rounded,filled";
            fillcolor="#F8FAFC";
            csvout [label="CSV summaries\\ndata_overview.csv\\nmetrics_dimension_comparison.csv", fillcolor="#EDE9FE"];
            figout [label="Existing figures\\nheatmaps, timelines, latency histograms", fillcolor="#EDE9FE"];
            diagout [label="New diagram assets\\nstructure + architecture SVGs", fillcolor="#EDE9FE"];
          }

          metrics -> split;
          logs -> split;
          traces -> split;
          inject -> split;
          clusterinfo -> logts;

          metrics -> simple;
          logs -> logts;
          traces -> tracelat;
          traces -> traceerr;
          inject -> labels;

          split -> metric_change;
          split -> latency;
          split -> logging;
          simple -> metric_change;
          logts -> logging;
          tracelat -> latency;
          traceerr -> latency;
          labels -> metric_change;
          labels -> crossmodal;
          simple -> crossmodal;
          logts -> crossmodal;
          tracelat -> crossmodal;

          metric_change -> csvout;
          metric_change -> figout;
          latency -> figout;
          logging -> figout;
          crossmodal -> figout;
          crossmodal -> diagout;
        }
        """
    ).strip()


def build_re2ob_architecture_dot(edges: list[tuple[str, str, int]], services: list[str]) -> str:
    edge_map = {(src, dst): count for src, dst, count in edges[:12]}
    visible_edges = [
        ("frontendservice", "productcatalogservice"),
        ("frontendservice", "currencyservice"),
        ("frontendservice", "recommendationservice"),
        ("frontendservice", "checkoutservice"),
        ("recommendationservice", "productcatalogservice"),
        ("checkoutservice", "currencyservice"),
        ("checkoutservice", "productcatalogservice"),
        ("checkoutservice", "paymentservice"),
        ("checkoutservice", "emailservice"),
    ]

    targeted = {
        "checkoutservice",
        "currencyservice",
        "emailservice",
        "productcatalogservice",
        "recommendationservice",
    }

    node_lines = []
    for service in services:
        fill = "#FFEDD5" if service in targeted else "#DBEAFE"
        node_lines.append(f'  {service} [label="{service}", fillcolor="{fill}"];')

    edge_lines = []
    for src, dst in visible_edges:
        count = edge_map.get((src, dst), 0)
        if count == 0:
            continue
        width = max(1.4, min(5.5, round(count / 18000, 2)))
        edge_lines.append(
            f'  {src} -> {dst} [label="{count:,}", penwidth={width}, color="#475569"];'
        )

    return "\n".join(
        [
            "digraph re2ob_service_architecture {",
            '  graph [rankdir=TB, pad=0.4, nodesep=0.55, ranksep=0.8, bgcolor="white"];',
            '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#334155"];',
            '  edge [fontname="Helvetica", fontsize=10, arrowsize=0.8];',
            '  label="RE2-OB Service Architecture (trace-derived from checkoutservice_cpu/1)";',
            '  labelloc="t";',
            "",
            '  legend1 [label="Orange: fault-targeted services in RE2-OB", shape=note, fillcolor="#FEF3C7", color="#A16207"];',
            '  legend2 [label="Blue: supporting services observed in traces", shape=note, fillcolor="#DBEAFE", color="#1D4ED8"];',
            "",
            "  { rank=min; frontendservice; }",
            "  { rank=same; recommendationservice; currencyservice; productcatalogservice; checkoutservice; }",
            "  { rank=max; paymentservice; emailservice; }",
            "",
            *node_lines,
            "",
            *edge_lines,
            "",
            "  legend1 -> legend2 [style=invis];",
            "}",
        ]
    )


def build_brief_markdown(
    summaries: list[dict[str, object]],
    edges: list[tuple[str, str, int]],
    svg_paths: list[Path],
) -> str:
    lines = [
        "# 图示说明",
        "",
        "## 数据集概览",
        "",
        "| 数据集 | 场景数 | 服务数 | 故障类型数 | 总案例数 | 模态 | 示例案例 |",
        "| --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]

    for summary in summaries:
        modalities = []
        shapes = summary["sample_shapes"]
        if "metrics.csv" in shapes:
            modalities.append("metrics")
        if "logs.csv" in shapes:
            modalities.append("logs")
        if "traces.csv" in shapes:
            modalities.append("traces")
        lines.append(
            "| "
            + f'{summary["name"]} | {len(summary["scenarios"])} | {len(summary["services"])} | '
            + f'{len(summary["fault_types"])} | {summary["total_cases"]} | '
            + f'{" + ".join(modalities)} | `{summary["sample_case"]}` |'
        )

    lines.extend(
        [
            "",
            "## 关键观察",
            "",
            "- 三套数据集都采用 24 分钟观测窗口，metrics 采样频率为 1 Hz；故障注入时刻保存在 `inject_time.txt`，位置接近时间窗中点。",
            "- `RE2-OB` 同时包含 metrics、logs、traces，是画系统架构图和多模态流程图的最佳主数据源。",
            "- `RE2-SS` 没有 traces，更适合用于数据结构图、指标分布图和日志结构说明。",
            "- `RE3-OB` 使用代码级故障标签（`f1`-`f5`），适合在汇报里强调隐蔽故障或细粒度根因分析。",
            "- `RE2-OB/checkoutservice_cpu` 目录下额外存在一个 `multi-source-data` 文件夹，因此总案例数是 91 而不是 90。",
            "",
            "## 建议用法",
            "",
            f"- `{svg_paths[0].name}`：放在数据集介绍部分，解释目录层级和每个案例文件构成。",
            f"- `{svg_paths[1].name}`：放在方法或实验设置部分，解释多模态预处理与分析流程。",
            f"- `{svg_paths[2].name}`：放在系统背景部分，解释 RE2-OB 中可由 traces 直接观测到的服务关系。",
            "",
            "## RE2-OB 中最主要的 traces 调用边",
            "",
            "| 调用方 | 被调方 | 次数 |",
            "| --- | --- | ---: |",
        ]
    )

    for src, dst, count in edges[:9]:
        lines.append(f"| `{src}` | `{dst}` | {count:,} |")

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    summaries = collect_dataset_summary()
    edges, services = extract_re2ob_edges()

    dataset_dot = OUTPUT / "dataset_structure.dot"
    pipeline_dot = OUTPUT / "multimodal_pipeline.dot"
    architecture_dot = OUTPUT / "re2ob_service_architecture.dot"

    write_file(dataset_dot, build_dataset_structure_dot(summaries))
    write_file(pipeline_dot, build_multimodal_pipeline_dot())
    write_file(architecture_dot, build_re2ob_architecture_dot(edges, services))

    svg_paths = [
        render_dot(dataset_dot),
        render_dot(pipeline_dot),
        render_dot(architecture_dot),
    ]

    brief_path = OUTPUT / "diagram_brief.md"
    write_file(brief_path, build_brief_markdown(summaries, edges, svg_paths))

    print("Generated:")
    for path in [dataset_dot, *svg_paths, pipeline_dot, architecture_dot, brief_path]:
        print(f"- {path}")


if __name__ == "__main__":
    main()
