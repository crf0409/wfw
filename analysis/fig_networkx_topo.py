# Professional service topology with networkx force-directed layout
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import networkx as nx
import seaborn as sns
import pickle
from pathlib import Path
import sys

sys.path.insert(0, "/home/siton02/md0/crf/wfw/src")
from config import RE2_OB

plt.rcParams.update({
    "font.family": "Noto Sans CJK JP",
    "font.size": 11,
    "axes.unicode_minus": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

OUT = "/home/siton02/md0/crf/wfw/figures"

# Load adjacency
cache_path = Path("/home/siton02/md0/crf/wfw/results/cache/RE2-OB_features_v2.pkl")
with open(cache_path, "rb") as f:
    cached = pickle.load(f)
adj = cached["graph_adj"]
svc_names = RE2_OB.all_services
target_svcs = set(RE2_OB.target_services)

# Build networkx graph
G = nx.DiGraph()
for i, svc in enumerate(svc_names):
    G.add_node(svc)

edge_weights = {}
for i in range(len(svc_names)):
    for j in range(len(svc_names)):
        if adj[i, j] > 0.01 and i != j:
            G.add_edge(svc_names[i], svc_names[j], weight=adj[i, j])
            edge_weights[(svc_names[i], svc_names[j])] = adj[i, j]

# ============================================================
# fig31: NetworkX force-directed topology (clean)
# ============================================================
print("Drawing fig31_networkx_topology...")
fig, ax = plt.subplots(figsize=(12, 10))

pos = nx.spring_layout(G, k=2.5, iterations=100, seed=42, weight="weight")

# Node properties
node_colors = []
node_sizes = []
node_border = []
for svc in G.nodes():
    degree = G.in_degree(svc) + G.out_degree(svc)
    if svc in target_svcs:
        node_colors.append("#E74C3C")
        node_sizes.append(2000 + degree * 200)
        node_border.append("#C0392B")
    elif svc == "frontend":
        node_colors.append("#3498DB")
        node_sizes.append(3000)
        node_border.append("#2980B9")
    else:
        node_colors.append("#95A5A6")
        node_sizes.append(1200 + degree * 150)
        node_border.append("#7F8C8D")

# Draw edges with varying width
edge_widths = [edge_weights.get((u, v), 0.01) * 8 for u, v in G.edges()]
edge_alphas = [min(edge_weights.get((u, v), 0.01) * 3, 0.8) for u, v in G.edges()]

nx.draw_networkx_edges(G, pos, ax=ax,
                        width=edge_widths,
                        alpha=0.4,
                        edge_color="#555555",
                        arrows=True,
                        arrowsize=20,
                        arrowstyle="-|>",
                        connectionstyle="arc3,rad=0.1",
                        min_source_margin=25,
                        min_target_margin=25)

# Draw nodes
nx.draw_networkx_nodes(G, pos, ax=ax,
                        node_color=node_colors,
                        node_size=node_sizes,
                        edgecolors=node_border,
                        linewidths=2.5,
                        alpha=0.9)

# Labels
labels = {}
for svc in G.nodes():
    short = svc.replace("service", "").replace("-", "")
    labels[svc] = short
nx.draw_networkx_labels(G, pos, labels=labels, ax=ax,
                         font_size=9, font_weight="bold",
                         font_color="white", font_family="Noto Sans CJK JP")

# Edge weight labels
edge_labels = {}
for (u, v), w in edge_weights.items():
    if w > 0.05:
        edge_labels[(u, v)] = f"{w:.2f}"
nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, ax=ax,
                              font_size=6, font_color="#666",
                              bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))

# Legend
legend_elements = [
    mpatches.Patch(facecolor="#3498DB", edgecolor="#2980B9", label="入口服务 (frontend)"),
    mpatches.Patch(facecolor="#E74C3C", edgecolor="#C0392B", label="可注入故障的目标服务"),
    mpatches.Patch(facecolor="#95A5A6", edgecolor="#7F8C8D", label="其他微服务"),
]
ax.legend(handles=legend_elements, loc="lower left", fontsize=10, framealpha=0.9, edgecolor="gray")
ax.set_title("Online Boutique 微服务调用拓扑图\n(力导向布局, 边宽度=调用频率权重)",
             fontsize=14, fontweight="bold")
ax.axis("off")
fig.savefig(f"{OUT}/fig31_networkx_topology.png", bbox_inches="tight")
plt.close()

# ============================================================
# fig32: 3-case topology comparison with fault propagation
# ============================================================
print("Drawing fig32_topology_fault_propagation_3cases...")

samples = cached["samples"]
all_metrics = np.stack([s["metrics"] for s in samples])

fault_cases = [
    ("checkoutservice_cpu", "checkout CPU"),
    ("currencyservice_delay", "currency DELAY"),
    ("recommendationservice_mem", "recommend MEM"),
]

fig, axes = plt.subplots(1, 3, figsize=(20, 7))

for ax_idx, (scenario, title) in enumerate(fault_cases):
    ax = axes[ax_idx]

    case_idx = None
    for i, s in enumerate(samples):
        if s["scenario"] == scenario:
            case_idx = i
            break
    if case_idx is None:
        ax.set_title(f"{title} (not found)"); ax.axis("off")
        continue

    m_feat = all_metrics[case_idx]
    anomaly = np.linalg.norm(m_feat, axis=1)
    anomaly_norm = anomaly / (anomaly.max() + 1e-10)
    root_svc = scenario.rsplit("_", 1)[0]

    # Node colors by anomaly
    cmap = plt.cm.YlOrRd
    node_colors = [cmap(anomaly_norm[svc_names.index(n)] * 0.8 + 0.1) for n in G.nodes()]
    node_sizes = [800 + anomaly_norm[svc_names.index(n)] * 2000 for n in G.nodes()]

    # Edge colors by anomaly transfer
    edge_colors_list = []
    for u, v in G.edges():
        ui, vi = svc_names.index(u), svc_names.index(v)
        intensity = (anomaly_norm[ui] + anomaly_norm[vi]) / 2
        edge_colors_list.append(cmap(intensity * 0.6))

    nx.draw_networkx_edges(G, pos, ax=ax,
                            width=[ew * 3 for ew in edge_widths],
                            edge_color=edge_colors_list,
                            arrows=True, arrowsize=15,
                            arrowstyle="-|>",
                            connectionstyle="arc3,rad=0.1",
                            min_source_margin=20, min_target_margin=20)

    node_collection = nx.draw_networkx_nodes(G, pos, ax=ax,
                        node_color=node_colors,
                        node_size=node_sizes,
                        edgecolors=["red" if n == root_svc else "white" for n in G.nodes()],
                        linewidths=[3.5 if n == root_svc else 1.5 for n in G.nodes()],
                        alpha=0.9)

    nx.draw_networkx_labels(G, pos, labels=labels, ax=ax,
                             font_size=7, font_weight="bold",
                             font_color="white", font_family="Noto Sans CJK JP")

    ax.set_title(title, fontsize=12, fontweight="bold",
                 color="#E74C3C" if "CPU" in title else "#E67E22" if "DELAY" in title else "#8E44AD")
    ax.axis("off")

# Colorbar
sm = plt.cm.ScalarMappable(cmap=plt.cm.YlOrRd, norm=plt.Normalize(0, 1))
sm.set_array([])
cbar = fig.colorbar(sm, ax=axes.tolist(), shrink=0.5, aspect=25, pad=0.02)
cbar.set_label("异常程度", fontsize=11)

fig.suptitle("故障传播拓扑可视化: 节点大小/颜色=异常程度, 红框=根因服务",
             fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
fig.savefig(f"{OUT}/fig32_topology_fault_propagation_3cases.png", bbox_inches="tight")
plt.close()

# ============================================================
# fig33: Adjacency matrix as structured heatmap with dendrogram
# ============================================================
print("Drawing fig33_adjacency_clustermap...")

adj_display = adj.copy()
np.fill_diagonal(adj_display, 0)
adj_bi = adj_display + adj_display.T

short_names = [s.replace("service", "").replace("-", "")[:10] for s in svc_names]

g = sns.clustermap(adj_bi, cmap="YlOrRd",
                    xticklabels=short_names, yticklabels=short_names,
                    figsize=(9, 8), linewidths=0.5, linecolor="white",
                    annot=True, fmt=".2f",
                    cbar_kws={"label": "调用权重 (双向)"},
                    dendrogram_ratio=(0.15, 0.15),
                    method="ward")
g.fig.suptitle("微服务调用关系聚类热力图\n(层次聚类揭示服务功能分组)",
               fontsize=13, fontweight="bold", y=1.02)
g.savefig(f"{OUT}/fig33_adjacency_clustermap.png", bbox_inches="tight")
plt.close()

print(f"\nTopology figures done!")
import os
os.system(f"ls -lh {OUT}/fig3[1-3]*.png")
