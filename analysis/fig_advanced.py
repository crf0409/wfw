# Advanced thesis figures: confusion matrix, t-SNE, attention heatmap, Sankey, etc.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import json
import seaborn as sns
from pathlib import Path
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import RobustScaler
import pickle
import sys, os

sys.path.insert(0, "/home/siton02/md0/crf/wfw/src")

plt.rcParams.update({
    "font.family": "Noto Sans CJK JP",
    "font.size": 11,
    "axes.unicode_minus": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

OUT = "/home/siton02/md0/crf/wfw/figures"
C = {
    "blue": "#4472C4", "orange": "#ED7D31", "green": "#70AD47",
    "red": "#C0504D", "purple": "#7030A0", "teal": "#00B0F0",
    "gray": "#A5A5A5", "gold": "#FFC000", "dark": "#333333",
    "pink": "#E84393", "cyan": "#00CEC9", "lime": "#00B894",
}

# Load cached features
cache_path = Path("/home/siton02/md0/crf/wfw/results/cache/RE2-OB_features_v2.pkl")
with open(cache_path, "rb") as f:
    cached = pickle.load(f)
samples = cached["samples"]
graph_adj = cached["graph_adj"]

# Prepare data arrays
all_metrics = np.stack([s["metrics"] for s in samples])   # (91, 11, 40)
all_logs = np.stack([s["logs"] for s in samples])          # (91, 11, 8)
all_traces = np.stack([s["traces"] for s in samples])      # (91, 11, 10)
rc_labels = np.array([s["root_cause_idx"] for s in samples])
ft_labels = np.array([s["fault_type_idx"] for s in samples])
scenarios = [s["scenario"] for s in samples]

from config import RE2_OB
svc_names = RE2_OB.all_services
ft_names = RE2_OB.fault_types
target_svcs = RE2_OB.target_services

# Concatenate all modalities for each sample -> flat feature vector
all_feats_per_sample = np.concatenate([
    all_metrics.reshape(len(samples), -1),
    all_logs.reshape(len(samples), -1),
    all_traces.reshape(len(samples), -1),
], axis=1)  # (91, 11*40 + 11*8 + 11*10) = (91, 638)

# Replace nan/inf
all_feats_per_sample = np.nan_to_num(all_feats_per_sample, nan=0, posinf=0, neginf=0)


def prepare_projection_features(features):
    """Stabilize heavy-tailed cached features before 2D projection."""
    feats = np.asarray(features, dtype=np.float64)
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)

    # Cached features contain sentinel-scale values up to 1e20. Clip per feature,
    # then compress the dynamic range so t-SNE/PCA reflect structure instead of overflow.
    clip_bound = np.percentile(np.abs(feats), 99.5, axis=0)
    clip_bound = np.where(np.isfinite(clip_bound) & (clip_bound > 0), clip_bound, 1.0)
    feats = np.clip(feats, -clip_bound, clip_bound)
    feats = np.sign(feats) * np.log1p(np.abs(feats))

    feats = RobustScaler(quantile_range=(10.0, 90.0)).fit_transform(feats)
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)

    keep_mask = feats.std(axis=0) > 1e-8
    if keep_mask.any():
        feats = feats[:, keep_mask]
    return feats


projection_feats = prepare_projection_features(all_feats_per_sample)
projection_pca_dim = min(50, projection_feats.shape[0] - 1, projection_feats.shape[1])
projection_feats_tsne = PCA(n_components=projection_pca_dim, random_state=42).fit_transform(projection_feats)
print(
    f"Projection features prepared: raw={all_feats_per_sample.shape}, "
    f"stable={projection_feats.shape}, tsne_input={projection_feats_tsne.shape}"
)

# ============================================================
# fig20: t-SNE visualization colored by FAULT TYPE
# ============================================================
print("Drawing fig20_tsne_fault_type...")
tsne = TSNE(
    n_components=2,
    random_state=42,
    perplexity=15,
    max_iter=2000,
    learning_rate="auto",
    init="pca",
)
emb = tsne.fit_transform(projection_feats_tsne)

ft_color_map = {0: C["red"], 1: C["orange"], 2: C["purple"], 3: C["teal"], 4: C["blue"], 5: C["green"]}
ft_marker_map = {0: "o", 1: "s", 2: "D", 3: "^", 4: "v", 5: "P"}

fig, ax = plt.subplots(figsize=(10, 8))
for ft_idx, ft_name in enumerate(ft_names):
    mask = ft_labels == ft_idx
    ax.scatter(emb[mask, 0], emb[mask, 1],
               c=ft_color_map[ft_idx], marker=ft_marker_map[ft_idx],
               s=120, alpha=0.85, edgecolors="white", linewidth=0.8,
               label=ft_name.upper(), zorder=3)

# Draw convex hulls for each cluster
from scipy.spatial import ConvexHull
for ft_idx in range(len(ft_names)):
    mask = ft_labels == ft_idx
    pts = emb[mask]
    if len(pts) >= 3:
        try:
            hull = ConvexHull(pts)
            hull_pts = np.append(hull.vertices, hull.vertices[0])
            ax.fill(pts[hull_pts, 0], pts[hull_pts, 1],
                    alpha=0.08, color=ft_color_map[ft_idx])
            ax.plot(pts[hull_pts, 0], pts[hull_pts, 1],
                    color=ft_color_map[ft_idx], alpha=0.3, linewidth=1.5, linestyle="--")
        except Exception:
            pass

ax.set_xlabel("t-SNE Dimension 1", fontsize=12)
ax.set_ylabel("t-SNE Dimension 2", fontsize=12)
ax.set_title("t-SNE: 多模态融合特征可视化 (按故障类型着色)", fontsize=14, fontweight="bold")
ax.legend(title="故障类型", fontsize=10, title_fontsize=11,
          loc="center left", bbox_to_anchor=(1.02, 0.5),
          framealpha=0.95, edgecolor="gray")
ax.grid(True, alpha=0.15)
fig.savefig(f"{OUT}/fig20_tsne_fault_type.png", bbox_inches="tight")
plt.close()

# ============================================================
# fig21: t-SNE visualization colored by ROOT CAUSE SERVICE
# ============================================================
print("Drawing fig21_tsne_root_cause...")
svc_color_map = {}
svc_colors_list = [C["red"], C["blue"], C["green"], C["orange"], C["purple"],
                   C["teal"], C["pink"], C["cyan"], C["gold"], C["lime"], C["gray"]]
svc_markers = ["o", "s", "D", "^", "v", "P", "X", "<", ">", "h", "*"]
for i, svc in enumerate(svc_names):
    svc_color_map[i] = svc_colors_list[i % len(svc_colors_list)]

fig, ax = plt.subplots(figsize=(10, 8))
for svc_idx, svc_name in enumerate(svc_names):
    mask = rc_labels == svc_idx
    if mask.sum() == 0:
        continue
    ax.scatter(emb[mask, 0], emb[mask, 1],
               c=svc_color_map[svc_idx], marker=svc_markers[svc_idx % len(svc_markers)],
               s=120, alpha=0.88,
               edgecolors="white", linewidth=0.8,
               label=svc_name, zorder=3)

ax.set_xlabel("t-SNE Dimension 1", fontsize=12)
ax.set_ylabel("t-SNE Dimension 2", fontsize=12)
ax.set_title("t-SNE: 多模态融合特征可视化 (按根因服务着色)", fontsize=14, fontweight="bold")
ax.legend(title="根因服务", fontsize=9, title_fontsize=10,
          loc="center left", bbox_to_anchor=(1.02, 0.5),
          framealpha=0.95, edgecolor="gray", ncol=1)
ax.grid(True, alpha=0.15)
fig.savefig(f"{OUT}/fig21_tsne_root_cause.png", bbox_inches="tight")
plt.close()

# ============================================================
# fig22: Confusion Matrix for ROOT CAUSE localization
# ============================================================
print("Drawing fig22_confusion_matrix_rc...")

# Run MMRCA inference to get predictions
import torch
from models.mmrca import MMRCA
from data.dataset import FaultDataset

ds = FaultDataset(RE2_OB, cache_dir=Path("/home/siton02/md0/crf/wfw/results/cache"))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

D_m, D_l, D_t = ds.metric_dim, ds.log_dim, ds.trace_dim
N_svc, N_ft = ds.num_services, len(ft_names)

model = MMRCA(D_m, D_l, D_t, N_svc, N_ft).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
from torch.utils.data import DataLoader
from train import collate_fn
import torch.nn.functional as F

loader = DataLoader(ds, batch_size=16, shuffle=True, collate_fn=collate_fn)

# Quick train for confusion matrix
model.train()
for epoch in range(80):
    for batch in loader:
        m = batch["metrics"].to(device)
        l = batch["logs"].to(device)
        t = batch["traces"].to(device)
        ei = batch["edge_index"].to(device)
        ew = batch["edge_weight"].to(device)
        rc_lab = batch["root_cause"].to(device)
        ft_lab = batch["fault_type"].to(device)
        rc_s, ft_s = model(m, l, t, ei, ew)
        loss = F.cross_entropy(rc_s, rc_lab) + 0.5 * F.cross_entropy(ft_s, ft_lab)
        optimizer.zero_grad(); loss.backward(); optimizer.step()

# Predict all
model.eval()
all_rc_pred, all_ft_pred = [], []
all_rc_true, all_ft_true = [], []
with torch.no_grad():
    for batch in DataLoader(ds, batch_size=len(ds), collate_fn=collate_fn):
        m = batch["metrics"].to(device)
        l = batch["logs"].to(device)
        t = batch["traces"].to(device)
        ei = batch["edge_index"].to(device)
        ew = batch["edge_weight"].to(device)
        rc_s, ft_s = model(m, l, t, ei, ew)
        all_rc_pred = rc_s.argmax(dim=-1).cpu().numpy()
        all_ft_pred = ft_s.argmax(dim=-1).cpu().numpy()
        all_rc_true = batch["root_cause"].numpy()
        all_ft_true = batch["fault_type"].numpy()

# RC confusion matrix - only target services
target_idx = [svc_names.index(s) for s in target_svcs]
target_labels = target_svcs

cm_rc = confusion_matrix(all_rc_true, all_rc_pred, labels=target_idx)
cm_rc_norm = cm_rc.astype(float) / (cm_rc.sum(axis=1, keepdims=True) + 1e-10)

fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(cm_rc_norm, annot=True, fmt=".2f", cmap="Blues",
            xticklabels=target_labels, yticklabels=target_labels,
            ax=ax, linewidths=0.5, linecolor="white",
            vmin=0, vmax=1, cbar_kws={"label": "预测比例"})
# Overlay raw counts
for i in range(len(target_idx)):
    for j in range(len(target_idx)):
        ax.text(j+0.5, i+0.72, f"({cm_rc[i,j]})",
                ha="center", va="center", fontsize=8, color="gray")

ax.set_xlabel("预测根因服务", fontsize=12)
ax.set_ylabel("真实根因服务", fontsize=12)
ax.set_title("MMRCA根因服务定位混淆矩阵", fontsize=14, fontweight="bold")
fig.savefig(f"{OUT}/fig22_confusion_matrix_rc.png", bbox_inches="tight")
plt.close()

# ============================================================
# fig23: Confusion Matrix for FAULT TYPE classification
# ============================================================
print("Drawing fig23_confusion_matrix_ft...")
cm_ft = confusion_matrix(all_ft_true, all_ft_pred, labels=range(len(ft_names)))
cm_ft_norm = cm_ft.astype(float) / (cm_ft.sum(axis=1, keepdims=True) + 1e-10)

ft_display = [n.upper() for n in ft_names]
fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(cm_ft_norm, annot=True, fmt=".2f", cmap="Oranges",
            xticklabels=ft_display, yticklabels=ft_display,
            ax=ax, linewidths=0.5, linecolor="white",
            vmin=0, vmax=1, cbar_kws={"label": "预测比例"})
for i in range(len(ft_names)):
    for j in range(len(ft_names)):
        ax.text(j+0.5, i+0.72, f"({cm_ft[i,j]})",
                ha="center", va="center", fontsize=8, color="gray")

ax.set_xlabel("预测故障类型", fontsize=12)
ax.set_ylabel("真实故障类型", fontsize=12)
ax.set_title("MMRCA故障类型分类混淆矩阵", fontsize=14, fontweight="bold")
fig.savefig(f"{OUT}/fig23_confusion_matrix_ft.png", bbox_inches="tight")
plt.close()

# ============================================================
# fig24: Attention weight heatmap (cross-modal gate values)
# ============================================================
print("Drawing fig24_gate_weights_analysis...")

# Extract gate values from the fusion module
model.eval()
gate_m_vals, gate_l_vals, gate_t_vals = [], [], []

def hook_gate(module, input, output):
    # GatedFusion forward: concat -> gates -> weighted sum
    pass

# Manually compute gate values
with torch.no_grad():
    for batch in DataLoader(ds, batch_size=len(ds), collate_fn=collate_fn):
        m = batch["metrics"].to(device)
        l = batch["logs"].to(device)
        t = batch["traces"].to(device)
        ei = batch["edge_index"].to(device)

        h_m = model.metric_enc(m)
        h_l = model.log_enc(l)
        h_t = model.trace_enc(t)

        # Cross-modal attention
        fusion = model.fusion
        h_m_new = fusion.m_from_l(h_m, h_l) + fusion.m_from_t(h_m, h_t)
        h_l_new = fusion.l_from_m(h_l, h_m) + fusion.l_from_t(h_l, h_t)
        h_t_new = fusion.t_from_m(h_t, h_m) + fusion.t_from_l(h_t, h_l)

        concat = torch.cat([h_m_new, h_l_new, h_t_new], dim=-1)
        g_m = torch.sigmoid(fusion.gate.gate_m(concat))
        g_l = torch.sigmoid(fusion.gate.gate_l(concat))
        g_t = torch.sigmoid(fusion.gate.gate_t(concat))

        # Average over hidden dim, per sample per service
        gate_m_vals = g_m.mean(dim=-1).cpu().numpy()  # (91, 11)
        gate_l_vals = g_l.mean(dim=-1).cpu().numpy()
        gate_t_vals = g_t.mean(dim=-1).cpu().numpy()

# Aggregate by fault type
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
modal_names = ["Metrics Gate $g_m$", "Logs Gate $g_l$", "Traces Gate $g_t$"]
gate_arrays = [gate_m_vals, gate_l_vals, gate_t_vals]
cmaps = ["Blues", "Greens", "Oranges"]

for ax, gvals, mname, cmap in zip(axes, gate_arrays, modal_names, cmaps):
    # Aggregate: rows=fault types, cols=services (target only)
    mat = np.zeros((len(ft_names), len(target_svcs)))
    for ft_idx in range(len(ft_names)):
        mask = ft_labels == ft_idx
        for si, svc in enumerate(target_svcs):
            svc_idx = svc_names.index(svc)
            mat[ft_idx, si] = gvals[mask, svc_idx].mean()

    sns.heatmap(mat, annot=True, fmt=".3f", cmap=cmap, ax=ax,
                xticklabels=[s.replace("service","") for s in target_svcs],
                yticklabels=[n.upper() for n in ft_names],
                linewidths=0.5, linecolor="white", vmin=0.3, vmax=0.7,
                cbar_kws={"shrink": 0.8})
    ax.set_title(mname, fontsize=12, fontweight="bold")
    ax.set_xlabel("目标服务", fontsize=10)

axes[0].set_ylabel("故障类型", fontsize=10)
fig.suptitle("跨模态门控权重分析: 不同故障类型下各模态的贡献度",
             fontsize=14, fontweight="bold", y=1.03)
plt.tight_layout()
fig.savefig(f"{OUT}/fig24_gate_weights_analysis.png", bbox_inches="tight")
plt.close()

# ============================================================
# fig25: Feature importance / contribution by modality (stacked area)
# ============================================================
print("Drawing fig25_modality_contribution_stacked...")

# For each fault type, show the relative gate contribution
gate_by_ft = np.zeros((len(ft_names), 3))  # M, L, T
for ft_idx in range(len(ft_names)):
    mask = ft_labels == ft_idx
    gate_by_ft[ft_idx, 0] = gate_m_vals[mask].mean()
    gate_by_ft[ft_idx, 1] = gate_l_vals[mask].mean()
    gate_by_ft[ft_idx, 2] = gate_t_vals[mask].mean()

# Normalize to sum=1
gate_by_ft_norm = gate_by_ft / gate_by_ft.sum(axis=1, keepdims=True)

fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(ft_names))
width = 0.6

bottom = np.zeros(len(ft_names))
colors_stack = [C["blue"], C["green"], C["orange"]]
labels_stack = ["Metrics (指标)", "Logs (日志)", "Traces (追踪)"]

for i, (color, label) in enumerate(zip(colors_stack, labels_stack)):
    bars = ax.bar(x, gate_by_ft_norm[:, i], width, bottom=bottom,
                  color=color, alpha=0.85, label=label, edgecolor="white", linewidth=0.8)
    # Add percentage text
    for j, (b, val) in enumerate(zip(bars, gate_by_ft_norm[:, i])):
        if val > 0.08:
            ax.text(b.get_x() + b.get_width()/2, bottom[j] + val/2,
                    f"{val:.0%}", ha="center", va="center", fontsize=9,
                    fontweight="bold", color="white")
    bottom += gate_by_ft_norm[:, i]

ax.set_xticks(x)
ax.set_xticklabels([n.upper() for n in ft_names], fontsize=11)
ax.set_ylabel("模态贡献比例", fontsize=12)
ax.set_ylim(0, 1.05)
ax.set_title("各故障类型下三种模态的贡献比例 (门控权重)", fontsize=14, fontweight="bold")
ax.legend(fontsize=10, loc="upper right", framealpha=0.9)
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(f"{OUT}/fig25_modality_contribution_stacked.png", bbox_inches="tight")
plt.close()

# ============================================================
# fig26: PCA 2D projection with decision boundaries feel
# ============================================================
print("Drawing fig26_pca_landscape...")
pca = PCA(n_components=2, random_state=42)
pca_emb = pca.fit_transform(projection_feats)

fig, ax = plt.subplots(figsize=(10, 8))

# Background density
from scipy.ndimage import gaussian_filter
xmin, xmax = pca_emb[:, 0].min()-2, pca_emb[:, 0].max()+2
ymin, ymax = pca_emb[:, 1].min()-2, pca_emb[:, 1].max()+2
xx, yy = np.meshgrid(np.linspace(xmin, xmax, 200), np.linspace(ymin, ymax, 200))

for ft_idx in range(len(ft_names)):
    mask = ft_labels == ft_idx
    pts = pca_emb[mask]
    density = np.zeros_like(xx)
    for p in pts:
        density += np.exp(-((xx-p[0])**2 + (yy-p[1])**2) / 8)
    density = gaussian_filter(density, sigma=3)
    ax.contourf(xx, yy, density, levels=5, alpha=0.06,
                colors=[ft_color_map[ft_idx]])
    ax.contour(xx, yy, density, levels=[density.max()*0.3],
               colors=[ft_color_map[ft_idx]], alpha=0.4, linewidths=1.5)

for ft_idx, ft_name in enumerate(ft_names):
    mask = ft_labels == ft_idx
    ax.scatter(pca_emb[mask, 0], pca_emb[mask, 1],
               c=ft_color_map[ft_idx], marker=ft_marker_map[ft_idx],
               s=100, alpha=0.9, edgecolors="white", linewidth=0.8,
               label=ft_name.upper(), zorder=5)

ax.set_xlabel(f"PC1 (方差解释率: {pca.explained_variance_ratio_[0]:.1%})", fontsize=12)
ax.set_ylabel(f"PC2 (方差解释率: {pca.explained_variance_ratio_[1]:.1%})", fontsize=12)
ax.set_title("PCA特征空间: 多模态融合特征的故障类型聚类分析", fontsize=14, fontweight="bold")
ax.legend(title="故障类型", fontsize=10, title_fontsize=11, framealpha=0.9)
ax.grid(True, alpha=0.1)
fig.savefig(f"{OUT}/fig26_pca_landscape.png", bbox_inches="tight")
plt.close()

# ============================================================
# fig27: Service graph with fault propagation flow (networkx-style)
# ============================================================
print("Drawing fig27_graph_propagation_viz...")

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fault_cases = [
    ("checkoutservice_cpu", "checkout CPU故障"),
    ("currencyservice_delay", "currency延迟故障"),
    ("emailservice_loss", "email丢包故障"),
]

positions = {
    "adservice": (0.5, 3), "cartservice": (4.5, 3),
    "checkoutservice": (2.5, 2), "currencyservice": (1, 1),
    "emailservice": (4, 1), "frontend": (2.5, 4),
    "paymentservice": (1, 0), "productcatalogservice": (0, 2),
    "recommendationservice": (4, 2),
    "redis": (5, 2), "shippingservice": (2.5, 0),
}

for ax_idx, (scenario, title) in enumerate(fault_cases):
    ax = axes[ax_idx]
    ax.set_xlim(-0.8, 5.8); ax.set_ylim(-0.8, 4.8)
    ax.axis("off")
    ax.set_title(title, fontsize=12, fontweight="bold")

    # Find the case
    case_idx = None
    for i, s in enumerate(samples):
        if s["scenario"] == scenario:
            case_idx = i
            break
    if case_idx is None:
        continue

    # Compute anomaly scores from metrics
    m_feat = all_metrics[case_idx]  # (11, 40)
    anomaly = np.linalg.norm(m_feat, axis=1)
    anomaly_norm = anomaly / (anomaly.max() + 1e-10)
    root_svc = scenarios[case_idx].rsplit("_", 1)[0]

    # Draw edges
    adj = graph_adj
    for i in range(len(svc_names)):
        for j in range(len(svc_names)):
            if adj[i, j] > 0.05 and i != j:
                si, sj = svc_names[i], svc_names[j]
                if si in positions and sj in positions:
                    x1, y1 = positions[si]
                    x2, y2 = positions[sj]
                    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                                arrowprops=dict(arrowstyle="-|>", color="#cccccc",
                                                lw=0.8, connectionstyle="arc3,rad=0.1"))

    # Draw nodes with anomaly intensity
    cmap_nodes = plt.cm.YlOrRd
    for svc_idx, svc in enumerate(svc_names):
        if svc not in positions:
            continue
        x, y = positions[svc]
        intensity = anomaly_norm[svc_idx]
        color = cmap_nodes(intensity * 0.8 + 0.1)
        size = 0.35 + intensity * 0.2

        if svc == root_svc:
            # Root cause: star shape
            ring = plt.Circle((x, y), size+0.08, fill=False,
                               edgecolor="red", linewidth=3, linestyle="-", zorder=4)
            ax.add_patch(ring)

        circle = plt.Circle((x, y), size, color=color, zorder=5,
                             edgecolor="white", linewidth=1.5)
        ax.add_patch(circle)
        short_name = svc.replace("service", "").replace("-", "")[:8]
        ax.text(x, y, short_name, ha="center", va="center",
                fontsize=6, fontweight="bold", color="white" if intensity > 0.5 else "black",
                zorder=6)
        if intensity > 0.3:
            ax.text(x, y-size-0.15, f"{intensity:.2f}", ha="center",
                    fontsize=6, color=C["red"])

# Add colorbar
sm = plt.cm.ScalarMappable(cmap=plt.cm.YlOrRd, norm=plt.Normalize(0, 1))
sm.set_array([])
cbar = fig.colorbar(sm, ax=axes, shrink=0.6, aspect=20, pad=0.02)
cbar.set_label("异常程度 (归一化)", fontsize=11)

fig.suptitle("故障传播可视化: 不同故障场景下各服务的异常程度 (红色圆圈=根因服务)",
             fontsize=13, fontweight="bold", y=1.03)
plt.tight_layout()
fig.savefig(f"{OUT}/fig27_graph_propagation_viz.png", bbox_inches="tight")
plt.close()

# ============================================================
# fig28: Multi-modal feature heatmap per service (single case deep dive)
# ============================================================
print("Drawing fig28_multimodal_feature_heatmap...")
case_idx = 0  # checkoutservice_cpu case 1
scenario_name = samples[case_idx]["scenario"]

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

data_parts = [
    (all_metrics[case_idx], "Metrics Features (40D)", "YlOrRd"),
    (all_logs[case_idx], "Log Features (8D)", "YlGn"),
    (all_traces[case_idx], "Trace Features (10D)", "YlOrBr"),
]

for ax, (data, title, cmap) in zip(axes, data_parts):
    # Clip for visualization
    vmax = np.percentile(np.abs(data[np.isfinite(data)]), 95) if np.any(np.isfinite(data)) else 1
    sns.heatmap(data, cmap=cmap, ax=ax, center=0,
                yticklabels=[s.replace("service","")[:10] for s in svc_names],
                xticklabels=False, vmin=-vmax, vmax=vmax,
                linewidths=0.3, linecolor="white",
                cbar_kws={"shrink": 0.7})
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_ylabel("" if ax != axes[0] else "微服务", fontsize=10)
    ax.set_xlabel("特征维度", fontsize=10)

    # Highlight root cause service
    rc_idx = samples[case_idx]["root_cause_idx"]
    ax.add_patch(plt.Rectangle((0, rc_idx), data.shape[1], 1,
                                fill=False, edgecolor="red", linewidth=2.5))

fig.suptitle(f"单案例多模态特征热力图 ({scenario_name})\n红色边框=根因服务",
             fontsize=14, fontweight="bold", y=1.05)
plt.tight_layout()
fig.savefig(f"{OUT}/fig28_multimodal_feature_heatmap.png", bbox_inches="tight")
plt.close()

# ============================================================
# fig29: Method comparison with grouped metrics (publication style)
# ============================================================
print("Drawing fig29_method_comparison_publication...")

with open("/home/siton02/md0/crf/wfw/results/re2ob_results.json") as f:
    main_results = json.load(f)

methods = ["RandomWalk", "MetricsOnly", "LogsOnly", "TracesOnly",
           "ConcatFusion-MLP", "ConcatFusion-GNN", "MMRCA-NoGNN", "MMRCA"]
display_names = ["RandomWalk", "Metrics", "Logs", "Traces",
                 "Concat+MLP", "Concat+GNN", "Ours-NoGNN", "MMRCA(Ours)"]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

metrics_list = [
    ("A@1", "Top-1 根因定位准确率 (%)", C["blue"]),
    ("MRR", "平均倒数排名 (MRR)", C["purple"]),
    ("FT_Acc", "故障类型分类准确率 (%)", C["orange"]),
    ("FT_F1", "故障类型分类 Macro-F1 (%)", C["green"]),
]

for ax, (metric, title, color) in zip(axes.flat, metrics_list):
    vals = [main_results[m]["avg"].get(metric, 0) for m in methods]
    errs = [main_results[m]["std"].get(metric, 0) for m in methods]

    x = np.arange(len(methods))
    colors_bar = [C["gray"]] + [C["blue"], C["green"], C["orange"]] + \
                 [C["teal"], C["purple"]] + [C["gold"], C["red"]]

    bars = ax.bar(x, vals, yerr=errs, color=colors_bar, alpha=0.85,
                  capsize=3, edgecolor="white", linewidth=0.8,
                  error_kw={"linewidth": 1, "capthick": 1})

    # Highlight best
    best_idx = np.argmax(vals[1:]) + 1  # skip RandomWalk
    bars[best_idx].set_edgecolor("red")
    bars[best_idx].set_linewidth(2.5)

    for bar, val in zip(bars, vals):
        if val > 0:
            fmt = f"{val:.3f}" if metric == "MRR" else f"{val:.1f}"
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+max(errs)*0.3+0.5,
                    fmt, ha="center", fontsize=7.5, fontweight="bold", rotation=0)

    ax.set_xticks(x)
    ax.set_xticklabels(display_names, fontsize=8, rotation=30, ha="right")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)

    if metric == "MRR":
        ax.set_ylim(0, 1.15)
    else:
        ax.set_ylim(0, 115)

fig.suptitle("RE2-OB 全方法性能对比 (红框=最佳)", fontsize=15, fontweight="bold", y=1.02)
plt.tight_layout()
fig.savefig(f"{OUT}/fig29_method_comparison_publication.png", bbox_inches="tight")
plt.close()

# ============================================================
# fig30: Parallel coordinates plot
# ============================================================
print("Drawing fig30_parallel_coordinates...")

fig, ax = plt.subplots(figsize=(12, 6))

dims_pc = ["A@1", "A@3", "MRR", "FT_Acc", "FT_F1"]
dim_labels = ["A@1(%)", "A@3(%)", "MRR\n(x100)", "FT_Acc(%)", "FT_F1(%)"]

methods_pc = {
    "MetricsOnly":     ([97.8, 100.0, 98.9, 61.6, 61.0], C["blue"], "-", "o"),
    "ConcatFusion-MLP":([100.0, 100.0, 100.0, 64.7, 64.1], C["teal"], "--", "s"),
    "ConcatFusion-GNN":([96.7, 98.9, 97.7, 79.2, 78.8], C["purple"], "-.", "D"),
    "MMRCA-NoGNN":     ([97.8, 100.0, 98.9, 84.5, 84.9], C["gold"], "-", "^"),
    "MMRCA(Ours)":     ([97.8, 98.9, 98.6, 78.9, 77.0], C["red"], "-", "P"),
}

x_coords = np.arange(len(dims_pc))
for method_name, (vals, color, ls, marker) in methods_pc.items():
    ax.plot(x_coords, vals, color=color, linewidth=2.5, alpha=0.85,
            marker=marker, markersize=10, markeredgecolor="white",
            markeredgewidth=1.5, label=method_name, linestyle=ls, zorder=3)

# Shade the "weakness" zone
ax.axhspan(0, 50, alpha=0.04, color="red")
ax.axhspan(80, 105, alpha=0.04, color="green")

ax.set_xticks(x_coords)
ax.set_xticklabels(dim_labels, fontsize=11)
ax.set_ylabel("得分", fontsize=12)
ax.set_ylim(50, 105)
ax.set_title("平行坐标图: 各方法多维性能对比", fontsize=14, fontweight="bold")
ax.legend(fontsize=9, loc="lower left", framealpha=0.9, ncol=2)
ax.grid(True, axis="y", alpha=0.2)
ax.spines[["top", "right"]].set_visible(False)

# Add vertical separator lines
for xc in x_coords:
    ax.axvline(x=xc, color="#ddd", linewidth=0.5, zorder=0)

fig.savefig(f"{OUT}/fig30_parallel_coordinates.png", bbox_inches="tight")
plt.close()

# ============================================================
print(f"\nAll advanced figures done!")
print(f"New figures: fig20-fig30")
os.system(f"ls -lh {OUT}/fig2*.png {OUT}/fig30*.png")
