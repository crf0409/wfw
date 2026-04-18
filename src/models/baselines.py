"""
Baseline models for comparison.
1. SingleModal-MLP (metrics/logs/traces only)
2. ConcatFusion-MLP (simple concatenation, no graph)
3. ConcatFusion-GNN (concat + GAT, no attention fusion)
4. MMRCA-NoGNN (attention fusion, no graph)
5. RandomWalk (unsupervised)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
import numpy as np


class SingleModalMLP(nn.Module):
    """Baseline: single modality + MLP."""
    def __init__(self, input_dim, num_services, num_fault_types,
                 hidden_dim=64, dropout=0.3):
        super().__init__()
        self.num_services = num_services
        flat_dim = input_dim * num_services
        self.encoder = nn.Sequential(
            nn.Linear(flat_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.rc_head = nn.Linear(hidden_dim, num_services)
        self.ft_head = nn.Linear(hidden_dim, num_fault_types)

    def forward(self, modal_input, edge_index=None, edge_weight=None):
        """modal_input: (B, N, D)"""
        B = modal_input.shape[0]
        x = modal_input.reshape(B, -1)
        h = self.encoder(x)
        rc_scores = self.rc_head(h)      # (B, N)
        ft_logits = self.ft_head(h)      # (B, num_ft)
        return rc_scores, ft_logits


class ConcatFusionMLP(nn.Module):
    """Baseline: concatenate all modalities + MLP."""
    def __init__(self, metric_dim, log_dim, trace_dim, num_services,
                 num_fault_types, hidden_dim=64, dropout=0.3):
        super().__init__()
        total_dim = (metric_dim + log_dim + trace_dim) * num_services
        self.encoder = nn.Sequential(
            nn.Linear(total_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.rc_head = nn.Linear(hidden_dim, num_services)
        self.ft_head = nn.Linear(hidden_dim, num_fault_types)

    def forward(self, metrics, logs, traces, edge_index=None, edge_weight=None):
        B = metrics.shape[0]
        x = torch.cat([metrics, logs, traces], dim=-1).reshape(B, -1)
        h = self.encoder(x)
        return self.rc_head(h), self.ft_head(h)


class ConcatFusionGNN(nn.Module):
    """Baseline: concatenate modalities + GAT (no attention fusion)."""
    def __init__(self, metric_dim, log_dim, trace_dim, num_services,
                 num_fault_types, hidden_dim=64, num_heads=4, dropout=0.3):
        super().__init__()
        total_dim = metric_dim + log_dim + trace_dim
        self.proj = nn.Sequential(
            nn.Linear(total_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.gat1 = GATConv(hidden_dim, hidden_dim // num_heads, heads=num_heads,
                            dropout=dropout, add_self_loops=True)
        self.gat2 = GATConv(hidden_dim, hidden_dim // num_heads, heads=num_heads,
                            dropout=dropout, add_self_loops=True)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.rc_head = nn.Linear(hidden_dim, 1)
        self.ft_attn = nn.Linear(hidden_dim, 1)
        self.ft_head = nn.Linear(hidden_dim, num_fault_types)

    def forward(self, metrics, logs, traces, edge_index, edge_weight=None):
        B, N = metrics.shape[0], metrics.shape[1]
        x_cat = torch.cat([metrics, logs, traces], dim=-1)  # (B, N, D_total)

        rc_list, ft_list = [], []
        for b in range(B):
            x = self.proj(x_cat[b])
            x = self.norm1(x + F.relu(self.gat1(x, edge_index)))
            x = self.norm2(x + F.relu(self.gat2(x, edge_index)))
            rc_list.append(self.rc_head(x).squeeze(-1))
            attn = F.softmax(self.ft_attn(x).squeeze(-1), dim=0)
            pooled = (attn.unsqueeze(-1) * x).sum(dim=0)
            ft_list.append(self.ft_head(pooled))

        return torch.stack(rc_list), torch.stack(ft_list)


class MMRCANoGNN(nn.Module):
    """Ablation: MMRCA without GNN (fusion only)."""
    def __init__(self, metric_dim, log_dim, trace_dim, num_services,
                 num_fault_types, hidden_dim=64, num_heads=4, dropout=0.3):
        super().__init__()
        from models.mmrca import ModalEncoder, MultiModalFusion
        self.metric_enc = ModalEncoder(metric_dim, hidden_dim, dropout)
        self.log_enc = ModalEncoder(log_dim, hidden_dim, dropout)
        self.trace_enc = ModalEncoder(trace_dim, hidden_dim, dropout)
        self.fusion = MultiModalFusion(hidden_dim, num_heads)
        self.rc_head = nn.Linear(hidden_dim, 1)
        self.ft_attn = nn.Linear(hidden_dim, 1)
        self.ft_head = nn.Linear(hidden_dim, num_fault_types)

    def forward(self, metrics, logs, traces, edge_index=None, edge_weight=None):
        h_m = self.metric_enc(metrics)
        h_l = self.log_enc(logs)
        h_t = self.trace_enc(traces)
        h = self.fusion(h_m, h_l, h_t)  # (B, N, H)

        rc_scores = self.rc_head(h).squeeze(-1)  # (B, N)
        B, N, H = h.shape
        ft_list = []
        for b in range(B):
            attn = F.softmax(self.ft_attn(h[b]).squeeze(-1), dim=0)
            pooled = (attn.unsqueeze(-1) * h[b]).sum(dim=0)
            ft_list.append(self.ft_head(pooled))
        return rc_scores, torch.stack(ft_list)


def random_walk_baseline(metrics_np: np.ndarray, adj: np.ndarray,
                         num_steps=20, restart_prob=0.15) -> np.ndarray:
    """
    Unsupervised random walk baseline.
    Uses anomaly scores from metrics as teleport probabilities.
    Args:
        metrics_np: (N, D) metric features for one case
        adj: (N, N) adjacency matrix
    Returns:
        scores: (N,) root cause scores
    """
    N = metrics_np.shape[0]
    # Anomaly score: L2 norm of feature vector (already z-scored)
    anomaly = np.linalg.norm(metrics_np, axis=1)
    anomaly = anomaly / (anomaly.sum() + 1e-10)

    # Transition matrix
    trans = adj.copy()
    row_sum = trans.sum(axis=1, keepdims=True) + 1e-10
    trans = trans / row_sum

    # Personalized PageRank
    scores = anomaly.copy()
    for _ in range(num_steps):
        scores = (1 - restart_prob) * trans.T @ scores + restart_prob * anomaly
    return scores
