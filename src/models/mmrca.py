"""
MMRCA: Multi-Modal Root Cause Analyzer
Core model with cross-modal attention fusion + GAT.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv


class ModalEncoder(nn.Module):
    """2-layer MLP encoder for a single modality."""
    def __init__(self, input_dim, hidden_dim, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, x):
        return self.net(x)


class CrossModalAttention(nn.Module):
    """Cross-modal attention: query from one modality, key/value from another."""
    def __init__(self, hidden_dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, query, kv):
        # query, kv: (batch, num_services, hidden_dim)
        out, _ = self.attn(query, kv, kv)
        return self.norm(query + out)


class GatedFusion(nn.Module):
    """Gated fusion of three modality representations."""
    def __init__(self, hidden_dim):
        super().__init__()
        self.gate_m = nn.Linear(hidden_dim * 3, hidden_dim)
        self.gate_l = nn.Linear(hidden_dim * 3, hidden_dim)
        self.gate_t = nn.Linear(hidden_dim * 3, hidden_dim)

    def forward(self, h_m, h_l, h_t):
        concat = torch.cat([h_m, h_l, h_t], dim=-1)
        g_m = torch.sigmoid(self.gate_m(concat))
        g_l = torch.sigmoid(self.gate_l(concat))
        g_t = torch.sigmoid(self.gate_t(concat))
        return g_m * h_m + g_l * h_l + g_t * h_t


class MultiModalFusion(nn.Module):
    """Full cross-modal attention fusion module."""
    def __init__(self, hidden_dim, num_heads=4, dropout=0.1):
        super().__init__()
        # Cross-modal attention (6 directions)
        self.m_from_l = CrossModalAttention(hidden_dim, num_heads, dropout)
        self.m_from_t = CrossModalAttention(hidden_dim, num_heads, dropout)
        self.l_from_m = CrossModalAttention(hidden_dim, num_heads, dropout)
        self.l_from_t = CrossModalAttention(hidden_dim, num_heads, dropout)
        self.t_from_m = CrossModalAttention(hidden_dim, num_heads, dropout)
        self.t_from_l = CrossModalAttention(hidden_dim, num_heads, dropout)
        self.gate = GatedFusion(hidden_dim)

    def forward(self, h_m, h_l, h_t):
        # Cross-modal attention
        h_m_new = self.m_from_l(h_m, h_l) + self.m_from_t(h_m, h_t)
        h_l_new = self.l_from_m(h_l, h_m) + self.l_from_t(h_l, h_t)
        h_t_new = self.t_from_m(h_t, h_m) + self.t_from_l(h_t, h_l)
        # Gated fusion
        return self.gate(h_m_new, h_l_new, h_t_new)


class GATBlock(nn.Module):
    """GAT layer with residual connection."""
    def __init__(self, hidden_dim, num_heads=4, dropout=0.3):
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.gat = GATConv(hidden_dim, hidden_dim // num_heads, heads=num_heads,
                           dropout=dropout, add_self_loops=False)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_weight=None):
        out = self.gat(x, edge_index)
        return self.norm(x + self.dropout(out))


class MMRCA(nn.Module):
    """Multi-Modal Root Cause Analyzer."""
    def __init__(self, metric_dim, log_dim, trace_dim, num_services,
                 num_fault_types, hidden_dim=64, num_heads=4,
                 num_gnn_layers=2, dropout=0.3):
        super().__init__()
        self.num_services = num_services

        # Per-modality encoders
        self.metric_enc = ModalEncoder(metric_dim, hidden_dim, dropout)
        self.log_enc = ModalEncoder(log_dim, hidden_dim, dropout)
        self.trace_enc = ModalEncoder(trace_dim, hidden_dim, dropout)

        # Cross-modal fusion
        self.fusion = MultiModalFusion(hidden_dim, num_heads, dropout=0.1)

        # GNN layers
        self.gnn_layers = nn.ModuleList([
            GATBlock(hidden_dim, num_heads, dropout)
            for _ in range(num_gnn_layers)
        ])

        # Root cause head: per-node score (after GNN)
        self.rc_head = nn.Linear(hidden_dim, 1)

        # Fault type head: from fused features BEFORE GNN
        # Rationale: root cause needs graph propagation (which service),
        # fault type needs modality fusion signals (what type of fault)
        self.ft_attn = nn.Linear(hidden_dim, 1)
        self.ft_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_fault_types),
        )

    def forward(self, metrics, logs, traces, edge_index, edge_weight=None):
        """
        Args:
            metrics: (B, N, D_m)
            logs: (B, N, D_l)
            traces: (B, N, D_t)
            edge_index: (2, E)
            edge_weight: (E,) optional
        Returns:
            rc_scores: (B, N) root cause scores
            ft_logits: (B, num_fault_types)
        """
        B, N = metrics.shape[0], metrics.shape[1]

        # Encode each modality
        h_m = self.metric_enc(metrics)   # (B, N, H)
        h_l = self.log_enc(logs)
        h_t = self.trace_enc(traces)

        # Cross-modal fusion
        h_fused = self.fusion(h_m, h_l, h_t)  # (B, N, H)

        # Fault type: from fused features (before GNN distorts them)
        ft_logits_list = []
        for b in range(B):
            attn_w = F.softmax(self.ft_attn(h_fused[b]).squeeze(-1), dim=0)
            pooled = (attn_w.unsqueeze(-1) * h_fused[b]).sum(dim=0)
            ft_logits_list.append(self.ft_head(pooled))
        ft_logits = torch.stack(ft_logits_list)

        # GNN for root cause: propagate fault signals along service graph
        rc_scores_list = []
        for b in range(B):
            x = h_fused[b]  # (N, H)
            for gnn in self.gnn_layers:
                x = gnn(x, edge_index, edge_weight)
            scores = self.rc_head(x).squeeze(-1)  # (N,)
            rc_scores_list.append(scores)
        rc_scores = torch.stack(rc_scores_list)

        return rc_scores, ft_logits
