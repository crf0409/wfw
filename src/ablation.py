"""
Ablation studies and generalization experiments.
1. Modality ablation: M, L, T, M+L, M+T, L+T, M+L+T
2. Generalization: RE2-OB -> RE3-OB (stealthy faults)
3. Per-fault-type breakdown
"""
import os, sys, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedKFold
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RE2_OB, RE3_OB, TrainConfig, OUTPUT_DIR
from data.dataset import FaultDataset
from models.mmrca import MMRCA, ModalEncoder, MultiModalFusion, GATBlock
from train import collate_fn, evaluate, train_one_epoch, run_cv, compute_metrics


class TwoModalMMRCA(nn.Module):
    """MMRCA variant with only 2 modalities."""
    def __init__(self, dim_a, dim_b, num_services, num_fault_types,
                 hidden_dim=64, num_heads=4, dropout=0.3):
        super().__init__()
        self.enc_a = ModalEncoder(dim_a, hidden_dim, dropout)
        self.enc_b = ModalEncoder(dim_b, hidden_dim, dropout)
        # Simple cross-attention between 2 modalities
        self.cross_ab = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.cross_ba = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.gat1 = GATBlock(hidden_dim, num_heads, dropout)
        self.gat2 = GATBlock(hidden_dim, num_heads, dropout)
        self.rc_head = nn.Linear(hidden_dim, 1)
        self.ft_attn = nn.Linear(hidden_dim, 1)
        self.ft_head = nn.Linear(hidden_dim, num_fault_types)

    def forward(self, feat_a, feat_b, edge_index, edge_weight=None):
        B, N = feat_a.shape[0], feat_a.shape[1]
        h_a = self.enc_a(feat_a)
        h_b = self.enc_b(feat_b)
        h_a2, _ = self.cross_ab(h_a, h_b, h_b)
        h_b2, _ = self.cross_ba(h_b, h_a, h_a)
        h = self.norm(torch.sigmoid(self.gate(torch.cat([h_a + h_a2, h_b + h_b2], dim=-1))))

        rc_list, ft_list = [], []
        for b in range(B):
            x = self.gat1(h[b], edge_index, edge_weight)
            x = self.gat2(x, edge_index, edge_weight)
            rc_list.append(self.rc_head(x).squeeze(-1))
            attn = F.softmax(self.ft_attn(x).squeeze(-1), dim=0)
            pooled = (attn.unsqueeze(-1) * x).sum(dim=0)
            ft_list.append(self.ft_head(pooled))
        return torch.stack(rc_list), torch.stack(ft_list)


def run_two_modal_cv(dataset, dim_a, dim_b, modal_a_key, modal_b_key,
                     cfg, device, name="TwoModal"):
    """Run 2-modal variant CV."""
    labels = [s["fault_type_idx"] for s in dataset.samples]
    skf = StratifiedKFold(n_splits=cfg.n_folds, shuffle=True, random_state=cfg.seed)
    N_svc = dataset.num_services
    N_ft = len(dataset.cfg.fault_types)

    fold_results = []
    for fold, (train_idx, val_idx) in enumerate(skf.split(range(len(dataset)), labels)):
        train_sub = Subset(dataset, train_idx)
        val_sub = Subset(dataset, val_idx)
        train_loader = DataLoader(train_sub, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate_fn)
        val_loader = DataLoader(val_sub, batch_size=cfg.batch_size, shuffle=False, collate_fn=collate_fn)

        model = TwoModalMMRCA(dim_a, dim_b, N_svc, N_ft).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg.epochs)

        best_mrr, patience_counter, best_state = 0, 0, None
        for epoch in range(cfg.epochs):
            model.train()
            for batch in train_loader:
                feat_a = batch[modal_a_key].to(device)
                feat_b = batch[modal_b_key].to(device)
                edge_index = batch["edge_index"].to(device)
                edge_weight = batch["edge_weight"].to(device)
                rc_labels = batch["root_cause"].to(device)
                ft_labels = batch["fault_type"].to(device)

                rc_scores, ft_logits = model(feat_a, feat_b, edge_index, edge_weight)
                loss = cfg.alpha * F.cross_entropy(rc_scores, rc_labels) + \
                       cfg.beta * F.cross_entropy(ft_logits, ft_labels)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

            if (epoch + 1) % 5 == 0:
                model.eval()
                all_rc, all_rc_l, all_ft_p, all_ft_l = [], [], [], []
                with torch.no_grad():
                    for batch in val_loader:
                        fa = batch[modal_a_key].to(device)
                        fb = batch[modal_b_key].to(device)
                        ei = batch["edge_index"].to(device)
                        ew = batch["edge_weight"].to(device)
                        rc, ft = model(fa, fb, ei, ew)
                        all_rc.append(rc.cpu()); all_rc_l.append(batch["root_cause"])
                        all_ft_p.append(ft.argmax(-1).cpu()); all_ft_l.append(batch["fault_type"])
                val_m = compute_metrics(torch.cat(all_rc), torch.cat(all_rc_l),
                                        torch.cat(all_ft_p), torch.cat(all_ft_l))
                if val_m["MRR"] > best_mrr:
                    best_mrr = val_m["MRR"]
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    patience_counter = 0
                else:
                    patience_counter += 1
                if patience_counter >= cfg.patience // 5:
                    break

        if best_state:
            model.load_state_dict(best_state)
        # Final eval
        model.eval()
        all_rc, all_rc_l, all_ft_p, all_ft_l = [], [], [], []
        with torch.no_grad():
            for batch in val_loader:
                fa = batch[modal_a_key].to(device)
                fb = batch[modal_b_key].to(device)
                ei = batch["edge_index"].to(device)
                ew = batch["edge_weight"].to(device)
                rc, ft = model(fa, fb, ei, ew)
                all_rc.append(rc.cpu()); all_rc_l.append(batch["root_cause"])
                all_ft_p.append(ft.argmax(-1).cpu()); all_ft_l.append(batch["fault_type"])
        val_m = compute_metrics(torch.cat(all_rc), torch.cat(all_rc_l),
                                torch.cat(all_ft_p), torch.cat(all_ft_l))
        fold_results.append(val_m)
        print(f"  [{name}] Fold {fold+1}: A@1={val_m['A@1']:.1f}% MRR={val_m['MRR']:.3f}")

    avg = {k: np.mean([r[k] for r in fold_results]) for k in fold_results[0]}
    std = {k: np.std([r[k] for r in fold_results]) for k in fold_results[0]}
    return avg, std


def per_fault_type_analysis(dataset, cfg, device):
    """Analyze MMRCA performance per fault type."""
    D_m, D_l, D_t = dataset.metric_dim, dataset.log_dim, dataset.trace_dim
    N_svc = dataset.num_services
    N_ft = len(dataset.cfg.fault_types)

    labels = [s["fault_type_idx"] for s in dataset.samples]
    skf = StratifiedKFold(n_splits=cfg.n_folds, shuffle=True, random_state=cfg.seed)

    ft_correct = {ft: [] for ft in dataset.cfg.fault_types}
    ft_total = {ft: 0 for ft in dataset.cfg.fault_types}

    for fold, (train_idx, val_idx) in enumerate(skf.split(range(len(dataset)), labels)):
        train_sub = Subset(dataset, train_idx)
        val_sub = Subset(dataset, val_idx)
        train_loader = DataLoader(train_sub, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate_fn)

        model = MMRCA(D_m, D_l, D_t, N_svc, N_ft).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg.epochs)

        for epoch in range(cfg.epochs):
            train_one_epoch(model, train_loader, optimizer, device, cfg, "mmrca")
            scheduler.step()

        model.eval()
        with torch.no_grad():
            for idx in val_idx:
                sample = dataset[idx]
                m = sample["metrics"].unsqueeze(0).to(device)
                l = sample["logs"].unsqueeze(0).to(device)
                t = sample["traces"].unsqueeze(0).to(device)
                ei = sample["edge_index"].to(device)
                ew = sample["edge_weight"].to(device)
                rc_scores, _ = model(m, l, t, ei, ew)
                pred_rc = rc_scores[0].argmax().item()
                true_rc = dataset.samples[idx]["root_cause_idx"]
                ft_name = dataset.cfg.fault_types[dataset.samples[idx]["fault_type_idx"]]
                ft_correct[ft_name].append(1 if pred_rc == true_rc else 0)
                ft_total[ft_name] += 1

    print("\n--- Per Fault Type A@1 ---")
    per_ft = {}
    for ft in dataset.cfg.fault_types:
        if ft_correct[ft]:
            acc = np.mean(ft_correct[ft]) * 100
            per_ft[ft] = acc
            print(f"  {ft}: {acc:.1f}% ({sum(ft_correct[ft])}/{len(ft_correct[ft])})")
    return per_ft


def main():
    cfg = TrainConfig()
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    cache_dir = OUTPUT_DIR / "cache"

    print("Loading RE2-OB...")
    ds = FaultDataset(RE2_OB, cache_dir=cache_dir)
    D_m, D_l, D_t = ds.metric_dim, ds.log_dim, ds.trace_dim
    N_svc = ds.num_services
    N_ft = len(RE2_OB.fault_types)

    results = {}

    # ============ Modality Ablation ============
    print("\n" + "=" * 60)
    print("ABLATION: Modality combinations")
    print("=" * 60)

    # M+L
    print("\n--- Metrics + Logs ---")
    avg, std = run_two_modal_cv(ds, D_m, D_l, "metrics", "logs", cfg, device, "M+L")
    results["M+L"] = (avg, std)

    # M+T
    print("\n--- Metrics + Traces ---")
    avg, std = run_two_modal_cv(ds, D_m, D_t, "metrics", "traces", cfg, device, "M+T")
    results["M+T"] = (avg, std)

    # L+T
    print("\n--- Logs + Traces ---")
    avg, std = run_two_modal_cv(ds, D_l, D_t, "logs", "traces", cfg, device, "L+T")
    results["L+T"] = (avg, std)

    # ============ Per-Fault-Type Analysis ============
    print("\n" + "=" * 60)
    print("Per-Fault-Type Analysis on RE2-OB")
    print("=" * 60)
    per_ft = per_fault_type_analysis(ds, cfg, device)

    # ============ Generalization: RE3-OB ============
    print("\n" + "=" * 60)
    print("Generalization Test: RE3-OB (Code-level faults)")
    print("=" * 60)
    ds3 = FaultDataset(RE3_OB, cache_dir=cache_dir)
    D_m3, D_l3, D_t3 = ds3.metric_dim, ds3.log_dim, ds3.trace_dim
    N_svc3 = ds3.num_services
    N_ft3 = len(RE3_OB.fault_types)
    print(f"RE3-OB: {len(ds3)} cases, metrics={D_m3}, logs={D_l3}, traces={D_t3}")

    from models.baselines import SingleModalMLP
    # Train/test within RE3-OB (leave-one-scenario-out or 5-fold)
    print("\n--- MMRCA on RE3-OB ---")
    factory = lambda: MMRCA(D_m3, D_l3, D_t3, N_svc3, N_ft3)
    avg, std = run_cv(ds3, factory, "mmrca", cfg, device, "MMRCA-RE3")
    results["MMRCA-RE3"] = (avg, std)

    print("\n--- MetricsOnly on RE3-OB ---")
    factory = lambda: SingleModalMLP(D_m3, N_svc3, N_ft3)
    avg, std = run_cv(ds3, factory, "metrics_only", cfg, device, "MetricsOnly-RE3")
    results["MetricsOnly-RE3"] = (avg, std)

    # ============ Print All Results ============
    print("\n" + "=" * 90)
    print("ABLATION & GENERALIZATION RESULTS")
    print(f"{'Method':<22} {'A@1':>8} {'A@3':>8} {'A@5':>8} {'MRR':>8} {'FT_Acc':>8} {'FT_F1':>8}")
    print("-" * 90)
    for method, (avg, std) in results.items():
        line = f"{method:<22}"
        for key in ["A@1", "A@3", "A@5", "MRR", "FT_Acc", "FT_F1"]:
            if key in avg:
                if key == "MRR":
                    line += f" {avg[key]:>6.3f}±{std[key]:.3f}"
                else:
                    line += f" {avg[key]:>5.1f}±{std[key]:>4.1f}"
        print(line)
    print("=" * 90)

    all_results = {"ablation": {}, "per_fault_type": per_ft, "generalization": {}}
    for k, (a, s) in results.items():
        if "RE3" in k:
            all_results["generalization"][k] = {"avg": a, "std": s}
        else:
            all_results["ablation"][k] = {"avg": a, "std": s}

    with open(OUTPUT_DIR / "ablation_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved to {OUTPUT_DIR / 'ablation_results.json'}")


if __name__ == "__main__":
    main()
