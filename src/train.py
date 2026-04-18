"""
Training and evaluation pipeline for MMRCA and baselines.
5-fold stratified cross-validation.
"""
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedKFold
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RE2_OB, RE2_SS, RE3_OB, TrainConfig, OUTPUT_DIR
from data.dataset import FaultDataset
from models.mmrca import MMRCA
from models.baselines import (
    SingleModalMLP, ConcatFusionMLP, ConcatFusionGNN,
    MMRCANoGNN, random_walk_baseline,
)


def collate_fn(batch):
    """Custom collate for variable-graph batching."""
    return {
        "metrics": torch.stack([b["metrics"] for b in batch]),
        "logs": torch.stack([b["logs"] for b in batch]),
        "traces": torch.stack([b["traces"] for b in batch]),
        "root_cause": torch.stack([b["root_cause"] for b in batch]),
        "fault_type": torch.stack([b["fault_type"] for b in batch]),
        "edge_index": batch[0]["edge_index"],
        "edge_weight": batch[0]["edge_weight"],
    }


def evaluate(model, loader, device, model_type="mmrca", num_services=None):
    """Evaluate model and return metrics."""
    model.eval()
    all_rc_scores = []
    all_rc_labels = []
    all_ft_preds = []
    all_ft_labels = []

    with torch.no_grad():
        for batch in loader:
            metrics = batch["metrics"].to(device)
            logs = batch["logs"].to(device)
            traces = batch["traces"].to(device)
            edge_index = batch["edge_index"].to(device)
            edge_weight = batch["edge_weight"].to(device)
            rc_labels = batch["root_cause"]
            ft_labels = batch["fault_type"]

            if model_type == "mmrca" or model_type in ["concat_gnn", "no_gnn"]:
                rc_scores, ft_logits = model(metrics, logs, traces, edge_index, edge_weight)
            elif model_type == "concat_mlp":
                rc_scores, ft_logits = model(metrics, logs, traces)
            elif model_type == "metrics_only":
                rc_scores, ft_logits = model(metrics)
            elif model_type == "logs_only":
                rc_scores, ft_logits = model(logs)
            elif model_type == "traces_only":
                rc_scores, ft_logits = model(traces)
            else:
                rc_scores, ft_logits = model(metrics, logs, traces, edge_index, edge_weight)

            all_rc_scores.append(rc_scores.cpu())
            all_rc_labels.append(rc_labels)
            all_ft_preds.append(ft_logits.argmax(dim=-1).cpu())
            all_ft_labels.append(ft_labels)

    rc_scores = torch.cat(all_rc_scores)
    rc_labels = torch.cat(all_rc_labels)
    ft_preds = torch.cat(all_ft_preds)
    ft_labels = torch.cat(all_ft_labels)

    return compute_metrics(rc_scores, rc_labels, ft_preds, ft_labels)


def compute_metrics(rc_scores, rc_labels, ft_preds, ft_labels):
    """Compute Top-K accuracy, MRR, and fault type metrics."""
    results = {}
    N = rc_scores.shape[0]

    # Top-K accuracy for root cause localization
    sorted_indices = rc_scores.argsort(dim=-1, descending=True)
    for k in [1, 3, 5]:
        correct = 0
        for i in range(N):
            if rc_labels[i] in sorted_indices[i, :k]:
                correct += 1
        results[f"A@{k}"] = correct / N * 100

    # MRR
    mrr = 0
    for i in range(N):
        rank = (sorted_indices[i] == rc_labels[i]).nonzero(as_tuple=True)[0]
        if len(rank) > 0:
            mrr += 1.0 / (rank[0].item() + 1)
    results["MRR"] = mrr / N

    # Fault type accuracy
    results["FT_Acc"] = (ft_preds == ft_labels).float().mean().item() * 100

    # Macro F1 for fault type
    from sklearn.metrics import f1_score
    results["FT_F1"] = f1_score(ft_labels.numpy(), ft_preds.numpy(),
                                average="macro", zero_division=0) * 100

    return results


def train_one_epoch(model, loader, optimizer, device, cfg, model_type="mmrca"):
    model.train()
    total_loss = 0
    for batch in loader:
        metrics = batch["metrics"].to(device)
        logs = batch["logs"].to(device)
        traces = batch["traces"].to(device)
        edge_index = batch["edge_index"].to(device)
        edge_weight = batch["edge_weight"].to(device)
        rc_labels = batch["root_cause"].to(device)
        ft_labels = batch["fault_type"].to(device)

        if model_type == "mmrca" or model_type in ["concat_gnn", "no_gnn"]:
            rc_scores, ft_logits = model(metrics, logs, traces, edge_index, edge_weight)
        elif model_type == "concat_mlp":
            rc_scores, ft_logits = model(metrics, logs, traces)
        elif model_type == "metrics_only":
            rc_scores, ft_logits = model(metrics)
        elif model_type == "logs_only":
            rc_scores, ft_logits = model(logs)
        elif model_type == "traces_only":
            rc_scores, ft_logits = model(traces)
        else:
            rc_scores, ft_logits = model(metrics, logs, traces, edge_index, edge_weight)

        # Root cause loss: cross-entropy over services
        rc_loss = F.cross_entropy(rc_scores, rc_labels)
        # Fault type loss
        ft_loss = F.cross_entropy(ft_logits, ft_labels)
        loss = cfg.alpha * rc_loss + cfg.beta * ft_loss

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


def run_cv(dataset, model_factory, model_type, cfg, device, name="Model"):
    """Run 5-fold CV and return average metrics."""
    labels = [s["fault_type_idx"] for s in dataset.samples]
    skf = StratifiedKFold(n_splits=cfg.n_folds, shuffle=True, random_state=cfg.seed)

    fold_results = []
    for fold, (train_idx, val_idx) in enumerate(skf.split(range(len(dataset)), labels)):
        train_sub = Subset(dataset, train_idx)
        val_sub = Subset(dataset, val_idx)
        train_loader = DataLoader(train_sub, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate_fn)
        val_loader = DataLoader(val_sub, batch_size=cfg.batch_size, shuffle=False, collate_fn=collate_fn)

        model = model_factory().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg.epochs)

        best_mrr = 0
        patience_counter = 0
        best_state = None

        for epoch in range(cfg.epochs):
            loss = train_one_epoch(model, train_loader, optimizer, device, cfg, model_type)
            scheduler.step()

            if (epoch + 1) % 5 == 0:
                val_metrics = evaluate(model, val_loader, device, model_type)
                if val_metrics["MRR"] > best_mrr:
                    best_mrr = val_metrics["MRR"]
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    patience_counter = 0
                else:
                    patience_counter += 1
                if patience_counter >= cfg.patience // 5:
                    break

        if best_state:
            model.load_state_dict(best_state)
        val_metrics = evaluate(model, val_loader, device, model_type)
        fold_results.append(val_metrics)
        print(f"  [{name}] Fold {fold+1}: A@1={val_metrics['A@1']:.1f}% "
              f"A@3={val_metrics['A@3']:.1f}% MRR={val_metrics['MRR']:.3f} "
              f"FT_Acc={val_metrics['FT_Acc']:.1f}%")

    # Average across folds
    avg = {}
    std = {}
    for key in fold_results[0]:
        vals = [r[key] for r in fold_results]
        avg[key] = np.mean(vals)
        std[key] = np.std(vals)
    return avg, std


def run_random_walk_baseline(dataset):
    """Unsupervised random walk baseline."""
    adj = dataset.graph_adj
    correct_at = {1: 0, 3: 0, 5: 0}
    mrr_sum = 0

    for sample in dataset.samples:
        scores = random_walk_baseline(sample["metrics"], adj)
        sorted_idx = np.argsort(-scores)
        target = sample["root_cause_idx"]
        rank = np.where(sorted_idx == target)[0]
        if len(rank) > 0:
            r = rank[0] + 1
            mrr_sum += 1.0 / r
            for k in [1, 3, 5]:
                if r <= k:
                    correct_at[k] += 1

    N = len(dataset)
    return {
        "A@1": correct_at[1] / N * 100,
        "A@3": correct_at[3] / N * 100,
        "A@5": correct_at[5] / N * 100,
        "MRR": mrr_sum / N,
        "FT_Acc": 0,
        "FT_F1": 0,
    }


def main():
    cfg = TrainConfig()
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_dir = OUTPUT_DIR / "cache"

    # ============ Load RE2-OB Dataset ============
    print("\n" + "=" * 60)
    print("Loading RE2-OB dataset...")
    print("=" * 60)
    ds = FaultDataset(RE2_OB, cache_dir=cache_dir)
    D_m, D_l, D_t = ds.metric_dim, ds.log_dim, ds.trace_dim
    N_svc = ds.num_services
    N_ft = len(RE2_OB.fault_types)
    print(f"Dims: metrics={D_m}, logs={D_l}, traces={D_t}, services={N_svc}, fault_types={N_ft}")

    results_table = {}

    # ============ 1. Random Walk Baseline ============
    print("\n--- Random Walk (Unsupervised) ---")
    rw_results = run_random_walk_baseline(ds)
    results_table["RandomWalk"] = (rw_results, {k: 0 for k in rw_results})
    print(f"  A@1={rw_results['A@1']:.1f}% A@3={rw_results['A@3']:.1f}% "
          f"A@5={rw_results['A@5']:.1f}% MRR={rw_results['MRR']:.3f}")

    # ============ 2. Single-Modal Baselines ============
    for modal_name, modal_dim, modal_type in [
        ("MetricsOnly", D_m, "metrics_only"),
        ("LogsOnly", D_l, "logs_only"),
        ("TracesOnly", D_t, "traces_only"),
    ]:
        print(f"\n--- {modal_name} MLP ---")
        factory = lambda d=modal_dim: SingleModalMLP(d, N_svc, N_ft)
        avg, std = run_cv(ds, factory, modal_type, cfg, device, modal_name)
        results_table[modal_name] = (avg, std)

    # ============ 3. ConcatFusion-MLP ============
    print("\n--- ConcatFusion-MLP ---")
    factory = lambda: ConcatFusionMLP(D_m, D_l, D_t, N_svc, N_ft)
    avg, std = run_cv(ds, factory, "concat_mlp", cfg, device, "ConcatMLP")
    results_table["ConcatFusion-MLP"] = (avg, std)

    # ============ 4. ConcatFusion-GNN ============
    print("\n--- ConcatFusion-GNN ---")
    factory = lambda: ConcatFusionGNN(D_m, D_l, D_t, N_svc, N_ft)
    avg, std = run_cv(ds, factory, "concat_gnn", cfg, device, "ConcatGNN")
    results_table["ConcatFusion-GNN"] = (avg, std)

    # ============ 5. MMRCA-NoGNN ============
    print("\n--- MMRCA-NoGNN ---")
    factory = lambda: MMRCANoGNN(D_m, D_l, D_t, N_svc, N_ft)
    avg, std = run_cv(ds, factory, "no_gnn", cfg, device, "MMRCA-NoGNN")
    results_table["MMRCA-NoGNN"] = (avg, std)

    # ============ 6. MMRCA (Ours) ============
    print("\n--- MMRCA (Ours) ---")
    factory = lambda: MMRCA(D_m, D_l, D_t, N_svc, N_ft)
    avg, std = run_cv(ds, factory, "mmrca", cfg, device, "MMRCA")
    results_table["MMRCA"] = (avg, std)

    # ============ Print Results Table ============
    print("\n" + "=" * 90)
    print(f"{'Method':<22} {'A@1':>8} {'A@3':>8} {'A@5':>8} {'MRR':>8} {'FT_Acc':>8} {'FT_F1':>8}")
    print("-" * 90)
    for method, (avg, std) in results_table.items():
        line = f"{method:<22}"
        for key in ["A@1", "A@3", "A@5", "MRR", "FT_Acc", "FT_F1"]:
            if key in avg:
                if key == "MRR":
                    line += f" {avg[key]:>6.3f}±{std[key]:.3f}" if std[key] > 0 else f" {avg[key]:>6.3f}      "
                else:
                    line += f" {avg[key]:>5.1f}±{std[key]:>4.1f}" if std[key] > 0 else f" {avg[key]:>5.1f}      "
        print(line)
    print("=" * 90)

    # Save results
    import json
    save_results = {}
    for method, (avg, std) in results_table.items():
        save_results[method] = {"avg": avg, "std": std}
    with open(OUTPUT_DIR / "re2ob_results.json", "w") as f:
        json.dump(save_results, f, indent=2)
    print(f"\nResults saved to {OUTPUT_DIR / 're2ob_results.json'}")


if __name__ == "__main__":
    main()
