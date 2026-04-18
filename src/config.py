"""Centralized configuration for MMRCA experiments."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

BASE_DIR = Path("/home/siton02/md0/crf/wfw")
DATA_DIR = BASE_DIR / "datasets"
OUTPUT_DIR = BASE_DIR / "results"

@dataclass
class DatasetConfig:
    name: str
    path: Path
    target_services: List[str]
    all_services: List[str]
    fault_types: List[str]
    has_traces: bool
    has_logts: bool
    # Map traces service names -> canonical (metrics/logs) names
    trace_svc_map: Dict[str, str] = field(default_factory=dict)

RE2_OB = DatasetConfig(
    name="RE2-OB",
    path=DATA_DIR / "RE2-OB" / "RE2-OB",
    target_services=["checkoutservice", "currencyservice", "emailservice",
                     "productcatalogservice", "recommendationservice"],
    all_services=["adservice", "cartservice", "checkoutservice", "currencyservice",
                  "emailservice", "frontend", "paymentservice",
                  "productcatalogservice", "recommendationservice",
                  "redis", "shippingservice"],
    fault_types=["cpu", "delay", "disk", "loss", "mem", "socket"],
    has_traces=True,
    has_logts=True,
    trace_svc_map={
        "frontendservice": "frontend",
        "traceservice": "_ignore",
    },
)

RE2_SS = DatasetConfig(
    name="RE2-SS",
    path=DATA_DIR / "RE2-SS" / "RE2-SS",
    target_services=["carts", "catalogue", "orders", "payment", "user"],
    all_services=["carts", "carts-db", "catalogue", "catalogue-db", "front-end",
                  "orders", "orders-db", "payment", "queue-master", "rabbitmq",
                  "rabbitmq-exporter", "session-db", "shipping", "user", "user-db"],
    fault_types=["cpu", "delay", "disk", "loss", "mem", "socket"],
    has_traces=False,
    has_logts=True,
    trace_svc_map={},
)

RE3_OB = DatasetConfig(
    name="RE3-OB",
    path=DATA_DIR / "RE3-OB" / "RE3-OB",
    target_services=["adservice", "cartservice", "currencyservice", "emailservice"],
    all_services=["adservice", "cartservice", "checkoutservice", "currencyservice",
                  "emailservice", "frontend", "paymentservice",
                  "productcatalogservice", "recommendationservice",
                  "redis", "shippingservice"],
    fault_types=["f1", "f2", "f3", "f4", "f5"],
    has_traces=True,
    has_logts=False,
    trace_svc_map={
        "frontendservice": "frontend",
        "traceservice": "_ignore",
    },
)

@dataclass
class ModelConfig:
    hidden_dim: int = 64
    num_gat_heads: int = 4
    num_gnn_layers: int = 2
    dropout: float = 0.3
    metric_feat_dim: int = 0   # set dynamically
    log_feat_dim: int = 0
    trace_feat_dim: int = 0

@dataclass
class TrainConfig:
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 200
    patience: int = 25
    batch_size: int = 16
    n_folds: int = 5
    seed: int = 42
    alpha: float = 1.0   # root cause loss weight
    beta: float = 0.5    # fault type loss weight
    device: str = "cuda"
