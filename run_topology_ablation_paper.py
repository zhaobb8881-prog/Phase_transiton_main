# run_topology_ablation_paper.py
# ==========================================================
# Topology ablation experiment for the paper revision.
#
# Variants:
#   1) Full GNN-LSTM:
#        uses normalized adjacency A_hat for graph message passing.
#   2) No message passing:
#        replaces A_hat by I, i.e., each node is encoded independently.
#   3) Node-wise MLP:
#        replaces graph convolution with a per-node MLP, while keeping
#        node-attention pooling, LSTM, classifier, split, and training protocol.
#
# This script uses a fixed protocol and fixed seeds. It does NOT repeat until
# a desired result appears. If the ablation does not show a clear topology
# advantage, the manuscript wording should be weakened accordingly.
#
# Expected HDF5:
#   /A       : (N,N), (S,N,N), or (N,N,S)
#   /X_resid : (S,W,L,N) or (N,L,W,S)
#   /y       : (S,)
#
# Example:
#   python run_topology_ablation_paper.py ^
#     --h5_path "E:\code\matlab\2026.4.18\compare\dataset.h5" ^
#     --save_root "E:\code\matlab\2026.4.18\compare\topology_ablation" ^
#     --runs 6
# ==========================================================

import os
import csv
import json
import math
import copy
import time
import random
import argparse
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional

import h5py
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.preprocessing import label_binarize

import matplotlib.pyplot as plt


# -----------------------------
# Global plotting style
# -----------------------------
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["axes.unicode_minus"] = False


# -----------------------------
# Utilities
# -----------------------------
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def set_global_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def mean_std(vals: List[float]) -> Tuple[float, float]:
    x = np.asarray(vals, dtype=float)
    if x.size == 0:
        return float("nan"), float("nan")
    if x.size == 1:
        return float(np.mean(x)), 0.0
    return float(np.mean(x)), float(np.std(x, ddof=1))


def stratified_split_indices(y: np.ndarray, val_ratio: float, test_ratio: float, seed: int = 42):
    rng = np.random.RandomState(seed)
    idx_all = np.arange(len(y))
    train_idx, val_idx, test_idx = [], [], []

    for c in np.unique(y):
        idx_c = idx_all[y == c]
        rng.shuffle(idx_c)

        n = len(idx_c)
        n_test = int(round(test_ratio * n))
        n_val = int(round(val_ratio * n))
        n_train = n - n_val - n_test

        if n_train <= 0:
            raise ValueError(f"Too few samples for class {c}: n={n}")

        train_idx.append(idx_c[:n_train])
        val_idx.append(idx_c[n_train:n_train + n_val])
        test_idx.append(idx_c[n_train + n_val:])

    train_idx = np.concatenate(train_idx)
    val_idx = np.concatenate(val_idx)
    test_idx = np.concatenate(test_idx)

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)

    return train_idx, val_idx, test_idx


def make_class_weights(y: np.ndarray, train_idx: np.ndarray, n_classes: int, device: str):
    counts = np.bincount(y[train_idx], minlength=n_classes).astype(float)
    counts = np.clip(counts, 1.0, None)
    weights = counts.sum() / (n_classes * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


# -----------------------------
# Config
# -----------------------------
@dataclass
class AblationConfig:
    h5_path: str
    save_root: str

    window_indices: Tuple[int, ...] = (0, 1)
    window_names: Tuple[str, ...] = ("pre0", "pre10")
    class_names: Tuple[str, str, str] = ("NONE", "FIRST", "SECOND")

    val_ratio: float = 0.15
    test_ratio: float = 0.15
    runs: int = 6
    base_seed: int = 42

    per_sample_zscore: bool = True

    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    max_epochs: int = 300
    batch_size: int = 128
    lr: float = 2e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    patience: int = 15
    min_delta: float = 1e-4
    label_smoothing: float = 0.0

    add_self_loops: bool = True
    adj_norm: str = "sym"

    in_channels: int = 1
    gnn_hidden: int = 64
    gnn_layers: int = 2
    gnn_dropout: float = 0.15

    lstm_hidden: int = 128
    lstm_layers: int = 1
    bidirectional: bool = False
    lstm_dropout: float = 0.0

    mlp_hidden: int = 128
    mlp_dropout: float = 0.20

    log_interval: int = 10


# -----------------------------
# H5 reader
# -----------------------------
class H5WindowReader:
    def __init__(self, h5_path: str, per_sample_zscore: bool = True):
        self.h5_path = h5_path
        self.per_sample_zscore = per_sample_zscore

        with h5py.File(h5_path, "r") as f:
            for key in ["/A", "/X_resid", "/y"]:
                if key not in f:
                    raise KeyError(f"H5 missing key: {key}")

            self.A_shape = tuple(f["/A"].shape)
            self.Xr_shape = tuple(f["/X_resid"].shape)
            self.y = np.asarray(f["/y"][:]).reshape(-1).astype(np.int64)

        # infer A layout
        if len(self.A_shape) == 2:
            self.A_layout = "NN"
            self.N = self.A_shape[0]
            self.S = len(self.y)
        elif len(self.A_shape) == 3:
            if self.A_shape[0] == self.A_shape[1] and self.A_shape[0] != self.A_shape[2]:
                self.A_layout = "NNS"
                self.N = self.A_shape[0]
                self.S = self.A_shape[2]
            else:
                self.A_layout = "SNN"
                self.S = self.A_shape[0]
                self.N = self.A_shape[1]
        else:
            raise ValueError(f"Unsupported /A shape: {self.A_shape}")

        if self.S != len(self.y):
            raise ValueError(f"A-inferred S={self.S}, but len(y)={len(self.y)}")

        self.num_windows = self._infer_num_windows()

    def _infer_num_windows(self) -> int:
        shp = self.Xr_shape
        if len(shp) != 4:
            raise ValueError(f"Unsupported /X_resid shape: {shp}")

        # (S,W,L,N)
        if shp[0] == self.S and shp[-1] == self.N:
            return int(shp[1])

        # (N,L,W,S)
        if shp[0] == self.N and shp[-1] == self.S:
            return int(shp[2])

        raise ValueError(f"Unsupported /X_resid shape: {shp}")

    @staticmethod
    def _zscore(x: np.ndarray) -> np.ndarray:
        mu = float(np.mean(x))
        sd = float(np.std(x))
        if sd < 1e-8:
            return x * 0.0
        return (x - mu) / sd

    def _read_A(self, f: h5py.File, idx: int) -> np.ndarray:
        if self.A_layout == "NN":
            A = np.asarray(f["/A"][:], dtype=np.float32)
        elif self.A_layout == "NNS":
            A = np.asarray(f["/A"][:, :, idx], dtype=np.float32)
        else:
            A = np.asarray(f["/A"][idx], dtype=np.float32)
        return A

    def _read_X(self, f: h5py.File, idx: int, window_index: int) -> np.ndarray:
        shp = self.Xr_shape

        # (S,W,L,N)
        if shp[0] == self.S and shp[-1] == self.N:
            X = np.asarray(f["/X_resid"][idx, window_index], dtype=np.float32)  # (L,N)
            return X

        # (N,L,W,S)
        if shp[0] == self.N and shp[-1] == self.S:
            X = np.asarray(f["/X_resid"][:, :, window_index, idx], dtype=np.float32).T  # (L,N)
            return X

        raise ValueError(f"Unsupported /X_resid shape: {shp}")

    def load_window(self, window_index: int):
        As, Xs = [], []
        with h5py.File(self.h5_path, "r") as f:
            for i in range(self.S):
                A = self._read_A(f, i)
                X = self._read_X(f, i, window_index)

                if self.per_sample_zscore:
                    X = self._zscore(X)

                As.append(A)
                Xs.append(X[..., None])  # (L,N,1)

        A_all = np.asarray(As, dtype=np.float32)
        X_all = np.asarray(Xs, dtype=np.float32)
        y_all = self.y.copy()

        return A_all, X_all, y_all


# -----------------------------
# Dataset
# -----------------------------
class GraphSeqDataset(Dataset):
    def __init__(self, A: np.ndarray, X: np.ndarray, y: np.ndarray, indices: np.ndarray):
        self.A = A[indices]
        self.X = X[indices]
        self.y = y[indices]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.A[idx], dtype=torch.float32),
            torch.tensor(self.X[idx], dtype=torch.float32),
            torch.tensor(self.y[idx], dtype=torch.long),
        )


# -----------------------------
# Model components
# -----------------------------
def normalize_adjacency(A: torch.Tensor, add_self_loops: bool = True, mode: str = "sym"):
    B, N, _ = A.shape
    A_use = A.clone()

    # remove diagonal before self-loop addition for consistency
    torch.diagonal(A_use, dim1=1, dim2=2).zero_()

    if add_self_loops:
        I = torch.eye(N, device=A.device, dtype=A.dtype).unsqueeze(0).expand(B, -1, -1)
        A_use = A_use + I

    if mode == "none":
        return A_use

    deg = A_use.sum(dim=-1).clamp_min(1e-8)

    if mode == "row":
        return A_use / deg.unsqueeze(-1)

    if mode == "sym":
        inv_sqrt = deg.pow(-0.5)
        return inv_sqrt.unsqueeze(-1) * A_use * inv_sqrt.unsqueeze(-2)

    raise ValueError(f"Unknown adj_norm mode: {mode}")


def identity_adjacency_like(A: torch.Tensor):
    B, N, _ = A.shape
    return torch.eye(N, device=A.device, dtype=A.dtype).unsqueeze(0).expand(B, -1, -1)


class DenseGraphConvBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, A_norm):
        # x: (B,N,F), A_norm: (B,N,N)
        h = torch.bmm(A_norm, x)
        h = self.lin(h)
        h = F.relu(h)
        h = self.dropout(h)
        return h


class NodeWiseMLPBlock(nn.Module):
    """
    Per-node MLP block. It does not mix information across nodes.
    """
    def __init__(self, in_dim: int, out_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class NodeAttentionPooling(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.score = nn.Linear(in_dim, 1)

    def forward(self, x):
        # x: (B,N,H)
        w = self.score(x)
        w = torch.softmax(w, dim=1)
        g = (w * x).sum(dim=1)
        return g


class TopologyEncoder(nn.Module):
    """
    topology_mode:
      - "full": graph convolution with normalized A
      - "identity": graph convolution with A_hat = I
      - "node_mlp": per-node MLP without graph convolution
    """
    def __init__(
        self,
        in_channels: int,
        hidden: int,
        layers: int,
        dropout: float,
        topology_mode: str,
    ):
        super().__init__()
        self.topology_mode = topology_mode

        if topology_mode in ["full", "identity"]:
            blocks = []
            last = in_channels
            for _ in range(layers):
                blocks.append(DenseGraphConvBlock(last, hidden, dropout))
                last = hidden
            self.blocks = nn.ModuleList(blocks)

        elif topology_mode == "node_mlp":
            blocks = []
            last = in_channels
            for _ in range(layers):
                blocks.append(NodeWiseMLPBlock(last, hidden, dropout))
                last = hidden
            self.blocks = nn.ModuleList(blocks)
        else:
            raise ValueError(f"Unknown topology_mode: {topology_mode}")

        self.pool = NodeAttentionPooling(hidden)

    def forward(self, x_t, A_norm=None):
        h = x_t
        if self.topology_mode in ["full", "identity"]:
            for block in self.blocks:
                h = block(h, A_norm)
        else:
            for block in self.blocks:
                h = block(h)
        return self.pool(h)


class AblationLSTMClassifier(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        gnn_hidden: int,
        gnn_layers: int,
        gnn_dropout: float,
        lstm_hidden: int,
        lstm_layers: int,
        bidirectional: bool,
        lstm_dropout: float,
        mlp_hidden: int,
        mlp_dropout: float,
        topology_mode: str,
    ):
        super().__init__()
        self.topology_mode = topology_mode

        self.encoder = TopologyEncoder(
            in_channels=in_channels,
            hidden=gnn_hidden,
            layers=gnn_layers,
            dropout=gnn_dropout,
            topology_mode=topology_mode,
        )

        self.lstm = nn.LSTM(
            input_size=gnn_hidden,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=lstm_dropout if lstm_layers > 1 else 0.0,
        )

        out_dim = lstm_hidden * (2 if bidirectional else 1)
        self.head = nn.Sequential(
            nn.Linear(out_dim, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(mlp_dropout),
            nn.Linear(mlp_hidden, num_classes),
        )

    def forward(self, A, X, add_self_loops=True, adj_norm="sym"):
        # X: (B,L,N,C)
        B, L, N, C = X.shape

        if self.topology_mode == "full":
            A_norm = normalize_adjacency(A, add_self_loops=add_self_loops, mode=adj_norm)
        elif self.topology_mode == "identity":
            A_norm = identity_adjacency_like(A)
        else:
            A_norm = None

        embeds = []
        for t in range(L):
            x_t = X[:, t, :, :]
            g_t = self.encoder(x_t, A_norm)
            embeds.append(g_t)

        seq = torch.stack(embeds, dim=1)
        out, _ = self.lstm(seq)
        feat = out[:, -1, :]
        logits = self.head(feat)
        return logits


# -----------------------------
# Training / evaluation
# -----------------------------
def run_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
    cfg: AblationConfig,
    train: bool,
):
    model.train(train)

    total_loss = 0.0
    ys_true, ys_pred, ys_prob = [], [], []

    for A, X, y in loader:
        A = A.to(device)
        X = X.to(device)
        y = y.to(device)

        with torch.set_grad_enabled(train):
            logits = model(A, X, add_self_loops=cfg.add_self_loops, adj_norm=cfg.adj_norm)
            loss = criterion(logits, y)

            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()

        total_loss += float(loss.item()) * y.size(0)

        prob = torch.softmax(logits, dim=1).detach().cpu().numpy()
        pred = np.argmax(prob, axis=1)

        ys_true.append(y.detach().cpu().numpy())
        ys_pred.append(pred)
        ys_prob.append(prob)

    ys_true = np.concatenate(ys_true)
    ys_pred = np.concatenate(ys_pred)
    ys_prob = np.concatenate(ys_prob)

    avg_loss = total_loss / max(1, len(loader.dataset))
    acc = accuracy_score(ys_true, ys_pred)
    macro_f1 = f1_score(ys_true, ys_pred, average="macro", zero_division=0)

    # Macro-AUC is optional; handle failures when a split misses a class.
    try:
        y_bin = label_binarize(ys_true, classes=np.arange(len(cfg.class_names)))
        macro_auc = roc_auc_score(y_bin, ys_prob, multi_class="ovr", average="macro")
    except Exception:
        macro_auc = float("nan")

    return {
        "loss": float(avg_loss),
        "acc": float(acc),
        "macro_f1": float(macro_f1),
        "macro_auc": float(macro_auc),
        "y_true": ys_true,
        "y_pred": ys_pred,
        "y_prob": ys_prob,
    }


def train_eval_variant(
    cfg: AblationConfig,
    A_all: np.ndarray,
    X_all: np.ndarray,
    y_all: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    variant_name: str,
    topology_mode: str,
    seed: int,
    save_dir: str,
):
    ensure_dir(save_dir)
    set_global_seed(seed)

    train_ds = GraphSeqDataset(A_all, X_all, y_all, train_idx)
    val_ds = GraphSeqDataset(A_all, X_all, y_all, val_idx)
    test_ds = GraphSeqDataset(A_all, X_all, y_all, test_idx)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, drop_last=False)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, drop_last=False)

    model = AblationLSTMClassifier(
        in_channels=cfg.in_channels,
        num_classes=len(cfg.class_names),
        gnn_hidden=cfg.gnn_hidden,
        gnn_layers=cfg.gnn_layers,
        gnn_dropout=cfg.gnn_dropout,
        lstm_hidden=cfg.lstm_hidden,
        lstm_layers=cfg.lstm_layers,
        bidirectional=cfg.bidirectional,
        lstm_dropout=cfg.lstm_dropout,
        mlp_hidden=cfg.mlp_hidden,
        mlp_dropout=cfg.mlp_dropout,
        topology_mode=topology_mode,
    ).to(cfg.device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.max_epochs)

    weights = make_class_weights(y_all, train_idx, len(cfg.class_names), cfg.device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=cfg.label_smoothing)

    best_val = float("inf")
    best_state = None
    best_epoch = 0
    bad_epochs = 0
    history = []

    t0 = time.perf_counter()

    for epoch in range(1, cfg.max_epochs + 1):
        tr = run_epoch(model, train_loader, optimizer, criterion, cfg.device, cfg, train=True)
        scheduler.step()

        va = run_epoch(model, val_loader, None, criterion, cfg.device, cfg, train=False)

        history.append({
            "epoch": epoch,
            "train_loss": tr["loss"],
            "train_acc": tr["acc"],
            "train_macro_f1": tr["macro_f1"],
            "val_loss": va["loss"],
            "val_acc": va["acc"],
            "val_macro_f1": va["macro_f1"],
        })

        if epoch % cfg.log_interval == 0:
            print(
                f"      epoch={epoch:03d} "
                f"train_loss={tr['loss']:.4f} val_loss={va['loss']:.4f} "
                f"val_acc={va['acc']:.4f} val_f1={va['macro_f1']:.4f}"
            )

        if va["loss"] < best_val - cfg.min_delta:
            best_val = va["loss"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                break

    train_time = time.perf_counter() - t0

    if best_state is not None:
        model.load_state_dict(best_state)

    te = run_epoch(model, test_loader, None, criterion, cfg.device, cfg, train=False)

    conf = confusion_matrix(te["y_true"], te["y_pred"], labels=np.arange(len(cfg.class_names)))

    torch.save(model.state_dict(), os.path.join(save_dir, "best_model.pt"))

    with open(os.path.join(save_dir, "history.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    with open(os.path.join(save_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({
            "variant": variant_name,
            "topology_mode": topology_mode,
            "seed": seed,
            "best_epoch": best_epoch,
            "best_val_loss": best_val,
            "epochs_trained": len(history),
            "test_acc": te["acc"],
            "test_macro_f1": te["macro_f1"],
            "test_macro_auc": te["macro_auc"],
            "confusion_matrix": conf.tolist(),
            "train_time_sec": train_time,
            "train_counts": np.bincount(y_all[train_idx], minlength=len(cfg.class_names)).tolist(),
            "val_counts": np.bincount(y_all[val_idx], minlength=len(cfg.class_names)).tolist(),
            "test_counts": np.bincount(y_all[test_idx], minlength=len(cfg.class_names)).tolist(),
        }, f, ensure_ascii=False, indent=2)

    return {
        "variant": variant_name,
        "seed": seed,
        "acc": te["acc"],
        "macro_f1": te["macro_f1"],
        "macro_auc": te["macro_auc"],
        "conf": conf,
        "epochs_trained": len(history),
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "train_time_sec": train_time,
    }


# -----------------------------
# Plotting
# -----------------------------
def plot_confusion(cm: np.ndarray, class_names: List[str], out_png: str, title: str):
    cm = cm.astype(float)
    den = cm.sum(axis=1, keepdims=True)
    den[den == 0] = 1.0
    cmn = cm / den

    fig, ax = plt.subplots(figsize=(5.8, 5.0), dpi=160)
    im = ax.imshow(cmn, cmap="Blues", aspect="equal")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)

    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)

    thresh = 0.5 * np.max(cmn) if cmn.size else 0.0
    for i in range(cmn.shape[0]):
        for j in range(cmn.shape[1]):
            ax.text(
                j, i, f"{cmn[i, j]:.2f}",
                ha="center", va="center",
                color="white" if cmn[i, j] >= thresh else "black"
            )

    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close()


# -----------------------------
# Main experiment
# -----------------------------
def run_ablation(cfg: AblationConfig):
    ensure_dir(cfg.save_root)

    with open(os.path.join(cfg.save_root, "config.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, ensure_ascii=False, indent=2)

    reader = H5WindowReader(cfg.h5_path, per_sample_zscore=cfg.per_sample_zscore)

    print(f"[INFO] device={cfg.device}")
    print(f"[INFO] H5={cfg.h5_path}")
    print(f"[INFO] samples={reader.S}, nodes={reader.N}, windows={reader.num_windows}")

    if len(cfg.window_indices) != len(cfg.window_names):
        raise ValueError("window_indices and window_names must have the same length.")

    variants = [
        ("Full GNN-LSTM", "full"),
        ("No message passing (Ahat=I)", "identity"),
        ("Node-wise MLP (capacity-matched)", "node_mlp"),
    ]

    overall = {}

    for w_idx, w_name in zip(cfg.window_indices, cfg.window_names):
        if w_idx >= reader.num_windows:
            raise ValueError(f"window index {w_idx} out of range; file has {reader.num_windows} windows")

        print("\n" + "=" * 80)
        print(f"[Window] {w_name} index={w_idx}")
        print("=" * 80)

        A_all, X_all, y_all = reader.load_window(w_idx)
        print("A:", A_all.shape, "X:", X_all.shape, "y:", y_all.shape)
        print("Class counts:", np.bincount(y_all, minlength=len(cfg.class_names)).tolist())

        window_root = os.path.join(cfg.save_root, w_name)
        ensure_dir(window_root)

        overall[w_name] = {}

        # Use identical train/val/test indices for all variants within each seed.
        split_by_seed = {}
        for r in range(cfg.runs):
            seed = cfg.base_seed + r
            split_by_seed[seed] = stratified_split_indices(y_all, cfg.val_ratio, cfg.test_ratio, seed)

        for variant_name, topology_mode in variants:
            print("\n" + "-" * 72)
            print(f"[Variant] {variant_name}")
            print("-" * 72)

            variant_safe = (
                variant_name
                .replace(" ", "_")
                .replace("(", "")
                .replace(")", "")
                .replace("=", "")
                .replace("-", "_")
            )
            variant_root = os.path.join(window_root, variant_safe)
            ensure_dir(variant_root)

            results = []

            for r in range(cfg.runs):
                seed = cfg.base_seed + r
                train_idx, val_idx, test_idx = split_by_seed[seed]

                print(f"  run {r+1}/{cfg.runs}, seed={seed}")

                save_dir = os.path.join(variant_root, f"seed_{seed}")
                res = train_eval_variant(
                    cfg=cfg,
                    A_all=A_all,
                    X_all=X_all,
                    y_all=y_all,
                    train_idx=train_idx,
                    val_idx=val_idx,
                    test_idx=test_idx,
                    variant_name=variant_name,
                    topology_mode=topology_mode,
                    seed=seed,
                    save_dir=save_dir,
                )
                results.append(res)

                print(
                    f"    test acc={res['acc']:.4f}, "
                    f"macroF1={res['macro_f1']:.4f}, "
                    f"macroAUC={res['macro_auc']:.4f}, "
                    f"best_epoch={res['best_epoch']}"
                )

            acc_mean, acc_std = mean_std([r["acc"] for r in results])
            f1_mean, f1_std = mean_std([r["macro_f1"] for r in results])
            auc_mean, auc_std = mean_std([r["macro_auc"] for r in results])
            ep_mean, ep_std = mean_std([r["epochs_trained"] for r in results])
            time_mean, time_std = mean_std([r["train_time_sec"] for r in results])

            conf_mean = np.mean(np.stack([r["conf"] for r in results], axis=0), axis=0)

            plot_confusion(
                conf_mean,
                list(cfg.class_names),
                os.path.join(variant_root, "confusion_mean.png"),
                title=f"{variant_name} | {w_name}"
            )

            with open(os.path.join(variant_root, "runs_summary.csv"), "w", encoding="utf-8") as f:
                f.write("seed,acc,macro_f1,macro_auc,epochs_trained,best_epoch,best_val_loss,train_time_sec\n")
                for r in results:
                    f.write(
                        f"{r['seed']},{r['acc']:.10f},{r['macro_f1']:.10f},{r['macro_auc']:.10f},"
                        f"{r['epochs_trained']},{r['best_epoch']},{r['best_val_loss']:.10f},"
                        f"{r['train_time_sec']:.6f}\n"
                    )

            overall[w_name][variant_name] = {
                "acc_mean": acc_mean,
                "acc_std": acc_std,
                "macro_f1_mean": f1_mean,
                "macro_f1_std": f1_std,
                "macro_auc_mean": auc_mean,
                "macro_auc_std": auc_std,
                "epochs_mean": ep_mean,
                "epochs_std": ep_std,
                "train_time_mean_sec": time_mean,
                "train_time_std_sec": time_std,
            }

            print(
                f"[{w_name} | {variant_name}] "
                f"acc={acc_mean:.4f}±{acc_std:.4f}, "
                f"macroF1={f1_mean:.4f}±{f1_std:.4f}, "
                f"macroAUC={auc_mean:.4f}±{auc_std:.4f}"
            )

        # window summary
        out_csv = os.path.join(window_root, "topology_ablation_summary.csv")
        with open(out_csv, "w", encoding="utf-8") as f:
            f.write(
                "variant,acc_mean,acc_std,macro_f1_mean,macro_f1_std,"
                "macro_auc_mean,macro_auc_std,epochs_mean,epochs_std,"
                "train_time_mean_sec,train_time_std_sec\n"
            )
            for variant_name, _ in variants:
                s = overall[w_name][variant_name]
                f.write(
                    f"{variant_name},"
                    f"{s['acc_mean']:.10f},{s['acc_std']:.10f},"
                    f"{s['macro_f1_mean']:.10f},{s['macro_f1_std']:.10f},"
                    f"{s['macro_auc_mean']:.10f},{s['macro_auc_std']:.10f},"
                    f"{s['epochs_mean']:.6f},{s['epochs_std']:.6f},"
                    f"{s['train_time_mean_sec']:.6f},{s['train_time_std_sec']:.6f}\n"
                )

    # overall summary
    with open(os.path.join(cfg.save_root, "overall_topology_ablation.json"), "w", encoding="utf-8") as f:
        json.dump(overall, f, ensure_ascii=False, indent=2)

    with open(os.path.join(cfg.save_root, "overall_topology_ablation.csv"), "w", encoding="utf-8") as f:
        f.write(
            "window,variant,acc_mean,acc_std,macro_f1_mean,macro_f1_std,"
            "macro_auc_mean,macro_auc_std,epochs_mean,epochs_std,"
            "train_time_mean_sec,train_time_std_sec\n"
        )
        for w_name, vd in overall.items():
            for variant_name, s in vd.items():
                f.write(
                    f"{w_name},{variant_name},"
                    f"{s['acc_mean']:.10f},{s['acc_std']:.10f},"
                    f"{s['macro_f1_mean']:.10f},{s['macro_f1_std']:.10f},"
                    f"{s['macro_auc_mean']:.10f},{s['macro_auc_std']:.10f},"
                    f"{s['epochs_mean']:.6f},{s['epochs_std']:.6f},"
                    f"{s['train_time_mean_sec']:.6f},{s['train_time_std_sec']:.6f}\n"
                )

    print("\n[DONE] topology ablation finished.")
    print("Saved root:", cfg.save_root)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--h5_path", type=str, default=r"E:\code\matlab\2026.4.18\compare\dataset.h5")
    p.add_argument("--save_root", type=str, default=r"E:\code\matlab\2026.4.18\compare\topology_ablation")
    p.add_argument("--window_indices", type=int, nargs="+", default=[0, 1])
    p.add_argument("--window_names", type=str, nargs="+", default=["pre0", "pre10"])
    p.add_argument("--runs", type=int, default=6)
    p.add_argument("--base_seed", type=int, default=42)
    p.add_argument("--max_epochs", type=int, default=300)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--min_delta", type=float, default=1e-4)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if len(args.window_indices) != len(args.window_names):
        raise ValueError("--window_indices and --window_names must have the same length.")

    cfg = AblationConfig(
        h5_path=args.h5_path,
        save_root=args.save_root,
        window_indices=tuple(args.window_indices),
        window_names=tuple(args.window_names),
        runs=args.runs,
        base_seed=args.base_seed,
        max_epochs=args.max_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        patience=args.patience,
        min_delta=args.min_delta,
        device=args.device,
    )

    run_ablation(cfg)
