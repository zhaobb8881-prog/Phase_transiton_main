# train_LOMO4_GNN_LSTM_resid_only.py
# =========================================================
#
# Data structure expected:
#   sigma_0p006/
#       LOMO_leave_Model1_out/
#           train_dataset.h5
#           test_dataset.h5
#       LOMO_leave_Model2_out/
#           train_dataset.h5
#           test_dataset.h5
#       LOMO_leave_Model3_out/
#           train_dataset.h5
#           test_dataset.h5
#       LOMO_leave_Model4_out/
#           train_dataset.h5
#           test_dataset.h5
#
# H5 keys:
#   /A        : (N,N,S) or (S,N,N)
#   /X_resid  : (N,L,W,S), (S,W,L,N), (S,L,N), or (N,L,S)
#   /y        : (1,S), (S,1), or (S,)
#
# Training protocol:
#   train_dataset.h5 -> train/val split
#   test_dataset.h5  -> external held-out test set
#
# Windows:
#   window_index=0 -> pre0
#   window_index=1 -> pre10
# ==========================================================

import os
import json
import time
import math
import random
import shutil
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any, List

import h5py
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset

import matplotlib.pyplot as plt


# ==========================================================
# Reproducibility
# ==========================================================
def set_global_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ==========================================================
# Stratified train/val split
# ==========================================================
def stratified_train_val_split(y: np.ndarray, val_ratio: float = 0.15, seed: int = 42):
    """
    Only split train_dataset.h5 into train and validation.
    test_dataset.h5 is used as external test set.
    """
    y = np.asarray(y).reshape(-1)
    rng = np.random.RandomState(seed)
    idx_all = np.arange(len(y))

    train_idx, val_idx = [], []

    for c in np.unique(y):
        idx_c = idx_all[y == c]
        rng.shuffle(idx_c)

        n = len(idx_c)
        n_val = int(round(val_ratio * n))
        n_train = n - n_val

        train_idx.append(idx_c[:n_train])
        val_idx.append(idx_c[n_train:])

    train_idx = np.concatenate(train_idx) if train_idx else np.array([], dtype=int)
    val_idx = np.concatenate(val_idx) if val_idx else np.array([], dtype=int)

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)

    return train_idx, val_idx


# ==========================================================
# Config
# ==========================================================
@dataclass
class TrainConfig:
    train_h5_path: str
    test_h5_path: str

    window_index: int = 0
    window_names: Tuple[str, ...] = ("pre0", "pre10")

    # input
    use_resid: bool = True
    per_sample_zscore: bool = True

    # adjacency normalization
    add_self_loops: bool = True
    adj_norm: str = "sym"        # "sym", "row", "none"
    adj_weight_clip: Optional[float] = None

    # GNN
    gnn_layers: int = 2
    gnn_hidden: int = 64
    gnn_dropout: float = 0.15

    # LSTM
    lstm_hidden: int = 128
    lstm_layers: int = 1
    bidirectional: bool = False
    lstm_dropout: float = 0.0

    # MLP
    mlp_hidden: int = 128
    mlp_dropout: float = 0.20

    # training
    lr: float = 2e-3
    weight_decay: float = 1e-4
    batch_size: int = 128
    epochs: int = 300
    grad_clip: float = 1.0
    label_smoothing: float = 0.0

    val_ratio: float = 0.15

    use_early_stopping: bool = True
    early_stop_patience: int = 15
    early_stop_min_delta: float = 1e-4

    use_class_weights: bool = True

    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers: int = 0

    n_runs: int = 6
    base_seed: int = 42

    save_root: Optional[str] = None

    class_names: Tuple[str, str, str] = ("NONE", "FIRST", "SECOND")


# ==========================================================
# Logger
# ==========================================================
class TeeLogger:
    def __init__(self, log_path: str):
        self.log_path = log_path
        os.makedirs(os.path.dirname(log_path), exist_ok=True)

    def write(self, msg: str):
        print(msg)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")


# ==========================================================
# H5 Dataset
# ==========================================================
class H5LOMODataset(Dataset):
    """
    Supports MATLAB-generated H5 formats:

    /A:
        (N,N,S)
        (S,N,N)

    /X_resid:
        (N,L,W,S)   <- your MATLAB writer format
        (S,W,L,N)
        (S,L,N)
        (N,L,S)

    /y:
        (1,S), (S,1), or (S,)

    Returns:
        A: (N,N)
        X: (L,N,1)
        y: scalar
    """
    def __init__(self, h5_path: str, cfg: TrainConfig):
        super().__init__()
        self.h5_path = h5_path
        self.cfg = cfg
        self.window_index = int(cfg.window_index)

        with h5py.File(self.h5_path, "r") as f:
            for key in ["/A", "/X_resid", "/y"]:
                if key not in f:
                    raise KeyError(f"{h5_path} missing required key: {key}")

            self.A_shape = tuple(f["/A"].shape)
            self.Xr_shape = tuple(f["/X_resid"].shape)
            y = np.asarray(f["/y"][:]).reshape(-1)

        if len(self.A_shape) != 3:
            raise ValueError(f"/A must be 3D, got {self.A_shape}")

        # infer A layout
        if self.A_shape[0] == self.A_shape[1]:
            # (N,N,S)
            self.N = int(self.A_shape[0])
            self.S = int(self.A_shape[2])
            self.a_layout = "NNS"
        else:
            # (S,N,N)
            self.S = int(self.A_shape[0])
            self.N = int(self.A_shape[1])
            if self.A_shape[2] != self.N:
                raise ValueError(f"/A shape error: {self.A_shape}")
            self.a_layout = "SNN"

        # infer X_resid layout
        if len(self.Xr_shape) == 4:
            self.has_windows = True

            if self.Xr_shape[0] == self.N and self.Xr_shape[3] == self.S:
                # (N,L,W,S)
                self.L = int(self.Xr_shape[1])
                self.W = int(self.Xr_shape[2])
                self.x_layout = "NLWS"

            elif self.Xr_shape[0] == self.S and self.Xr_shape[3] == self.N:
                # (S,W,L,N)
                self.W = int(self.Xr_shape[1])
                self.L = int(self.Xr_shape[2])
                self.x_layout = "SWLN"

            else:
                raise ValueError(
                    f"Unsupported /X_resid 4D shape: {self.Xr_shape}, "
                    f"inferred S={self.S}, N={self.N}"
                )

            if not (0 <= self.window_index < self.W):
                raise ValueError(
                    f"window_index={self.window_index} out of range, W={self.W}"
                )

        elif len(self.Xr_shape) == 3:
            self.has_windows = False
            self.W = 1

            if self.Xr_shape[0] == self.S and self.Xr_shape[2] == self.N:
                # (S,L,N)
                self.L = int(self.Xr_shape[1])
                self.x_layout = "SLN"

            elif self.Xr_shape[0] == self.N and self.Xr_shape[2] == self.S:
                # (N,L,S)
                self.L = int(self.Xr_shape[1])
                self.x_layout = "NLS"

            else:
                raise ValueError(
                    f"Unsupported /X_resid 3D shape: {self.Xr_shape}, "
                    f"inferred S={self.S}, N={self.N}"
                )

        else:
            raise ValueError(f"/X_resid must be 3D or 4D, got {self.Xr_shape}")

        if y.shape[0] != self.S:
            raise ValueError(
                f"/y length mismatch: y length={y.shape[0]}, inferred S={self.S}"
            )

        self.y = y.astype(np.int64)
        self.in_channels = 1

    @staticmethod
    def _zscore(x: np.ndarray) -> np.ndarray:
        mu = float(np.mean(x))
        sd = float(np.std(x))
        if sd < 1e-8:
            return np.zeros_like(x, dtype=np.float32)
        return ((x - mu) / sd).astype(np.float32)

    def __len__(self):
        return self.S

    def _read_A(self, f: h5py.File, idx: int) -> np.ndarray:
        if self.a_layout == "NNS":
            A = np.asarray(f["/A"][:, :, idx], dtype=np.float32)
        else:
            A = np.asarray(f["/A"][idx, :, :], dtype=np.float32)
        return A

    def _read_X(self, f: h5py.File, idx: int) -> np.ndarray:
        if self.has_windows:
            if self.x_layout == "NLWS":
                # (N,L,W,S) -> (L,N)
                X = np.asarray(
                    f["/X_resid"][:, :, self.window_index, idx],
                    dtype=np.float32
                ).T

            elif self.x_layout == "SWLN":
                # (S,W,L,N) -> (L,N)
                X = np.asarray(
                    f["/X_resid"][idx, self.window_index, :, :],
                    dtype=np.float32
                )

            else:
                raise ValueError(f"Unknown x_layout: {self.x_layout}")

        else:
            if self.x_layout == "SLN":
                # (S,L,N)
                X = np.asarray(f["/X_resid"][idx, :, :], dtype=np.float32)

            elif self.x_layout == "NLS":
                # (N,L,S) -> (L,N)
                X = np.asarray(f["/X_resid"][:, :, idx], dtype=np.float32).T

            else:
                raise ValueError(f"Unknown x_layout: {self.x_layout}")

        return X

    def __getitem__(self, idx: int):
        with h5py.File(self.h5_path, "r") as f:
            A = self._read_A(f, idx)
            Xr = self._read_X(f, idx)

        if self.cfg.per_sample_zscore:
            Xr = self._zscore(Xr)
        else:
            Xr = Xr.astype(np.float32)

        X = np.expand_dims(Xr, axis=-1).astype(np.float32)  # (L,N,1)
        y = int(self.y[idx])

        return torch.from_numpy(A), torch.from_numpy(X), torch.tensor(y, dtype=torch.long)


def collate_fn(batch):
    A, X, y = zip(*batch)
    return {
        "A": torch.stack(A, dim=0),
        "X": torch.stack(X, dim=0),
        "y": torch.stack(y, dim=0),
    }


# ==========================================================
# Adjacency normalization
# ==========================================================
def normalize_adj_dense(A, add_self_loops=True, mode="sym", weight_clip=None):
    """
    A: (B,N,N)
    """
    B, N, _ = A.shape

    A_hat = A.clone()
    torch.diagonal(A_hat, dim1=1, dim2=2).zero_()

    if weight_clip is not None:
        A_hat = torch.clamp(A_hat, min=0.0, max=float(weight_clip))

    if add_self_loops:
        I = torch.eye(N, device=A_hat.device, dtype=A_hat.dtype)
        A_hat = A_hat + I.unsqueeze(0)

    if mode == "none":
        return A_hat

    deg = A_hat.sum(dim=2).clamp_min(1e-12)

    if mode == "row":
        return A_hat * (1.0 / deg).unsqueeze(2)

    if mode == "sym":
        inv_sqrt = torch.rsqrt(deg)
        return A_hat * inv_sqrt.unsqueeze(2) * inv_sqrt.unsqueeze(1)

    raise ValueError(f"Unknown adj_norm mode: {mode}")


# ==========================================================
# Model
# ==========================================================
class DenseGraphConv(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)

    def forward(self, X, A_hat):
        """
        X:     (B,L,N,F)
        A_hat: (B,N,N)
        """
        M = torch.einsum("bij,bljf->blif", A_hat, X)
        return self.lin(M)


class NodeAttnPool(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.score = nn.Linear(hidden_dim, 1)

    def forward(self, h):
        """
        h: (B,L,N,H)
        """
        s = self.score(h).squeeze(-1)       # (B,L,N)
        a = torch.softmax(s, dim=2)         # node attention
        g = (h * a.unsqueeze(-1)).sum(dim=2)  # (B,L,H)
        return g, a


class GNNAttnLSTMClassifier(nn.Module):
    def __init__(
        self,
        in_node_dim: int,
        gnn_layers: int,
        gnn_hidden: int,
        gnn_dropout: float,
        lstm_hidden: int,
        lstm_layers: int,
        bidirectional: bool,
        lstm_dropout: float,
        mlp_hidden: int,
        mlp_dropout: float,
        num_classes: int = 3,
    ):
        super().__init__()

        self.gnn_dropout = float(gnn_dropout)

        dims = [in_node_dim] + [gnn_hidden] * gnn_layers
        self.convs = nn.ModuleList([
            DenseGraphConv(dims[i], dims[i + 1])
            for i in range(gnn_layers)
        ])

        self.pool = NodeAttnPool(gnn_hidden)

        lstm_out = lstm_hidden * (2 if bidirectional else 1)

        self.lstm = nn.LSTM(
            input_size=gnn_hidden,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            dropout=lstm_dropout if lstm_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=bidirectional,
        )

        self.head = nn.Sequential(
            nn.Linear(lstm_out, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(mlp_dropout),
            nn.Linear(mlp_hidden, num_classes),
        )

    def forward(self, A_hat, X):
        """
        A_hat: (B,N,N)
        X:     (B,L,N,C)
        """
        h = X

        for conv in self.convs:
            h = conv(h, A_hat)
            h = F.relu(h)
            h = F.dropout(h, p=self.gnn_dropout, training=self.training)

        g, _attn = self.pool(h)     # (B,L,H)

        out, _ = self.lstm(g)
        z = out[:, -1, :]

        logits = self.head(z)
        return logits


# ==========================================================
# Metrics
# ==========================================================
def make_class_weights(y: np.ndarray, num_classes: int = 3) -> torch.Tensor:
    y = torch.tensor(y, dtype=torch.long)
    counts = torch.bincount(y, minlength=num_classes).float().clamp_min(1.0)
    total = counts.sum()
    weights = total / (num_classes * counts)
    return weights


@torch.no_grad()
def evaluate(model, loader, cfg: TrainConfig):
    model.eval()

    total = 0
    correct = 0
    loss_sum = 0.0

    y_true_all = []
    y_pred_all = []

    for batch in loader:
        A = batch["A"].to(cfg.device)
        X = batch["X"].to(cfg.device)
        y = batch["y"].to(cfg.device)

        A_hat = normalize_adj_dense(
            A,
            add_self_loops=cfg.add_self_loops,
            mode=cfg.adj_norm,
            weight_clip=cfg.adj_weight_clip,
        )

        logits = model(A_hat, X)
        loss = F.cross_entropy(logits, y)

        pred = logits.argmax(dim=1)

        total += y.numel()
        correct += (pred == y).sum().item()
        loss_sum += loss.item() * y.numel()

        y_true_all.append(y.cpu())
        y_pred_all.append(pred.cpu())

    if total == 0:
        conf = np.zeros((3, 3), dtype=np.int64)
        return {
            "loss": float("nan"),
            "acc": float("nan"),
            "macro_f1": float("nan"),
            "conf": conf,
        }

    y_true = torch.cat(y_true_all)
    y_pred = torch.cat(y_pred_all)

    conf = torch.zeros(3, 3, dtype=torch.int64)
    for t, p in zip(y_true, y_pred):
        conf[int(t), int(p)] += 1

    f1s = []
    for c in range(3):
        tp = ((y_pred == c) & (y_true == c)).sum().item()
        fp = ((y_pred == c) & (y_true != c)).sum().item()
        fn = ((y_pred != c) & (y_true == c)).sum().item()

        prec = tp / (tp + fp + 1e-12)
        rec = tp / (tp + fn + 1e-12)
        f1 = 2 * prec * rec / (prec + rec + 1e-12)
        f1s.append(f1)

    return {
        "loss": loss_sum / total,
        "acc": correct / total,
        "macro_f1": float(np.mean(f1s)),
        "conf": conf.numpy(),
    }


# ==========================================================
# Plot helpers
# ==========================================================
def normalize_confusion(conf: np.ndarray, normalize: str = "none"):
    conf = conf.astype(np.float64)

    if normalize == "none":
        return conf

    if normalize == "true":
        denom = conf.sum(axis=1, keepdims=True)
        denom = np.where(denom == 0, 1.0, denom)
        return conf / denom

    if normalize == "pred":
        denom = conf.sum(axis=0, keepdims=True)
        denom = np.where(denom == 0, 1.0, denom)
        return conf / denom

    if normalize == "all":
        s = conf.sum()
        return conf / (s if s > 0 else 1.0)

    raise ValueError("normalize must be one of: none, true, pred, all")


def plot_confusion_matrix(
    conf: np.ndarray,
    class_names: List[str],
    title: str,
    out_png: str,
    normalize: str = "true",
):
    conf_show = normalize_confusion(conf, normalize=normalize)

    fig, ax = plt.subplots(figsize=(6.5, 5.6), dpi=160)
    im = ax.imshow(conf_show, interpolation="nearest", cmap="Blues", aspect="equal")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_title(title, fontsize=14)
    ax.set_xlabel("Predicted label", fontsize=12)
    ax.set_ylabel("True label", fontsize=12)

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)

    ax.set_xticks(np.arange(-0.5, len(class_names), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(class_names), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.5)
    ax.tick_params(which="minor", bottom=False, left=False)

    maxv = np.nanmax(conf_show) if conf_show.size else 0.0
    thresh = 0.55 * maxv if maxv > 0 else 0.0

    for i in range(conf_show.shape[0]):
        for j in range(conf_show.shape[1]):
            v = conf_show[i, j]
            if normalize == "none":
                text = f"{int(round(v))}"
            else:
                text = f"{v:.2f}"

            ax.text(
                j, i, text,
                ha="center",
                va="center",
                fontsize=12,
                color="white" if v >= thresh else "black",
            )

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def plot_history(history_csv: str, out_png: str):
    data = np.genfromtxt(history_csv, delimiter=",", names=True, dtype=None, encoding="utf-8")
    if getattr(data, "shape", ()) == ():
        data = np.array([data])

    epoch = np.asarray(data["epoch"])
    train_loss = np.asarray(data["train_loss"])
    val_loss = np.asarray(data["val_loss"])
    val_acc = np.asarray(data["val_acc"])

    fig, ax1 = plt.subplots(figsize=(7.2, 4.8), dpi=160)

    ax1.plot(epoch, train_loss, label="train_loss")
    ax1.plot(epoch, val_loss, label="val_loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(epoch, val_acc, linestyle="--", label="val_acc")
    ax2.set_ylabel("Validation accuracy")
    ax2.set_ylim(0, 1.05)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def plot_mean_metrics(metrics: Dict[str, List[float]], out_png: str, title: str):
    keys = list(metrics.keys())
    vals = [np.asarray(metrics[k], dtype=float) for k in keys]
    means = [float(np.nanmean(v)) for v in vals]
    stds = [float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0 for v in vals]

    x = np.arange(len(keys))

    plt.figure(figsize=(6.6, 4.5), dpi=160)
    plt.bar(x, means)
    plt.errorbar(x, means, yerr=stds, fmt="none", capsize=6)
    plt.xticks(x, keys)
    plt.ylabel("Value")
    plt.title(title)
    plt.tight_layout()

    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.savefig(out_png, bbox_inches="tight")
    plt.close()


def save_runs_summary_csv(rows: List[Dict[str, Any]], out_csv: str):
    headers = [
        "run_seed",
        "best_val_loss",
        "best_epoch",
        "actual_epochs",
        "test_loss",
        "test_acc",
        "test_macro_f1",
        "run_dir",
        "best_ckpt",
        "last_ckpt",
        "history_csv",
    ]

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    with open(out_csv, "w", encoding="utf-8") as f:
        f.write(",".join(headers) + "\n")

        for r in rows:
            vals = [
                str(int(r["run_seed"])),
                f"{float(r['best_val_loss']):.10f}",
                str(int(r["best_epoch"])),
                str(int(r["actual_epochs"])),
                f"{float(r['test_loss']):.10f}",
                f"{float(r['test_acc']):.10f}",
                f"{float(r['test_macro_f1']):.10f}",
                str(r["run_dir"]).replace(",", " "),
                str(r["best_ckpt"]).replace(",", " "),
                str(r["last_ckpt"]).replace(",", " "),
                str(r["history_csv"]).replace(",", " "),
            ]
            f.write(",".join(vals) + "\n")


# ==========================================================
# One run
# ==========================================================
def train_one_run(cfg: TrainConfig, run_seed: int, run_dir: str) -> Dict[str, Any]:
    os.makedirs(run_dir, exist_ok=True)

    logger = TeeLogger(os.path.join(run_dir, "train.log"))
    set_global_seed(run_seed)

    train_full = H5LOMODataset(cfg.train_h5_path, cfg)
    test_set = H5LOMODataset(cfg.test_h5_path, cfg)

    if train_full.N != test_set.N:
        raise ValueError(f"N mismatch: train N={train_full.N}, test N={test_set.N}")

    if train_full.L != test_set.L:
        raise ValueError(f"L mismatch: train L={train_full.L}, test L={test_set.L}")

    y_train_all = train_full.y

    train_idx, val_idx = stratified_train_val_split(
        y_train_all,
        val_ratio=cfg.val_ratio,
        seed=run_seed,
    )

    def bincount3_from_array(y):
        return np.bincount(np.asarray(y).reshape(-1), minlength=3).tolist()

    def bincount3_from_idx(idx):
        if len(idx) == 0:
            return [0, 0, 0]
        return np.bincount(y_train_all[idx], minlength=3).tolist()

    logger.write("[Dataset]")
    logger.write(f"  train_h5: {cfg.train_h5_path}")
    logger.write(f"  test_h5 : {cfg.test_h5_path}")
    logger.write(f"  train A shape: {train_full.A_shape}, X_resid shape: {train_full.Xr_shape}")
    logger.write(f"  test  A shape: {test_set.A_shape}, X_resid shape: {test_set.Xr_shape}")
    logger.write(f"  window_index={cfg.window_index}, L={train_full.L}, N={train_full.N}")

    logger.write("[Split counts]")
    logger.write(f"  train subset: n={len(train_idx)}, counts={bincount3_from_idx(train_idx)}")
    logger.write(f"  val   subset: n={len(val_idx)}, counts={bincount3_from_idx(val_idx)}")
    logger.write(f"  external test: n={len(test_set)}, counts={bincount3_from_array(test_set.y)}")

    train_loader = DataLoader(
        Subset(train_full, train_idx),
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        collate_fn=collate_fn,
        pin_memory=cfg.device.startswith("cuda"),
    )

    val_loader = DataLoader(
        Subset(train_full, val_idx),
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=collate_fn,
        pin_memory=cfg.device.startswith("cuda"),
    )

    test_loader = DataLoader(
        test_set,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=collate_fn,
        pin_memory=cfg.device.startswith("cuda"),
    )

    A0, X0, y0 = train_full[0]
    in_node_dim = int(X0.shape[-1])

    logger.write("[Sanity]")
    logger.write(f"  A0={tuple(A0.shape)}, X0={tuple(X0.shape)}, y0={int(y0)}")
    logger.write(f"  in_node_dim={in_node_dim}")

    model = GNNAttnLSTMClassifier(
        in_node_dim=in_node_dim,
        gnn_layers=cfg.gnn_layers,
        gnn_hidden=cfg.gnn_hidden,
        gnn_dropout=cfg.gnn_dropout,
        lstm_hidden=cfg.lstm_hidden,
        lstm_layers=cfg.lstm_layers,
        bidirectional=cfg.bidirectional,
        lstm_dropout=cfg.lstm_dropout,
        mlp_hidden=cfg.mlp_hidden,
        mlp_dropout=cfg.mlp_dropout,
        num_classes=3,
    ).to(cfg.device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg.epochs,
    )

    class_weights = None
    if cfg.use_class_weights:
        class_weights = make_class_weights(y_train_all[train_idx], num_classes=3).to(cfg.device)
        logger.write(
            "[Class weights] "
            + np.array2string(class_weights.detach().cpu().numpy(), precision=6)
        )

    best_val = float("inf")
    best_epoch = 0
    best_state = None
    bad_epochs = 0

    history_csv = os.path.join(run_dir, "history.csv")
    with open(history_csv, "w", encoding="utf-8") as f:
        f.write("epoch,lr,train_loss,val_loss,val_acc,val_macro_f1\n")

    actual_epochs = 0

    for epoch in range(1, cfg.epochs + 1):
        model.train()

        t0 = time.time()
        loss_sum = 0.0
        seen = 0

        for batch in train_loader:
            A = batch["A"].to(cfg.device)
            X = batch["X"].to(cfg.device)
            y = batch["y"].to(cfg.device)

            A_hat = normalize_adj_dense(
                A,
                add_self_loops=cfg.add_self_loops,
                mode=cfg.adj_norm,
                weight_clip=cfg.adj_weight_clip,
            )

            optimizer.zero_grad(set_to_none=True)

            logits = model(A_hat, X)

            loss = F.cross_entropy(
                logits,
                y,
                weight=class_weights,
                label_smoothing=cfg.label_smoothing,
            )

            loss.backward()

            if cfg.grad_clip is not None and cfg.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)

            optimizer.step()

            loss_sum += loss.item() * y.numel()
            seen += y.numel()

        scheduler.step()

        train_loss = loss_sum / max(1, seen)
        val_metrics = evaluate(model, val_loader, cfg)

        lr = optimizer.param_groups[0]["lr"]
        epoch_time = time.time() - t0

        actual_epochs = epoch

        logger.write(
            f"Epoch {epoch:03d} | "
            f"lr={lr:.3e} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | "
            f"val_acc={val_metrics['acc']:.4f} | "
            f"val_f1={val_metrics['macro_f1']:.4f} | "
            f"time={epoch_time:.1f}s"
        )

        with open(history_csv, "a", encoding="utf-8") as f:
            f.write(
                f"{epoch},{lr:.8e},{train_loss:.8f},"
                f"{val_metrics['loss']:.8f},{val_metrics['acc']:.8f},"
                f"{val_metrics['macro_f1']:.8f}\n"
            )

        improved = (
            not np.isnan(val_metrics["loss"])
            and val_metrics["loss"] < best_val - cfg.early_stop_min_delta
        )

        if improved:
            best_val = float(val_metrics["loss"])
            best_epoch = int(epoch)
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
            bad_epochs = 0
        else:
            bad_epochs += 1

        if (
            cfg.use_early_stopping
            and cfg.early_stop_patience > 0
            and bad_epochs >= cfg.early_stop_patience
        ):
            logger.write(
                f"[EarlyStop] stop at epoch={epoch}, "
                f"best_epoch={best_epoch}, best_val_loss={best_val:.6f}"
            )
            break

    last_ckpt = os.path.join(run_dir, "last.pt")
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": cfg.__dict__,
            "run_seed": run_seed,
            "actual_epochs": actual_epochs,
        },
        last_ckpt,
    )

    if best_state is not None:
        model.load_state_dict(best_state)

    best_ckpt = os.path.join(run_dir, "best.pt")
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": cfg.__dict__,
            "run_seed": run_seed,
            "best_val_loss": best_val,
            "best_epoch": best_epoch,
            "actual_epochs": actual_epochs,
        },
        best_ckpt,
    )

    test_metrics = evaluate(model, test_loader, cfg)

    logger.write("\n[External TEST]")
    logger.write(
        f"  loss={test_metrics['loss']:.4f}, "
        f"acc={test_metrics['acc']:.4f}, "
        f"macro_f1={test_metrics['macro_f1']:.4f}"
    )
    logger.write("  confusion:\n" + str(test_metrics["conf"]))

    conf = test_metrics["conf"]
    class_names = list(cfg.class_names)

    plot_confusion_matrix(
        conf,
        class_names=class_names,
        title=f"External Test Confusion Matrix Counts | seed={run_seed}",
        out_png=os.path.join(run_dir, "confusion_counts.png"),
        normalize="none",
    )

    plot_confusion_matrix(
        conf,
        class_names=class_names,
        title=f"External Test Confusion Matrix Scores | seed={run_seed}",
        out_png=os.path.join(run_dir, "confusion_scores.png"),
        normalize="true",
    )

    plot_history(
        history_csv,
        out_png=os.path.join(run_dir, "loss_acc_curve.png"),
    )

    summary = {
        "run_seed": int(run_seed),
        "best_val_loss": float(best_val),
        "best_epoch": int(best_epoch),
        "actual_epochs": int(actual_epochs),
        "test_loss": float(test_metrics["loss"]),
        "test_acc": float(test_metrics["acc"]),
        "test_macro_f1": float(test_metrics["macro_f1"]),
        "run_dir": run_dir,
        "best_ckpt": best_ckpt,
        "last_ckpt": last_ckpt,
        "history_csv": history_csv,
    }

    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    logger.write(f"\n[Saved] run_dir={run_dir}")

    return {**summary, "conf": conf}


# ==========================================================
# Repeated runs for one fold-window
# ==========================================================
def train_repeated_runs(cfg: TrainConfig):
    if cfg.window_index < len(cfg.window_names):
        wname = cfg.window_names[cfg.window_index]
    else:
        wname = f"window_{cfg.window_index}"

    root = cfg.save_root
    if root is None:
        fold_dir = os.path.dirname(cfg.train_h5_path)
        root = os.path.join(fold_dir, f"runs_GNN_LSTM_resid_{wname}")

    os.makedirs(root, exist_ok=True)

    with open(os.path.join(root, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg.__dict__, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 90)
    print("[Training Root]", root)
    print("[Train H5]", cfg.train_h5_path)
    print("[Test  H5]", cfg.test_h5_path)
    print("[Window]", cfg.window_index, wname)
    print("[Device]", cfg.device)
    print("=" * 90)

    all_rows = []
    confs = []

    for i in range(cfg.n_runs):
        run_seed = cfg.base_seed + i
        run_dir = os.path.join(root, f"seed_{run_seed}")

        print("\n" + "-" * 80)
        print(f"[Run {i + 1}/{cfg.n_runs}] seed={run_seed}")
        print("-" * 80)

        row = train_one_run(cfg, run_seed=run_seed, run_dir=run_dir)
        all_rows.append(row)
        confs.append(row["conf"])

    # summary
    test_loss = [r["test_loss"] for r in all_rows]
    test_acc = [r["test_acc"] for r in all_rows]
    test_f1 = [r["test_macro_f1"] for r in all_rows]
    best_val_loss = [r["best_val_loss"] for r in all_rows]

    save_runs_summary_csv(
        all_rows,
        out_csv=os.path.join(root, "runs_summary.csv"),
    )

    plot_mean_metrics(
        {
            "loss": test_loss,
            "acc": test_acc,
            "macro_f1": test_f1,
        },
        out_png=os.path.join(root, "mean_std_test_metrics.png"),
        title=f"External Test Metrics | {wname}",
    )

    conf_mean = np.mean(np.stack(confs, axis=0).astype(np.float64), axis=0)

    plot_confusion_matrix(
        conf_mean,
        class_names=list(cfg.class_names),
        title=f"Mean External Test Confusion Counts | {wname}",
        out_png=os.path.join(root, "confusion_mean_counts.png"),
        normalize="none",
    )

    plot_confusion_matrix(
        conf_mean,
        class_names=list(cfg.class_names),
        title=f"Mean External Test Confusion Scores | {wname}",
        out_png=os.path.join(root, "confusion_mean_scores.png"),
        normalize="true",
    )

    # best overall by validation loss
    best_row = min(all_rows, key=lambda r: float(r["best_val_loss"]))
    best_overall_path = os.path.join(root, "best_overall.pt")
    shutil.copyfile(best_row["best_ckpt"], best_overall_path)

    def mean_std(x):
        x = np.asarray(x, dtype=float)
        return [
            float(np.nanmean(x)),
            float(np.nanstd(x, ddof=1)) if x.size > 1 else 0.0,
        ]

    summary_all = {
        "window_index": int(cfg.window_index),
        "window_name": wname,
        "n_runs": int(cfg.n_runs),
        "seeds": [int(r["run_seed"]) for r in all_rows],
        "best_val_loss_mean_std": mean_std(best_val_loss),
        "test_loss_mean_std": mean_std(test_loss),
        "test_acc_mean_std": mean_std(test_acc),
        "test_macro_f1_mean_std": mean_std(test_f1),
        "best_overall": {
            "selected_by": "minimum best_val_loss",
            "path": best_overall_path,
            "run_seed": int(best_row["run_seed"]),
            "best_val_loss": float(best_row["best_val_loss"]),
            "test_acc": float(best_row["test_acc"]),
            "test_macro_f1": float(best_row["test_macro_f1"]),
        },
    }

    with open(os.path.join(root, "summary_all.json"), "w", encoding="utf-8") as f:
        json.dump(summary_all, f, ensure_ascii=False, indent=2)

    print("\n[DONE] window training finished")
    print("[Saved root]", root)

    return summary_all


# ==========================================================
# Detect number of windows
# ==========================================================
def detect_num_windows(h5_path: str) -> int:
    with h5py.File(h5_path, "r") as f:
        A_shape = tuple(f["/A"].shape)
        X_shape = tuple(f["/X_resid"].shape)

    if len(A_shape) != 3:
        raise ValueError(f"/A must be 3D, got {A_shape}")

    if A_shape[0] == A_shape[1]:
        N = A_shape[0]
        S = A_shape[2]
    else:
        S = A_shape[0]
        N = A_shape[1]

    if len(X_shape) == 4:
        if X_shape[0] == N and X_shape[3] == S:
            # (N,L,W,S)
            return int(X_shape[2])
        elif X_shape[0] == S and X_shape[3] == N:
            # (S,W,L,N)
            return int(X_shape[1])
        else:
            raise ValueError(f"Cannot infer W from X_shape={X_shape}, N={N}, S={S}")

    elif len(X_shape) == 3:
        return 1

    else:
        raise ValueError(f"/X_resid must be 3D or 4D, got {X_shape}")


# ==========================================================
# Train all windows for one fold
# ==========================================================
def train_all_windows_for_fold(
    fold_dir: str,
    base_cfg_kwargs: Dict[str, Any],
):
    train_h5 = os.path.join(fold_dir, "train_dataset.h5")
    test_h5 = os.path.join(fold_dir, "test_dataset.h5")

    if not os.path.exists(train_h5):
        raise FileNotFoundError(train_h5)

    if not os.path.exists(test_h5):
        raise FileNotFoundError(test_h5)

    W = detect_num_windows(train_h5)

    print("\n" + "#" * 100)
    print("[Fold]", fold_dir)
    print("[Detected windows]", W)
    print("#" * 100)

    fold_rows = []

    for w in range(W):
        cfg = TrainConfig(
            train_h5_path=train_h5,
            test_h5_path=test_h5,
            window_index=w,
            **base_cfg_kwargs,
        )

        if w < len(cfg.window_names):
            wname = cfg.window_names[w]
        else:
            wname = f"window_{w}"

        cfg.save_root = os.path.join(
            fold_dir,
            f"runs_GNN_LSTM_resid_externalTest_{wname}"
        )

        summary = train_repeated_runs(cfg)

        row = {
            "window_index": w,
            "window_name": wname,
            "test_loss_mean": summary["test_loss_mean_std"][0],
            "test_loss_std": summary["test_loss_mean_std"][1],
            "test_acc_mean": summary["test_acc_mean_std"][0],
            "test_acc_std": summary["test_acc_mean_std"][1],
            "test_macro_f1_mean": summary["test_macro_f1_mean_std"][0],
            "test_macro_f1_std": summary["test_macro_f1_mean_std"][1],
            "best_val_loss_mean": summary["best_val_loss_mean_std"][0],
            "best_val_loss_std": summary["best_val_loss_mean_std"][1],
            "run_root": cfg.save_root,
        }

        fold_rows.append(row)

    # save fold window summary
    out_csv = os.path.join(fold_dir, "summary_windows_externalTest.csv")
    headers = [
        "window_index",
        "window_name",
        "test_loss_mean",
        "test_loss_std",
        "test_acc_mean",
        "test_acc_std",
        "test_macro_f1_mean",
        "test_macro_f1_std",
        "best_val_loss_mean",
        "best_val_loss_std",
        "run_root",
    ]

    with open(out_csv, "w", encoding="utf-8") as f:
        f.write(",".join(headers) + "\n")
        for r in fold_rows:
            f.write(",".join([
                str(r["window_index"]),
                str(r["window_name"]),
                f"{float(r['test_loss_mean']):.10f}",
                f"{float(r['test_loss_std']):.10f}",
                f"{float(r['test_acc_mean']):.10f}",
                f"{float(r['test_acc_std']):.10f}",
                f"{float(r['test_macro_f1_mean']):.10f}",
                f"{float(r['test_macro_f1_std']):.10f}",
                f"{float(r['best_val_loss_mean']):.10f}",
                f"{float(r['best_val_loss_std']):.10f}",
                str(r["run_root"]).replace(",", " "),
            ]) + "\n")

    print("[Saved fold summary]", out_csv)

    return fold_rows


# ==========================================================
# Train all 4 LOMO folds
# ==========================================================
def train_all_lomo_folds(
    data_root: str,
    base_cfg_kwargs: Dict[str, Any],
):
    """
    data_root should be:
        .../outputs_LOMO4_L500_cluster2D_xxx/sigma_0p006
    """
    fold_names = [
        "LOMO_leave_Model1_out",
        "LOMO_leave_Model2_out",
        "LOMO_leave_Model3_out",
        "LOMO_leave_Model4_out",
    ]

    all_rows = []

    for fold_name in fold_names:
        fold_dir = os.path.join(data_root, fold_name)

        if not os.path.isdir(fold_dir):
            print(f"[Skip] fold dir not found: {fold_dir}")
            continue

        fold_rows = train_all_windows_for_fold(
            fold_dir=fold_dir,
            base_cfg_kwargs=base_cfg_kwargs,
        )

        for r in fold_rows:
            r2 = dict(r)
            r2["fold_name"] = fold_name
            r2["fold_dir"] = fold_dir
            all_rows.append(r2)

    # save global summary
    out_csv = os.path.join(data_root, "summary_all_folds_all_windows_externalTest.csv")

    headers = [
        "fold_name",
        "window_index",
        "window_name",
        "test_loss_mean",
        "test_loss_std",
        "test_acc_mean",
        "test_acc_std",
        "test_macro_f1_mean",
        "test_macro_f1_std",
        "best_val_loss_mean",
        "best_val_loss_std",
        "run_root",
    ]

    with open(out_csv, "w", encoding="utf-8") as f:
        f.write(",".join(headers) + "\n")

        for r in all_rows:
            vals = [
                str(r["fold_name"]),
                str(r["window_index"]),
                str(r["window_name"]),
                f"{float(r['test_loss_mean']):.10f}",
                f"{float(r['test_loss_std']):.10f}",
                f"{float(r['test_acc_mean']):.10f}",
                f"{float(r['test_acc_std']):.10f}",
                f"{float(r['test_macro_f1_mean']):.10f}",
                f"{float(r['test_macro_f1_std']):.10f}",
                f"{float(r['best_val_loss_mean']):.10f}",
                f"{float(r['best_val_loss_std']):.10f}",
                str(r["run_root"]).replace(",", " "),
            ]
            f.write(",".join(vals) + "\n")

    print("\n" + "=" * 100)
    print("[DONE] All LOMO folds and all windows finished.")
    print("[Global summary]", out_csv)
    print("=" * 100)


# ==========================================================
# Main
# ==========================================================
if __name__ == "__main__":

    DATA_ROOT = r"LOMO"

    base_cfg_kwargs = dict(
        window_names=("pre0", "pre10"),

        use_resid=True,
        per_sample_zscore=True,

        add_self_loops=True,
        adj_norm="sym",
        adj_weight_clip=None,

        gnn_layers=2,
        gnn_hidden=64,
        gnn_dropout=0.15,

        lstm_hidden=128,
        lstm_layers=1,
        bidirectional=False,
        lstm_dropout=0.0,

        mlp_hidden=128,
        mlp_dropout=0.20,

        lr=2e-3,
        weight_decay=1e-4,
        batch_size=128,
        epochs=300,
        grad_clip=1.0,
        label_smoothing=0.0,

        val_ratio=0.15,

        use_early_stopping=True,
        early_stop_patience=15,
        early_stop_min_delta=1e-4,

        use_class_weights=True,

        device="cuda" if torch.cuda.is_available() else "cpu",
        num_workers=0,

        n_runs=6,
        base_seed=42,

        save_root=None,
        class_names=("NONE", "FIRST", "SECOND"),
    )

    train_all_lomo_folds(
        data_root=DATA_ROOT,
        base_cfg_kwargs=base_cfg_kwargs,
    )