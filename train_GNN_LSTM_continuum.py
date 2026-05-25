import os
import time
import json
import math
import shutil
import random
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Any, List

import h5py
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import matplotlib.pyplot as plt


# -------------------------
# Reproducibility
# -------------------------
def set_global_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# -------------------------
# Stratified split
# -------------------------
def stratified_split_indices(y: np.ndarray, val_ratio: float, test_ratio: float, seed: int = 42):
    assert y.ndim == 1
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
        train_idx.append(idx_c[:n_train])
        val_idx.append(idx_c[n_train:n_train + n_val])
        test_idx.append(idx_c[n_train + n_val:])

    train_idx = np.concatenate(train_idx) if len(train_idx) else np.array([], dtype=int)
    val_idx = np.concatenate(val_idx) if len(val_idx) else np.array([], dtype=int)
    test_idx = np.concatenate(test_idx) if len(test_idx) else np.array([], dtype=int)

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)
    return train_idx, val_idx, test_idx




def continuum_split_indices(
    y: np.ndarray,
    meta: Dict[str, np.ndarray],
    val_ratio: float,
    test_ratio: float,
    seed: int,
    split_mode: str = "stratified",
    holdout_b_min: float = 5.5,
    holdout_b_max: Optional[float] = None,
):
    """Create dataset splits.

    split_mode="stratified":
        Random stratified train/val/test split over all samples.

    split_mode="holdout_b":
        Use samples with b_ctrl in the held-out strong higher-order region as
        the test set. The remaining samples are split into train/val only.
        This matches the continuum-of-mechanisms experiment described in the
        manuscript.
    """
    y = np.asarray(y).reshape(-1)
    split_mode = str(split_mode).lower()

    if split_mode == "stratified":
        return stratified_split_indices(y, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed)

    if split_mode not in {"holdout_b", "b_holdout", "heldout_b"}:
        raise ValueError(f"Unknown split_mode={split_mode}. Use 'stratified' or 'holdout_b'.")

    if "b_ctrl" not in meta:
        raise KeyError(
            "split_mode='holdout_b' requires metadata key /b_ctrl in the HDF5 file. "
            "Please regenerate the dataset with GNN_LSTM_data_continuum.m."
        )

    rng = np.random.RandomState(seed)
    b = np.asarray(meta["b_ctrl"]).reshape(-1).astype(float)

    test_mask = b >= float(holdout_b_min)
    if holdout_b_max is not None:
        test_mask &= (b <= float(holdout_b_max))

    trainval_mask = ~test_mask
    idx_all = np.arange(len(y))
    test_idx = idx_all[test_mask]
    trainval_idx = idx_all[trainval_mask]

    if len(test_idx) == 0:
        raise ValueError(
            f"holdout_b split produced an empty test set. "
            f"Check holdout_b_min={holdout_b_min}, holdout_b_max={holdout_b_max}, and /b_ctrl."
        )
    if len(trainval_idx) == 0:
        raise ValueError("holdout_b split produced an empty train/val set.")

    # Stratify train/val over the non-held-out region.
    train_idx, val_idx = [], []
    for c in np.unique(y[trainval_idx]):
        idx_c = trainval_idx[y[trainval_idx] == c]
        rng.shuffle(idx_c)
        n_val = int(round(val_ratio * len(idx_c)))
        val_idx.append(idx_c[:n_val])
        train_idx.append(idx_c[n_val:])

    train_idx = np.concatenate(train_idx) if len(train_idx) else np.array([], dtype=int)
    val_idx = np.concatenate(val_idx) if len(val_idx) else np.array([], dtype=int)

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)

    return train_idx, val_idx, test_idx


# -------------------------
# Config
# -------------------------
@dataclass
class TrainConfig:
    h5_path: str

    window_index: int = 0
    window_names: Tuple[str, str, str, str] = ("pre0", "pre10", "pre15", "pre20")

    # input channels
    use_resid: bool = True
    use_dresid: bool = False
    use_raw: bool = False
    add_global_mean: bool = False

    # normalization
    per_sample_zscore: bool = True

    # adjacency normalization
    add_self_loops: bool = True
    adj_norm: str = "sym"              # "sym" | "row" | "none"
    adj_weight_clip: Optional[float] = None

    # model
    gnn_layers: int = 2
    gnn_hidden: int = 64
    gnn_dropout: float = 0.15

    lstm_hidden: int = 128
    lstm_layers: int = 1
    bidirectional: bool = False
    lstm_dropout: float = 0.0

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
    test_ratio: float = 0.15

    # continuum split/evaluation
    # "stratified": ordinary in-distribution random split
    # "holdout_b": train/val on b_ctrl < holdout_b_min, test on b_ctrl >= holdout_b_min
    split_mode: str = "stratified"
    holdout_b_min: float = 5.5
    holdout_b_max: Optional[float] = None
    save_split_indices: bool = True

    # early stopping
    use_early_stopping: bool = True
    early_stop_patience: int = 15
    early_stop_min_delta: float = 1e-4

    use_class_weights: bool = True

    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers: int = 0

    # repeated runs
    n_runs: int = 6
    base_seed: int = 42

    save_root: Optional[str] = None
    class_names: Tuple[str, str, str] = ("NONE", "FIRST", "SECOND")


# -------------------------
# Logger
# -------------------------
class TeeLogger:
    def __init__(self, log_path: str):
        self.log_path = log_path
        os.makedirs(os.path.dirname(log_path), exist_ok=True)

    def write(self, msg: str):
        print(msg)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")


# -------------------------
# Dataset
# -------------------------
class H5StandardDataset(Dataset):
    """
    Supports:
      /A       : (S,N,N) or (N,N,S)
      /X_resid : (S,L,N) or (N,L,S) or (S,W,L,N) or (N,L,W,S)
      /y       : (S,)

    Returns:
      A: (N,N)
      X: (L,N,1)   [resid-only, single channel]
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
                    raise KeyError(f"H5 missing required key: {key}")

            self.A_shape = tuple(f["/A"].shape)
            self.Xr_shape = tuple(f["/X_resid"].shape)
            y = np.asarray(f["/y"][:]).reshape(-1)

            # Optional metadata written by the continuum MATLAB generator.
            # They are not used as neural-network inputs; they are only used for
            # split construction and reproducibility.
            self.meta: Dict[str, np.ndarray] = {}
            for mkey in ["/a_ctrl", "/b_ctrl", "/r_ctrl", "/scan_id", "/direction", "/p_rewire"]:
                if mkey in f:
                    self.meta[mkey.strip("/")] = np.asarray(f[mkey][:]).reshape(-1)
            if "/offset_list" in f:
                self.offset_list = np.asarray(f["/offset_list"][:]).reshape(-1).astype(int).tolist()
            else:
                self.offset_list = []

        if getattr(cfg, "add_global_mean", False):
            raise ValueError("add_global_mean must be False in resid-only mode.")

        # infer A layout
        if len(self.A_shape) != 3:
            raise ValueError(f"/A must be 3D. got {self.A_shape}")

        if self.A_shape[0] == self.A_shape[1] and self.A_shape[0] != self.A_shape[2]:
            # (N,N,S)
            self.N = int(self.A_shape[0])
            self.S = int(self.A_shape[2])
            self.a_layout = "NNS"
        else:
            # (S,N,N)
            self.S = int(self.A_shape[0])
            self.N = int(self.A_shape[1])
            if self.A_shape[2] != self.N:
                raise ValueError(f"/A last two dims must be N,N. got {self.A_shape}")
            self.a_layout = "SNN"

        # infer X_resid layout
        if len(self.Xr_shape) == 3:
            self.has_windows = False
            self.W = 1

            if self.Xr_shape[0] == self.S and self.Xr_shape[2] == self.N:
                self.L = int(self.Xr_shape[1])
                self.x_layout = "SLN"      # (S,L,N)
            elif self.Xr_shape[0] == self.N and self.Xr_shape[2] == self.S:
                self.L = int(self.Xr_shape[1])
                self.x_layout = "NLS"      # (N,L,S)
            else:
                raise ValueError(
                    f"/X_resid shape must be (S,L,N) or (N,L,S). "
                    f"got {self.Xr_shape}, inferred S={self.S}, N={self.N}"
                )

        elif len(self.Xr_shape) == 4:
            self.has_windows = True

            if self.Xr_shape[0] == self.S and self.Xr_shape[3] == self.N:
                # (S,W,L,N)
                self.W = int(self.Xr_shape[1])
                self.L = int(self.Xr_shape[2])
                self.x_layout = "SWLN"

            elif self.Xr_shape[0] == self.N and self.Xr_shape[3] == self.S:
                # (N,L,W,S)
                self.L = int(self.Xr_shape[1])
                self.W = int(self.Xr_shape[2])
                self.x_layout = "NLWS"

            else:
                raise ValueError(
                    f"/X_resid 4D shape must be (S,W,L,N) or (N,L,W,S). "
                    f"got {self.Xr_shape}, inferred S={self.S}, N={self.N}"
                )

            if not (0 <= self.window_index < self.W):
                raise ValueError(f"window_index={self.window_index} out of range, W={self.W}")

        else:
            raise ValueError(f"/X_resid must be 3D or 4D. got {self.Xr_shape}")

        if y.shape[0] != self.S:
            raise ValueError(f"/y length mismatch: y={y.shape}, inferred S={self.S}")
        self.y = y.astype(np.int64)

        for name, arr in list(self.meta.items()):
            if arr.shape[0] != self.S:
                raise ValueError(f"/{name} length mismatch: {arr.shape[0]} vs inferred S={self.S}")

        self.in_channels = 1
        if not cfg.use_resid:
            raise ValueError("use_resid must be True in resid-only mode.")

    @staticmethod
    def _zscore(x: np.ndarray) -> np.ndarray:
        mu = float(np.mean(x))
        sd = float(np.std(x))
        if sd < 1e-8:
            return x * 0.0
        return (x - mu) / sd

    def __len__(self):
        return self.S

    def _read_A(self, f: h5py.File, idx: int) -> np.ndarray:
        if self.a_layout == "SNN":
            A = np.asarray(f["/A"][idx], dtype=np.float32)
        else:
            A = np.asarray(f["/A"][:, :, idx], dtype=np.float32)
        return A

    def _read_X(self, f: h5py.File, idx: int) -> np.ndarray:
        if not self.has_windows:
            if self.x_layout == "SLN":
                X = np.asarray(f["/X_resid"][idx], dtype=np.float32)          # (L,N)
            else:
                X = np.asarray(f["/X_resid"][:, :, idx], dtype=np.float32).T  # (L,N)
            return X

        if self.x_layout == "SWLN":
            X = np.asarray(f["/X_resid"][idx, self.window_index], dtype=np.float32)   # (L,N)
        elif self.x_layout == "NLWS":
            X = np.asarray(f["/X_resid"][:, :, self.window_index, idx], dtype=np.float32).T
        else:
            raise ValueError(f"Unknown x_layout: {self.x_layout}")
        return X

    def __getitem__(self, idx: int):
        with h5py.File(self.h5_path, "r") as f:
            A = self._read_A(f, idx)
            Xr = self._read_X(f, idx)

        xr = Xr.copy()
        if self.cfg.per_sample_zscore:
            xr = self._zscore(xr)

        X = np.expand_dims(xr, axis=-1).astype(np.float32)   # (L,N,1)
        y = int(self.y[idx])
        return torch.from_numpy(A), torch.from_numpy(X), torch.tensor(y, dtype=torch.long)


def collate_fn(batch):
    A, X, y = zip(*batch)
    return {
        "A": torch.stack(A, dim=0),
        "X": torch.stack(X, dim=0),
        "y": torch.stack(y, dim=0)
    }


# -------------------------
# Dense adjacency normalization
# -------------------------
def normalize_adj_dense(A, add_self_loops=True, mode="sym", weight_clip=None):
    B, N, _ = A.shape
    A_hat = A.clone()
    torch.diagonal(A_hat, dim1=1, dim2=2).zero_()

    if add_self_loops:
        I = torch.eye(N, device=A_hat.device, dtype=A_hat.dtype).unsqueeze(0).expand(B, -1, -1)
        A_hat = A_hat + I

    if weight_clip is not None:
        A_hat = torch.clamp(A_hat, min=0.0, max=float(weight_clip))

    if mode == "none":
        return A_hat

    deg = A_hat.sum(dim=2).clamp_min(1e-12)

    if mode == "row":
        return A_hat * (1.0 / deg).unsqueeze(2)

    if mode == "sym":
        inv_sqrt = torch.rsqrt(deg)
        return A_hat * inv_sqrt.unsqueeze(2) * inv_sqrt.unsqueeze(1)

    raise ValueError(f"Unknown adj_norm mode: {mode}")


# -------------------------
# Model blocks
# -------------------------
class DenseGraphConv(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)

    def forward(self, X, A_hat):
        M = torch.einsum("bij,bljf->blif", A_hat, X)
        return self.lin(M)


class NodeAttnPool(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.score = nn.Linear(hidden_dim, 1)

    def forward(self, h):
        s = self.score(h).squeeze(-1)
        a = torch.softmax(s, dim=2)
        g = (h * a.unsqueeze(-1)).sum(dim=2)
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
        self.gnn_dropout = gnn_dropout

        self.convs = nn.ModuleList()
        dims = [in_node_dim] + [gnn_hidden] * gnn_layers
        for i in range(gnn_layers):
            self.convs.append(DenseGraphConv(dims[i], dims[i + 1]))

        self.pool = NodeAttnPool(gnn_hidden)

        lstm_out = lstm_hidden * (2 if bidirectional else 1)
        self.lstm = nn.LSTM(
            input_size=gnn_hidden,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            dropout=(lstm_dropout if lstm_layers > 1 else 0.0),
            batch_first=True,
            bidirectional=bidirectional,
        )

        self.head = nn.Sequential(
            nn.Linear(lstm_out, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(p=mlp_dropout),
            nn.Linear(mlp_hidden, num_classes),
        )

    def forward(self, A_hat, X):
        h = X
        for conv in self.convs:
            h = conv(h, A_hat)
            h = F.relu(h)
            h = F.dropout(h, p=self.gnn_dropout, training=self.training)

        g, _attn = self.pool(h)
        out, _ = self.lstm(g)
        z = out[:, -1, :]
        logits = self.head(z)
        return logits


def make_class_weights(y: torch.Tensor, num_classes: int = 3) -> torch.Tensor:
    counts = torch.bincount(y, minlength=num_classes).float().clamp_min(1.0)
    total = counts.sum()
    return total / (num_classes * counts)


@torch.no_grad()
def evaluate(model, loader, cfg: TrainConfig):
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    y_true_all, y_pred_all = [], []

    for batch in loader:
        A = batch["A"].to(cfg.device)
        X = batch["X"].to(cfg.device)
        y = batch["y"].to(cfg.device)

        A_hat = normalize_adj_dense(A, cfg.add_self_loops, cfg.adj_norm, cfg.adj_weight_clip)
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
        return {"loss": float("nan"), "acc": float("nan"), "macro_f1": float("nan"), "conf": conf}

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
        f1s.append(2 * prec * rec / (prec + rec + 1e-12))

    return {
        "loss": loss_sum / max(1, total),
        "acc": correct / max(1, total),
        "macro_f1": float(sum(f1s) / 3.0),
        "conf": conf.numpy(),
    }


# ==========================================================
# Pretty confusion matrix
# ==========================================================
def _normalize_confusion(conf: np.ndarray, normalize: str = "none") -> np.ndarray:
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
        return conf / (s if s != 0 else 1.0)
    raise ValueError("normalize must be one of: none/true/pred/all")


def plot_confusion_matrix_pretty(
    conf: np.ndarray,
    class_names: List[str],
    title: str,
    out_png: str,
    normalize: str = "none",
    value_fmt: Optional[str] = None,
    cmap: str = "Blues",
):
    conf_show = _normalize_confusion(conf, normalize=normalize)

    if value_fmt is None:
        value_fmt = "d" if normalize == "none" else ".2f"

    fig, ax = plt.subplots(figsize=(6.8, 5.8), dpi=150)
    im = ax.imshow(conf_show, interpolation="nearest", cmap=cmap, aspect="equal")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=10)

    ax.set_title(title, fontsize=16, pad=12)
    ax.set_xlabel("Predicted label", fontsize=12)
    ax.set_ylabel("True label", fontsize=12)

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, fontsize=11)
    ax.set_yticklabels(class_names, fontsize=11)

    ax.set_xticks(np.arange(-0.5, len(class_names), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(class_names), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.5)
    ax.tick_params(which="minor", bottom=False, left=False)

    maxv = np.nanmax(conf_show) if conf_show.size else 0.0
    thresh = 0.55 * maxv if maxv > 0 else 0.0

    for i in range(conf_show.shape[0]):
        for j in range(conf_show.shape[1]):
            v = conf_show[i, j]
            text = f"{int(round(v))}" if normalize == "none" else format(float(v), value_fmt)
            ax.text(
                j, i, text,
                ha="center", va="center",
                fontsize=12,
                color="white" if v >= thresh else "black"
            )

    if normalize != "none":
        ax.text(
            0.0, -0.12,
            f"Normalization: {normalize}",
            transform=ax.transAxes,
            fontsize=10,
            ha="left",
            va="top"
        )

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


# ==========================================================
# Bar plot helpers
# ==========================================================
def t_crit_95(df: int) -> float:
    table = {
        1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
        6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
        16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
        25: 2.060, 30: 2.042
    }
    if df in table:
        return table[df]
    if df > 30:
        return 1.96
    ks = sorted(table.keys())
    lo = max([k for k in ks if k < df], default=5)
    hi = min([k for k in ks if k > df], default=30)
    if lo == hi:
        return table.get(lo, 2.571)
    return table[lo] + (table[hi] - table[lo]) * (df - lo) / (hi - lo)


def summarize_with_error(values: List[float], error: str = "ci95") -> Tuple[float, float]:
    x = np.asarray(values, dtype=float)
    n = x.size
    mean = float(np.nanmean(x))
    if n <= 1:
        return mean, 0.0
    std = float(np.nanstd(x, ddof=1))
    if error == "std":
        return mean, std
    if error == "ci95":
        t = t_crit_95(df=n - 1)
        return mean, float(t * std / math.sqrt(n))
    raise ValueError("error must be 'std' or 'ci95'")


def plot_mean_error_bars(metrics: Dict[str, List[float]], error: str, out_png: str, title: str):
    keys = list(metrics.keys())
    means, errs = [], []
    for k in keys:
        m, e = summarize_with_error(metrics[k], error=error)
        means.append(m)
        errs.append(e)

    x = np.arange(len(keys))
    plt.figure(figsize=(6.6, 4.6), dpi=150)
    plt.bar(x, means)
    plt.errorbar(x, means, yerr=errs, fmt="none", capsize=6)
    plt.xticks(x, keys)
    plt.title(title + f" (error={error})")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close()


# ==========================================================
# Epoch curves
# ==========================================================
def read_history_csv(hist_csv_path: str) -> Dict[str, np.ndarray]:
    data = np.genfromtxt(hist_csv_path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    if getattr(data, "shape", ()) == ():
        data = np.array([data])
    out = {}
    for k in data.dtype.names:
        out[k] = np.asarray(data[k])
    return out


def plot_curves_with_band(
    epochs: np.ndarray,
    series: List[Tuple[str, np.ndarray, np.ndarray]],
    title: str,
    ylabel: str,
    out_png: str,
    clip_y01: bool = False,
):
    plt.figure(figsize=(7.2, 4.8), dpi=160)

    for label, mean, band in series:
        plt.plot(epochs, mean, label=label)
        lo = mean - band
        hi = mean + band
        if clip_y01:
            lo = np.clip(lo, 0.0, 1.0)
            hi = np.clip(hi, 0.0, 1.0)
        plt.fill_between(epochs, lo, hi, alpha=0.2)

    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close()


# ==========================================================
# CSV summary
# ==========================================================
def save_runs_summary_csv(all_rows: List[Dict[str, Any]], out_csv: str):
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
        "hist_csv",
    ]
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", encoding="utf-8") as f:
        f.write(",".join(headers) + "\n")
        for r in all_rows:
            row = [
                str(int(r["run_seed"])),
                f"{float(r['best_val_loss']):.10f}",
                str(int(r.get("best_epoch", 0))),
                str(int(r.get("actual_epochs", 0))),
                f"{float(r['test_loss']):.10f}",
                f"{float(r['test_acc']):.10f}",
                f"{float(r['test_macro_f1']):.10f}",
                str(r["run_dir"]).replace(",", " "),
                str(r["best_ckpt"]).replace(",", " "),
                str(r["last_ckpt"]).replace(",", " "),
                str(r["hist_csv"]).replace(",", " "),
            ]
            f.write(",".join(row) + "\n")


def save_best_overall(all_rows: List[Dict[str, Any]], out_root: str):
    best_row = min(all_rows, key=lambda r: float(r["best_val_loss"]))
    src = os.path.join(best_row["run_dir"], "best.pt")
    dst = os.path.join(out_root, "best_overall.pt")
    shutil.copyfile(src, dst)

    info = {
        "selected_by": "min best_val_loss",
        "run_seed": int(best_row["run_seed"]),
        "run_dir": best_row["run_dir"],
        "best_val_loss": float(best_row["best_val_loss"]),
        "best_epoch": int(best_row.get("best_epoch", 0)),
        "actual_epochs": int(best_row.get("actual_epochs", 0)),
        "test_loss": float(best_row["test_loss"]),
        "test_acc": float(best_row["test_acc"]),
        "test_macro_f1": float(best_row["test_macro_f1"]),
        "path": dst,
    }
    with open(os.path.join(out_root, "best_overall_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    print(f"[Best Overall] saved: {dst}")
    print(f"[Best Overall] info : {os.path.join(out_root, 'best_overall_info.json')}")


# -------------------------
# One run training
# -------------------------
def train_one_run(cfg: TrainConfig, run_seed: int, run_dir: str) -> Dict[str, Any]:
    os.makedirs(run_dir, exist_ok=True)
    logger = TeeLogger(os.path.join(run_dir, "train.log"))

    set_global_seed(run_seed)

    dataset = H5StandardDataset(cfg.h5_path, cfg)
    y_np = dataset.y
    train_idx, val_idx, test_idx = continuum_split_indices(
        y_np,
        meta=getattr(dataset, "meta", {}),
        val_ratio=cfg.val_ratio,
        test_ratio=cfg.test_ratio,
        seed=run_seed,
        split_mode=cfg.split_mode,
        holdout_b_min=cfg.holdout_b_min,
        holdout_b_max=cfg.holdout_b_max,
    )

    def bincount3(idx):
        if len(idx) == 0:
            return [0, 0, 0]
        return np.bincount(y_np[idx], minlength=3).tolist()

    logger.write("[Split counts]")
    logger.write(f"  train: n={len(train_idx)} counts={bincount3(train_idx)}")
    logger.write(f"  val  : n={len(val_idx)} counts={bincount3(val_idx)}")
    logger.write(f"  test : n={len(test_idx)} counts={bincount3(test_idx)}")
    logger.write(f"[Split mode] {cfg.split_mode}")
    if getattr(dataset, "offset_list", []):
        logger.write(f"[offset_list from H5] {dataset.offset_list}")
    if "b_ctrl" in getattr(dataset, "meta", {}):
        b = dataset.meta["b_ctrl"].astype(float)
        logger.write(
            f"[b_ctrl] all=[{b.min():.4f},{b.max():.4f}] "
            f"train=[{b[train_idx].min():.4f},{b[train_idx].max():.4f}] "
            f"val=[{b[val_idx].min():.4f},{b[val_idx].max():.4f}] "
            f"test=[{b[test_idx].min():.4f},{b[test_idx].max():.4f}]"
        )

    if cfg.save_split_indices:
        np.savez(
            os.path.join(run_dir, "split_indices.npz"),
            train_idx=train_idx.astype(np.int64),
            val_idx=val_idx.astype(np.int64),
            test_idx=test_idx.astype(np.int64),
        )

    train_loader = DataLoader(
        torch.utils.data.Subset(dataset, train_idx),
        batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, collate_fn=collate_fn,
        pin_memory=cfg.device.startswith("cuda"),
    )
    val_loader = DataLoader(
        torch.utils.data.Subset(dataset, val_idx),
        batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, collate_fn=collate_fn,
        pin_memory=cfg.device.startswith("cuda"),
    )
    test_loader = DataLoader(
        torch.utils.data.Subset(dataset, test_idx),
        batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, collate_fn=collate_fn,
        pin_memory=cfg.device.startswith("cuda"),
    )

    A0, X0, y0 = dataset[0]
    in_node_dim = int(X0.shape[-1])

    logger.write("[Data sanity]")
    logger.write(f"  window_index: {cfg.window_index}")
    logger.write(f"  A: {tuple(A0.shape)} X: {tuple(X0.shape)} y: {int(y0)} in_channels: {in_node_dim}")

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

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    class_weights = None
    if cfg.use_class_weights and len(train_idx) > 0:
        y_train = torch.tensor(y_np[train_idx], dtype=torch.long)
        class_weights = make_class_weights(y_train, num_classes=3).to(cfg.device)
        logger.write("[Info] class_weights: " + np.array2string(class_weights.detach().cpu().numpy(), precision=6))

    best_val = float("inf")
    best_state = None
    best_epoch = 0

    use_es = bool(cfg.use_early_stopping)
    patience = int(cfg.early_stop_patience)
    min_delta = float(cfg.early_stop_min_delta)
    bad_epochs = 0

    hist_path = os.path.join(run_dir, "history.csv")
    with open(hist_path, "w", encoding="utf-8") as f:
        f.write("epoch,lr,train_loss,val_loss,val_acc,val_macro_f1\n")

    actual_epochs = 0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        t0 = time.time()
        loss_sum, seen = 0.0, 0

        for batch in train_loader:
            A = batch["A"].to(cfg.device)
            X = batch["X"].to(cfg.device)
            y = batch["y"].to(cfg.device)

            A_hat = normalize_adj_dense(A, cfg.add_self_loops, cfg.adj_norm, cfg.adj_weight_clip)

            optimizer.zero_grad(set_to_none=True)
            logits = model(A_hat, X)

            if class_weights is not None:
                loss = F.cross_entropy(logits, y, weight=class_weights, label_smoothing=cfg.label_smoothing)
            else:
                loss = F.cross_entropy(logits, y, label_smoothing=cfg.label_smoothing)

            loss.backward()
            if cfg.grad_clip and cfg.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()

            loss_sum += loss.item() * y.numel()
            seen += y.numel()

        scheduler.step()
        train_loss = loss_sum / max(1, seen)

        val_metrics = evaluate(model, val_loader, cfg)
        lr = optimizer.param_groups[0]["lr"]
        dt_epoch = time.time() - t0

        msg = (
            f"Epoch {epoch:03d} | "
            f"lr={lr:.2e} | train_loss={train_loss:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['acc']:.4f} val_f1={val_metrics['macro_f1']:.4f} | "
            f"time={dt_epoch:.1f}s"
        )
        logger.write(msg)

        with open(hist_path, "a", encoding="utf-8") as f:
            f.write(
                f"{epoch},{lr:.8e},{train_loss:.8f},{val_metrics['loss']:.8f},"
                f"{val_metrics['acc']:.8f},{val_metrics['macro_f1']:.8f}\n"
            )

        actual_epochs = epoch

        improved = (not np.isnan(val_metrics["loss"])) and (val_metrics["loss"] < best_val - min_delta)
        if improved:
            best_val = float(val_metrics["loss"])
            best_epoch = int(epoch)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1

        if use_es and (patience > 0) and (bad_epochs >= patience):
            logger.write(f"[EarlyStop] stop at epoch={epoch}, best_epoch={best_epoch}, best_val_loss={best_val:.6f}")
            break

    last_ckpt = os.path.join(run_dir, "last.pt")
    torch.save({"state_dict": model.state_dict(), "config": cfg.__dict__, "run_seed": run_seed}, last_ckpt)

    if best_state is not None:
        model.load_state_dict(best_state)

    best_ckpt = os.path.join(run_dir, "best.pt")
    torch.save(
        {"state_dict": model.state_dict(), "config": cfg.__dict__, "run_seed": run_seed,
         "best_val_loss": best_val, "best_epoch": best_epoch, "actual_epochs": actual_epochs},
        best_ckpt
    )

    test_metrics = evaluate(model, test_loader, cfg)
    logger.write("\n[TEST]")
    logger.write(f"  loss={test_metrics['loss']:.4f} acc={test_metrics['acc']:.4f} macro_f1={test_metrics['macro_f1']:.4f}")
    logger.write("  confusion:\n" + str(test_metrics["conf"]))

    class_names = list(cfg.class_names)
    conf = test_metrics["conf"]

    plot_confusion_matrix_pretty(
        conf=conf,
        class_names=class_names,
        title=f"Test Confusion Matrix (Counts) | seed={run_seed}",
        out_png=os.path.join(run_dir, "confusion_counts.png"),
        normalize="none",
        value_fmt="d",
    )
    plot_confusion_matrix_pretty(
        conf=conf,
        class_names=class_names,
        title=f"Test Confusion Matrix (Scores, row-normalized) | seed={run_seed}",
        out_png=os.path.join(run_dir, "confusion_scores.png"),
        normalize="true",
        value_fmt=".2f",
    )

    run_summary = {
        "run_seed": run_seed,
        "best_val_loss": best_val,
        "best_epoch": int(best_epoch),
        "actual_epochs": int(actual_epochs),
        "test_loss": float(test_metrics["loss"]),
        "test_acc": float(test_metrics["acc"]),
        "test_macro_f1": float(test_metrics["macro_f1"]),
        "run_dir": run_dir,
        "best_ckpt": best_ckpt,
        "last_ckpt": last_ckpt,
        "hist_csv": hist_path,
    }
    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(run_summary, f, ensure_ascii=False, indent=2)

    logger.write(f"\n[Saved] best.pt, last.pt, history.csv, confusion_*.png, summary.json in: {run_dir}")
    return {**run_summary, "conf": conf}


# -------------------------
# 6-run orchestrator
# -------------------------
def train_6_runs(cfg: TrainConfig):
    h5_dir = os.path.dirname(cfg.h5_path)

    if cfg.window_index < len(cfg.window_names):
        wname = cfg.window_names[cfg.window_index]
    else:
        wname = f"window_{cfg.window_index}"

    root = cfg.save_root or os.path.join(h5_dir, f"runs_6_paper_std_es_{wname}")
    os.makedirs(root, exist_ok=True)

    with open(os.path.join(root, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg.__dict__, f, ensure_ascii=False, indent=2)

    print("[Root]", root)
    print("[Device]", cfg.device)
    print("[Window]", cfg.window_index, wname)
    print("[Runs]", cfg.n_runs, "base_seed=", cfg.base_seed)
    print("[Split mode]", cfg.split_mode, "holdout_b_min=", cfg.holdout_b_min, "holdout_b_max=", cfg.holdout_b_max)
    print("[EarlyStop]", cfg.use_early_stopping, "patience=", cfg.early_stop_patience, "min_delta=", cfg.early_stop_min_delta)

    all_rows: List[Dict[str, Any]] = []
    confs = []

    for i in range(cfg.n_runs):
        run_seed = cfg.base_seed + i
        run_dir = os.path.join(root, f"seed_{run_seed}")
        print("\n" + "=" * 72)
        print(f"[Run {i+1}/{cfg.n_runs}] seed={run_seed} dir={run_dir}")
        print("=" * 72)
        row = train_one_run(cfg, run_seed=run_seed, run_dir=run_dir)
        all_rows.append(row)
        confs.append(row["conf"])

    test_loss = [r["test_loss"] for r in all_rows]
    test_acc = [r["test_acc"] for r in all_rows]
    test_f1 = [r["test_macro_f1"] for r in all_rows]
    best_val_losses = [r["best_val_loss"] for r in all_rows]
    metrics = {"loss": test_loss, "acc": test_acc, "macro_f1": test_f1}

    plot_mean_error_bars(
        metrics, error="std",
        out_png=os.path.join(root, "mean_std_test_metrics.png"),
        title="Test metrics"
    )
    plot_mean_error_bars(
        metrics, error="ci95",
        out_png=os.path.join(root, "mean_ci95_test_metrics.png"),
        title="Test metrics"
    )

    conf_mean_counts = np.mean(np.stack(confs, axis=0).astype(np.float64), axis=0)
    class_names = list(cfg.class_names)

    plot_confusion_matrix_pretty(
        conf=conf_mean_counts,
        class_names=class_names,
        title=f"Mean Confusion Matrix (Counts) | {cfg.n_runs} runs",
        out_png=os.path.join(root, "confusion_mean_counts.png"),
        normalize="none",
        value_fmt="d",
    )
    plot_confusion_matrix_pretty(
        conf=conf_mean_counts,
        class_names=class_names,
        title=f"Mean Confusion Matrix (Scores, row-normalized) | {cfg.n_runs} runs",
        out_png=os.path.join(root, "confusion_mean_scores.png"),
        normalize="true",
        value_fmt=".2f",
    )

    histories = [read_history_csv(r["hist_csv"]) for r in all_rows]
    R = len(histories)
    E = cfg.epochs

    if E > 0 and R > 0:
        train_loss_mat = np.full((R, E), np.nan, dtype=float)
        val_loss_mat   = np.full((R, E), np.nan, dtype=float)
        val_acc_mat    = np.full((R, E), np.nan, dtype=float)

        for i, h in enumerate(histories):
            ep = h.get("epoch", np.array([], dtype=int)).astype(int)
            if ep.size == 0:
                continue
            if int(np.min(ep)) != 1:
                raise RuntimeError(f"history epoch must start at 1. got min={ep.min()} for run {i}")

            idx = ep - 1
            idx = idx[idx < E]
            L = idx.size
            if L <= 0:
                continue

            train_loss_mat[i, idx] = h["train_loss"].astype(float)[:L]
            val_loss_mat[i, idx]   = h["val_loss"].astype(float)[:L]
            val_acc_mat[i, idx]    = h["val_acc"].astype(float)[:L]

        def nan_mean_std(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            mean = np.nanmean(mat, axis=0)
            std  = np.nanstd(mat, axis=0, ddof=1) if mat.shape[0] > 1 else np.zeros(mat.shape[1], dtype=float)
            std  = np.where(np.isnan(std), 0.0, std)
            return mean, std

        mn_acc = float(np.nanmin(val_acc_mat))
        mx_acc = float(np.nanmax(val_acc_mat))
        print(f"[Epochwise sanity] val_acc range over all runs/epochs: [{mn_acc:.6f}, {mx_acc:.6f}]")
        if (mn_acc < -1e-6) or (mx_acc > 1.0 + 1e-6):
            raise RuntimeError("val_acc values out of [0,1]. Check val_acc scale.")

        epochs_arr = np.arange(1, E + 1, dtype=int)

        train_loss_mean, train_loss_std = nan_mean_std(train_loss_mat)
        val_loss_mean,   val_loss_std   = nan_mean_std(val_loss_mat)
        val_acc_mean,    val_acc_std    = nan_mean_std(val_acc_mat)

        plot_curves_with_band(
            epochs=epochs_arr,
            series=[
                ("train_loss (mean±std)", train_loss_mean, train_loss_std),
                ("val_loss (mean±std)", val_loss_mean, val_loss_std),
            ],
            title=f"Loss vs Epoch (n_runs={cfg.n_runs})",
            ylabel="Loss",
            out_png=os.path.join(root, "loss_vs_epoch_std.png"),
            clip_y01=False,
        )

        plot_curves_with_band(
            epochs=epochs_arr,
            series=[
                ("val_acc (mean±std)", val_acc_mean, val_acc_std),
            ],
            title=f"Validation Accuracy vs Epoch (n_runs={cfg.n_runs})",
            ylabel="Accuracy",
            out_png=os.path.join(root, "val_acc_vs_epoch_std.png"),
            clip_y01=True,
        )

        print("[Saved] loss_vs_epoch_std.png")
        print("[Saved] val_acc_vs_epoch_std.png")

    out_csv = os.path.join(root, "runs_6_summary.csv")
    save_runs_summary_csv(all_rows, out_csv)
    print("[Saved] runs_6_summary.csv:", out_csv)

    save_best_overall(all_rows, out_root=root)

    def mean_std(x):
        x = np.asarray(x, dtype=float)
        return float(np.nanmean(x)), float(np.nanstd(x, ddof=1)) if x.size > 1 else 0.0

    summary = {
        "window_index": int(cfg.window_index),
        "window_name": wname,
        "n_runs": cfg.n_runs,
        "seeds": [int(r["run_seed"]) for r in all_rows],
        "best_val_loss_mean_std": list(mean_std(best_val_losses)),
        "test_loss_mean_std": list(mean_std(test_loss)),
        "test_acc_mean_std": list(mean_std(test_acc)),
        "test_macro_f1_mean_std": list(mean_std(test_f1)),
        "split_mode": cfg.split_mode,
        "holdout_b_min": cfg.holdout_b_min,
        "holdout_b_max": cfg.holdout_b_max,
        "early_stopping": {
            "enabled": bool(cfg.use_early_stopping),
            "patience": int(cfg.early_stop_patience),
            "min_delta": float(cfg.early_stop_min_delta),
        },
        "plots": {
            "mean_std_test_metrics": "mean_std_test_metrics.png",
            "mean_ci95_test_metrics": "mean_ci95_test_metrics.png",
            "confusion_mean_counts": "confusion_mean_counts.png",
            "confusion_mean_scores": "confusion_mean_scores.png",
            "loss_vs_epoch_std": "loss_vs_epoch_std.png",
            "val_acc_vs_epoch_std": "val_acc_vs_epoch_std.png",
        },
        "tables": {
            "runs_6_summary_csv": "runs_6_summary.csv"
        }
    }
    with open(os.path.join(root, "summary_all.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 72)
    print("[DONE] 6-run training finished.")
    print("Saved root:", root)
    print("=" * 72)


# -------------------------
# Train all windows
# -------------------------
def train_all_4_windows(cfg: TrainConfig):
    """
    分别训练连续机制数据中的 4 个窗口:
      0 -> pre0
      1 -> pre10
      2 -> pre15
      3 -> pre20
    """
    h5_dir = os.path.dirname(cfg.h5_path)
    all_summary_rows = []

    with h5py.File(cfg.h5_path, "r") as f:
        xr_shape = tuple(f["/X_resid"].shape)

    if len(xr_shape) == 4:
        if xr_shape[1] == 4:
            W = xr_shape[1]     # (S,W,L,N)
        else:
            W = xr_shape[2]     # (N,L,W,S)
    else:
        W = 1

    print(f"[Detected windows] W = {W}")

    for w in range(W):
        cfg_one = TrainConfig(**cfg.__dict__)
        cfg_one.window_index = w

        if w < len(cfg.window_names):
            wname = cfg.window_names[w]
        else:
            wname = f"window_{w}"

        print("\n" + "#" * 88)
        print(f"[Train window {w}] {wname}")
        print("#" * 88)

        train_6_runs(cfg_one)

        run_root = cfg_one.save_root or os.path.join(h5_dir, f"runs_6_paper_std_es_{wname}")
        summary_json = os.path.join(run_root, "summary_all.json")

        if os.path.exists(summary_json):
            with open(summary_json, "r", encoding="utf-8") as f:
                s = json.load(f)

            row = {
                "window_index": w,
                "window_name": wname,
                "test_loss_mean": s["test_loss_mean_std"][0],
                "test_loss_std": s["test_loss_mean_std"][1],
                "test_acc_mean": s["test_acc_mean_std"][0],
                "test_acc_std": s["test_acc_mean_std"][1],
                "test_macro_f1_mean": s["test_macro_f1_mean_std"][0],
                "test_macro_f1_std": s["test_macro_f1_mean_std"][1],
                "best_val_loss_mean": s["best_val_loss_mean_std"][0],
                "best_val_loss_std": s["best_val_loss_mean_std"][1],
                "run_root": run_root,
            }
            all_summary_rows.append(row)

    if all_summary_rows:
        out_csv = os.path.join(h5_dir, "summary_4_windows.csv")
        headers = [
            "window_index", "window_name",
            "test_loss_mean", "test_loss_std",
            "test_acc_mean", "test_acc_std",
            "test_macro_f1_mean", "test_macro_f1_std",
            "best_val_loss_mean", "best_val_loss_std",
            "run_root"
        ]
        with open(out_csv, "w", encoding="utf-8") as f:
            f.write(",".join(headers) + "\n")
            for r in all_summary_rows:
                vals = [
                    str(r["window_index"]),
                    str(r["window_name"]),
                    f'{float(r["test_loss_mean"]):.10f}',
                    f'{float(r["test_loss_std"]):.10f}',
                    f'{float(r["test_acc_mean"]):.10f}',
                    f'{float(r["test_acc_std"]):.10f}',
                    f'{float(r["test_macro_f1_mean"]):.10f}',
                    f'{float(r["test_macro_f1_std"]):.10f}',
                    f'{float(r["best_val_loss_mean"]):.10f}',
                    f'{float(r["best_val_loss_std"]):.10f}',
                    str(r["run_root"]).replace(",", " "),
                ]
                f.write(",".join(vals) + "\n")

        print("\n" + "=" * 88)
        print("[DONE] All windows finished.")
        print("[Saved] summary_4_windows.csv:", out_csv)
        print("=" * 88)


if __name__ == "__main__":
    cfg = TrainConfig(
        h5_path=r"dataset.h5",

        window_index=0,
        window_names=("pre0", "pre10", "pre15", "pre20"),

        use_resid=True,
        use_dresid=False,
        use_raw=False,
        add_global_mean=False,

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

        val_ratio=0.15,
        test_ratio=0.15,

        # For ordinary continuum in-distribution training, use "stratified".
        # For held-out strong higher-order evaluation, use "holdout_b".
        split_mode="stratified",
        holdout_b_min=5.5,
        holdout_b_max=None,
        save_split_indices=True,

        use_early_stopping=True,
        early_stop_patience=15,
        early_stop_min_delta=1e-4,

        use_class_weights=True,
        label_smoothing=0.0,

        device="cuda" if torch.cuda.is_available() else "cpu",
        num_workers=0,

        n_runs=6,
        base_seed=42,

        save_root=None,
        class_names=("NONE", "FIRST", "SECOND"),
    )

    train_all_4_windows(cfg)