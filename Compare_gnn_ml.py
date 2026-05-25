import os
import json
import math
import copy
import random
import time
import csv
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple

import h5py
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.preprocessing import label_binarize, StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# =========================================================
# Unified comparison script
# Compare on 2 windows: pre0 / pre10
#
# Methods:
#   1) GNN-LSTM
#   2) GNN-GRU
#   3) DecisionTree
#   4) RandomForest
#   5) SVM_RBF
#
# Current data setting:
#   - 3 classes
#   - 100 samples per class
#   - total 300 samples
#   - node number = 60
#   - sequence length = 500
#   - 2 windows only: pre0 / pre10
#
# Supported HDF5:
#   /A       : (N,N), (S,N,N), or (N,N,S)
#   /X_resid : (S,W,L,N) or (N,L,W,S)
#   /y       : (S,)
#
# New details:
#   - save epoch-wise training history
#   - save loss / accuracy / Macro-F1 / Macro-AUC curves
#   - save runtime for each method and each run
#   - save runtime comparison figures
#   - save mean loss curves over repeated runs
# =========================================================


# -----------------------------
# Global plotting style
# -----------------------------
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["axes.unicode_minus"] = False


# -----------------------------
# Utils
# -----------------------------
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def set_global_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def t_crit_95(df: int) -> float:
    table = {
        1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
        6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
        16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
        25: 2.060, 30: 2.042,
    }
    if df in table:
        return table[df]
    if df > 30:
        return 1.96
    ks = sorted(table.keys())
    lo = max([k for k in ks if k < df], default=5)
    hi = min([k for k in ks if k > df], default=30)
    if lo == hi:
        return table[lo]
    return table[lo] + (table[hi] - table[lo]) * (df - lo) / (hi - lo)


def mean_err(vals: List[float], mode: str = "std"):
    x = np.asarray(vals, dtype=float)
    m = float(np.mean(x))
    if len(x) <= 1:
        return m, 0.0
    s = float(np.std(x, ddof=1))
    if mode == "std":
        return m, s
    if mode == "ci95":
        return m, t_crit_95(len(x) - 1) * s / math.sqrt(len(x))
    raise ValueError(mode)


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


# -----------------------------
# Config
# -----------------------------
@dataclass
class CompareConfig:
    h5_path: str
    save_root: str

    window_indices: Tuple[int, int] = (0, 1)
    window_names: Tuple[str, str] = ("pre0", "pre10")

    class_names: Tuple[str, str, str] = ("NONE", "FIRST", "SECOND")

    val_ratio: float = 0.15
    test_ratio: float = 0.15
    n_runs: int = 6
    base_seed: int = 42

    per_sample_zscore: bool = True

    # GNN-RNN params
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    max_epochs: int = 300
    batch_size: int = 128
    lr: float = 2e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    patience: int = 15
    min_delta: float = 1e-4

    # 新增：详细日志设置
    log_interval: int = 1
    save_history_fig: bool = True

    add_self_loops: bool = True
    adj_norm: str = "sym"          # sym / row / none

    in_channels: int = 1           # X_resid only
    gnn_hidden: int = 64
    gnn_layers: int = 2
    gnn_dropout: float = 0.15

    rnn_hidden: int = 128
    rnn_layers: int = 1
    bidirectional: bool = False
    rnn_dropout: float = 0.0

    mlp_hidden: int = 128
    mlp_dropout: float = 0.20

    # traditional ML params
    pca_variance: float = 0.95


# -----------------------------
# H5 reader
# -----------------------------
class H5UnifiedReader:
    def __init__(self, h5_path: str, per_sample_zscore: bool = True):
        self.h5_path = h5_path
        self.per_sample_zscore = bool(per_sample_zscore)

        with h5py.File(self.h5_path, "r") as f:
            self.A_shape = tuple(f["/A"].shape)
            self.Xr_shape = tuple(f["/X_resid"].shape)
            self.y = np.asarray(f["/y"][:]).reshape(-1).astype(np.int64)

        # infer A shape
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

        self.num_windows = self._infer_num_windows()

    def _infer_num_windows(self):
        shp = self.Xr_shape
        if len(shp) == 4:
            if shp[0] == self.S and shp[-1] == self.N:
                return shp[1]
            if shp[0] == self.N and shp[-1] == self.S:
                return shp[2]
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
        elif self.A_layout == "SNN":
            A = np.asarray(f["/A"][idx], dtype=np.float32)
        else:
            raise ValueError(self.A_layout)
        return A

    def _read_Xr(self, f: h5py.File, idx: int, window_index: int) -> np.ndarray:
        shp = self.Xr_shape
        if len(shp) == 4:
            # (S,W,L,N)
            if shp[0] == self.S and shp[-1] == self.N:
                return np.asarray(f["/X_resid"][idx, window_index], dtype=np.float32)  # (L,N)

            # (N,L,W,S)
            if shp[0] == self.N and shp[-1] == self.S:
                return np.asarray(f["/X_resid"][:, :, window_index, idx], dtype=np.float32).T  # (L,N)

        raise ValueError(f"Unsupported /X_resid shape: {shp}")

    def load_window_for_gnn(self, window_index: int):
        As, Xs = [], []
        with h5py.File(self.h5_path, "r") as f:
            for i in range(self.S):
                A = self._read_A(f, i)
                xr = self._read_Xr(f, i, window_index)  # (L,N)

                if self.per_sample_zscore:
                    xr = self._zscore(xr)

                Xs.append(xr[..., None])   # (L,N,1)
                As.append(A)

        A_all = np.asarray(As, dtype=np.float32)   # (S,N,N)
        X_all = np.asarray(Xs, dtype=np.float32)   # (S,L,N,1)
        y_all = self.y.copy()

        return A_all, X_all, y_all

    def load_window_for_ml(self, window_index: int):
        feats = []
        with h5py.File(self.h5_path, "r") as f:
            for i in range(self.S):
                xr = self._read_Xr(f, i, window_index)  # (L,N)

                if self.per_sample_zscore:
                    xr = self._zscore(xr)

                dx = np.diff(xr, axis=0, prepend=xr[:1])
                feat = np.concatenate([xr.reshape(-1), dx.reshape(-1)], axis=0)
                feats.append(feat)

        X = np.asarray(feats, dtype=np.float32)
        y = self.y.copy()

        return X, y


# -----------------------------
# Torch dataset
# -----------------------------
class TorchGraphSeqDataset(Dataset):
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
# GNN model
# -----------------------------
def normalize_adjacency(A: torch.Tensor, add_self_loops: bool = True, mode: str = "sym"):
    B, N, _ = A.shape

    if add_self_loops:
        I = torch.eye(N, device=A.device, dtype=A.dtype).unsqueeze(0).expand(B, -1, -1)
        A = A + I

    if mode == "none":
        return A

    deg = A.sum(dim=-1)

    if mode == "row":
        deg = torch.clamp(deg, min=1e-8)
        return A / deg.unsqueeze(-1)

    if mode == "sym":
        deg = torch.clamp(deg, min=1e-8)
        deg_inv_sqrt = deg.pow(-0.5)
        return deg_inv_sqrt.unsqueeze(-1) * A * deg_inv_sqrt.unsqueeze(-2)

    raise ValueError(f"Unknown adj norm mode: {mode}")


class DenseGraphConvBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.0):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, A_norm):
        x = torch.bmm(A_norm, x)
        x = self.lin(x)
        x = F.relu(x)
        x = self.dropout(x)
        return x


class NodeAttentionPooling(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.score = nn.Linear(in_dim, 1)

    def forward(self, x):
        w = self.score(x)
        w = torch.softmax(w, dim=1)
        g = (w * x).sum(dim=1)
        return g


class GNNEncoder(nn.Module):
    def __init__(self, in_channels: int, gnn_hidden: int, gnn_layers: int, gnn_dropout: float):
        super().__init__()
        layers = []
        last_dim = in_channels

        for _ in range(gnn_layers):
            layers.append(DenseGraphConvBlock(last_dim, gnn_hidden, dropout=gnn_dropout))
            last_dim = gnn_hidden

        self.layers = nn.ModuleList(layers)
        self.pool = NodeAttentionPooling(gnn_hidden)

    def forward(self, x_t, A_norm):
        h = x_t
        for layer in self.layers:
            h = layer(h, A_norm)
        return self.pool(h)


class GNNRNNClassifier(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        gnn_hidden: int,
        gnn_layers: int,
        gnn_dropout: float,
        rnn_hidden: int,
        rnn_layers: int,
        bidirectional: bool,
        rnn_dropout: float,
        mlp_hidden: int,
        mlp_dropout: float,
        rnn_type: str = "lstm",
    ):
        super().__init__()

        self.encoder = GNNEncoder(in_channels, gnn_hidden, gnn_layers, gnn_dropout)
        self.rnn_type = rnn_type.lower()

        if self.rnn_type == "lstm":
            self.rnn = nn.LSTM(
                input_size=gnn_hidden,
                hidden_size=rnn_hidden,
                num_layers=rnn_layers,
                batch_first=True,
                bidirectional=bidirectional,
                dropout=rnn_dropout if rnn_layers > 1 else 0.0
            )
        elif self.rnn_type == "gru":
            self.rnn = nn.GRU(
                input_size=gnn_hidden,
                hidden_size=rnn_hidden,
                num_layers=rnn_layers,
                batch_first=True,
                bidirectional=bidirectional,
                dropout=rnn_dropout if rnn_layers > 1 else 0.0
            )
        else:
            raise ValueError(f"Unknown rnn_type: {rnn_type}")

        out_dim = rnn_hidden * (2 if bidirectional else 1)

        self.head = nn.Sequential(
            nn.Linear(out_dim, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(mlp_dropout),
            nn.Linear(mlp_hidden, num_classes)
        )

    def forward(self, A, X, add_self_loops=True, adj_norm="sym"):
        B, L, N, C = X.shape

        A_norm = normalize_adjacency(
            A,
            add_self_loops=add_self_loops,
            mode=adj_norm
        )

        embeds = []
        for t in range(L):
            x_t = X[:, t, :, :]
            g_t = self.encoder(x_t, A_norm)
            embeds.append(g_t)

        seq = torch.stack(embeds, dim=1)
        out, _ = self.rnn(seq)

        feat = out[:, -1, :]
        logits = self.head(feat)

        return logits


class EarlyStopping:
    def __init__(self, patience=15, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best = None
        self.counter = 0
        self.best_state = None

    def step(self, val_loss, model):
        if self.best is None or val_loss < self.best - self.min_delta:
            self.best = val_loss
            self.counter = 0
            self.best_state = copy.deepcopy(model.state_dict())
            return False

        self.counter += 1
        return self.counter >= self.patience


def run_one_epoch_gnn(model, loader, optimizer, device, cfg: CompareConfig, train: bool):
    criterion = nn.CrossEntropyLoss()

    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    ys_true, ys_pred, ys_prob = [], [], []

    for A, X, y in loader:
        A = A.to(device)
        X = X.to(device)
        y = y.to(device)

        with torch.set_grad_enabled(train):
            logits = model(
                A,
                X,
                add_self_loops=cfg.add_self_loops,
                adj_norm=cfg.adj_norm
            )
            loss = criterion(logits, y)

            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()

        total_loss += loss.item() * y.size(0)

        prob = torch.softmax(logits, dim=1).detach().cpu().numpy()
        pred = np.argmax(prob, axis=1)

        ys_true.append(y.detach().cpu().numpy())
        ys_pred.append(pred)
        ys_prob.append(prob)

    ys_true = np.concatenate(ys_true)
    ys_pred = np.concatenate(ys_pred)
    ys_prob = np.concatenate(ys_prob)

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(ys_true, ys_pred)
    macro_f1 = f1_score(ys_true, ys_pred, average="macro")

    y_bin = label_binarize(ys_true, classes=np.arange(len(cfg.class_names)))
    macro_auc = roc_auc_score(y_bin, ys_prob, multi_class="ovr", average="macro")

    return {
        "loss": float(avg_loss),
        "acc": float(acc),
        "macro_f1": float(macro_f1),
        "macro_auc": float(macro_auc),
        "y_true": ys_true,
        "y_pred": ys_pred,
        "y_prob": ys_prob,
    }


def train_eval_gnn(
    cfg: CompareConfig,
    A_all: np.ndarray,
    X_all: np.ndarray,
    y_all: np.ndarray,
    method_name: str,
    seed: int,
    save_dir: str,
):
    ensure_dir(save_dir)
    set_global_seed(seed)

    total_start_time = time.perf_counter()

    train_idx, val_idx, test_idx = stratified_split_indices(
        y_all,
        cfg.val_ratio,
        cfg.test_ratio,
        seed
    )

    train_ds = TorchGraphSeqDataset(A_all, X_all, y_all, train_idx)
    val_ds = TorchGraphSeqDataset(A_all, X_all, y_all, val_idx)
    test_ds = TorchGraphSeqDataset(A_all, X_all, y_all, test_idx)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, drop_last=False)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, drop_last=False)

    rnn_type = "lstm" if method_name == "GNN-LSTM" else "gru"

    model = GNNRNNClassifier(
        in_channels=cfg.in_channels,
        num_classes=len(cfg.class_names),
        gnn_hidden=cfg.gnn_hidden,
        gnn_layers=cfg.gnn_layers,
        gnn_dropout=cfg.gnn_dropout,
        rnn_hidden=cfg.rnn_hidden,
        rnn_layers=cfg.rnn_layers,
        bidirectional=cfg.bidirectional,
        rnn_dropout=cfg.rnn_dropout,
        mlp_hidden=cfg.mlp_hidden,
        mlp_dropout=cfg.mlp_dropout,
        rnn_type=rnn_type,
    ).to(cfg.device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay
    )

    stopper = EarlyStopping(cfg.patience, cfg.min_delta)

    history = []
    train_start_time = time.perf_counter()

    best_epoch = None
    best_val_loss = None

    for epoch in range(1, cfg.max_epochs + 1):
        epoch_start_time = time.perf_counter()

        tr = run_one_epoch_gnn(
            model,
            train_loader,
            optimizer,
            cfg.device,
            cfg,
            train=True
        )

        va = run_one_epoch_gnn(
            model,
            val_loader,
            optimizer,
            cfg.device,
            cfg,
            train=False
        )

        epoch_time = time.perf_counter() - epoch_start_time

        row = {
            "epoch": epoch,

            "train_loss": tr["loss"],
            "train_acc": tr["acc"],
            "train_macro_f1": tr["macro_f1"],
            "train_macro_auc": tr["macro_auc"],

            "val_loss": va["loss"],
            "val_acc": va["acc"],
            "val_macro_f1": va["macro_f1"],
            "val_macro_auc": va["macro_auc"],

            "epoch_time_sec": float(epoch_time),
        }

        history.append(row)

        improved = best_val_loss is None or va["loss"] < best_val_loss - cfg.min_delta
        if improved:
            best_val_loss = va["loss"]
            best_epoch = epoch

        if epoch % cfg.log_interval == 0:
            print(
                f"    Epoch {epoch:03d} | "
                f"train_loss={tr['loss']:.4f}, val_loss={va['loss']:.4f}, "
                f"train_acc={tr['acc']:.4f}, val_acc={va['acc']:.4f}, "
                f"train_f1={tr['macro_f1']:.4f}, val_f1={va['macro_f1']:.4f}, "
                f"time={epoch_time:.2f}s"
            )

        if stopper.step(va["loss"], model):
            print(
                f"    Early stopping at epoch {epoch}. "
                f"Best epoch = {best_epoch}, best val_loss = {best_val_loss:.6f}"
            )
            break

    train_time_sec = time.perf_counter() - train_start_time

    if stopper.best_state is not None:
        model.load_state_dict(stopper.best_state)

    test_start_time = time.perf_counter()

    te = run_one_epoch_gnn(
        model,
        test_loader,
        optimizer=None,
        device=cfg.device,
        cfg=cfg,
        train=False
    )

    test_time_sec = time.perf_counter() - test_start_time
    total_time_sec = time.perf_counter() - total_start_time

    conf = confusion_matrix(
        te["y_true"],
        te["y_pred"],
        labels=np.arange(len(cfg.class_names))
    )

    with open(os.path.join(save_dir, "history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    save_history_csv(
        history,
        os.path.join(save_dir, "history.csv")
    )

    if cfg.save_history_fig:
        plot_training_history(
            history,
            os.path.join(save_dir, "training_curves.png"),
            title=f"{method_name} | seed={seed}"
        )

    avg_epoch_time_sec = (
        float(np.mean([h["epoch_time_sec"] for h in history]))
        if len(history) > 0 else 0.0
    )

    with open(os.path.join(save_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({
            "seed": seed,
            "method": method_name,

            "test_acc": te["acc"],
            "test_macro_f1": te["macro_f1"],
            "test_macro_auc": te["macro_auc"],
            "confusion_matrix": conf.tolist(),

            "num_epochs_trained": len(history),
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,

            "train_time_sec": float(train_time_sec),
            "test_time_sec": float(test_time_sec),
            "total_time_sec": float(total_time_sec),
            "avg_epoch_time_sec": avg_epoch_time_sec,
        }, f, ensure_ascii=False, indent=2)

    torch.save(model.state_dict(), os.path.join(save_dir, "best_model.pt"))

    print(
        f"    Test: acc={te['acc']:.4f}, macro_F1={te['macro_f1']:.4f}, "
        f"macro_AUC={te['macro_auc']:.4f}, total_time={total_time_sec:.2f}s"
    )

    return {
        "seed": seed,

        "acc": te["acc"],
        "macro_f1": te["macro_f1"],
        "macro_auc": te["macro_auc"],
        "conf": conf,

        "num_epochs_trained": len(history),
        "best_epoch": best_epoch,
        "best_val_loss": float(best_val_loss) if best_val_loss is not None else None,

        "train_time_sec": float(train_time_sec),
        "test_time_sec": float(test_time_sec),
        "total_time_sec": float(total_time_sec),
        "avg_epoch_time_sec": avg_epoch_time_sec,
    }


# -----------------------------
# Traditional ML
# -----------------------------
def build_ml_models(seed: int, pca_variance: float):
    models = {
        "DecisionTree": Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=pca_variance, svd_solver="full")),
            ("clf", DecisionTreeClassifier(
                max_depth=12,
                min_samples_split=8,
                random_state=seed
            )),
        ]),

        "RandomForest": Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=pca_variance, svd_solver="full")),
            ("clf", RandomForestClassifier(
                n_estimators=300,
                max_depth=16,
                min_samples_split=4,
                class_weight="balanced",
                random_state=seed,
                n_jobs=-1,
            )),
        ]),

        "SVM_RBF": Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=pca_variance, svd_solver="full")),
            ("clf", SVC(
                C=3.0,
                kernel="rbf",
                gamma="scale",
                probability=True,
                class_weight="balanced",
                random_state=seed
            )),
        ]),
    }

    return models


def train_eval_ml(
    cfg: CompareConfig,
    X_all: np.ndarray,
    y_all: np.ndarray,
    method_name: str,
    seed: int,
    save_dir: str,
):
    ensure_dir(save_dir)
    set_global_seed(seed)

    total_start_time = time.perf_counter()

    train_idx, val_idx, test_idx = stratified_split_indices(
        y_all,
        cfg.val_ratio,
        cfg.test_ratio,
        seed
    )

    # 传统机器学习方法使用 train + val 训练，然后 test 测试
    tr_idx = np.concatenate([train_idx, val_idx])

    X_train, y_train = X_all[tr_idx], y_all[tr_idx]
    X_test, y_test = X_all[test_idx], y_all[test_idx]

    models = build_ml_models(seed=seed, pca_variance=cfg.pca_variance)
    model = models[method_name]

    train_start_time = time.perf_counter()
    model.fit(X_train, y_train)
    train_time_sec = time.perf_counter() - train_start_time

    test_start_time = time.perf_counter()
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)
    test_time_sec = time.perf_counter() - test_start_time

    total_time_sec = time.perf_counter() - total_start_time

    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")

    y_bin = label_binarize(y_test, classes=np.arange(len(cfg.class_names)))
    macro_auc = roc_auc_score(y_bin, y_prob, multi_class="ovr", average="macro")

    conf = confusion_matrix(
        y_test,
        y_pred,
        labels=np.arange(len(cfg.class_names))
    )

    with open(os.path.join(save_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({
            "seed": seed,
            "method": method_name,

            "test_acc": float(acc),
            "test_macro_f1": float(macro_f1),
            "test_macro_auc": float(macro_auc),
            "confusion_matrix": conf.tolist(),

            "train_time_sec": float(train_time_sec),
            "test_time_sec": float(test_time_sec),
            "total_time_sec": float(total_time_sec),
        }, f, ensure_ascii=False, indent=2)

    print(
        f"    Test: acc={acc:.4f}, macro_F1={macro_f1:.4f}, "
        f"macro_AUC={macro_auc:.4f}, total_time={total_time_sec:.2f}s"
    )

    return {
        "seed": seed,

        "acc": float(acc),
        "macro_f1": float(macro_f1),
        "macro_auc": float(macro_auc),
        "conf": conf,

        "num_epochs_trained": 0,
        "best_epoch": 0,
        "best_val_loss": None,

        "train_time_sec": float(train_time_sec),
        "test_time_sec": float(test_time_sec),
        "total_time_sec": float(total_time_sec),
        "avg_epoch_time_sec": 0.0,
    }


# -----------------------------
# plots / saving
# -----------------------------
def plot_confusion(cm: np.ndarray, class_names: List[str], out_png: str, title: str, normalize: bool = True):
    cm = cm.astype(np.float64)

    if normalize:
        rs = cm.sum(axis=1, keepdims=True)
        rs[rs == 0] = 1.0
        cm = cm / rs

    fig, ax = plt.subplots(figsize=(5.8, 5.0), dpi=160)

    im = ax.imshow(cm, cmap="Blues", aspect="equal")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))

    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)

    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)

    thresh = 0.5 * np.max(cm) if cm.size else 0.0

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{cm[i, j]:.2f}" if normalize else str(int(cm[i, j])),
                ha="center",
                va="center",
                color="white" if cm[i, j] >= thresh else "black"
            )

    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close()


def plot_metric_bars(summary_dict: Dict[str, Dict[str, List[float]]], out_png: str, title: str, err_mode: str = "std"):
    metrics = ["acc", "macro_f1", "macro_auc"]
    methods = list(summary_dict.keys())

    x = np.arange(len(methods))
    width = 0.16

    plt.figure(figsize=(11.0, 5.2), dpi=160)

    for j, metric in enumerate(metrics):
        means, errs = [], []

        for m in methods:
            mu, er = mean_err(summary_dict[m][metric], mode=err_mode)
            means.append(mu)
            errs.append(er)

        plt.bar(
            x + (j - 1) * width,
            means,
            width=width,
            label=metric
        )

        plt.errorbar(
            x + (j - 1) * width,
            means,
            yerr=errs,
            fmt="none",
            capsize=4
        )

    plt.xticks(x, methods, rotation=15)
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title(title + f" ({err_mode})")
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close()


def plot_overall_heatmap(overall_table: Dict[str, Dict[str, Dict[str, float]]], metric: str, out_png: str):
    windows = list(overall_table.keys())
    methods = list(next(iter(overall_table.values())).keys())

    mat = np.zeros((len(windows), len(methods)), dtype=np.float32)
    txt = [["" for _ in methods] for _ in windows]

    for i, w in enumerate(windows):
        for j, m in enumerate(methods):
            mu = overall_table[w][m][f"{metric}_mean"]
            sd = overall_table[w][m][f"{metric}_std"]

            mat[i, j] = mu
            txt[i][j] = f"{mu:.3f}\n±{sd:.3f}"

    fig, ax = plt.subplots(figsize=(10.0, 5.6), dpi=160)

    im = ax.imshow(mat, cmap="Blues", aspect="auto")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(np.arange(len(methods)))
    ax.set_yticks(np.arange(len(windows)))

    ax.set_xticklabels(methods, rotation=20)
    ax.set_yticklabels(windows)

    ax.set_title(f"{metric} across windows and methods")

    thresh = 0.5 * np.max(mat) if mat.size else 0.0

    for i in range(len(windows)):
        for j in range(len(methods)):
            ax.text(
                j,
                i,
                txt[i][j],
                ha="center",
                va="center",
                color="white" if mat[i, j] >= thresh else "black"
            )

    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close()


def save_history_csv(history: List[Dict], out_csv: str):
    if len(history) == 0:
        return

    keys = list(history[0].keys())

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()

        for row in history:
            writer.writerow(row)


def save_runs_csv(results: List[Dict], out_csv: str):
    with open(out_csv, "w", encoding="utf-8") as f:
        f.write(
            "seed,acc,macro_f1,macro_auc,"
            "num_epochs_trained,best_epoch,best_val_loss,"
            "train_time_sec,test_time_sec,total_time_sec,avg_epoch_time_sec\n"
        )

        for r in results:
            best_val_loss = r.get("best_val_loss", None)
            best_val_loss_str = "" if best_val_loss is None else f"{best_val_loss:.10f}"

            f.write(
                f"{r['seed']},"
                f"{r['acc']:.10f},"
                f"{r['macro_f1']:.10f},"
                f"{r['macro_auc']:.10f},"
                f"{r.get('num_epochs_trained', 0)},"
                f"{r.get('best_epoch', 0)},"
                f"{best_val_loss_str},"
                f"{r.get('train_time_sec', 0.0):.6f},"
                f"{r.get('test_time_sec', 0.0):.6f},"
                f"{r.get('total_time_sec', 0.0):.6f},"
                f"{r.get('avg_epoch_time_sec', 0.0):.6f}\n"
            )


def plot_training_history(history: List[Dict], out_png: str, title: str):
    if len(history) == 0:
        return

    epochs = [h["epoch"] for h in history]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.5), dpi=160)

    # Loss
    axes[0, 0].plot(epochs, [h["train_loss"] for h in history], label="Train loss")
    axes[0, 0].plot(epochs, [h["val_loss"] for h in history], label="Val loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].set_title("Loss curve")
    axes[0, 0].grid(alpha=0.25)
    axes[0, 0].legend()

    # Accuracy
    axes[0, 1].plot(epochs, [h["train_acc"] for h in history], label="Train acc")
    axes[0, 1].plot(epochs, [h["val_acc"] for h in history], label="Val acc")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Accuracy")
    axes[0, 1].set_ylim(0, 1.05)
    axes[0, 1].set_title("Accuracy curve")
    axes[0, 1].grid(alpha=0.25)
    axes[0, 1].legend()

    # Macro-F1
    axes[1, 0].plot(epochs, [h["train_macro_f1"] for h in history], label="Train macro-F1")
    axes[1, 0].plot(epochs, [h["val_macro_f1"] for h in history], label="Val macro-F1")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Macro-F1")
    axes[1, 0].set_ylim(0, 1.05)
    axes[1, 0].set_title("Macro-F1 curve")
    axes[1, 0].grid(alpha=0.25)
    axes[1, 0].legend()

    # Macro-AUC
    axes[1, 1].plot(epochs, [h["train_macro_auc"] for h in history], label="Train macro-AUC")
    axes[1, 1].plot(epochs, [h["val_macro_auc"] for h in history], label="Val macro-AUC")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Macro-AUC")
    axes[1, 1].set_ylim(0, 1.05)
    axes[1, 1].set_title("Macro-AUC curve")
    axes[1, 1].grid(alpha=0.25)
    axes[1, 1].legend()

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close()


def plot_mean_loss_curves(method_root: str, out_png: str, title: str):
    histories = []

    for name in os.listdir(method_root):
        if not name.startswith("seed_"):
            continue

        hp = os.path.join(method_root, name, "history.json")

        if os.path.exists(hp):
            with open(hp, "r", encoding="utf-8") as f:
                h = json.load(f)

            if len(h) > 0:
                histories.append(h)

    if len(histories) == 0:
        return

    max_len = max(len(h) for h in histories)

    train_loss = np.full((len(histories), max_len), np.nan, dtype=np.float64)
    val_loss = np.full((len(histories), max_len), np.nan, dtype=np.float64)

    for i, h in enumerate(histories):
        for j, row in enumerate(h):
            train_loss[i, j] = row["train_loss"]
            val_loss[i, j] = row["val_loss"]

    epochs = np.arange(1, max_len + 1)

    train_mean = np.nanmean(train_loss, axis=0)
    train_std = np.nanstd(train_loss, axis=0)

    val_mean = np.nanmean(val_loss, axis=0)
    val_std = np.nanstd(val_loss, axis=0)

    plt.figure(figsize=(8.5, 5.5), dpi=160)

    plt.plot(epochs, train_mean, label="Train loss mean")
    plt.fill_between(
        epochs,
        train_mean - train_std,
        train_mean + train_std,
        alpha=0.20
    )

    plt.plot(epochs, val_mean, label="Val loss mean")
    plt.fill_between(
        epochs,
        val_mean - val_std,
        val_mean + val_std,
        alpha=0.20
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close()


def plot_runtime_bars(runtime_table: Dict[str, Dict[str, List[float]]], out_png: str, title: str):
    methods = list(runtime_table.keys())
    x = np.arange(len(methods))

    total_means, total_stds = [], []
    train_means, train_stds = [], []
    test_means, test_stds = [], []

    for m in methods:
        total_mu, total_sd = mean_err(runtime_table[m]["total_time_sec"], "std")
        train_mu, train_sd = mean_err(runtime_table[m]["train_time_sec"], "std")
        test_mu, test_sd = mean_err(runtime_table[m]["test_time_sec"], "std")

        total_means.append(total_mu)
        total_stds.append(total_sd)

        train_means.append(train_mu)
        train_stds.append(train_sd)

        test_means.append(test_mu)
        test_stds.append(test_sd)

    width = 0.24

    plt.figure(figsize=(11.0, 5.5), dpi=160)

    plt.bar(
        x - width,
        train_means,
        width=width,
        yerr=train_stds,
        capsize=4,
        label="Train/Fit time"
    )

    plt.bar(
        x,
        test_means,
        width=width,
        yerr=test_stds,
        capsize=4,
        label="Test/Eval time"
    )

    plt.bar(
        x + width,
        total_means,
        width=width,
        yerr=total_stds,
        capsize=4,
        label="Total time"
    )

    plt.xticks(x, methods, rotation=15)
    plt.ylabel("Time / s")
    plt.title(title)
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close()


# -----------------------------
# main compare
# -----------------------------
def run_compare(cfg: CompareConfig):
    ensure_dir(cfg.save_root)

    with open(os.path.join(cfg.save_root, "config.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, ensure_ascii=False, indent=2)

    reader = H5UnifiedReader(
        cfg.h5_path,
        per_sample_zscore=cfg.per_sample_zscore
    )

    print(f"[INFO] device = {cfg.device}")
    print(f"[INFO] num_windows in file = {reader.num_windows}")
    print(f"[INFO] total samples = {reader.S}")
    print(f"[INFO] node number = {reader.N}")

    if len(cfg.window_indices) != len(cfg.window_names):
        raise ValueError("window_indices and window_names length mismatch.")

    if max(cfg.window_indices) >= reader.num_windows:
        raise ValueError(
            f"Configured window index exceeds data window count. "
            f"Configured max index = {max(cfg.window_indices)}, "
            f"but file only has {reader.num_windows} windows."
        )

    all_methods = [
        "GNN-LSTM",
        "GNN-GRU",
        "DecisionTree",
        "RandomForest",
        "SVM_RBF"
    ]

    overall_summary = {}

    for w_idx, w_name in zip(cfg.window_indices, cfg.window_names):
        print("\n" + "=" * 80)
        print(f"[Window] {w_idx} {w_name}")
        print("=" * 80)

        window_root = os.path.join(cfg.save_root, w_name)
        ensure_dir(window_root)

        # load once per window
        A_all, X_gnn, y_all = reader.load_window_for_gnn(w_idx)
        X_ml, _ = reader.load_window_for_ml(w_idx)

        print("A_all:", A_all.shape)
        print("X_gnn:", X_gnn.shape)
        print("X_ml :", X_ml.shape)
        print("y_all:", y_all.shape)
        print("Class counts:", {int(c): int(np.sum(y_all == c)) for c in np.unique(y_all)})

        results_this_window = {m: [] for m in all_methods}
        overall_summary[w_name] = {}

        for run_i in range(cfg.n_runs):
            seed = cfg.base_seed + run_i

            print(f"\n[Run {run_i + 1}/{cfg.n_runs}] seed={seed}")

            # deep models
            for method in ["GNN-LSTM", "GNN-GRU"]:
                save_dir = os.path.join(window_root, method, f"seed_{seed}")
                print(f"  -> {method}")

                res = train_eval_gnn(
                    cfg=cfg,
                    A_all=A_all,
                    X_all=X_gnn,
                    y_all=y_all,
                    method_name=method,
                    seed=seed,
                    save_dir=save_dir,
                )

                results_this_window[method].append(res)

            # traditional ML
            for method in ["DecisionTree", "RandomForest", "SVM_RBF"]:
                save_dir = os.path.join(window_root, method, f"seed_{seed}")
                print(f"  -> {method}")

                res = train_eval_ml(
                    cfg=cfg,
                    X_all=X_ml,
                    y_all=y_all,
                    method_name=method,
                    seed=seed,
                    save_dir=save_dir,
                )

                results_this_window[method].append(res)

        # summarize current window
        summary_dict = {}

        for method in all_methods:
            method_root = os.path.join(window_root, method)
            ensure_dir(method_root)

            save_runs_csv(
                results_this_window[method],
                os.path.join(method_root, "runs_summary.csv")
            )

            mean_conf = np.mean(
                np.stack([r["conf"] for r in results_this_window[method]], axis=0),
                axis=0
            )

            plot_confusion(
                mean_conf,
                list(cfg.class_names),
                os.path.join(method_root, "confusion_mean.png"),
                title=f"{method} | {w_name} | mean confusion",
                normalize=True
            )

            acc_mean, acc_std = mean_err(
                [r["acc"] for r in results_this_window[method]],
                "std"
            )

            f1_mean, f1_std = mean_err(
                [r["macro_f1"] for r in results_this_window[method]],
                "std"
            )

            auc_mean, auc_std = mean_err(
                [r["macro_auc"] for r in results_this_window[method]],
                "std"
            )

            train_time_mean, train_time_std = mean_err(
                [r["train_time_sec"] for r in results_this_window[method]],
                "std"
            )

            test_time_mean, test_time_std = mean_err(
                [r["test_time_sec"] for r in results_this_window[method]],
                "std"
            )

            total_time_mean, total_time_std = mean_err(
                [r["total_time_sec"] for r in results_this_window[method]],
                "std"
            )

            if method in ["GNN-LSTM", "GNN-GRU"]:
                epochs_mean, epochs_std = mean_err(
                    [r["num_epochs_trained"] for r in results_this_window[method]],
                    "std"
                )

                avg_epoch_time_mean, avg_epoch_time_std = mean_err(
                    [r["avg_epoch_time_sec"] for r in results_this_window[method]],
                    "std"
                )
            else:
                epochs_mean, epochs_std = 0.0, 0.0
                avg_epoch_time_mean, avg_epoch_time_std = 0.0, 0.0

            overall_summary[w_name][method] = {
                "acc_mean": acc_mean,
                "acc_std": acc_std,

                "macro_f1_mean": f1_mean,
                "macro_f1_std": f1_std,

                "macro_auc_mean": auc_mean,
                "macro_auc_std": auc_std,

                "train_time_mean_sec": train_time_mean,
                "train_time_std_sec": train_time_std,

                "test_time_mean_sec": test_time_mean,
                "test_time_std_sec": test_time_std,

                "total_time_mean_sec": total_time_mean,
                "total_time_std_sec": total_time_std,

                "epochs_mean": epochs_mean,
                "epochs_std": epochs_std,

                "avg_epoch_time_mean_sec": avg_epoch_time_mean,
                "avg_epoch_time_std_sec": avg_epoch_time_std,
            }

            summary_dict[method] = {
                "acc": [r["acc"] for r in results_this_window[method]],
                "macro_f1": [r["macro_f1"] for r in results_this_window[method]],
                "macro_auc": [r["macro_auc"] for r in results_this_window[method]],
            }

        # save per-window table
        with open(os.path.join(window_root, "window_summary.csv"), "w", encoding="utf-8") as f:
            f.write(
                "method,"
                "acc_mean,acc_std,"
                "macro_f1_mean,macro_f1_std,"
                "macro_auc_mean,macro_auc_std,"
                "train_time_mean_sec,train_time_std_sec,"
                "test_time_mean_sec,test_time_std_sec,"
                "total_time_mean_sec,total_time_std_sec,"
                "epochs_mean,epochs_std,"
                "avg_epoch_time_mean_sec,avg_epoch_time_std_sec\n"
            )

            for method in all_methods:
                s = overall_summary[w_name][method]

                f.write(
                    f"{method},"
                    f"{s['acc_mean']:.10f},{s['acc_std']:.10f},"
                    f"{s['macro_f1_mean']:.10f},{s['macro_f1_std']:.10f},"
                    f"{s['macro_auc_mean']:.10f},{s['macro_auc_std']:.10f},"
                    f"{s['train_time_mean_sec']:.6f},{s['train_time_std_sec']:.6f},"
                    f"{s['test_time_mean_sec']:.6f},{s['test_time_std_sec']:.6f},"
                    f"{s['total_time_mean_sec']:.6f},{s['total_time_std_sec']:.6f},"
                    f"{s['epochs_mean']:.6f},{s['epochs_std']:.6f},"
                    f"{s['avg_epoch_time_mean_sec']:.6f},{s['avg_epoch_time_std_sec']:.6f}\n"
                )

        plot_metric_bars(
            summary_dict,
            os.path.join(window_root, "window_compare_std.png"),
            title=f"All-method comparison on {w_name}",
            err_mode="std"
        )

        plot_metric_bars(
            summary_dict,
            os.path.join(window_root, "window_compare_ci95.png"),
            title=f"All-method comparison on {w_name}",
            err_mode="ci95"
        )

        # Runtime summary figure
        runtime_table = {}

        for method in all_methods:
            runtime_table[method] = {
                "train_time_sec": [r["train_time_sec"] for r in results_this_window[method]],
                "test_time_sec": [r["test_time_sec"] for r in results_this_window[method]],
                "total_time_sec": [r["total_time_sec"] for r in results_this_window[method]],
            }

        plot_runtime_bars(
            runtime_table,
            os.path.join(window_root, "runtime_compare.png"),
            title=f"Runtime comparison on {w_name}"
        )

        # Mean loss curves for deep models
        for method in ["GNN-LSTM", "GNN-GRU"]:
            method_root = os.path.join(window_root, method)

            plot_mean_loss_curves(
                method_root,
                os.path.join(method_root, "history_loss_mean.png"),
                title=f"{method} | {w_name} | mean loss curves"
            )

    # save overall summary
    with open(os.path.join(cfg.save_root, "overall_summary.json"), "w", encoding="utf-8") as f:
        json.dump(overall_summary, f, ensure_ascii=False, indent=2)

    with open(os.path.join(cfg.save_root, "overall_summary.csv"), "w", encoding="utf-8") as f:
        f.write(
            "window,method,"
            "acc_mean,acc_std,"
            "macro_f1_mean,macro_f1_std,"
            "macro_auc_mean,macro_auc_std,"
            "train_time_mean_sec,train_time_std_sec,"
            "test_time_mean_sec,test_time_std_sec,"
            "total_time_mean_sec,total_time_std_sec,"
            "epochs_mean,epochs_std,"
            "avg_epoch_time_mean_sec,avg_epoch_time_std_sec\n"
        )

        for w_name, d in overall_summary.items():
            for method, s in d.items():
                f.write(
                    f"{w_name},{method},"
                    f"{s['acc_mean']:.10f},{s['acc_std']:.10f},"
                    f"{s['macro_f1_mean']:.10f},{s['macro_f1_std']:.10f},"
                    f"{s['macro_auc_mean']:.10f},{s['macro_auc_std']:.10f},"
                    f"{s['train_time_mean_sec']:.6f},{s['train_time_std_sec']:.6f},"
                    f"{s['test_time_mean_sec']:.6f},{s['test_time_std_sec']:.6f},"
                    f"{s['total_time_mean_sec']:.6f},{s['total_time_std_sec']:.6f},"
                    f"{s['epochs_mean']:.6f},{s['epochs_std']:.6f},"
                    f"{s['avg_epoch_time_mean_sec']:.6f},{s['avg_epoch_time_std_sec']:.6f}\n"
                )

    # overall heatmaps
    for metric in ["acc", "macro_f1", "macro_auc"]:
        plot_overall_heatmap(
            overall_summary,
            metric=metric,
            out_png=os.path.join(cfg.save_root, f"overall_{metric}_heatmap.png")
        )

    print("\n[DONE] unified comparison finished.")
    print("Saved root:", cfg.save_root)


if __name__ == "__main__":
    cfg = CompareConfig(
        h5_path=r"E:\code\matlab\2026.4.18\compare\dataset.h5",

        save_root=r"E:\code\matlab\2026.4.18\compare\all_compare_2windows_detail",

        window_indices=(0, 1),
        window_names=("pre0", "pre10"),

        n_runs=6,
        base_seed=42,

        max_epochs=300,
        batch_size=128,
        lr=2e-3,
        weight_decay=1e-4,
        grad_clip=1.0,
        patience=15,
        min_delta=1e-4,

        log_interval=1,
        save_history_fig=True,

        in_channels=1,
        gnn_hidden=64,
        gnn_layers=2,
        gnn_dropout=0.15,

        rnn_hidden=128,
        rnn_layers=1,
        bidirectional=False,
        rnn_dropout=0.0,

        mlp_hidden=128,
        mlp_dropout=0.20,

        pca_variance=0.95,
    )

    run_compare(cfg)
