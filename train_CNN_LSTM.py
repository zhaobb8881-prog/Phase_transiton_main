# -*- coding: utf-8 -*-
import os
import argparse
import json
import shutil
import numpy as np
import h5py
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve, auc,
    f1_score, accuracy_score
)

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Dropout, LSTM, Dense
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, CSVLogger


# =========================================================
# Global plotting style (Times New Roman)
# =========================================================
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["axes.unicode_minus"] = False


# -------------------------
# Path / FS Utils
# -------------------------
def ensure_dir(p: str):
    """Create directory if missing. If a file exists with same name, remove it."""
    if not p:
        return
    if os.path.isfile(p):
        os.remove(p)
    os.makedirs(p, exist_ok=True)


def ensure_clean_path(path: str):
    """Remove file or directory if exists (to avoid conflicts)."""
    if os.path.isdir(path):
        shutil.rmtree(path)
    elif os.path.isfile(path):
        os.remove(path)


def safe_save_model(model, save_path: str):
    """
    Save model robustly across TF/Keras save formats.

    - If save_path ends with .keras: native Keras format -> do NOT pass include_optimizer
    - If ends with .h5/.hdf5: H5 format -> pass include_optimizer=False
    - If no extension: default to .keras
    """
    root, ext = os.path.splitext(save_path)
    if ext == "":
        save_path = save_path + ".keras"
        ext = ".keras"

    ext = ext.lower()
    ensure_clean_path(save_path)

    if ext == ".keras":
        model.save(save_path)
    elif ext in [".h5", ".hdf5"]:
        model.save(save_path, include_optimizer=False)
    else:
        model.save(save_path)

    return save_path


# -------------------------
# H5 Utils
# -------------------------
def list_h5_root_keys(h5_path):
    with h5py.File(h5_path, "r") as f:
        return list(f.keys())


def read_h5_dataset(h5_path, key):
    with h5py.File(h5_path, "r") as f:
        if key not in f:
            raise KeyError(f"Key '{key}' not found. Available keys: {list(f.keys())}")
        data = f[key][...]
    return data


def fix_X_shape_to_NTF(X, y_len):
    """
    Convert X to (N,T,F) where N == len(y).
    Supports permutations:
      (N,T,F) ok
      (F,T,N) -> (N,T,F)
      (T,F,N) -> (N,T,F)
      (F,N,T) -> (N,T,F)
    """
    X = np.asarray(X)
    if X.ndim != 3:
        raise ValueError(f"Expected X to be 3D, got shape {X.shape}")

    axes = [0, 1, 2]
    n_ax_candidates = [ax for ax in axes if X.shape[ax] == y_len]
    if len(n_ax_candidates) != 1:
        raise ValueError(
            f"Cannot uniquely determine sample axis. X shape={X.shape}, len(y)={y_len}. "
            f"Candidates={n_ax_candidates}"
        )
    n_ax = n_ax_candidates[0]
    rem = [ax for ax in axes if ax != n_ax]

    # time axis = larger, feature axis = smaller
    if X.shape[rem[0]] >= X.shape[rem[1]]:
        t_ax, f_ax = rem[0], rem[1]
    else:
        t_ax, f_ax = rem[1], rem[0]

    X_ntf = np.transpose(X, (n_ax, t_ax, f_ax))
    return X_ntf


# -------------------------
# Label / balancing
# -------------------------
def remap_labels_to_0K(y):
    """Ensure labels are contiguous integers [0..K-1]."""
    y = np.asarray(y).reshape(-1)
    classes = np.unique(y)
    classes_sorted = np.sort(classes)
    remap = {int(c): i for i, c in enumerate(classes_sorted)}
    y_new = np.array([remap[int(v)] for v in y], dtype=np.int64)
    return y_new, remap, len(classes_sorted)


def compute_class_weight(y, n_classes):
    """Balanced class weights: total/(n_classes * count_c)."""
    y = np.asarray(y)
    counts = np.bincount(y, minlength=n_classes)
    total = counts.sum()
    weights = {}
    for c in range(n_classes):
        weights[c] = float(total / (n_classes * counts[c])) if counts[c] > 0 else 0.0
    return weights, counts


# -------------------------
# Preprocess
# -------------------------
def standardize_per_sample(X, saturation=100.0):
    """
    Per-sample-feature standardization over time:
      - subtract mean over time
      - divide by std over time
      - NaNs -> 0
      - clip
    X: (N,T,F)
    """
    X = X.astype(np.float32)
    mu = np.mean(X, axis=1, keepdims=True)          # (N,1,F)
    sd = np.std(X, axis=1, keepdims=True)           # (N,1,F)
    sd = np.where(sd < 1e-8, 1.0, sd)
    X = (X - mu) / sd
    X = np.nan_to_num(X, nan=0.0, posinf=saturation, neginf=-saturation)
    X = np.clip(X, -saturation, saturation)
    return X


# -------------------------
# Model
# -------------------------
def build_cnn_lstm(seq_len, n_feat,
                   cnn_layers=2, lstm_layers=1,
                   filters=20, kernel=8, pool=2,
                   dropout=0.1, mem=20, mem2=5,
                   n_classes=3):
    model = Sequential()

    if cnn_layers == 1:
        model.add(Conv1D(filters=filters, kernel_size=kernel,
                         activation='relu', padding='same',
                         input_shape=(seq_len, n_feat)))
    elif cnn_layers == 2:
        model.add(Conv1D(filters=filters, kernel_size=kernel,
                         activation='relu', padding='same',
                         input_shape=(seq_len, n_feat)))
        model.add(Conv1D(filters=2 * filters, kernel_size=kernel,
                         activation='relu', padding='same'))
    elif cnn_layers == 3:
        model.add(Conv1D(filters=filters, kernel_size=kernel,
                         activation='relu', padding='same',
                         input_shape=(seq_len, n_feat)))
        model.add(Conv1D(filters=2 * filters, kernel_size=kernel,
                         activation='relu', padding='same'))
        model.add(Conv1D(filters=2 * filters, kernel_size=kernel,
                         activation='relu', padding='same'))
    else:
        raise ValueError("cnn_layers must be 1,2,3")

    model.add(Dropout(dropout))
    model.add(MaxPooling1D(pool_size=pool))

    if lstm_layers == 1:
        model.add(LSTM(mem))
    elif lstm_layers == 2:
        model.add(LSTM(mem, return_sequences=True))
        model.add(LSTM(mem2))
    else:
        raise ValueError("lstm_layers must be 1 or 2")

    model.add(Dropout(dropout))
    model.add(Dense(n_classes, activation='softmax'))
    return model


# =========================================================
# Metrics helpers
# =========================================================
def macro_auc_ovr(y_true, y_prob, n_classes):
    """Macro AUC (OvR). Skips classes absent in y_true."""
    y_true = np.asarray(y_true).reshape(-1)
    y_prob = np.asarray(y_prob)
    aucs = []
    for c in range(n_classes):
        y_bin = (y_true == c).astype(int)
        # if only one label present, roc_curve is undefined
        if np.unique(y_bin).size < 2:
            continue
        fpr, tpr, _ = roc_curve(y_bin, y_prob[:, c])
        aucs.append(auc(fpr, tpr))
    if len(aucs) == 0:
        return float("nan"), []
    return float(np.mean(aucs)), aucs


# =========================================================
# Paper-ready plots
# =========================================================
def plot_history_single(history, out_dir):
    ensure_dir(out_dir)

    # loss
    plt.figure()
    plt.plot(history.history.get("loss", []), label="train_loss")
    if "val_loss" in history.history:
        plt.plot(history.history["val_loss"], label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "history_loss.png"), dpi=220)
    plt.close()

    # acc
    plt.figure()
    plt.plot(history.history.get("accuracy", []), label="train_acc")
    if "val_accuracy" in history.history:
        plt.plot(history.history["val_accuracy"], label="val_acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "history_acc.png"), dpi=220)
    plt.close()


def plot_history_agg(hist_list, out_dir, max_epochs):
    """
    Aggregate 6 runs: mean ± std curves for loss/acc (train/val).
    We pad with NaN to max_epochs then compute nanmean/nanstd.
    """
    ensure_dir(out_dir)

    keys = ["loss", "val_loss", "accuracy", "val_accuracy"]
    H = {k: np.full((len(hist_list), max_epochs), np.nan, dtype=np.float32) for k in keys}

    for i, hist in enumerate(hist_list):
        for k in keys:
            arr = np.asarray(hist.get(k, []), dtype=np.float32)
            L = min(len(arr), max_epochs)
            if L > 0:
                H[k][i, :L] = arr[:L]

    x = np.arange(1, max_epochs + 1)

    def _plot_mean_std(mat, title, ylabel, fname):
        mu = np.nanmean(mat, axis=0)
        sd = np.nanstd(mat, axis=0)
        plt.figure()
        plt.plot(x, mu, label="mean")
        plt.fill_between(x, mu - sd, mu + sd, alpha=0.2, label="± std")
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, fname), dpi=220)
        plt.close()

    _plot_mean_std(H["loss"],      "Train Loss (mean ± std over runs)",      "Loss",     "agg_train_loss_mean_std.png")
    _plot_mean_std(H["val_loss"],  "Val Loss (mean ± std over runs)",        "Loss",     "agg_val_loss_mean_std.png")
    _plot_mean_std(H["accuracy"],  "Train Accuracy (mean ± std over runs)",  "Accuracy", "agg_train_acc_mean_std.png")
    _plot_mean_std(H["val_accuracy"], "Val Accuracy (mean ± std over runs)", "Accuracy", "agg_val_acc_mean_std.png")


def plot_confmat_normalized(y_true, y_pred, out_dir, class_names, title="Confusion Matrix (row-normalized)"):
    """
    Row-normalized confusion matrix: each row sums to 1, decimals shown.
    """
    ensure_dir(out_dir)
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(class_names))).astype(np.float64)
    row_sum = cm.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    cmn = cm / row_sum

    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(cmn, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True label",
        xlabel="Predicted label",
        title=title
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")

    # annotate decimals
    for i in range(cmn.shape[0]):
        for j in range(cmn.shape[1]):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", color="black")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "confusion_matrix_norm.png"), dpi=220)
    plt.close(fig)
    return cmn


def plot_roc_ovr_per_run(y_true, y_prob, out_dir, class_names):
    """
    Save OvR ROC for each class within one run, also return AUC list.
    """
    ensure_dir(out_dir)
    y_true = np.asarray(y_true).reshape(-1)
    y_prob = np.asarray(y_prob)
    n_classes = len(class_names)

    plt.figure(figsize=(7, 6))
    aucs = []
    for c in range(n_classes):
        y_bin = (y_true == c).astype(int)
        if np.unique(y_bin).size < 2:
            continue
        fpr, tpr, _ = roc_curve(y_bin, y_prob[:, c])
        roc_auc = auc(fpr, tpr)
        aucs.append(roc_auc)
        plt.plot(fpr, tpr, label=f"{class_names[c]} (AUC={roc_auc:.3f})")

    diag = np.linspace(0, 1, 200)
    plt.plot(diag, diag, "--", linewidth=1)

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC (One-vs-Rest)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "roc_ovr.png"), dpi=220)
    plt.close()

    macro_auc, _ = macro_auc_ovr(y_true, y_prob, n_classes)
    return float(macro_auc), [float(a) for a in aucs]


def plot_boxplots(metrics_dict, out_dir):
    """
    metrics_dict: {"Accuracy":[...], "MacroF1":[...], "MacroAUC":[...]}
    """
    ensure_dir(out_dir)
    labels = list(metrics_dict.keys())
    data = [metrics_dict[k] for k in labels]

    plt.figure(figsize=(7, 5))
    plt.boxplot(data, labels=labels, showmeans=True)
    plt.ylabel("Score")
    plt.title("Test Metrics across 6 runs (boxplot)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "boxplot_test_metrics.png"), dpi=220)
    plt.close()


def save_summary_csv_json(rows, out_dir):
    """
    rows: list of dict
    """
    ensure_dir(out_dir)
    # CSV
    keys = list(rows[0].keys()) if rows else []
    csv_path = os.path.join(out_dir, "runs_summary.csv")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in keys) + "\n")
    # JSON
    json_path = os.path.join(out_dir, "runs_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    return csv_path, json_path


# -------------------------
# Main
# -------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5", type=str, required=True, help="Path to dataset.h5")
    parser.add_argument("--out", type=str, default="trained_models_ws", help="Output directory")

    parser.add_argument("--key_x", type=str, default="X", help="H5 key for X (features)")
    parser.add_argument("--key_y", type=str, default="y", help="H5 key for y (labels)")

    parser.add_argument("--seeds", type=str, default="1,2,3,4,5,6", help="Comma-separated run seeds")

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--cnn_layers", type=int, default=2)
    parser.add_argument("--lstm_layers", type=int, default=1)
    parser.add_argument("--filters", type=int, default=20)
    parser.add_argument("--kernel", type=int, default=8)
    parser.add_argument("--pool", type=int, default=2)
    parser.add_argument("--mem", type=int, default=20)
    parser.add_argument("--mem2", type=int, default=5)

    parser.add_argument("--saturation", type=float, default=100.0)
    parser.add_argument("--val_frac", type=float, default=0.15)
    parser.add_argument("--test_frac", type=float, default=0.15)

    parser.add_argument("--early_stop", type=int, default=1)
    parser.add_argument("--patience", type=int, default=50)

    parser.add_argument("--balance", type=str, default="none", choices=["none", "class_weight"])

    args = parser.parse_args()

    print("TensorFlow:", tf.__version__)
    print(f"Loading data from: {args.h5}")
    print("H5 root keys:", list_h5_root_keys(args.h5))

    X_raw = read_h5_dataset(args.h5, args.key_x)
    y_raw = read_h5_dataset(args.h5, args.key_y)
    y_raw = np.asarray(y_raw).reshape(-1)

    print(f"Loaded X={np.shape(X_raw)}, y={np.shape(y_raw)}")

    # Fix X -> (N,T,F)
    X = fix_X_shape_to_NTF(X_raw, y_len=len(y_raw))
    print("Fixed X shape to (N,T,F):", X.shape)

    # Remap labels
    y, remap, n_classes = remap_labels_to_0K(y_raw)
    print(f"Label mapping (old->new): {remap} | n_classes={n_classes}")

    # IMPORTANT: Set class names for paper
    # assume your true meaning is: 0=none, 1=first-order, 2=second-order
    # (if your remap changes order, this still corresponds to new labels 0..K-1)
    class_names = ["none", "first-order", "second-order"]
    if n_classes != 3:
        # fallback if different
        class_names = [f"class_{i}" for i in range(n_classes)]

    # Standardize
    X = standardize_per_sample(X, saturation=args.saturation)
    N, T, F = X.shape
    print(f"N={N}, seq_len={T}, n_feat={F}")

    # Split indices (stratified)
    idx_all = np.arange(N)
    idx_trainval, idx_test = train_test_split(
        idx_all, test_size=args.test_frac, random_state=123, stratify=y
    )
    y_trainval = y[idx_trainval]
    val_rel = args.val_frac / (1.0 - args.test_frac)

    idx_train, idx_val = train_test_split(
        idx_trainval, test_size=val_rel, random_state=456, stratify=y_trainval
    )

    X_train, y_train = X[idx_train], y[idx_train]
    X_val,   y_val   = X[idx_val],   y[idx_val]
    X_test,  y_test  = X[idx_test],  y[idx_test]

    print("Split sizes:", X_train.shape, X_val.shape, X_test.shape)
    print("Train label counts:", np.bincount(y_train, minlength=n_classes))

    # Class weights
    class_weight = None
    if args.balance == "class_weight":
        class_weight, counts = compute_class_weight(y_train, n_classes)
        print("Using class_weight:", class_weight, "counts:", counts)

    # Output dir
    ensure_dir(args.out)

    meta = {
        "h5": args.h5,
        "keys": {"X": args.key_x, "y": args.key_y},
        "X_shape_raw": list(np.shape(X_raw)),
        "X_shape_fixed": list(X.shape),
        "label_remap_old_to_new": remap,
        "n_classes": int(n_classes),
        "class_names": class_names,
        "split_counts": {"train": int(len(idx_train)), "val": int(len(idx_val)), "test": int(len(idx_test))}
    }
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    run_seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip() != ""]

    # ---- collect across runs ----
    histories_all = []      # list of dict(history.history)
    summary_rows = []       # per-run metrics

    best_key = None         # tuple for sorting
    best_model_path = None
    best_run_dir = None

    max_epochs_seen = 0

    for run_seed in run_seeds:
        print("\n" + "=" * 70)
        print(f"Training with run_seed = {run_seed}")
        print("=" * 70)

        tf.keras.utils.set_random_seed(run_seed)

        run_dir = os.path.join(args.out, f"seed_{run_seed}")
        ensure_dir(run_dir)
        plot_dir = os.path.join(run_dir, "plots")
        ensure_dir(plot_dir)

        model = build_cnn_lstm(
            seq_len=T, n_feat=F,
            cnn_layers=args.cnn_layers,
            lstm_layers=args.lstm_layers,
            filters=args.filters,
            kernel=args.kernel,
            pool=args.pool,
            dropout=args.dropout,
            mem=args.mem,
            mem2=args.mem2,
            n_classes=n_classes
        )

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )

        best_weights_path = os.path.join(run_dir, "best_weights.weights.h5")
        ckpt = ModelCheckpoint(
            filepath=best_weights_path,
            monitor="val_accuracy",
            save_best_only=True,
            save_weights_only=True,
            mode="max",
            verbose=1
        )

        callbacks = [ckpt, CSVLogger(os.path.join(run_dir, "history.csv"), append=False)]
        if args.early_stop == 1:
            callbacks.append(
                EarlyStopping(
                    monitor="val_accuracy",
                    mode="max",
                    patience=args.patience,
                    restore_best_weights=True
                )
            )

        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=args.epochs,
            batch_size=args.batch,
            callbacks=callbacks,
            class_weight=class_weight,
            verbose=2
        )

        # store history
        hist_dict = history.history
        histories_all.append(hist_dict)
        max_epochs_seen = max(max_epochs_seen, len(hist_dict.get("loss", [])))

        # Load best weights
        if os.path.exists(best_weights_path):
            model.load_weights(best_weights_path)

        # Save final model
        final_model_path = os.path.join(run_dir, "final_model.keras")
        saved_path = safe_save_model(model, final_model_path)
        print("Saved final model to:", saved_path)

        # per-run history plot
        plot_history_single(history, plot_dir)

        # Test predictions
        test_prob = model.predict(X_test, batch_size=args.batch, verbose=0)
        test_pred = np.argmax(test_prob, axis=1)

        # Per-run metrics
        acc = float(accuracy_score(y_test, test_pred))
        macro_f1 = float(f1_score(y_test, test_pred, average="macro"))
        macro_auc, auc_list = macro_auc_ovr(y_test, test_prob, n_classes)

        # Save report
        report = classification_report(y_test, test_pred, digits=4, target_names=class_names)
        with open(os.path.join(run_dir, "test_report.txt"), "w", encoding="utf-8") as f:
            f.write(report)
        print(report)

        # Confusion matrix (normalized decimals)
        cmn = plot_confmat_normalized(y_test, test_pred, plot_dir, class_names=class_names)

        # ROC
        macro_auc_run, aucs_run = plot_roc_ovr_per_run(y_test, test_prob, plot_dir, class_names=class_names)

        # Save per-run metrics json
        run_metrics = {
            "run_seed": int(run_seed),
            "test_acc": acc,
            "test_macro_f1": macro_f1,
            "test_macro_auc_ovr": float(macro_auc_run),
        }
        with open(os.path.join(run_dir, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(run_metrics, f, indent=2, ensure_ascii=False)

        summary_rows.append({
            "run_seed": int(run_seed),
            "test_acc": round(acc, 6),
            "test_macro_f1": round(macro_f1, 6),
            "test_macro_auc_ovr": round(float(macro_auc_run), 6),
            "model_path": os.path.join(run_dir, "final_model.keras")
        })

        # choose best run: primary macro_f1, secondary acc
        key = (macro_f1, acc)
        if (best_key is None) or (key > best_key):
            best_key = key
            best_model_path = os.path.join(run_dir, "final_model.keras")
            best_run_dir = run_dir

    # =========================================================
    # Aggregate plots across runs
    # =========================================================
    agg_dir = os.path.join(args.out, "aggregate_plots")
    ensure_dir(agg_dir)

    # mean ± std curves
    plot_history_agg(histories_all, agg_dir, max_epochs=max_epochs_seen)

    # boxplots for metrics
    accs = [r["test_acc"] for r in summary_rows]
    f1s  = [r["test_macro_f1"] for r in summary_rows]
    aucs = [r["test_macro_auc_ovr"] for r in summary_rows]
    plot_boxplots(
        {"Accuracy": accs, "Macro-F1": f1s, "Macro-AUC(OvR)": aucs},
        agg_dir
    )

    # save summary tables
    csv_path, json_path = save_summary_csv_json(summary_rows, args.out)
    print("Saved summary CSV:", csv_path)
    print("Saved summary JSON:", json_path)

    # copy best model out
    if best_model_path is not None:
        best_out = os.path.join(args.out, "best_overall_model.keras")
        ensure_clean_path(best_out)
        shutil.copy2(best_model_path, best_out)

        best_info = {
            "best_run_dir": best_run_dir,
            "best_model_path": best_out,
            "selection_rule": "max(test_macro_f1), tie-breaker max(test_acc)",
            "best_key": {"test_macro_f1": float(best_key[0]), "test_acc": float(best_key[1])}
        }
        with open(os.path.join(args.out, "best_overall.json"), "w", encoding="utf-8") as f:
            json.dump(best_info, f, indent=2, ensure_ascii=False)

        print("Best overall model copied to:", best_out)
        print("Best overall info saved to:", os.path.join(args.out, "best_overall.json"))

    print("\nDone.")


if __name__ == "__main__":
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    main()
