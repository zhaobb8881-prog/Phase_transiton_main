import argparse
import glob
import os
import numpy as np
import torch

from run_experiments import train_one as gnn_train_one
from dataset import grouped_split


def load(data_dir):
    S = []
    for f in sorted(glob.glob(os.path.join(data_dir, "*.npz"))):
        d = np.load(f)
        S.append({k: d[k] for k in ("A", "X")} | {
            "y": int(d["y"]), "model_id": int(d["model_id"]),
            "lam": float(d["lam"]), "eta": float(d["eta"]), "r": float(d["r"]),
            "p": float(d["p"]), "realization_id": int(d["realization_id"]),
            "traj_id": int(d["traj_id"])})
    return S


def repeat(tr, te, args, device):
    accs, f1s = [], []
    for r in range(args.runs):
        a, f, _, _ = gnn_train_one(tr, te, args, device, seed=r, use_topology=True)
        accs.append(a); f1s.append(f)
    return np.mean(accs), np.std(accs), np.mean(f1s), np.std(f1s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max_epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--min_delta", type=float, default=1e-4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--grad_clip", type=float, default=5.0)
    ap.add_argument("--L", type=int, default=120)
    ap.add_argument("--N", type=int, default=36)
    ap.add_argument("--hold_quantile", type=float, default=0.7,
                    help="hold out eta above this quantile (strong higher-order region)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    S = load(args.data_dir)
    print(f"device={device}; loaded {len(S)} continuum samples")
    etas = np.array([s["eta"] for s in S])
    thr = float(np.quantile(etas, args.hold_quantile))

    # ---- region-held-out OOD: train on eta<=thr, test on eta>thr ----
    tr_pool = [s for s in S if s["eta"] <= thr]
    te_pool = [s for s in S if s["eta"] > thr]
    print(f"eta threshold={thr:.2f}  | train(region) {len(tr_pool)}  test(held-out high-eta) {len(te_pool)}")
    if te_pool and tr_pool:
        res = repeat(tr_pool, te_pool, args, device)
        print(f"[region-held-out OOD (interpolation)]  acc {res[0]:.3f}±{res[1]:.3f}   F1 {res[2]:.3f}±{res[3]:.3f}")

    # ---- in-distribution reference (grouped split over all) ----
    tr, va, te = grouped_split(S, val=0.15, test=0.15, seed=0)
    res = repeat([S[i] for i in tr] + [S[i] for i in va], [S[i] for i in te], args, device)
    print(f"[in-distribution reference]            acc {res[0]:.3f}±{res[1]:.3f}   F1 {res[2]:.3f}±{res[3]:.3f}")


if __name__ == "__main__":
    main()
