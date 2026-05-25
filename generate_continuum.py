import argparse
import os
import numpy as np
from scipy.ndimage import gaussian_filter1d

from generate_dataset import (ws_network, triangle_index, sweep, js_features,
                              assign_labels, BETA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_cont")
    ap.add_argument("--realizations", type=int, default=12)
    ap.add_argument("--n_param", type=int, default=8, help="mechanisms per network")
    ap.add_argument("--N", type=int, default=36)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--p_grid", type=float, nargs="*", default=[0.0, 0.1, 0.3, 0.5, 0.7, 1.0])
    ap.add_argument("--steps", type=int, default=260)
    ap.add_argument("--sigma", type=float, default=0.015)
    ap.add_argument("--lam_max", type=float, default=2.0)
    ap.add_argument("--eta_max", type=float, default=4.0)
    ap.add_argument("--r_max", type=float, default=0.2)
    ap.add_argument("--n_lead", type=int, default=10)
    ap.add_argument("--min_len", type=int, default=20)
    ap.add_argument("--trend_sigma", type=float, default=8.0)
    ap.add_argument("--rho_m", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)

    records, JS, tid = [], [], 0
    for rid in range(args.realizations):
        p = float(rng.choice(args.p_grid))
        A = ws_network(args.N, args.k, p, seed=int(rng.integers(1e9)))
        tri = triangle_index(A)
        for _ in range(args.n_param):
            lam = float(rng.uniform(0, args.lam_max))
            eta = float(rng.uniform(0, args.eta_max))
            r = 0.0 if rng.random() < 0.5 else float(rng.uniform(0, min(args.r_max, BETA)))
            scen = dict(lam=lam, eta=eta, r=r)
            for direction in ("forward", "backward"):
                X, _ = sweep(A, tri, scen, direction, steps=args.steps,
                             seed=int(rng.integers(1e9)))
                Xobs = X + args.sigma * rng.standard_normal(X.shape).astype(np.float32)
                m = Xobs.mean(0)
                J, S, tc = js_features(m)
                records.append(dict(A=A, Xobs=Xobs, tc=tc, lam=lam, eta=eta, r=r,
                                    p=p, realization_id=rid, traj_id=tid))
                JS.append([J, S]); tid += 1
    labels, keep = assign_labels(np.array(JS), rho_m=args.rho_m)

    n = 0
    for rec, y, k in zip(records, labels, keep):
        if not k:
            continue
        tc = rec["tc"]
        idx_cut = max(args.n_lead + args.min_len, tc - args.n_lead)
        Xpre = rec["Xobs"][:, :idx_cut]
        trend = gaussian_filter1d(Xpre, sigma=args.trend_sigma, axis=1)
        resid = (Xpre - trend).astype(np.float32)
        # model_id kept only for schema compatibility (coarse regime code)
        mid = 2 if rec["eta"] > rec["lam"] else 1
        np.savez(os.path.join(args.out, f"c_{rec['traj_id']:06d}.npz"),
                 A=rec["A"], X=resid, y=int(y), model_id=mid,
                 lam=rec["lam"], eta=rec["eta"], r=rec["r"], p=rec["p"],
                 realization_id=rec["realization_id"], traj_id=rec["traj_id"])
        n += 1
    counts = np.bincount(labels[keep], minlength=3)
    print(f"wrote {n} continuum samples to {args.out}")
    print(f"label counts (NONE, FIRST, SECOND) = {counts.tolist()}")


if __name__ == "__main__":
    main()
