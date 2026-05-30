"""Evaluate ensemble MSE on the validation split for each horizon.

Reproduces the same val split used in train.py, runs each saved model on it,
then reports per-model and ensemble (1/val_mse weighted) MSE.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import load_train_array, make_splits
from models import build_model


def load_ckpt(ckpt_path: Path, device: torch.device):
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(state["model_name"], state["c_in"], state["seq_len"], state["pred_len"])
    model.load_state_dict(state["model"])
    model.to(device).eval()
    return model, state


@torch.no_grad()
def predict_val(model, val_loader, device):
    preds, ys = [], []
    for x, y in val_loader:
        x = x.to(device, non_blocking=True)
        p = model(x).cpu().numpy()
        preds.append(p)
        ys.append(y.numpy())
    return np.concatenate(preds), np.concatenate(ys)


def mse(a, b):
    return float(np.mean((a - b) ** 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="train/train.csv")
    ap.add_argument("--summary", default="checkpoints/train_summary.json")
    ap.add_argument("--horizons", nargs="+", type=int, default=[96, 192, 336, 720])
    ap.add_argument("--seq_len", type=int, default=96)
    ap.add_argument("--val_ratio", type=float, default=0.1)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--clip01", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"device={device}")
    data = load_train_array(args.csv)
    summary = json.load(open(args.summary, "r", encoding="utf-8"))

    by_L = {}
    for row in summary:
        by_L.setdefault(row["pred_len"], []).append(row)

    per_horizon_avg = []
    print()
    for L in args.horizons:
        rows = by_L.get(L, [])
        if not rows:
            print(f"== L={L}: no checkpoints found, skip")
            continue
        rows.sort(key=lambda r: r["best_val_mse"])
        # build val loader for this horizon
        _, val_ds = make_splits(data, args.seq_len, L, val_ratio=args.val_ratio, stride=1)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

        print(f"== L={L}  val windows={len(val_ds)}  using {len(rows)} model(s)")
        preds_list, weights, ys_ref = [], [], None
        for row in rows:
            model, _ = load_ckpt(Path(row["ckpt"]), device)
            preds, ys = predict_val(model, val_loader, device)
            ys_ref = ys
            m = mse(preds, ys)
            preds_list.append(preds)
            weights.append(1.0 / max(row["best_val_mse"], 1e-6))
            print(f"   {row['model_name']:>12s}  re-eval mse={m:.6f}")

        weights = np.array(weights)
        weights /= weights.sum()
        ensemble = np.zeros_like(preds_list[0], dtype=np.float64)
        for p, w in zip(preds_list, weights):
            ensemble += w * p
        if args.clip01:
            ensemble = np.clip(ensemble, 0.0, 1.0)
        ens_mse = mse(ensemble, ys_ref)
        per_horizon_avg.append(ens_mse)
        print(f"   ENSEMBLE   mse={ens_mse:.6f}  weights={weights.round(3).tolist()}")

    if per_horizon_avg:
        avg = float(np.mean(per_horizon_avg))
        print()
        print("======================================")
        for L, m in zip(args.horizons[: len(per_horizon_avg)], per_horizon_avg):
            print(f"  L={L:>3d}  ensemble val_mse = {m:.6f}")
        print(f"  AVERAGE          = {avg:.6f}")
        print("======================================")


if __name__ == "__main__":
    main()
