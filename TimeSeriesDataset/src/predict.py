"""Run the trained model(s) on hist_96.npy and write pred_{96,192,336,720}.npy.

By default, for each horizon we pick the checkpoint with the lowest val MSE
across all trained model families, and (optionally) ensemble the top-K.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import build_model


def load_ckpt(ckpt_path: Path, device: torch.device):
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(state["model_name"], state["c_in"], state["seq_len"], state["pred_len"])
    model.load_state_dict(state["model"])
    model.to(device).eval()
    return model, state


@torch.no_grad()
def predict_batched(model, x: np.ndarray, device, batch_size: int = 64) -> np.ndarray:
    x_t = torch.from_numpy(x.astype(np.float32)).to(device)
    outs = []
    for i in range(0, x_t.size(0), batch_size):
        out = model(x_t[i : i + batch_size])
        outs.append(out.cpu().numpy())
    return np.concatenate(outs, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hist", default="test_demo/hist_96.npy",
                    help="path to history npy, shape [N, 96, 100]")
    ap.add_argument("--ckpt_dir", default="checkpoints")
    ap.add_argument("--summary", default="checkpoints/train_summary.json",
                    help="json with val MSEs per (model, horizon)")
    ap.add_argument("--out_dir", default=".")
    ap.add_argument("--horizons", nargs="+", type=int, default=[96, 192, 336, 720])
    ap.add_argument("--ensemble_topk", type=int, default=1,
                    help=">1 to average top-k models by val MSE per horizon")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--clip01", action="store_true",
                    help="Clip predictions to [0,1] (training data range)")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"device={device}")

    hist = np.load(args.hist)
    print(f"hist shape: {hist.shape}")

    summary = json.load(open(args.summary, "r", encoding="utf-8"))
    # group by pred_len
    by_L = {}
    for row in summary:
        by_L.setdefault(row["pred_len"], []).append(row)
    for L, rows in by_L.items():
        rows.sort(key=lambda r: r["best_val_mse"])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for L in args.horizons:
        rows = by_L.get(L, [])
        if not rows:
            raise SystemExit(f"no checkpoint found for horizon {L}")
        top = rows[: args.ensemble_topk]
        print(f"\nHorizon {L}: using {len(top)} model(s)")
        preds = []
        weights = []
        for row in top:
            ck = Path(row["ckpt"])
            model, state = load_ckpt(ck, device)
            n_p = sum(p.numel() for p in model.parameters())
            pred = predict_batched(model, hist, device)
            print(f"  {row['model_name']:>12s} val_mse={row['best_val_mse']:.5f} "
                  f"params={n_p/1e6:.2f}M  pred shape={pred.shape}")
            preds.append(pred)
            # weight by inverse val MSE so better models contribute more
            weights.append(1.0 / max(row["best_val_mse"], 1e-6))
        weights = np.array(weights, dtype=np.float64)
        weights /= weights.sum()
        avg = np.zeros_like(preds[0], dtype=np.float64)
        for p, w in zip(preds, weights):
            avg += w * p
        out = avg.astype(np.float64)
        if args.clip01:
            out = np.clip(out, 0.0, 1.0)
        out_path = out_dir / f"pred_{L}.npy"
        np.save(out_path, out)
        print(f"  saved {out_path}  shape={out.shape} dtype={out.dtype} "
              f"weights={weights.round(3).tolist()}")


if __name__ == "__main__":
    main()
