"""Train one forecasting model per horizon and save the best checkpoint."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import load_train_array, make_splits
from models import build_model


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    tot_se = 0.0
    tot_n = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            pred = model(x)
            se = (pred - y).pow(2).sum().item()
            tot_se += se
            tot_n += y.numel()
    return tot_se / tot_n


def train_one(
    model_name: str,
    pred_len: int,
    csv_path: str,
    out_dir: Path,
    seq_len: int = 96,
    batch_size: int = 64,
    lr: float = 5e-4,
    weight_decay: float = 1e-4,
    epochs: int = 40,
    patience: int = 8,
    val_ratio: float = 0.1,
    train_stride: int = 1,
    device: str = "cuda",
    seed: int = 42,
):
    set_seed(seed)
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    print(f"[{model_name}|L={pred_len}] device={device}")

    data = load_train_array(csv_path)
    c_in = data.shape[1]
    train_ds, val_ds = make_splits(data, seq_len, pred_len, val_ratio=val_ratio, stride=train_stride)
    print(f"  train windows: {len(train_ds)}  val windows: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=0, pin_memory=True)

    model = build_model(model_name, c_in, seq_len, pred_len).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  model params: {n_params/1e6:.2f}M")

    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs, eta_min=lr * 0.01)
    loss_fn = nn.MSELoss()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_val = float("inf")
    best_epoch = -1
    no_improve = 0
    ckpt_path = out_dir / f"{model_name}_L{pred_len}.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        run_loss = 0.0
        n_batches = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optim.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                pred = model(x)
                loss = loss_fn(pred, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optim)
            scaler.update()
            run_loss += loss.item()
            n_batches += 1
        sched.step()
        train_mse = run_loss / max(n_batches, 1)
        val_mse = evaluate(model, val_loader, device)
        dt = time.time() - t0
        improved = val_mse < best_val - 1e-7
        if improved:
            best_val = val_mse
            best_epoch = epoch
            no_improve = 0
            torch.save({"model": model.state_dict(),
                        "model_name": model_name,
                        "pred_len": pred_len,
                        "seq_len": seq_len,
                        "c_in": c_in}, ckpt_path)
        else:
            no_improve += 1
        flag = " *" if improved else ""
        print(f"  ep{epoch:03d} train_mse={train_mse:.5f} val_mse={val_mse:.5f} "
              f"lr={optim.param_groups[0]['lr']:.2e} time={dt:.1f}s{flag}")
        if no_improve >= patience:
            print(f"  early stop @ epoch {epoch} (best ep {best_epoch} val={best_val:.5f})")
            break
    print(f"[{model_name}|L={pred_len}] BEST val_mse={best_val:.5f} -> {ckpt_path}")
    return {"model_name": model_name, "pred_len": pred_len, "best_val_mse": best_val,
            "ckpt": str(ckpt_path)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="train/train.csv")
    ap.add_argument("--out", default="checkpoints")
    ap.add_argument("--models", nargs="+", default=["patchtst", "dlinear", "itransformer"])
    ap.add_argument("--horizons", nargs="+", type=int, default=[96, 192, 336, 720])
    ap.add_argument("--seq_len", type=int, default=96)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for m in args.models:
        for L in args.horizons:
            r = train_one(
                model_name=m,
                pred_len=L,
                csv_path=args.csv,
                out_dir=out_dir,
                seq_len=args.seq_len,
                batch_size=args.batch_size,
                lr=args.lr,
                epochs=args.epochs,
                patience=args.patience,
                seed=args.seed,
            )
            results.append(r)

    with open(out_dir / "train_summary.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\n=== Summary ===")
    for r in results:
        print(f"  {r['model_name']:>12s} L={r['pred_len']:>3d}  val_mse={r['best_val_mse']:.5f}")


if __name__ == "__main__":
    main()
