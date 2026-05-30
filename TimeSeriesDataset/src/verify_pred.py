"""Verify the four prediction files have the expected shape and dtype."""
import sys
from pathlib import Path
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

root = Path(__file__).resolve().parent.parent
hist = np.load(root / "test_demo" / "hist_96.npy")
N = hist.shape[0]
print(f"hist shape: {hist.shape}")
ok = True
for L in [96, 192, 336, 720]:
    p = root / f"pred_{L}.npy"
    if not p.exists():
        print(f"MISSING: {p}")
        ok = False
        continue
    arr = np.load(p)
    exp = (N, L, 100)
    msg = f"pred_{L}.npy shape={arr.shape} dtype={arr.dtype}"
    if arr.shape != exp:
        msg += f"  EXPECTED {exp}"
        ok = False
    msg += f"  min={arr.min():.4f} max={arr.max():.4f} mean={arr.mean():.4f}"
    print(msg)
print("OK" if ok else "FAILED")
