"""Data exploration to understand the time series structure."""
import sys
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

df = pd.read_csv("train/train.csv")
arr = df.values.astype(np.float32)
print("shape:", arr.shape, "dtype:", arr.dtype)
print("global min/max/mean/std:", arr.min(), arr.max(), arr.mean(), arr.std())
print("per-col std (first 10):", arr.std(axis=0)[:10])
print("per-col std mean/min/max:", arr.std(axis=0).mean(), arr.std(axis=0).min(), arr.std(axis=0).max())

# Naive baselines on a held-out tail to estimate scale of MSE
T = 96
np.random.seed(0)
print("\n--- naive baseline MSEs on 200 random windows ---")
for L in [96, 192, 336, 720]:
    starts = np.random.choice(np.arange(arr.shape[0] - T - L), size=200, replace=False)
    mse_last, mse_mean, mse_linear = 0.0, 0.0, 0.0
    for s in starts:
        hist = arr[s : s + T]
        tgt = arr[s + T : s + T + L]
        pred_last = np.repeat(hist[-1:], L, axis=0)
        pred_mean = np.repeat(hist.mean(axis=0, keepdims=True), L, axis=0)
        # linear extrapolation using slope
        slope = (hist[-1] - hist[0]) / (T - 1)
        steps = np.arange(1, L + 1)[:, None]
        pred_lin = hist[-1:] + slope * steps
        mse_last += np.mean((pred_last - tgt) ** 2)
        mse_mean += np.mean((pred_mean - tgt) ** 2)
        mse_linear += np.mean((pred_lin - tgt) ** 2)
    print(
        f"L={L}: last={mse_last/200:.5f}, mean={mse_mean/200:.5f}, linear={mse_linear/200:.5f}"
    )

print("\n--- autocorrelation for first 5 cols ---")
for c in range(5):
    x = arr[:, c] - arr[:, c].mean()
    denom = np.dot(x, x)
    lags = [1, 24, 48, 96, 168, 192, 336, 720]
    accs = [np.dot(x[:-k], x[k:]) / denom for k in lags]
    print(f"col {c}: " + ", ".join(f"ac({k})={a:.3f}" for k, a in zip(lags, accs)))

# FFT period detection on a sample column
print("\n--- top FFT periods (col 0) ---")
x = arr[:, 0] - arr[:, 0].mean()
F = np.fft.rfft(x)
mag = np.abs(F)
freqs = np.fft.rfftfreq(len(x), d=1.0)
top = np.argsort(mag)[-6:][::-1]
for k in top:
    if freqs[k] > 0:
        print(f"period={1.0/freqs[k]:.2f} mag={mag[k]:.1f}")
