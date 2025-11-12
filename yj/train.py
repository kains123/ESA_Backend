#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
train.py

Trains the CNN forecaster that expects inputs shaped (B, W, C, 1).
- Builds datasets (X: (B, W, C), Y: (B, H, C))
- Estimates per-channel mean/std on the TRAIN split
- Normalizes X and expands to (B, W, C, 1) for Conv2D
- Compiles with MSE; provides 'mse' metric so we can monitor 'val_mse'
- Saves: best model (.keras), training loss plot (PNG), training history (CSV),
         normalization stats (NPZ), and meta.json
- Returns the absolute path to the training loss PNG
"""

import argparse
from pathlib import Path
from typing import Optional
import json
import csv

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras

from .dataset_with_times import make_tf_datasets_with_times
from .model import build_flat_bounded_model

ARTIFACTS_DIR = Path("./artifacts")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------ utilities ------------------------------

def _save_history_plot(history, out_path: Path) -> str:
    """Save training/validation loss curves and return the absolute file path."""
    h = history.history
    # Derive number of epochs from the 'loss' series (fallback to any metric)
    epochs = range(1, len(h["loss"]) + 1) if "loss" in h else range(1, len(next(iter(h.values()))) + 1)

    plt.figure()
    if "loss" in h:
        plt.plot(epochs, h["loss"], label="train_loss")
    if "val_loss" in h:
        plt.plot(epochs, h["val_loss"], label="val_loss")
    if "mse" in h:
        plt.plot(epochs, h["mse"], label="train_mse")
    if "val_mse" in h:
        plt.plot(epochs, h["val_mse"], label="val_mse")
    if "mae" in h:
        plt.plot(epochs, h["mae"], label="train_mae")
    if "val_mae" in h:
        plt.plot(epochs, h["val_mae"], label="val_mae")
    if "rmse" in h:
        plt.plot(epochs, h["rmse"], label="train_rmse")
    if "val_rmse" in h:
        plt.plot(epochs, h["val_rmse"], label="val_rmse")

    plt.xlabel("Epoch")
    plt.ylabel("Loss / Error")
    plt.title("Training Curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    return str(out_path.resolve())


def _estimate_norm_stats(train_ds: tf.data.Dataset, take_batches: int = 80) -> tuple[np.ndarray, np.ndarray]:
    """
    Estimate per-channel mean/std from the TRAIN dataset.
    Assumes X has shape (B, W, C). Flattens batch and time to compute channel-wise stats.
    """
    count = 0
    sum_vec = None
    sumsq_vec = None

    for i, (xb, yb) in enumerate(train_ds.take(take_batches)):
        x = tf.cast(xb, tf.float32).numpy()  # (B, W, C)
        if sum_vec is None:
            C = x.shape[-1]
            sum_vec = np.zeros((C,), dtype=np.float64)
            sumsq_vec = np.zeros((C,), dtype=np.float64)
        x2d = x.reshape(-1, x.shape[-1])     # ((B*W), C)
        sum_vec += x2d.sum(axis=0)
        sumsq_vec += (x2d ** 2).sum(axis=0)
        count += x2d.shape[0]

    if count == 0:
        raise RuntimeError("Empty dataset while estimating normalization stats.")

    mean = sum_vec / count
    var = sumsq_vec / count - mean ** 2
    std = np.sqrt(np.maximum(var, 1e-8))
    return mean.astype(np.float32), std.astype(np.float32)


def _normalize_and_expand(ds: tf.data.Dataset, mean: np.ndarray, std: np.ndarray) -> tf.data.Dataset:
    """
    Map (B, W, C) -> z-score normalize per channel -> expand to (B, W, C, 1).
    This matches the CNN input: Input(shape=(window, n_channels, 1)).
    """
    mean_t = tf.constant(mean, dtype=tf.float32)[tf.newaxis, tf.newaxis, :]  # (1,1,C) for broadcasting
    std_t  = tf.constant(std, dtype=tf.float32)[tf.newaxis, tf.newaxis, :]   # (1,1,C)

    def _map(x, y):
        x = tf.cast(x, tf.float32)
        x = (x - mean_t) / tf.maximum(std_t, 1e-6)  # per-channel z-score
        x = tf.expand_dims(x, axis=-1)              # (B, W, C, 1)
        return x, y

    return ds.map(_map, num_parallel_calls=tf.data.AUTOTUNE)


# ------------------------------ training API ------------------------------

def train_and_return_plot(
    data_root: str,
    channel_ids: Optional[str] = None,
    resample: str = "1min",
    start: Optional[str] = None,
    end: Optional[str] = None,
    window: int = 60,
    forecast_horizon: int = 30,
    stride: int = 30,
    batch_size: int = 64,
    label_mode: str = "binary",
    splits=(0.7, 0.15, 0.15),
    epochs: int = 30,
    latent: int = 128,  # kept for CLI compatibility, not used by this CNN
) -> str:
    """
    Train the CNN forecaster and return the absolute path to the saved loss plot (PNG).
    Also saves:
      - best model → artifacts/model.keras
      - training history CSV → artifacts/training_history.csv
      - normalization stats → artifacts/norm_stats.npz
      - meta.json → artifacts/meta.json
    """
    # Build datasets
    train_ds, val_ds, test_ds, meta = make_tf_datasets_with_times(
        data_root=data_root,
        channel_ids=[int(x) for x in channel_ids.split(",")] if channel_ids else None,
        resample=resample,
        start=start,
        end=end,
        window=window,
        forecast_horizon=forecast_horizon,
        stride=stride,
        batch_size=batch_size,
        label_mode=label_mode,
        splits=splits,
        cache=None,
        threaded=True,
        max_workers=8,
        verbose=True,
        use_full_timespan=False,
    )

    # Estimate per-channel normalization from TRAIN (on (B, W, C))
    mean, std = _estimate_norm_stats(train_ds, take_batches=80)
    np.savez(ARTIFACTS_DIR / "norm_stats.npz", mean=mean, std=std)
    print("[norm] saved →", (ARTIFACTS_DIR / "norm_stats.npz").resolve())

    # Normalize and reshape to (B, W, C, 1) for Conv2D
    train_ds = _normalize_and_expand(train_ds, mean, std).prefetch(tf.data.AUTOTUNE)
    val_ds   = _normalize_and_expand(val_ds,   mean, std).prefetch(tf.data.AUTOTUNE)
    test_ds  = _normalize_and_expand(test_ds,  mean, std).prefetch(tf.data.AUTOTUNE)

    # Build model (must match model.py exactly)
    n_channels = meta["n_channels"]
    model = build_flat_bounded_model(window=window, n_channels=n_channels, forecast_horizon=forecast_horizon)
    model.summary()

    # Compile with MSE + extra metrics so 'val_mse' exists for callbacks
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss=keras.losses.MeanSquaredError(name="loss"),
        metrics=[
            keras.metrics.MeanSquaredError(name="mse"),
            keras.metrics.MeanAbsoluteError(name="mae"),
            keras.metrics.RootMeanSquaredError(name="rmse"),
        ],
    )

    # Callbacks: save best on val_mse, early-stop on val_mse
    ckpt_path = ARTIFACTS_DIR / "model.keras"
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            str(ckpt_path), monitor="val_mse", mode="min", save_best_only=True, save_weights_only=False
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_mse", mode="min", patience=10, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_mse", mode="min", patience=5, factor=0.5
        ),
        # Optional: TensorBoard can be added here if you want
    ]

    # Train
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        verbose=1,
        callbacks=callbacks,
    )

    # Save curves (PNG) + CSV
    plot_path = ARTIFACTS_DIR / "training_loss.png"
    out_path = _save_history_plot(history, plot_path)

    csv_path = ARTIFACTS_DIR / "training_history.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        keys = list(history.history.keys())
        w.writerow(["epoch"] + keys)
        for i in range(len(history.history[keys[0]])):
            row = [i + 1] + [history.history[k][i] for k in keys]
            w.writerow(row)
    print("[save] Training curves  →", out_path)
    print("[save] History (CSV)   →", csv_path.resolve())

    # Save meta (useful for evaluation)
    with open(ARTIFACTS_DIR / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, default=str, indent=2)

    print(f"[done] best model saved → {ckpt_path.resolve()}")
    print(f"[done] training loss plot → {out_path}")
    return out_path


# ------------------------------ CLI ------------------------------

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--channel_ids", type=str, default=None, help="e.g., 1,2,3 (If omitted, use all channels)")
    ap.add_argument("--resample", type=str, default="1min")
    ap.add_argument("--start", type=str, default=None)
    ap.add_argument("--end", type=str, default=None)
    ap.add_argument("--window", type=int, default=60)
    ap.add_argument("--forecast_horizon", type=int, default=30)
    ap.add_argument("--stride", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--label_mode", type=str, default="binary")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--latent", type=int, default=128)  # kept for compatibility; not used
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    path = train_and_return_plot(
        data_root=args.data_root,
        channel_ids=args.channel_ids,
        resample=args.resample,
        start=args.start,
        end=args.end,
        window=args.window,
        forecast_horizon=args.forecast_horizon,
        stride=args.stride,
        batch_size=args.batch_size,
        label_mode=args.label_mode,
        epochs=args.epochs,
        latent=args.latent,
    )
    print(path)
