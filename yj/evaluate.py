#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evaluate.py (multi-channel, ESA-aware)

This evaluator is designed for multi-channel ESA data:
- Computes per-channel MAE for each sample by averaging over the first K future steps (K = --eval_h).
- Aggregates channel-wise MAE robustly (median by default) to produce a single "global" anomaly score per sample.
- Optionally rescales per-channel errors using robust train statistics (per-channel median or IQR) to avoid variance-dominant channels.
- Auto-calibrates threshold from the TRAIN split (p99 of aggregated scores) if requested.
- Writes:
  * Line plot of the aggregated MAE over time (with thresholds).
  * Heatmap of per-channel MAE over time.
  * JSONL stream with a 'config' header and per-tick 'tick' objects containing:
      - mae_ch (list of floats, one per channel)
      - agg (float) the aggregated MAE score at the tick
      - topk (list[[channel_index, value], ...]) the worst channels at that tick
      - anomaly flags (flag/critical/severe)
      - truth (0/1) if labels.csv are available for the window

CLI Examples:
  python -m yj.evaluate \
    --data_root /path/to/ESA-Mission1 \
    --model_path ./artifacts/model.keras \
    --norm_stats ./artifacts/norm_stats.npz \
    --split test \
    --eval_h 30 \
    --aggregate median \
    --ch_scale median \
    --auto_threshold

All code and comments are in English.
"""
from __future__ import annotations
import re
import argparse
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List
import inspect

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json

import tensorflow as tf
keras = tf.keras  # force tf.keras

from .dataset_with_times import make_tf_datasets_with_times

ARTIFACTS_DIR = Path("./artifacts")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------- Data utilities -------------------------

def _channel_sort_key(name: str):
    """
    Return a sortable key:
    - If the name ends with digits, use that integer (numeric ascending).
    - Otherwise, fall back to lexicographic order.
    """
    s = str(name)
    m = re.search(r'(\d+)$', s)
    if m:
        return (0, int(m.group(1)))
    return (1, s.lower())

def _sorted_channel_indices(names):
    """
    Given a list of channel names, return (order_idx, sorted_names).
    order_idx maps from old column index -> new sorted index positions.
    """
    pairs = [(_channel_sort_key(n), i) for i, n in enumerate(names)]
    pairs.sort(key=lambda x: x[0])
    order_idx = [i for _, i in pairs]
    sorted_names = [names[i] for i in order_idx]
    return order_idx, sorted_names

def _collect_ds(ds: tf.data.Dataset) -> Tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for xb, yb in ds:
        xs.append(xb.numpy())
        ys.append(yb.numpy())
    if not xs:
        return np.zeros((0,)), np.zeros((0,))
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)

def _window_labels_from_times(data_root: str, times_future: np.ndarray) -> np.ndarray:
    labels = pd.read_csv(Path(data_root) / "labels.csv")
    labels["StartTime"] = pd.to_datetime(labels["StartTime"], utc=True)
    labels["EndTime"]   = pd.to_datetime(labels["EndTime"],   utc=True)

    y = np.zeros((times_future.shape[0],), dtype=np.int64)
    if times_future.size == 0:
        return y

    t = times_future  # (N, H) datetime64[ns]
    for _, r in labels.iterrows():
        s = r["StartTime"].to_datetime64()
        e = r["EndTime"].to_datetime64()
        mask = (t >= s) & (t <= e)
        hit = np.any(mask, axis=1)
        y[hit] = 1
    return y

def _maybe_normalize(X: np.ndarray, norm_stats: Optional[str]) -> np.ndarray:
    """Apply per-channel z-score using stats.npz if provided. X: (N, W, C)."""
    if not norm_stats:
        return X
    stats = np.load(norm_stats)
    mean, std = stats["mean"], stats["std"]  # (C,)
    return (X - mean) / np.maximum(std, 1e-6)

def _maybe_expand_to_4d(model: keras.Model, X: np.ndarray) -> np.ndarray:
    """Expand to (B, W, C, 1) if the model expects 4D inputs (Conv2D)."""
    in_shape = model.input_shape
    if isinstance(in_shape, list):
        in_shape = in_shape[0]
    return np.expand_dims(X, axis=-1) if len(in_shape) == 4 else X

def _load_model_compat(model_path: str) -> keras.Model:
    """
    Load a .keras model robustly across TF/Keras versions.
    If an InputLayer 'batch_shape' vs 'shape' mismatch occurs, retry with a small shim.
    """
    try:
        return keras.models.load_model(model_path, compile=False)
    except Exception as e1:
        # Fallback: register a small InputLayer compat class
        from tensorflow.keras.layers import InputLayer as TFInputLayer
        @keras.utils.register_keras_serializable(package="compat")
        class InputLayerCompat(TFInputLayer):
            @classmethod
            def from_config(cls, config):
                cfg = dict(config)
                if "batch_shape" in cfg and "shape" not in cfg:
                    bs = cfg.pop("batch_shape")
                    try: cfg["shape"] = tuple(bs[1:])
                    except Exception: pass
                if "batch_input_shape" in cfg and "shape" not in cfg:
                    bs = cfg.pop("batch_input_shape")
                    try: cfg["shape"] = tuple(bs[1:])
                    except Exception: pass
                for k in ("sparse", "ragged"):
                    if k in cfg and k not in inspect.signature(TFInputLayer.__init__).parameters:
                        cfg.pop(k, None)
                return super(InputLayerCompat, cls).from_config(cfg)
        return keras.models.load_model(model_path, custom_objects={"InputLayer": InputLayerCompat}, compile=False)


# ------------------------- MAE and aggregation -------------------------

def _compute_channel_mae(Y_true: np.ndarray, Y_pred: np.ndarray, use_h: int) -> np.ndarray:
    """
    Compute per-channel MAE for each sample by averaging over the first use_h steps.
    Y_true, Y_pred: (N, H, C)
    Returns: mae_ch of shape (N, C)
    """
    H = min(use_h, Y_true.shape[1], Y_pred.shape[1])
    err = np.abs(Y_true[:, :H, :] - Y_pred[:, :H, :])
    mae_ch = np.mean(err, axis=1)  # (N, C)
    return mae_ch

def _apply_channel_scaling(mae_ch: np.ndarray, scale_vec: Optional[np.ndarray]) -> np.ndarray:
    """Divide per-channel MAE by a scale_vec (C,) to reduce dominance of high-variance channels."""
    if scale_vec is None:
        return mae_ch
    return mae_ch / np.maximum(scale_vec, 1e-8)

def _aggregate_mae(mae_ch: np.ndarray, mode: str = "median", trim_ratio: float = 0.1) -> np.ndarray:
    """
    Aggregate channel-wise MAE to a single score per sample.
    - 'median': robust against a few bad channels.
    - 'mean': simple average.
    - 'trimmed': drop lowest/highest trim_ratio before averaging.
    """
    if mode == "median":
        return np.median(mae_ch, axis=1)
    elif mode == "mean":
        return np.mean(mae_ch, axis=1)
    elif mode == "trimmed":
        k = int(mae_ch.shape[1] * trim_ratio)
        if k <= 0:
            return np.mean(mae_ch, axis=1)
        sorted_vals = np.sort(mae_ch, axis=1)
        return np.mean(sorted_vals[:, k:-k], axis=1) if mae_ch.shape[1] - 2*k > 0 else np.mean(sorted_vals, axis=1)
    else:
        raise ValueError(f"Unknown aggregate mode: {mode}")


# ------------------------- Visualization helpers -------------------------

def _plot_agg_line(t_idx: np.ndarray, agg: np.ndarray, threshold: float,
                   critical: float, severe: float, truth: Optional[np.ndarray],
                   out_path: Path, title: str):
    plt.figure(figsize=(11, 4))
    plt.plot(t_idx, agg, label="Aggregated MAE", linewidth=2)
    # thresholds
    plt.axhline(threshold, color="#facc15", linestyle="--", label="threshold")
    plt.axhline(critical, color="#fb923c", linestyle="--", label="critical")
    plt.axhline(severe, color="#ef4444", linestyle="--", label="severe")
    if truth is not None:
        # highlight truth anomalies
        # draw vertical bands where truth==1
        y0, y1 = plt.ylim()
        for i, flag in enumerate(truth):
            if flag:
                x = t_idx[i]
                # draw a faint band over the cell width; use step distance if available
                plt.axvspan(x, x + (t_idx[1]-t_idx[0] if len(t_idx)>1 else 1), color="#60a5fa", alpha=0.15)
        plt.ylim(y0, y1)
    plt.xlabel("Time (seconds)")
    plt.ylabel("Aggregated MAE")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def _plot_heatmap(mae_ch: np.ndarray, out_path: Path, title: str, channel_names: List[str] | None = None):
    """
    Save a heatmap figure: rows=time, cols=channels.
    For large N, we render a compact image (no tick clutter). Frontend provides interactive view.
    """
    plt.figure(figsize=(12, 5))
    plt.imshow(mae_ch, aspect="auto", interpolation="nearest", origin="lower")
    plt.colorbar(label="MAE")
    plt.xlabel("Channel")
    plt.ylabel("Time index")
    plt.title(title)
    # optional sparse channel ticks
    if channel_names:
        C = len(channel_names)
        step = max(1, C // 16)
        xticks = list(range(0, C, step))
        plt.xticks(xticks, [channel_names[i] for i in xticks], rotation=90, fontsize=7)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


# ------------------------- Main evaluation -------------------------

def evaluate_multichannel(
    data_root: str,
    model_path: str,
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
    split: str = "test",
    eval_h: Optional[int] = None,
    aggregate: str = "median",        # 'median' | 'mean' | 'trimmed'
    ch_scale: str = "median",         # 'none' | 'median' | 'iqr'   (based on TRAIN)
    auto_threshold: bool = True,      # calibrate from TRAIN aggregated distribution (p99)
    threshold: float = 0.05,          # base fallback
    critical: float = 0.5,
    severe: float = 1.0,
    topk: int = 5,
    norm_stats: Optional[str] = None,
) -> Dict[str, Any]:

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
    feature_names = meta.get("feature_names") or [f"ch{i}" for i in range(meta["n_channels"])]
    order_idx, feature_names_sorted = _sorted_channel_indices(feature_names)

    # Load model and normalize inputs
    model = _load_model_compat(model_path)

    def _prep_XY(ds):
        X, Y = _collect_ds(ds)                # (N, W, C), (N, H, C)
        X = _maybe_normalize(X, norm_stats)   # per-channel z-score if provided
        X_in = _maybe_expand_to_4d(model, X)  # (N, W, C, 1) if needed
        return X_in, Y

    X_tr, Y_tr = _prep_XY(train_ds)
    X_va, Y_va = _prep_XY(val_ds)
    X_te, Y_te = _prep_XY(test_ds)

    # Choose split
    if split == "train":
        X_sel, Y_sel = X_tr, Y_tr
        times_future = np.array(meta["times"]["train_future"])
    elif split == "val":
        X_sel, Y_sel = X_va, Y_va
        times_future = np.array(meta["times"]["val_future"])
    else:
        X_sel, Y_sel = X_te, Y_te
        times_future = np.array(meta["times"]["test_future"])

    if X_sel.size == 0:
        raise RuntimeError(f"{split} split has no samples. Adjust window/horizon/stride/splits.")

    # Predict selected split
    Y_pred_sel = model.predict(X_sel, verbose=0)   # (N, H, C)
    H = Y_sel.shape[1]
    use_h = H if (eval_h is None) else max(1, min(eval_h, H))

    # Compute per-channel MAE for selected split
    mae_ch_sel = _compute_channel_mae(Y_sel, Y_pred_sel, use_h)   # (N, C)
    # Reorder per-channel MAE for the selected split
    mae_ch_sel = mae_ch_sel[:, order_idx]

    # If you computed MAE on train for scaling, reorder that too
    if ch_scale != "none" and X_tr.size > 0:
        Y_tr_pred = model.predict(X_tr, verbose=0)
        mae_ch_tr = _compute_channel_mae(Y_tr, Y_tr_pred, use_h)
        mae_ch_tr = mae_ch_tr[:, order_idx]  # <-- keep same order across splits

        if ch_scale == "median":
            scale_vec = np.median(mae_ch_tr, axis=0)  # (C,)
        elif ch_scale == "iqr":
            q75 = np.percentile(mae_ch_tr, 75, axis=0)
            q25 = np.percentile(mae_ch_tr, 25, axis=0)
            scale_vec = q75 - q25
        scale_vec = np.where(scale_vec <= 1e-8, 1.0, scale_vec)

        mae_ch_sel_scaled = _apply_channel_scaling(mae_ch_sel, scale_vec)
        mae_ch_tr_scaled  = _apply_channel_scaling(mae_ch_tr,  scale_vec)
    else:
        mae_ch_sel_scaled = mae_ch_sel
        mae_ch_tr_scaled  = None

    # If requested, compute per-channel scale factors from TRAIN and rescale MAE
    scale_vec = None
    if ch_scale != "none" and X_tr.size > 0:
        Y_tr_pred = model.predict(X_tr, verbose=0)
        mae_ch_tr = _compute_channel_mae(Y_tr, Y_tr_pred, use_h)  # (Ntr, C)
        if ch_scale == "median":
            scale_vec = np.median(mae_ch_tr, axis=0)  # (C,)
        elif ch_scale == "iqr":
            q75 = np.percentile(mae_ch_tr, 75, axis=0)
            q25 = np.percentile(mae_ch_tr, 25, axis=0)
            scale_vec = q75 - q25
        else:
            raise ValueError("Unknown ch_scale. Use 'none' | 'median' | 'iqr'.")
        scale_vec = np.where(scale_vec <= 1e-8, 1.0, scale_vec)   # avoid divide-by-zero
        mae_ch_sel_scaled = _apply_channel_scaling(mae_ch_sel, scale_vec)
        mae_ch_tr_scaled  = _apply_channel_scaling(mae_ch_tr,  scale_vec)
    else:
        mae_ch_sel_scaled = mae_ch_sel
        mae_ch_tr_scaled  = None

    # Aggregate across channels
    agg_sel = _aggregate_mae(mae_ch_sel_scaled, mode=aggregate)

    # Threshold calibration
    if auto_threshold and mae_ch_tr_scaled is not None:
        agg_tr = _aggregate_mae(mae_ch_tr_scaled, mode=aggregate)
        calibrated = float(np.quantile(agg_tr, 0.99))  # robust tail estimate
        threshold = max(threshold, calibrated)

    # Build truth labels for metrics
    y_truth = _window_labels_from_times(data_root, times_future) if times_future.size > 0 else None

    # Flags
    flags = agg_sel >= threshold
    flags_critical = agg_sel >= critical
    flags_severe = agg_sel >= severe

    # Metrics
    metrics = {}
    if y_truth is not None and y_truth.size == len(flags):
        TP = int(np.sum((flags.astype(int) == 1) & (y_truth == 1)))
        TN = int(np.sum((flags.astype(int) == 0) & (y_truth == 0)))
        FP = int(np.sum((flags.astype(int) == 1) & (y_truth == 0)))
        FN = int(np.sum((flags.astype(int) == 0) & (y_truth == 1)))
        acc = (TP + TN) / max(1, (TP + TN + FP + FN))
        prec = TP / max(1, (TP + FP))
        rec = TP / max(1, (TP + FN))
        f1 = 2 * prec * rec / max(1e-9, (prec + rec)) if (prec + rec) > 0 else 0.0
        metrics = dict(TP=TP, TN=TN, FP=FP, FN=FN, accuracy=acc, precision=prec, recall=rec, f1=f1)

    # Offline PNGs
    out_dir = ARTIFACTS_DIR / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    step_sec = int((meta.get("resample_seconds") or 1) * stride)
    t_idx = np.arange(len(agg_sel)) * step_sec

    _plot_agg_line(
        t_idx, agg_sel, threshold, critical, severe, y_truth,
        out_dir / f"agg_mae_{split}.png",
        title=f"Aggregated MAE over time ({split}, agg={aggregate}, ch_scale={ch_scale})"
    )
    _plot_heatmap(
        mae_ch_sel_scaled, out_dir / f"heatmap_mae_{split}.png",
        title=f"Per-channel MAE heatmap ({split}, agg={aggregate}, ch_scale={ch_scale})",
        channel_names=feature_names
    )

    # Convert first future step time per sample to ISO and epoch
    def _tick_time(i):
        t0 = times_future[i, 0]
        ts = pd.to_datetime(t0, utc=True)
        return ts.isoformat(), int(ts.timestamp())

    # Summary time range (first/last sample)
    time_start_iso, _ = _tick_time(0)
    time_end_iso, _   = _tick_time(len(t_idx) - 1)

    # JSON summary
    summary = dict(
        split=split,
        eval_h=use_h,
        aggregate=aggregate,
        ch_scale=ch_scale,
        threshold=float(threshold),
        critical=float(critical),
        severe=float(severe),
        samples=int(mae_ch_sel_scaled.shape[0]),
        n_channels=int(mae_ch_sel_scaled.shape[1]),
        step_seconds=step_sec,
        mae_agg=dict(min=float(agg_sel.min()), max=float(agg_sel.max()), mean=float(agg_sel.mean())),
        metrics=metrics,
        feature_names=feature_names_sorted,          # <-- sorted names
        channel_order="ascending_numeric_then_lex",  # <-- document the rule
        time_start_iso=time_start_iso,                  # NEW
        time_end_iso=time_end_iso                       # NEW
    )
    with open(out_dir / f"evaluation_summary_{split}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # JSONL stream (config + ticks)
    stream_path = out_dir / f"evaluation_stream_{split}.jsonl"
    with open(stream_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(dict(type="config", payload=summary), ensure_ascii=False) + "\n")
        for i in range(mae_ch_sel_scaled.shape[0]):
            row = mae_ch_sel_scaled[i].tolist()
            # top-k channels at this tick
            top_idx = np.argsort(row)[-topk:][::-1].tolist()
            top_list = [[int(idx), float(row[idx])] for idx in top_idx]
            time_iso, time_unix = _tick_time(i)
            
            tick = dict(
                type="tick",
                t_s=int(t_idx[i]),
                time_iso=time_iso, 
                time_unix=int(time_unix),
                mae_ch=row,
                agg=float(agg_sel[i]),
                topk=top_list,
                anomaly=dict(
                    flag=bool(flags[i]),
                    critical=bool(flags_critical[i]),
                    severe=bool(flags_severe[i]),
                )
            )
            if y_truth is not None:
                tick["truth"] = int(y_truth[i])
            f.write(json.dumps(tick, ensure_ascii=False) + "\n")

    print(f"[done] saved evaluation artifacts → {out_dir.resolve()} ({split})")
    return summary


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--channel_ids", type=str, default=None)
    ap.add_argument("--resample", type=str, default="1min")
    ap.add_argument("--start", type=str, default=None)
    ap.add_argument("--end", type=str, default=None)
    ap.add_argument("--window", type=int, default=60)
    ap.add_argument("--forecast_horizon", type=int, default=30)
    ap.add_argument("--stride", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--label_mode", type=str, default="binary")
    ap.add_argument("--split", type=str, default="test", choices=["train","val","test"])
    ap.add_argument("--eval_h", type=int, default=None)
    ap.add_argument("--aggregate", type=str, default="median", choices=["median","mean","trimmed"])
    ap.add_argument("--ch_scale", type=str, default="median", choices=["none","median","iqr"])
    ap.add_argument("--auto_threshold", action="store_true", default=False)
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--critical", type=float, default=0.5)
    ap.add_argument("--severe", type=float, default=1.0)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--norm_stats", type=str, default=None)
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_multichannel(
        data_root=args.data_root,
        model_path=args.model_path,
        channel_ids=args.channel_ids,
        resample=args.resample,
        start=args.start,
        end=args.end,
        window=args.window,
        forecast_horizon=args.forecast_horizon,
        stride=args.stride,
        batch_size=args.batch_size,
        label_mode=args.label_mode,
        split=args.split,
        eval_h=args.eval_h,
        aggregate=args.aggregate,
        ch_scale=args.ch_scale,
        auto_threshold=args.auto_threshold,
        threshold=args.threshold,
        critical=args.critical,
        severe=args.severe,
        topk=args.topk,
        norm_stats=args.norm_stats,
    )

# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-
# """
# evaluate.py (compat-ready)

# This evaluator:
# - Loads models saved with TF-Keras 2.x (.keras) even when InputLayer config uses 'batch_shape'.
#   If the standard loader fails, it retries with a compatibility shim that maps
#   'batch_shape'/'batch_input_shape' -> 'shape' and drops deprecated args if necessary.
# - Supports split selection: --split train|val|test
# - Supports auto threshold calibration from train MAE p99: --auto_threshold
# - Supports evaluation horizon selection: --eval_h K (K <= model horizon)
# - Supports normalization stats: --norm_stats stats.npz (per-channel mean/std used in training)
# - Streams JSONL that includes both labels.csv truth and model flags per sample.
# """
# from __future__ import annotations

# import argparse
# from pathlib import Path
# from typing import Dict, Any, Tuple, Optional
# import inspect

# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# import json

# import tensorflow as tf
# keras = tf.keras  # ensure we use tf.keras

# from .dataset_with_times import make_tf_datasets_with_times

# ARTIFACTS_DIR = Path("./artifacts")
# ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

# # ------------------------- helpers -------------------------

# def _collect_ds(ds: tf.data.Dataset) -> Tuple[np.ndarray, np.ndarray]:
#     xs, ys = [], []
#     for xb, yb in ds:
#         xs.append(xb.numpy())
#         ys.append(yb.numpy())
#     if not xs:
#         return np.zeros((0,)), np.zeros((0,))
#     return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)

# def _window_labels_from_times(data_root: str, times_future: np.ndarray) -> np.ndarray:
#     """
#     times_future: (num_samples, H) datetime64[ns] array
#     returns: (num_samples,) 0/1 label (1 if any of horizon steps lies within any anomaly interval)
#     """
#     labels = pd.read_csv(Path(data_root) / "labels.csv")
#     labels["StartTime"] = pd.to_datetime(labels["StartTime"], utc=True)
#     labels["EndTime"]   = pd.to_datetime(labels["EndTime"],   utc=True)

#     y = np.zeros((times_future.shape[0],), dtype=np.int64)
#     if times_future.size == 0:
#         return y

#     t = times_future
#     for _, r in labels.iterrows():
#         s = r["StartTime"].to_datetime64()
#         e = r["EndTime"].to_datetime64()
#         mask = (t >= s) & (t <= e)
#         hit = np.any(mask, axis=1)
#         y[hit] = 1
#     return y

# def _plot_eval_curves(time_idx: np.ndarray, y_true_1d: np.ndarray, y_pred_1d: np.ndarray,
#                       mae: np.ndarray, out_dir: Path):
#     out_dir.mkdir(parents=True, exist_ok=True)
#     # 1) prediction vs actual (channel 0, first horizon step)
#     plt.figure()
#     plt.plot(time_idx, y_true_1d, label="actual")
#     plt.plot(time_idx, y_pred_1d, label="predicted")
#     plt.xlabel("sample index (or seconds)")
#     plt.ylabel("value")
#     plt.title("Prediction vs Actual (channel 0)")
#     plt.legend()
#     plt.tight_layout()
#     plt.savefig(out_dir / "eval_pred_vs_actual.png")
#     plt.close()

#     # 2) MAE
#     plt.figure()
#     plt.plot(time_idx, mae, label="MAE")
#     plt.xlabel("sample index (or seconds)")
#     plt.ylabel("error")
#     plt.title("MAE over time")
#     plt.legend()
#     plt.tight_layout()
#     plt.savefig(out_dir / "eval_mae.png")
#     plt.close()
    

# def _choose_split(split: str, train_ds, val_ds, test_ds, meta):
#     if split == "train":
#         X, Y = _collect_ds(train_ds)
#         times = np.array(meta["times"]["train_future"])
#     elif split == "val":
#         X, Y = _collect_ds(val_ds)
#         times = np.array(meta["times"]["val_future"])
#     else:
#         X, Y = _collect_ds(test_ds)
#         times = np.array(meta["times"]["test_future"])
#     return X, Y, times

# def _maybe_normalize(X: np.ndarray, norm_stats: Optional[str]) -> np.ndarray:
#     """Apply per-channel z-score using mean/std from stats.npz if provided. X: (N, W, C)"""
#     if not norm_stats:
#         return X
#     stats = np.load(norm_stats)
#     mean = stats["mean"]  # (C,)
#     std  = stats["std"]   # (C,)
#     return (X - mean) / np.maximum(std, 1e-6)

# def _maybe_expand_to_4d(model: keras.Model, X: np.ndarray) -> np.ndarray:
#     """Expand to (B, W, C, 1) if the model expects 4D input (your CNN)."""
#     in_shape = model.input_shape
#     if isinstance(in_shape, list):
#         in_shape = in_shape[0]
#     return np.expand_dims(X, axis=-1) if len(in_shape) == 4 else X

# # ------------------------- robust loader -------------------------

# def _load_model_compat(model_path: str) -> keras.Model:
#     """
#     Try loading a .keras model. If 'batch_shape' mismatch occurs for InputLayer,
#     retry with a compatibility shim that maps 'batch_shape'/'batch_input_shape' to 'shape'.
#     """
#     load_kwargs = dict(compile=False)
#     # Be tolerant across Keras versions if 'safe_mode' exists
#     try:
#         if "safe_mode" in inspect.signature(keras.models.load_model).parameters:
#             load_kwargs["safe_mode"] = False
#     except Exception:
#         pass

#     try:
#         return keras.models.load_model(model_path, **load_kwargs)
#     except TypeError as e:
#         msg = str(e)
#         if ("batch_shape" in msg) or ("batch_input_shape" in msg):
#             # Register a compatibility InputLayer that rewrites the config.
#             from tensorflow.keras.layers import InputLayer as TFInputLayer
#             @keras.utils.register_keras_serializable(package="compat")
#             class InputLayerCompat(TFInputLayer):
#                 @classmethod
#                 def from_config(cls, config):
#                     cfg = dict(config)
#                     # Map legacy keys to modern 'shape'
#                     if "batch_shape" in cfg and "shape" not in cfg:
#                         bs = cfg.pop("batch_shape")
#                         try:
#                             cfg["shape"] = tuple(bs[1:])  # drop batch dim
#                         except Exception:
#                             pass
#                     if "batch_input_shape" in cfg and "shape" not in cfg:
#                         bs = cfg.pop("batch_input_shape")
#                         try:
#                             cfg["shape"] = tuple(bs[1:])
#                         except Exception:
#                             pass
#                     # Drop rarely used/removed args if they cause issues
#                     for k in ("sparse", "ragged"):
#                         if k in cfg and k not in inspect.signature(TFInputLayer.__init__).parameters:
#                             cfg.pop(k, None)
#                     return super(InputLayerCompat, cls).from_config(cfg)
#             # Retry with custom_objects
#             return keras.models.load_model(model_path, custom_objects={"InputLayer": InputLayerCompat}, **load_kwargs)
#         # Otherwise, re-raise
#         raise

# # ------------------------- main API -------------------------

# def evaluate_offline(
#     data_root: str,
#     model_path: str,
#     channel_ids: Optional[str] = None,
#     resample: str = "1min",
#     start: Optional[str] = None,
#     end: Optional[str] = None,
#     window: int = 60,
#     forecast_horizon: int = 30,
#     stride: int = 30,
#     batch_size: int = 64,
#     label_mode: str = "binary",
#     splits=(0.7, 0.15, 0.15),
#     threshold: float = 0.05,
#     critical: float = 0.5,
#     severe: float = 1.0,
#     split: str = "test",
#     auto_threshold: bool = False,
#     eval_h: Optional[int] = None,
#     norm_stats: Optional[str] = None,
# ) -> Dict[str, Any]:

#     # Build datasets
#     train_ds, val_ds, test_ds, meta = make_tf_datasets_with_times(
#         data_root=data_root,
#         channel_ids=[int(x) for x in channel_ids.split(",")] if channel_ids else None,
#         resample=resample,
#         start=start,
#         end=end,
#         window=window,
#         forecast_horizon=forecast_horizon,
#         stride=stride,
#         batch_size=batch_size,
#         label_mode=label_mode,
#         splits=splits,
#         cache=None,
#         threaded=True,
#         max_workers=8,
#         verbose=True,
#         use_full_timespan=False,
#     )

#     # Robust model loader (no change to your architecture or params)
#     model = _load_model_compat(model_path)

#     # Choose split
#     X, Y, times_future = _choose_split(split, train_ds, val_ds, test_ds, meta)
#     if X.size == 0:
#         raise RuntimeError(f"{split} split has no samples. Adjust window/horizon/stride/splits.")

#     # Optional normalization (must match your training)
#     X = _maybe_normalize(X, norm_stats)
#     # Adapt to 4D if your model expects (B, W, C, 1)
#     X_in = _maybe_expand_to_4d(model, X)

#     # Predict
#     Y_pred = model.predict(X_in, verbose=0)  # (N, H, C)

#     # Evaluation horizon (<= model horizon)
#     H = Y.shape[1]
#     use_h = H if (eval_h is None) else max(1, min(eval_h, H))
#     mae_per_sample = np.mean(np.abs(Y[:, :use_h, :] - Y_pred[:, :use_h, :]), axis=(1,2))

    
#     # Single-channel view for plots (t=0, c=0)
#     y_true_1d = Y[:, 0, 0]
#     y_pred_1d = Y_pred[:, 0, 0]

#     print(f"y_true_1d stats: min={np.min(y_true_1d)}, max={np.max(y_true_1d)}, mean={np.mean(y_true_1d)}")
#     print(f"y_pred_1d stats: min={np.min(y_pred_1d)}, max={np.max(y_pred_1d)}, mean={np.mean(y_pred_1d)}")
#     print(f"mae_per_sample stats: min={np.min(mae_per_sample)}, max={np.max(mae_per_sample)}, mean={np.mean(mae_per_sample)}")

#     # Synthetic seconds index
#     step_sec = meta.get("resample_seconds") or 1
#     t_idx = np.arange(len(mae_per_sample)) * (step_sec * stride)

#     # Truth from labels.csv for metrics
#     y_truth = _window_labels_from_times(data_root, np.array(times_future)) if np.array(times_future).size > 0 else None

#     # Optional auto threshold from TRAIN p99 (calibrated to your data scale)
#     calib_info = {}
#     if auto_threshold:
#         X_tr, Y_tr, _ = _choose_split("train", train_ds, val_ds, test_ds, meta)
#         if X_tr.size > 0:
#             X_tr = _maybe_normalize(X_tr, norm_stats)
#             X_tr_in = _maybe_expand_to_4d(model, X_tr)
#             Y_tr_pred = model.predict(X_tr_in, verbose=0)
#             Htr = Y_tr.shape[1]
#             use_h_tr = min(use_h, Htr)
#             mae_tr = np.mean(np.abs(Y_tr[:, :use_h_tr, :] - Y_tr_pred[:, :use_h_tr, :]), axis=(1,2))
#             q99 = float(np.quantile(mae_tr, 0.99))
#             mu, sd = float(np.mean(mae_tr)), float(np.std(mae_tr))
#             threshold = max(threshold, q99)   # keep critical/severe as provided
#             calib_info = dict(train_mae_mean=mu, train_mae_std=sd, train_mae_q99=q99)
#         else:
#             calib_info = dict(note="no_train_samples")

#     # Flags
#     flags = mae_per_sample >= threshold
#     flags_critical = mae_per_sample >= critical
#     flags_severe = mae_per_sample >= severe

#     # Metrics
#     metrics = {}
#     print(f"flags shape: {flags.shape}, sum of flags: {np.sum(flags)}")
#     if y_truth is not None and y_truth.size == len(flags):
#         TP = int(np.sum((flags.astype(int) == 1) & (y_truth == 1)))
#         TN = int(np.sum((flags.astype(int) == 0) & (y_truth == 0)))
#         FP = int(np.sum((flags.astype(int) == 1) & (y_truth == 0)))
#         FN = int(np.sum((flags.astype(int) == 0) & (y_truth == 1)))
#         acc = (TP + TN) / max(1, (TP + TN + FP + FN))
#         prec = TP / max(1, (TP + FP))
#         rec = TP / max(1, (TP + FN))
#         f1 = 2 * prec * rec / max(1e-9, (prec + rec)) if (prec + rec) > 0 else 0.0
#         metrics = dict(TP=TP, TN=TN, FP=FP, FN=FN, accuracy=acc, precision=prec, recall=rec, f1=f1)
#         print(f"y_truth shape: {y_truth.shape}, sum of anomalies: {np.sum(y_truth)}")

#     # Save plots + summary + stream
#     out_dir = ARTIFACTS_DIR / "eval"
#     _plot_eval_curves(t_idx, y_true_1d, y_pred_1d, mae_per_sample, out_dir)

#     summary = dict(
#         split=split,
#         eval_h=use_h,
#         threshold=float(threshold),
#         critical=float(critical),
#         severe=float(severe),
#         mae=dict(min=float(np.min(mae_per_sample)), max=float(np.max(mae_per_sample)), mean=float(np.mean(mae_per_sample))),
#         metrics=metrics,
#         samples=len(mae_per_sample),
#         step_seconds=int(step_sec * stride),
#         calibration=calib_info,
#     )
#     with open(out_dir / f"evaluation_summary_{split}.json", "w", encoding="utf-8") as f:
#         json.dump(summary, f, ensure_ascii=False, indent=2)

#     stream_path = out_dir / f"evaluation_stream_{split}.jsonl"
#     with open(stream_path, "w", encoding="utf-8") as f:
#         f.write(json.dumps(dict(type="config", payload=summary), ensure_ascii=False) + "\n")
#         for i in range(len(mae_per_sample)):
#             item = dict(
#                 type="tick",
#                 t_s=int(t_idx[i]),
#                 actual=float(y_true_1d[i]),
#                 predicted=float(y_pred_1d[i]),
#                 mae=float(mae_per_sample[i]),
#                 anomaly=dict(
#                     flag=bool(flags[i]),
#                     critical=bool(flags_critical[i]),
#                     severe=bool(flags_severe[i]),
#                 )
#             )
#             if y_truth is not None:
#                 item["truth"] = int(y_truth[i])
#             f.write(json.dumps(item, ensure_ascii=False) + "\n")

#     print(f"[done] saved evaluation artifacts → {out_dir.resolve()} ({split})")
#     return summary

# def parse_args():
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--data_root", required=True)
#     ap.add_argument("--model_path", required=True)
#     ap.add_argument("--channel_ids", type=str, default=None)
#     ap.add_argument("--resample", type=str, default="1min")
#     ap.add_argument("--start", type=str, default=None)
#     ap.add_argument("--end", type=str, default=None)
#     ap.add_argument("--window", type=int, default=60)
#     ap.add_argument("--forecast_horizon", type=int, default=30)
#     ap.add_argument("--stride", type=int, default=30)
#     ap.add_argument("--batch_size", type=int, default=64)
#     ap.add_argument("--label_mode", type=str, default="binary")
#     ap.add_argument("--threshold", type=float, default=0.05)
#     ap.add_argument("--critical", type=float, default=0.5)
#     ap.add_argument("--severe", type=float, default=1.0)
#     ap.add_argument("--split", type=str, default="test", choices=["train","val","test"])
#     ap.add_argument("--auto_threshold", action="store_true")
#     ap.add_argument("--eval_h", type=int, default=None)
#     ap.add_argument("--norm_stats", type=str, default=None)
#     return ap.parse_args()

# if __name__ == "__main__":
#     args = parse_args()
#     evaluate_offline(
#         data_root=args.data_root,
#         model_path=args.model_path,
#         channel_ids=args.channel_ids,
#         resample=args.resample,
#         start=args.start,
#         end=args.end,
#         window=args.window,
#         forecast_horizon=args.forecast_horizon,
#         stride=args.stride,
#         batch_size=args.batch_size,
#         label_mode=args.label_mode,
#         threshold=args.threshold,
#         critical=args.critical,
#         severe=args.severe,
#         split=args.split,
#         auto_threshold=args.auto_threshold,
#         eval_h=args.eval_h,
#         norm_stats=args.norm_stats,
#     )
