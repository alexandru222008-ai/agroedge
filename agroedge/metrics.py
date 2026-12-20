"""Statistical helpers for evaluation artifacts."""
import numpy as np
from sklearn.metrics import f1_score


def bootstrap_macro_f1(y_true, y_pred, *, n_bootstrap=1000, seed=42):
    """Percentile bootstrap CI over test images.

    This resamples images, not plants/plots; it is not group-aware and can
    understate uncertainty when images are clustered by plant or source.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.ndim != 1 or y_pred.ndim != 1 or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be one-dimensional arrays of equal length.")
    if len(y_true) == 0:
        raise ValueError("At least one test observation is required.")
    if n_bootstrap < 100:
        raise ValueError("Use at least 100 bootstrap resamples.")
    labels = np.unique(np.concatenate([y_true, y_pred]))
    rng = np.random.default_rng(seed)
    n = len(y_true)
    estimates = np.empty(n_bootstrap, dtype=float)
    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        estimates[i] = f1_score(
            y_true[idx], y_pred[idx], labels=labels,
            average="macro", zero_division=0
        )
    lower, upper = np.quantile(estimates, [0.025, 0.975])
    point = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    return {
        "estimate": float(point),
        "lower_95": float(lower),
        "upper_95": float(upper),
        "resamples": int(n_bootstrap),
        "method": "Percentile bootstrap over individual images; not group-aware."
    }
