"""Paired comparison of two runs scored on the same held-out points (see DECISIONS 2026-12-23).

Primary statistic: a district cluster bootstrap. Districts are resampled with replacement and both runs
are re-scored on the same resample, so the spread reflects that points within a district are not
independent. Implemented exactly and quickly through one confusion matrix per district: a resample is a
weighted sum of district matrices.

Macro-F1 here is taken over the classes present in the truth of the scored points, so both runs are
scored on the same class set.
"""

import numpy as np
import pandas as pd
from scipy import stats

from crop.config import SEED
from crop.evaluation import OTHER

N_BOOT = 2000
MIN_EFFECT = 0.01  # |delta macro-F1| needed (besides p < 0.05 after Holm) to call a difference supported


def macro_f1_from_confusion(matrix: np.ndarray) -> np.ndarray:
    """Macro-F1 over truth classes for a stack of confusion matrices (..., K, K), rows = truth."""
    tp = np.diagonal(matrix, axis1=-2, axis2=-1)
    truth = matrix.sum(axis=-1)
    predicted = matrix.sum(axis=-2)
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where(truth + predicted > 0, 2 * tp / (truth + predicted), 0.0)
    present = truth > 0
    return (f1 * present).sum(axis=-1) / np.maximum(present.sum(axis=-1), 1)


def kappa_from_confusion(matrix: np.ndarray) -> np.ndarray:
    n = matrix.sum(axis=(-2, -1))
    observed = np.diagonal(matrix, axis1=-2, axis2=-1).sum(axis=-1) / n
    expected = (matrix.sum(axis=-1) * matrix.sum(axis=-2)).sum(axis=-1) / n**2
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(expected < 1, (observed - expected) / (1 - expected), 0.0)


def accuracy_from_confusion(matrix: np.ndarray) -> np.ndarray:
    return np.diagonal(matrix, axis1=-2, axis2=-1).sum(axis=-1) / matrix.sum(axis=(-2, -1))


METRICS = {
    "macro_f1": macro_f1_from_confusion,
    "kappa": kappa_from_confusion,
    "accuracy": accuracy_from_confusion,
}


def district_confusions(
    groups: np.ndarray, truth: np.ndarray, predicted: np.ndarray, classes: list[str]
) -> tuple[list, np.ndarray]:
    """One confusion matrix per group (district): returns (group names, array (G, K, K))."""
    index = {name: i for i, name in enumerate(classes)}
    t = np.array([index[v] for v in truth])
    p = np.array([index[v] for v in predicted])
    names, g = np.unique(groups, return_inverse=True)
    k = len(classes)
    flat = np.zeros((len(names), k * k))
    np.add.at(flat, (g, t * k + p), 1)
    return list(names), flat.reshape(len(names), k, k)


def align(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Join two prediction tables on point_id; the truth must agree (same folds, same label merge)."""
    merged = a[["point_id", "district", "y_true", "y_pred"]].merge(
        b[["point_id", "y_true", "y_pred"]], on="point_id", suffixes=("_a", "_b"), validate="one_to_one"
    )
    if len(merged) != len(a) or len(merged) != len(b):
        raise ValueError("the two runs did not score the same points")
    differ = merged.y_true_a != merged.y_true_b
    if differ.any():
        # Different fold schemes merge different rare classes into `other`. Classes merged in either run are
        # treated as `other` in both runs (truth and predictions), so both are scored on the same classes.
        sides = merged.loc[differ, ["y_true_a", "y_true_b"]].to_numpy()
        if not ((sides == OTHER).sum(axis=1) == 1).all():
            raise ValueError("the two runs disagree on truth labels beyond the rare-class merge")
        unstable = set(sides[sides != OTHER])
        for column in ("y_true_a", "y_true_b", "y_pred_a", "y_pred_b"):
            merged[column] = merged[column].where(~merged[column].isin(unstable), OTHER)
        merged.attrs["merged_for_comparison"] = sorted(unstable)
    return merged


def bootstrap_draws(n_groups: int, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """(n_boot, n_groups) counts: how often each district is drawn in each replicate."""
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, n_groups, size=(n_boot, n_groups))
    counts = np.zeros((n_boot, n_groups))
    np.add.at(counts, (np.arange(n_boot)[:, None], picks), 1)
    return counts


def bootstrap_metric_deltas(merged: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Per metric: the pooled value of A and of B, and the bootstrap replicates of A - B."""
    classes = sorted(set(merged.y_true_a) | set(merged.y_pred_a) | set(merged.y_pred_b))
    groups = merged.district.to_numpy()
    _, conf_a = district_confusions(groups, merged.y_true_a.to_numpy(), merged.y_pred_a.to_numpy(), classes)
    _, conf_b = district_confusions(groups, merged.y_true_a.to_numpy(), merged.y_pred_b.to_numpy(), classes)
    counts = bootstrap_draws(len(conf_a), n_boot, seed)
    k = len(classes)
    boot_a = (counts @ conf_a.reshape(len(conf_a), -1)).reshape(n_boot, k, k)
    boot_b = (counts @ conf_b.reshape(len(conf_b), -1)).reshape(n_boot, k, k)
    out = {}
    for name, metric in METRICS.items():
        out[name] = {
            "a": float(metric(conf_a.sum(axis=0))),
            "b": float(metric(conf_b.sum(axis=0))),
            "boot_delta": metric(boot_a) - metric(boot_b),  # A - B
        }
    return out


def bootstrap_p(deltas: np.ndarray) -> float:
    """Two-sided percentile-bootstrap p for 'delta = 0' (floored at 1 / n replicates)."""
    p = 2 * min((deltas <= 0).mean(), (deltas >= 0).mean())
    return float(min(1.0, max(p, 1 / len(deltas))))


def mcnemar(correct_a: np.ndarray, correct_b: np.ndarray) -> float:
    """Exact (binomial) McNemar p on pooled correctness. Ignores clustering: supporting evidence only."""
    only_a = int((correct_a & ~correct_b).sum())
    only_b = int((~correct_a & correct_b).sum())
    if only_a + only_b == 0:
        return 1.0
    return float(stats.binomtest(only_a, only_a + only_b, 0.5).pvalue)


def paired(a: pd.DataFrame, b: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Compare run A with run B (delta = A - B) on their out-of-fold predictions.

    Returns a flat dict: for each metric the value of A and B, delta, 95% CI and bootstrap p; plus per-fold
    macro-F1 deltas (if both tables carry `fold`) and the McNemar p.
    """
    merged = align(a, b)
    result = {
        "n_points": len(merged),
        "n_districts": merged.district.nunique(),
        "merged_for_comparison": ";".join(merged.attrs.get("merged_for_comparison", [])),
    }
    boot = bootstrap_metric_deltas(merged, n_boot, seed)
    for name, values in boot.items():
        low, high = np.percentile(values["boot_delta"], [2.5, 97.5])
        result |= {
            f"{name}_a": values["a"],
            f"{name}_b": values["b"],
            f"{name}_delta": values["a"] - values["b"],
            f"{name}_ci_low": float(low),
            f"{name}_ci_high": float(high),
            f"{name}_p": bootstrap_p(values["boot_delta"]),
        }
    result["mcnemar_p"] = mcnemar(
        (merged.y_true_a == merged.y_pred_a).to_numpy(), (merged.y_true_a == merged.y_pred_b).to_numpy()
    )
    if "fold" in a and "fold" in b:
        result["fold_deltas"] = per_fold_deltas(a, b)
    return result


def per_fold_deltas(a: pd.DataFrame, b: pd.DataFrame) -> list[float]:
    """Macro-F1 of A minus B within each of A's folds (descriptive; 5 values)."""
    merged = align(a, b).merge(a[["point_id", "fold"]], on="point_id").rename(columns={"y_true_a": "y_true"})
    deltas = []
    for _, rows in merged.groupby("fold"):
        classes = sorted(set(rows.y_true) | set(rows.y_pred_a) | set(rows.y_pred_b))
        index = {c: i for i, c in enumerate(classes)}
        t = rows.y_true.map(index).to_numpy()
        scores = []
        for column in ("y_pred_a", "y_pred_b"):
            matrix = np.zeros((len(classes), len(classes)))
            np.add.at(matrix, (t, rows[column].map(index).to_numpy()), 1)
            scores.append(macro_f1_from_confusion(matrix))
        deltas.append(round(float(scores[0] - scores[1]), 4))
    return deltas


def difference_of_differences(
    first: tuple[pd.DataFrame, pd.DataFrame],
    second: tuple[pd.DataFrame, pd.DataFrame],
    metric: str = "macro_f1",
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict:
    """(A1 - B1) - (A2 - B2) with independent district bootstraps of the two pairs (e.g. Kharif vs Rabi)."""
    one = bootstrap_metric_deltas(align(*first), n_boot, seed)[metric]
    two = bootstrap_metric_deltas(align(*second), n_boot, seed + 1)[metric]
    boot = one["boot_delta"] - two["boot_delta"]
    estimate = (one["a"] - one["b"]) - (two["a"] - two["b"])
    low, high = np.percentile(boot, [2.5, 97.5])
    return {
        f"{metric}_delta_first": one["a"] - one["b"],
        f"{metric}_delta_second": two["a"] - two["b"],
        f"{metric}_delta": estimate,
        f"{metric}_ci_low": float(low),
        f"{metric}_ci_high": float(high),
        f"{metric}_p": bootstrap_p(boot),
    }


def holm(p_values: pd.Series) -> pd.Series:
    """Holm step-down adjusted p-values (same index)."""
    order = p_values.sort_values()
    m = len(order)
    adjusted = np.maximum.accumulate([(m - i) * p for i, p in enumerate(order.to_numpy())])
    return pd.Series(np.minimum(adjusted, 1.0), index=order.index).reindex(p_values.index)


def verdict(delta: float, p_adjusted: float) -> str:
    if p_adjusted < 0.05 and abs(delta) >= MIN_EFFECT:
        return "supported" if delta > 0 else "reversed"
    return "no clear difference"
