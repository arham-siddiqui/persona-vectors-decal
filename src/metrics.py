"""Statistics: question-clustered means, bootstrap CIs and paired comparisons.

The unit of analysis is the evaluation prompt (question). When several samples
are drawn per prompt, they are first averaged within the prompt, so CIs reflect
variability across questions rather than treating samples as independent.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def bootstrap_ci(values, n_boot: int = 10000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return (float("nan"), float("nan"))
    if len(v) == 1:
        return (float(v[0]), float(v[0]))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def summarize(values, n_boot: int = 10000, seed: int = 0) -> dict:
    v = np.asarray(values, dtype=float)
    n_total = len(v)
    v = v[~np.isnan(v)]
    n = len(v)
    lo, hi = bootstrap_ci(v, n_boot=n_boot, seed=seed)
    return {
        "n": n,
        "n_missing": n_total - n,
        "mean": float(v.mean()) if n else float("nan"),
        "sd": float(v.std(ddof=1)) if n > 1 else float("nan"),
        "se": float(v.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan"),
        "ci_low": lo,
        "ci_high": hi,
    }


def cluster_means(df: pd.DataFrame, value: str, cluster: str = "prompt_id") -> pd.Series:
    """Mean of `value` within each cluster, ignoring missing values. Clusters with no data are NaN."""
    return df.groupby(cluster)[value].apply(lambda s: pd.to_numeric(s, errors="coerce").mean())


def sign_flip_pvalue(diffs, n_perm: int = 10000, seed: int = 0) -> float:
    """Two-sided paired permutation (sign-flip) test of mean difference = 0."""
    d = np.asarray(diffs, dtype=float)
    d = d[~np.isnan(d)]
    if len(d) < 2:
        return float("nan")
    rng = np.random.default_rng(seed)
    obs = abs(d.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = np.abs((signs * d).mean(axis=1))
    return float((np.sum(null >= obs - 1e-12) + 1) / (n_perm + 1))


def paired_difference(df_cond: pd.DataFrame, df_base: pd.DataFrame, value: str, cluster: str = "prompt_id", n_boot: int = 10000, seed: int = 0) -> dict:
    """Mean (condition - baseline) over clusters present in both, with bootstrap CI."""
    a = cluster_means(df_cond, value, cluster)
    b = cluster_means(df_base, value, cluster)
    joined = pd.concat([a.rename("cond"), b.rename("base")], axis=1)
    n_clusters = len(joined)
    joined = joined.dropna()
    diffs = (joined["cond"] - joined["base"]).to_numpy()
    s = summarize(diffs, n_boot=n_boot, seed=seed)
    s = {f"diff_{k}": v for k, v in s.items()}
    s["n_pairs"] = len(diffs)
    s["n_unpaired_or_missing"] = n_clusters - len(diffs)
    s["p_signflip"] = sign_flip_pvalue(diffs, seed=seed)
    return s


def condition_summary(df: pd.DataFrame, value: str, cluster: str = "prompt_id", n_boot: int = 10000, seed: int = 0) -> dict:
    """Summary over cluster means, plus raw record counts / missingness."""
    raw = pd.to_numeric(df[value], errors="coerce") if value in df else pd.Series([np.nan] * len(df))
    cm = cluster_means(df.assign(**{value: raw}), value, cluster)
    s = summarize(cm.to_numpy(), n_boot=n_boot, seed=seed)
    s["n_records"] = int(len(df))
    s["n_records_missing"] = int(raw.isna().sum())
    return s


def cosine(a, b) -> float:
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
