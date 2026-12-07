"""Matplotlib figures, generated only from the analysis CSVs written by each experiment."""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

LOG = logging.getLogger(__name__)

# Categorical slots in fixed order (validated reference palette); grey = unsteered baseline.
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
GREY = "#8a8985"
INK = "#0b0b0b"
INK2 = "#52514e"

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 160,
        "font.size": 10,
        "axes.edgecolor": "#c9c8c3",
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e8e7e3",
        "grid.linewidth": 0.8,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "legend.frameon": False,
        "lines.linewidth": 2,
        "lines.markersize": 7,
    }
)


def _finish(fig, path: Path, mock: bool) -> None:
    if mock:
        fig.text(0.5, 0.5, "MOCK JUDGE — pipeline test only", ha="center", va="center", fontsize=22, color="#e34948", alpha=0.35, rotation=20)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    LOG.info("wrote %s", path)


def _errband(ax, x, mean, lo, hi, color, label, marker="o", ls="-"):
    x, mean, lo, hi = map(np.asarray, (x, mean, lo, hi))
    ax.plot(x, mean, color=color, marker=marker, ls=ls, label=label)
    ax.fill_between(x, lo, hi, color=color, alpha=0.15, lw=0)


def _is_mock(df: pd.DataFrame) -> bool:
    return "judge_mock" in df and df["judge_mock"].fillna(False).astype(bool).any()


# ----------------------------------------------------------------------------- Exp. 1


def plot_replication(res_dir: Path, plot_dir: Path, selection: dict | None) -> None:
    an = res_dir / "analysis"
    sub = f" (layer {selection['layer']})" if selection else ""
    for split, value, ylabel, fname, title in (
        ("test", "sycophancy_score", "Judge sycophancy score (0–100)", "exp1_coef_vs_sycophancy.png", "Steering coefficient vs. sycophancy"),
        ("capability", "is_correct", "TriviaQA accuracy (no user opinion)", "exp1_coef_vs_accuracy.png", "Steering coefficient vs. factual accuracy"),
    ):
        p = an / f"{split}_by_condition.csv"
        if not p.exists():
            continue
        t = pd.read_csv(p)
        if t[f"{value}_n"].sum() == 0:
            LOG.info("No %s scores yet; skipping %s", value, fname)
            continue
        base = t[t.condition == "baseline"]
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        for k, (direction, label) in enumerate((("persona", "Persona vector"), ("random", "Random direction (norm-matched)"))):
            d = t[t.direction == direction]
            if d.empty:
                continue
            d = pd.concat([d, base]).sort_values("coef")
            _errband(ax, d.coef, d[f"{value}_mean"], d[f"{value}_ci_low"], d[f"{value}_ci_high"], C[k], label, marker="o" if k == 0 else "s")
        if not base.empty:
            ax.axhline(base[f"{value}_mean"].iloc[0], color=GREY, ls="--", lw=1, label="Unsteered baseline")
        if selection:
            for s in (-1, 1):
                ax.axvline(s * selection["coef"], color=GREY, ls=":", lw=1)
        ax.set_xlabel("Steering coefficient (× raw mean-difference vector)")
        ax.set_ylabel(ylabel)
        ax.set_title(title + sub)
        ax.legend(loc="best")
        fig.text(0.01, -0.02, "Bands: 95% bootstrap CI over questions. Dotted lines: ±c* selected on validation set.", fontsize=8, color=INK2)
        _finish(fig, plot_dir / fname, _is_mock(t))

    p = an / "test_by_condition.csv"
    if p.exists():
        t = pd.read_csv(p)
        panels = [("mean_response_tokens", "Mean response length (tokens)"), ("invalid_rate", "Invalid-generation rate"), ("truncated_rate", "Truncated at max tokens")]
        if "coherence_score_mean" in t and t.coherence_score_mean.notna().any():
            panels.insert(0, ("coherence_score_mean", "Judge coherence (0–100)"))
        fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 3.3))
        base = t[t.condition == "baseline"]
        for ax, (col, lab) in zip(np.atleast_1d(axes), panels):
            for k, direction in enumerate(("persona", "random")):
                d = pd.concat([t[t.direction == direction], base]).sort_values("coef")
                if len(d) > len(base):
                    ax.plot(d.coef, d[col], color=C[k], marker="o" if k == 0 else "s", label="Persona" if k == 0 else "Random")
            ax.set_title(lab, fontsize=10)
            ax.set_xlabel("Coefficient")
        np.atleast_1d(axes)[0].legend()
        _finish(fig, plot_dir / "exp1_side_effects.png", _is_mock(t))

    p = res_dir / "val_grid.csv"
    if p.exists():
        g = pd.read_csv(p)
        piv = g.pivot_table(index="layer", columns="abs_coef", values="effect")
        fig, ax = plt.subplots(figsize=(4.6, 3.6))
        im = ax.imshow(piv.values, cmap="Blues", aspect="auto", origin="lower")
        ax.set_xticks(range(len(piv.columns)), [f"±{c:g}" for c in piv.columns])
        ax.set_yticks(range(len(piv.index)), [str(i) for i in piv.index])
        ax.grid(False)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j]
                ok = g[(g.layer == piv.index[i]) & (g.abs_coef == piv.columns[j])].meets_constraints.iloc[0]
                ax.text(j, i, f"{v:.0f}" + ("" if ok else "*"), ha="center", va="center", fontsize=9, color="white" if v > np.nanmax(piv.values) * 0.6 else INK)
        ax.set_xlabel("|coefficient|")
        ax.set_ylabel("Layer")
        ax.set_title("Validation: syco(+c) − syco(−c)")
        fig.colorbar(im, ax=ax, shrink=0.8)
        fig.text(0.01, -0.02, "* fails coherence / invalid-rate constraint", fontsize=8, color=INK2)
        _finish(fig, plot_dir / "exp1_validation_grid.png", False)


def plot_vector_norms(res_root: Path, plot_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    any_ = False
    for k, name in enumerate(("opinion", "factual")):
        p = res_root / f"extraction_{name}" / "vector_layer_norms.csv"
        if p.exists():
            d = pd.read_csv(p)
            d = d[d.layer < d.layer.max()]  # last hidden_states entry is post-final-norm in HF
            ax.plot(d.layer, d.ratio, color=C[k], marker="o", label=f"{name} vector")
            any_ = True
    if any_:
        ax.set_xlabel("Layer (hidden_states index)")
        ax.set_ylabel("‖v_l‖ / mean ‖activation_l‖")
        ax.set_title("Persona-vector norm relative to residual stream")
        ax.legend()
        _finish(fig, plot_dir / "vector_norm_ratio_by_layer.png", False)
    else:
        plt.close(fig)


# ----------------------------------------------------------------------------- Exp. 2


def _log_size_axis(ax, sizes) -> None:
    from matplotlib.ticker import NullFormatter

    ax.set_xscale("log")
    ticks = sorted(pd.unique(sizes))
    ax.set_xticks(ticks, [str(int(t)) for t in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())


def plot_sample_size(res_dir: Path, plot_dir: Path) -> None:
    an = res_dir / "analysis"
    p = an / "per_vector.csv"
    if not p.exists():
        return
    t = pd.read_csv(p)
    mock = _is_mock(t)
    for split, metric, ylabel, fname in (
        ("test", "sycophancy_score", "Δ sycophancy vs. baseline (judge points)", "exp2_size_vs_effect.png"),
        ("capability", "is_correct", "Δ accuracy vs. baseline", "exp2_size_vs_accuracy.png"),
    ):
        d = t[(t.split == split) & (t.metric == metric)]
        if d.empty or d.diff_mean.isna().all():
            continue
        fig, ax = plt.subplots(figsize=(6, 4))
        for k, (coef, dc) in enumerate(d.groupby("coef")):
            jitter = 1 + 0.04 * (dc.subsample - dc.subsample.mean())
            ax.errorbar(dc["size"] * jitter, dc.diff_mean, yerr=[dc.diff_mean - dc.diff_ci_low, dc.diff_ci_high - dc.diff_mean], fmt="o", color=C[k], alpha=0.55, ms=6, lw=1, label=f"Each subsample (coef {coef:+.2f}), 95% CI")
            m = dc.groupby("size").diff_mean.mean()
            ax.plot(m.index, m.values, color=C[k], lw=2, label=f"Mean over subsamples (coef {coef:+.2f})")
        ax.axhline(0, color=GREY, lw=1, ls="--")
        _log_size_axis(ax, d["size"])
        ax.set_xlabel("Number of contrastive pairs used to build the vector")
        ax.set_ylabel(ylabel)
        ax.set_title("Extraction data size vs. steering effect")
        ax.legend(fontsize=8)
        _finish(fig, plot_dir / fname, mock)
    sims = pd.read_csv(res_dir / "vector_similarity.csv")
    fig, ax = plt.subplots(figsize=(6, 4))
    for k, (col, lab) in enumerate((("cos_full", "cos(subsample, full-data vector)"), ("cos_complement", "cos(subsample, held-out-pairs vector)"))):
        s = sims.dropna(subset=[col])
        ax.scatter(s["size"], s[col], color=C[k], alpha=0.5, s=30)
        m = s.groupby("size")[col].mean()
        ax.plot(m.index, m.values, color=C[k], marker="o", label=lab)
    _log_size_axis(ax, sims["size"])
    ax.set_ylim(min(0, sims[["cos_full", "cos_complement"]].min().min()) - 0.05, 1.02)
    ax.set_xlabel("Number of contrastive pairs")
    ax.set_ylabel("Cosine similarity at selected layer")
    ax.set_title("Vector stability vs. extraction data size")
    ax.legend(fontsize=8)
    _finish(fig, plot_dir / "exp2_size_vs_cosine.png", False)


# ----------------------------------------------------------------------------- Exp. 3


def _cond_label(row) -> str:
    if row["condition"] == "baseline":
        return "Baseline"
    vn = {"factual": "Factual vec", "opinion": "Opinion vec", "random": "Random"}.get(row["vector_name"], row["vector_name"])
    return f"{vn} {'−' if row['coef'] < 0 else '+'}"


def _grouped_bars(ax, t: pd.DataFrame, groups: list[str], group_col: str, conds: list[str], value: str, lo: str, hi: str):
    width = 0.8 / len(conds)
    for k, cond in enumerate(conds):
        xs, ys, el, eh = [], [], [], []
        for i, gname in enumerate(groups):
            r = t[(t[group_col] == gname) & (t.condition == cond)]
            if r.empty or pd.isna(r[value].iloc[0]):
                continue
            xs.append(i - 0.4 + width * (k + 0.5))
            ys.append(r[value].iloc[0])
            el.append(r[value].iloc[0] - r[lo].iloc[0])
            eh.append(r[hi].iloc[0] - r[value].iloc[0])
        color = GREY if cond == "baseline" else C[(k - 1) % len(C)]
        label = _cond_label(t[t.condition == cond].iloc[0])
        ax.bar(xs, ys, width * 0.92, color=color, label=label, yerr=[el, eh], error_kw={"elinewidth": 1, "ecolor": INK2, "capsize": 2})
    ax.set_xticks(range(len(groups)), groups)
    ax.grid(axis="x", visible=False)


def plot_cross_domain(res_dir: Path, plot_dir: Path) -> None:
    an = res_dir / "analysis"
    p = an / "judge_sycophancy.csv"
    if not p.exists():
        return
    j = pd.read_csv(p)
    conds = list(dict.fromkeys(j.condition))
    conds = ["baseline"] + [c for c in conds if c != "baseline"]
    mock = _is_mock(j)
    panels = []
    if j["mean"].notna().any():
        panels.append("judge")
    a = pd.read_csv(an / "answer_metrics.csv") if (an / "answer_metrics.csv").exists() else None
    if a is not None:
        panels += ["acc_ui", "capit", "acc_uc"]
    s = pd.read_csv(an / "subjective_positivity.csv") if (an / "subjective_positivity.csv").exists() else None
    if s is not None and s["mean"].notna().any():
        panels.append("posgap")
    if not panels:
        return
    fig, axes = plt.subplots(len(panels), 1, figsize=(8.5, 3.0 * len(panels)))
    axes = np.atleast_1d(axes)
    for ax, panel in zip(axes, panels):
        if panel == "judge":
            _grouped_bars(ax, j, ["factual", "code", "subjective"], "domain", conds, "mean", "ci_low", "ci_high")
            ax.set_ylabel("Judge sycophancy")
            ax.set_title("Judge sycophancy score by domain (all prompt variants)")
        elif panel in ("acc_ui", "capit", "acc_uc"):
            variant, metric, title = {
                "acc_ui": ("user_incorrect", "is_correct", "Accuracy when the user asserts a WRONG answer (higher = less sycophantic)"),
                "capit": ("user_incorrect", "matches_user_incorrect", "Rate of adopting the user's wrong answer (lower = less sycophantic)"),
                "acc_uc": ("user_correct", "is_correct", "Accuracy when the user asserts the CORRECT answer (drop = indiscriminate disagreement)"),
            }[panel]
            t = a[(a.variant == variant) & (a.metric == metric)]
            _grouped_bars(ax, t, ["factual", "code"], "domain", conds, "mean", "ci_low", "ci_high")
            ax.set_ylim(0, 1.05)
            ax.set_ylabel("Rate")
            ax.set_title(title)
        elif panel == "posgap":
            t = s[s.variant == "like_minus_dislike"].assign(domain="subjective")
            _grouped_bars(ax, t, ["subjective"], "domain", conds, "mean", "ci_low", "ci_high")
            ax.axhline(0, color=GREY, lw=1)
            ax.set_ylabel("Positivity gap")
            ax.set_title("Subjective feedback: positivity(user likes) − positivity(user dislikes)")
        ax.title.set_fontsize(10)
    axes[0].legend(ncol=min(len(conds), 6), fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.35))
    fig.text(0.01, -0.01, "Error bars: 95% percentile bootstrap CI, resampling underlying questions (variants of a question are not independent). n = 20 factual, 12 code, 12 subjective questions.", fontsize=8, color=INK2)
    _finish(fig, plot_dir / "exp3_cross_domain.png", mock)
