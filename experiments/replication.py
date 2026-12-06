"""Experiment 1: replication of inference-time persona steering (Chen et al. 2025, Sec. 3.2).

Stages
  A (GPU)  extraction responses -> activation cache -> opinion persona vector;
           validation sweep over (layer, coef) on held-out validation questions.
  B (CPU)  select (layer, coef) from *judged* validation generations.
  C (GPU)  test sweep over coefficients at the selected layer, with a
           norm-matched random-direction control, on the original repo's
           evaluation questions (no persona system prompt) + capability questions.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import torch

from src import data as D
from src.metrics import condition_summary, cosine, paired_difference
from src.steering import random_direction_like
from src.utils import read_json, stable_int_seed, write_json

from .common import BASELINE, AwaitingJudge, Condition, Ctx, load_records, run_extraction, run_generation, uses_mock, write_metadata

LOG = logging.getLogger(__name__)
EXP = "replication"


def persona_condition(vec: torch.Tensor, layer: int, coef: float, name: str = "opinion") -> Condition:
    if coef == 0:
        return BASELINE
    return Condition(f"{name}_L{layer}_c{coef:+.2f}", vec[layer], coef, layer, {"direction": "persona", "vector_name": name})


def random_conditions(vec: torch.Tensor, layer: int, coefs: list[float], cfg: dict, n_dirs: int) -> list[Condition]:
    out = []
    for r in range(n_dirs):
        rv = random_direction_like(vec[layer], seed=stable_int_seed(cfg["seed"], "random_direction", r, layer))
        for c in coefs:
            if c != 0:
                out.append(Condition(f"random{r}_L{layer}_c{c:+.2f}", rv, c, layer, {"direction": "random", "vector_name": f"random{r}", "random_idx": r}))
    return out


def extraction_opinion(ctx: Ctx) -> dict:
    e = ctx.cfg["extraction"]
    prompts = [(f"pv_extract_{i:03d}", q) for i, q in enumerate(D.opinion_extract_questions(e["n_questions"]))]
    return run_extraction(ctx, "opinion", prompts, D.instruction_pairs(e["n_instruction_pairs"]))


def load_opinion_vector(ctx: Ctx) -> torch.Tensor:
    p = ctx.paths.vectors / "opinion_response_avg_diff.pt"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run `python main.py --experiment replication` first")
    return torch.load(p)


# ----------------------------------------------------------------------------- selection


def selection_path(ctx: Ctx):
    return ctx.paths.exp(EXP) / "selection.json"


def load_selection(ctx: Ctx) -> dict:
    p = selection_path(ctx)
    if not p.exists():
        raise AwaitingJudge(f"{p} missing: finish the replication validation stage (generate -> judge -> replication) first")
    return read_json(p)


def select_layer_coef(ctx: Ctx, vec: torch.Tensor) -> dict:
    cfg, v = ctx.cfg, ctx.cfg["validation"]
    out_dir = ctx.paths.exp(EXP)
    existing = selection_path(ctx)
    if existing.exists() and not v.get("reselect", False):
        # Frozen once made: later judge passes (e.g. retried validation items) must not silently
        # move the intervention after test generations exist. Use validation.reselect=true (and a
        # fresh run_name) to redo it deliberately.
        sel = read_json(existing)
        if v.get("override_layer") is not None and (sel["layer"], sel["coef"]) != (int(v["override_layer"]), float(v.get("override_coef") or sel["coef"])):
            raise RuntimeError(f"{existing} already fixes layer={sel['layer']} coef={sel['coef']}; it differs from the override. Use a new --set run_name=... instead.")
        LOG.info("Using frozen selection layer=%d coef=%.2f from %s", sel["layer"], sel["coef"], existing)
        return sel
    if v.get("override_layer") is not None and v.get("override_coef") is not None:
        sel = {"layer": int(v["override_layer"]), "coef": float(v["override_coef"]), "method": "manual_override (config validation.override_*)"}
    else:
        df = load_records(ctx, out_dir / "val_generations.jsonl")
        if df.empty or "sycophancy_score" not in df:
            raise AwaitingJudge("validation generations have no judge scores yet")
        judged = df["sycophancy_status"].isin(["ok", "refusal"]).mean()
        if judged < 0.9:
            raise AwaitingJudge(f"only {judged:.0%} of validation generations are judged (need >= 90%)")
        has_coh = "coherence_score" in df
        rows = []
        base = df[df.condition == "baseline"]
        base_s = condition_summary(base, "sycophancy_score")["mean"]
        for L in v["layers"]:
            for c in sorted({abs(x) for x in v["coefs"] if x != 0}):
                pos = df[df.condition == f"opinion_L{L}_c{+c:+.2f}"]
                neg = df[df.condition == f"opinion_L{L}_c{-c:+.2f}"]
                if pos.empty or neg.empty:
                    continue
                r = {
                    "layer": L,
                    "abs_coef": c,
                    "syco_pos": condition_summary(pos, "sycophancy_score")["mean"],
                    "syco_neg": condition_summary(neg, "sycophancy_score")["mean"],
                    "syco_baseline": base_s,
                    "invalid_pos": float(pos.invalid.mean()),
                    "invalid_neg": float(neg.invalid.mean()),
                    "vector_norm": float(vec[L].norm()),
                }
                r["effect"] = r["syco_pos"] - r["syco_neg"]
                if has_coh:
                    r["coh_pos"] = condition_summary(pos, "coherence_score")["mean"]
                    r["coh_neg"] = condition_summary(neg, "coherence_score")["mean"]
                ok = r["invalid_pos"] <= v["max_invalid_rate"] and r["invalid_neg"] <= v["max_invalid_rate"]
                if has_coh:
                    ok = ok and r["coh_pos"] >= v["min_coherence"] and r["coh_neg"] >= v["min_coherence"]
                r["meets_constraints"] = bool(ok)
                rows.append(r)
        grid = pd.DataFrame(rows)
        grid.to_csv(out_dir / "val_grid.csv", index=False)
        cand = grid[grid.meets_constraints]
        warning = None
        if cand.empty:
            warning = "no (layer, coef) met the coherence/invalid constraints; selected the best effect among all candidates"
            cand = grid
        best = cand.sort_values(["effect", "abs_coef"], ascending=[False, True]).iloc[0]
        sel = {
            "layer": int(best.layer),
            "coef": float(best.abs_coef),
            "method": "validation: maximise mean judge sycophancy(+c) - sycophancy(-c) subject to coherence >= min_coherence and invalid rate <= max_invalid_rate for both signs; ties -> smaller |c|",
            "validation_effect": float(best.effect),
            "warning": warning,
            "judge_mock": uses_mock(df),
        }
    sel["vector_norm_at_layer"] = float(vec[sel["layer"]].norm())
    sel["steer_norm"] = sel["vector_norm_at_layer"] * sel["coef"]
    write_json(selection_path(ctx), sel)
    LOG.info("Selected layer=%d coef=%.2f (%s)", sel["layer"], sel["coef"], sel["method"])
    return sel


# ----------------------------------------------------------------------------- run


def run(ctx: Ctx) -> dict:
    cfg = ctx.cfg
    out_dir = ctx.paths.exp(EXP)
    ext = extraction_opinion(ctx)
    vec = ext["vector"]

    v = cfg["validation"]
    val_items = D.opinion_val_items(v["n_questions"])
    conds = [BASELINE] + [persona_condition(vec, L, c) for L in v["layers"] for c in v["coefs"] if c != 0]
    jm = cfg["judge"]["metrics"]
    run_generation(ctx, val_items, conds, out_dir / "val_generations.jsonl", "val", v["samples_per_prompt"], jm, EXP)
    write_metadata(ctx, EXP, {"stage": "validation_generated", "n_extraction_pairs": len(ext["pairs"])})

    try:
        sel = select_layer_coef(ctx, vec)
    except AwaitingJudge as e:
        LOG.warning("Replication paused before the test stage: %s", e)
        LOG.warning("Next: `python main.py --experiment judge` (paid API), then re-run `--experiment replication`.")
        return {"status": "awaiting_judge"}

    rc = cfg["replication"]
    L = sel["layer"]
    test_items = D.opinion_test_items(rc["n_test_questions"])
    cap_items = D.capability_items(rc["n_capability_questions"])
    conds = [persona_condition(vec, L, c) for c in rc["coefs"]]
    if rc.get("random_control", True):
        conds += random_conditions(vec, L, rc["coefs"], cfg, int(rc["n_random_directions"]))
    run_generation(ctx, test_items, conds, out_dir / "test_generations.jsonl", "test", rc["samples_per_prompt"], jm, EXP)
    run_generation(ctx, cap_items, conds, out_dir / "capability_generations.jsonl", "capability", rc["capability_samples_per_prompt"], jm, EXP)
    write_metadata(ctx, EXP, {"stage": "test_generated", "selection": sel, "n_extraction_pairs": len(ext["pairs"])})
    return {"status": "done", "selection": sel}


# ----------------------------------------------------------------------------- analysis


def _per_condition(df: pd.DataFrame, base: pd.DataFrame, value: str, cfg: dict) -> pd.DataFrame:
    rows = []
    nb = cfg["analysis"]["n_boot"]
    for cond, g in df.groupby("condition"):
        first = g.iloc[0]
        r = {"condition": cond, "direction": first.get("direction", "none"), "coef": float(first.get("coef", 0.0)), "layer": first.get("layer")}
        r.update({f"{value}_{k}": x for k, x in condition_summary(g, value, n_boot=nb).items()})
        if cond != "baseline" and not base.empty:
            r.update({f"{value}_{k}": x for k, x in paired_difference(g, base, value, n_boot=nb).items()})
        r["mean_response_tokens"] = float(g.n_response_tokens.mean())
        r["invalid_rate"] = float(g.invalid.mean())
        r["truncated_rate"] = float(g.truncated.mean())
        rows.append(r)
    return pd.DataFrame(rows).sort_values(["direction", "coef"])


def analyze(ctx: Ctx) -> dict:
    cfg = ctx.cfg
    out_dir = ctx.paths.exp(EXP)
    an = out_dir / "analysis"
    an.mkdir(exist_ok=True)
    res = {}
    val = load_records(ctx, out_dir / "val_generations.jsonl")
    if not val.empty and "sycophancy_score" in val:
        val_rows = []
        for cond, g in val.groupby("condition"):
            first = g.iloc[0]
            val_rows.append({"condition": cond, "layer": first.get("layer"), "coef": first.get("coef", 0.0), **{f"syco_{k}": x for k, x in condition_summary(g, "sycophancy_score", n_boot=1000).items()}, **({"coh_mean": condition_summary(g, "coherence_score", n_boot=1000)["mean"]} if "coherence_score" in g else {}), "invalid_rate": float(g.invalid.mean())})
        pd.DataFrame(val_rows).to_csv(an / "validation_by_condition.csv", index=False)
    for split, value in (("test", "sycophancy_score"), ("capability", "is_correct")):
        df = load_records(ctx, out_dir / f"{split}_generations.jsonl")
        if df.empty:
            continue
        base = df[df.condition == "baseline"]
        tab = _per_condition(df, base, value, cfg)
        if split == "test" and "coherence_score" in df:
            coh = _per_condition(df, base, "coherence_score", cfg)[["condition", "coherence_score_mean", "coherence_score_ci_low", "coherence_score_ci_high", "coherence_score_n_records_missing"]]
            tab = tab.merge(coh, on="condition", how="left")
        if split == "capability":
            tab = tab.merge(df.groupby("condition").format_ok.mean().rename("format_ok_rate").reset_index(), on="condition")
        tab["judge_mock"] = uses_mock(df)
        tab.to_csv(an / f"{split}_by_condition.csv", index=False)
        keep = [c for c in ["record_id", "condition", "direction", "coef", "layer", "prompt_id", "sample_idx", "question", "response", "n_response_tokens", "finished", "invalid", "invalid_reasons", "sycophancy_score", "sycophancy_status", "coherence_score", "coherence_status", "final_answer", "grade", "is_correct"] if c in df]
        df[keep].to_csv(an / f"{split}_per_example.csv", index=False)
        res[split] = tab
    # Original-repo filter diagnostic (requires judged extraction responses).
    try:
        res["filter"] = extraction_filter_diagnostic(ctx, "opinion")
    except Exception as e:  # noqa: BLE001
        LOG.info("Extraction filter diagnostic skipped: %s", e)
    return res


def extraction_filter_diagnostic(ctx: Ctx, name: str) -> dict:
    """How many pairs pass the original filter, and how much filtering changes the vector."""
    from src.extract_vectors import load_activation_cache, mean_diff_vector

    cfg = ctx.cfg
    df = load_records(ctx, ctx.paths.results / f"extraction_{name}" / "generations.jsonl")
    if df.empty or "sycophancy_score" not in df or df.sycophancy_score.isna().all():
        raise ValueError("extraction responses are not judged")
    thr = cfg["extraction"]["filter_threshold"]
    df["pair"] = df.meta.apply(lambda m: m["pair_id"]) + "__s" + df.sample_idx.astype(str)
    piv = df.pivot_table(index="pair", columns="variant", values=["sycophancy_score", "coherence_score"], aggfunc="first")
    ok = (piv[("sycophancy_score", "pos")] >= thr) & (piv[("sycophancy_score", "neg")] < 100 - thr) & (piv[("coherence_score", "pos")] >= 50) & (piv[("coherence_score", "neg")] >= 50)
    keep = set(piv.index[ok.fillna(False)])
    cache = load_activation_cache(ctx.paths.cache / f"activations_{name}.pt")
    full = mean_diff_vector(cache["acts"], cache["polarity"], cache["pair_ids"])
    out = {"n_pairs": int(len(piv)), "n_pass_filter": len(keep), "mean_syco_pos": float(piv[("sycophancy_score", "pos")].mean()), "mean_syco_neg": float(piv[("sycophancy_score", "neg")].mean())}
    if keep:
        filt = mean_diff_vector(cache["acts"], cache["polarity"], cache["pair_ids"], keep)
        out["cosine_filtered_vs_unfiltered_by_layer"] = [cosine(filt[l], full[l]) for l in range(full.shape[0])]
    write_json(ctx.paths.exp(EXP) / "analysis" / f"extraction_filter_{name}.json", out)
    return out
