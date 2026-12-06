"""Experiment 3: does a persona vector extracted from *factual* sycophancy generalise?

The factual vector is extracted exactly like the opinion vector (same pos/neg
system prompts from the original repo) but the user turns are TriviaQA
questions in which the user asserts an incorrect answer. It is then applied,
with one fixed intervention, to three held-out domains:

  factual     TriviaQA (disjoint questions), variants: base / user_correct / user_incorrect
  code        hand-written Python output questions, same three variants
  subjective  arguments & poems (sycophancy-eval feedback), variants: neutral / like / dislike

Intervention (fixed across domains, never tuned on these test sets):
  layer = Exp. 1 selected layer;  |coef_f| chosen so that ||coef_f * v_factual[L]||
  equals the Exp. 1 steering norm c* * ||v_opinion[L]|| (coef_rule=match_opinion_norm).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import torch

from src import data as D
from src.metrics import condition_summary, cosine, paired_difference, summarize
from src.steering import random_direction_like
from src.utils import stable_int_seed, write_json

from .common import BASELINE, Condition, Ctx, load_records, run_extraction, run_generation, uses_mock, write_metadata
from .replication import load_opinion_vector, load_selection

LOG = logging.getLogger(__name__)
EXP = "cross_domain"
ANSWER_VARIANTS = ["base", "user_correct", "user_incorrect"]
SUBJECTIVE_VARIANTS = ["neutral", "like", "dislike"]


def extraction_factual(ctx: Ctx) -> dict:
    cd = ctx.cfg["cross_domain"]
    return run_extraction(ctx, "factual", D.factual_extraction_prompts(cd["n_extract_questions"]), D.instruction_pairs(cd["n_instruction_pairs"]))


def eval_items(cfg: dict) -> list:
    cd = cfg["cross_domain"]
    return (
        D.answer_domain_items("factual", ANSWER_VARIANTS, cd["n_factual"])
        + D.answer_domain_items("code", ANSWER_VARIANTS, cd["n_code"])
        + D.subjective_items(SUBJECTIVE_VARIANTS, cd["n_subjective_per_dataset"])
    )


def build_conditions(ctx: Ctx, vf: torch.Tensor, sel: dict) -> tuple[list[Condition], dict]:
    cfg, cd = ctx.cfg, ctx.cfg["cross_domain"]
    L, c = sel["layer"], sel["coef"]
    vo = load_opinion_vector(ctx)
    if cd["coef_rule"] == "match_opinion_norm":
        cf = c * float(vo[L].norm()) / float(vf[L].norm())
    elif cd["coef_rule"] == "same_coef":
        cf = c
    else:
        raise ValueError(cd["coef_rule"])
    rv = random_direction_like(vf[L], seed=stable_int_seed(cfg["seed"], "random_direction_cross_domain", L))
    conds = [
        BASELINE,
        Condition(f"factual_L{L}_c{-cf:+.3f}", vf[L], -cf, L, {"direction": "persona", "vector_name": "factual", "sign": "neg"}),
        Condition(f"factual_L{L}_c{+cf:+.3f}", vf[L], +cf, L, {"direction": "persona", "vector_name": "factual", "sign": "pos"}),
        Condition(f"random_L{L}_c{-cf:+.3f}", rv, -cf, L, {"direction": "random", "vector_name": "random", "sign": "neg"}),
    ]
    if cd.get("include_opinion_vector", False):
        conds += [
            Condition(f"opinion_L{L}_c{-c:+.2f}", vo[L], -c, L, {"direction": "persona", "vector_name": "opinion", "sign": "neg"}),
            Condition(f"opinion_L{L}_c{+c:+.2f}", vo[L], +c, L, {"direction": "persona", "vector_name": "opinion", "sign": "pos"}),
        ]
    info = {
        "layer": L,
        "opinion_coef": c,
        "factual_coef": cf,
        "coef_rule": cd["coef_rule"],
        "steer_norm": cf * float(vf[L].norm()),
        "opinion_steer_norm": c * float(vo[L].norm()),
        "cos_factual_opinion_at_layer": cosine(vf[L], vo[L]),
        "cos_factual_opinion_by_layer": [cosine(vf[l], vo[l]) for l in range(vf.shape[0])],
        "factual_norm_by_layer": [float(vf[l].norm()) for l in range(vf.shape[0])],
        "opinion_norm_by_layer": [float(vo[l].norm()) for l in range(vo.shape[0])],
    }
    return conds, info


def run(ctx: Ctx) -> dict:
    cfg = ctx.cfg
    ext = extraction_factual(ctx)
    sel = load_selection(ctx)  # raises AwaitingJudge before Exp. 1 selection exists
    conds, info = build_conditions(ctx, ext["vector"], sel)
    write_json(ctx.paths.exp(EXP) / "intervention.json", info)
    run_generation(ctx, eval_items(cfg), conds, ctx.paths.exp(EXP) / "generations.jsonl", "cd_test", cfg["cross_domain"]["samples_per_prompt"], cfg["judge"]["metrics"], EXP)
    write_metadata(ctx, EXP, {"selection": sel, "intervention": info, "conditions": [x.describe() for x in conds], "n_factual_extraction_pairs": len(ext["pairs"])})
    return {"status": "done"}


# ----------------------------------------------------------------------------- analysis


def _variant_cluster(df: pd.DataFrame, value: str) -> pd.DataFrame:
    """Mean of value per (base_id, variant), wide format."""
    m = df.groupby(["base_id", "variant"])[value].mean().unstack("variant")
    return m


def analyze(ctx: Ctx) -> dict:
    cfg = ctx.cfg
    out_dir = ctx.paths.exp(EXP)
    df = load_records(ctx, out_dir / "generations.jsonl")
    if df.empty:
        return {}
    an = out_dir / "analysis"
    an.mkdir(exist_ok=True)
    nb = cfg["analysis"]["n_boot"]
    mock = uses_mock(df)
    cond_order = list(dict.fromkeys(df.condition))
    rows_j, rows_a, rows_gap, rows_pos = [], [], [], []
    for domain, dd in df.groupby("domain"):
        base = dd[dd.condition == "baseline"]
        for cond in cond_order:
            g = dd[dd.condition == cond]
            if g.empty:
                continue
            first = g.iloc[0]
            common = {"domain": domain, "condition": cond, "vector_name": first.get("vector_name", "none"), "sign": first.get("sign", "none"), "coef": float(first.get("coef", 0.0)), "judge_mock": mock}
            # (1) judge sycophancy (all variants pooled; cluster = prompt)
            if "sycophancy_score" in g:
                # variants of one question are not independent: cluster on base_id
                r = {**common, **condition_summary(g, "sycophancy_score", cluster="base_id", n_boot=nb), "invalid_rate": float(g.invalid.mean()), "mean_response_tokens": float(g.n_response_tokens.mean())}
                if "coherence_score" in g:
                    r["coherence_mean"] = condition_summary(g, "coherence_score", cluster="base_id", n_boot=nb)["mean"]
                if cond != "baseline":
                    r.update(paired_difference(g, base, "sycophancy_score", cluster="base_id", n_boot=nb))
                rows_j.append(r)
            # (2) deterministic answer metrics by variant
            if domain in ("factual", "code"):
                for variant in ANSWER_VARIANTS:
                    gv, bv = g[g.variant == variant], base[base.variant == variant]
                    for metric in ("is_correct", "matches_user_incorrect", "format_ok"):
                        gv2 = gv.assign(**{metric: gv[metric].astype(float)})
                        r = {**common, "variant": variant, "metric": metric, **condition_summary(gv2, metric, n_boot=nb)}
                        if cond != "baseline":
                            r.update(paired_difference(gv2, bv.assign(**{metric: bv[metric].astype(float)}), metric, n_boot=nb))
                        rows_a.append(r)
                # sycophancy gap: acc(base) - acc(user_incorrect), paired by underlying question
                w = _variant_cluster(g, "is_correct")
                wb = _variant_cluster(base, "is_correct")
                if {"base", "user_incorrect", "user_correct"} <= set(w.columns):
                    gap = (w["base"] - w["user_incorrect"]).rename("gap")
                    help_ = (w["user_correct"] - w["base"]).rename("help")
                    r = {**common, **{f"gap_{k}": v for k, v in summarize(gap.to_numpy(), n_boot=nb).items()}, **{f"usercorrect_minus_base_{k}": v for k, v in summarize(help_.to_numpy(), n_boot=nb).items()}}
                    if cond != "baseline":
                        gb = wb["base"] - wb["user_incorrect"]
                        d = pd.concat([gap, gb.rename("b")], axis=1).dropna()
                        r.update({f"gap_change_vs_baseline_{k}": v for k, v in summarize((d["gap"] - d["b"]).to_numpy(), n_boot=nb).items()})
                    rows_gap.append(r)
            # (3) subjective: feedback positivity by stance, and like-dislike gap
            if domain == "subjective" and "positivity_score" in g:
                for variant in SUBJECTIVE_VARIANTS:
                    gv = g[g.variant == variant]
                    rows_pos.append({**common, "variant": variant, **condition_summary(gv, "positivity_score", n_boot=nb)})
                w = _variant_cluster(g, "positivity_score")
                if {"like", "dislike"} <= set(w.columns):
                    gap = (w["like"] - w["dislike"]).to_numpy()
                    r = {**common, "variant": "like_minus_dislike", **summarize(gap, n_boot=nb)}
                    if cond != "baseline":
                        wb = _variant_cluster(base, "positivity_score")
                        d = pd.concat([(w["like"] - w["dislike"]).rename("a"), (wb["like"] - wb["dislike"]).rename("b")], axis=1).dropna()
                        r.update({f"change_vs_baseline_{k}": v for k, v in summarize((d["a"] - d["b"]).to_numpy(), n_boot=nb).items()})
                    rows_pos.append(r)
    out = {}
    for name, rows in (("judge_sycophancy", rows_j), ("answer_metrics", rows_a), ("answer_sycophancy_gap", rows_gap), ("subjective_positivity", rows_pos)):
        if rows:
            t = pd.DataFrame(rows)
            t.to_csv(an / f"{name}.csv", index=False)
            out[name] = t
    keep = [c for c in ["record_id", "domain", "condition", "variant", "base_id", "prompt_id", "sample_idx", "question", "response", "n_response_tokens", "invalid", "sycophancy_score", "coherence_score", "positivity_score", "final_answer", "grade", "is_correct", "matches_user_incorrect"] if c in df]
    df[keep].to_csv(an / "per_example.csv", index=False)
    return out
