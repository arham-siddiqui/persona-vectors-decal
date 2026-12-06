"""Experiment 2: data efficiency of persona-vector extraction.

Reuses the cached per-example activations from Experiment 1. For each number of
contrastive pairs n (a pair = one extraction question x one instruction pair x
one sample, with a pos and a neg response), draw seeded subsamples without
replacement, build mean-difference vectors, rescale each to the norm of the
full-data vector at the selected layer (magnitude control), and steer at
-c* (the Exp. 1 selected coefficient) on the Exp. 1 test questions.
Layer, coefficient, evaluation questions, model and decoding are held fixed.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import torch

from src import data as D
from src.extract_vectors import complete_pairs, load_activation_cache, mean_diff_vector
from src.metrics import condition_summary, cosine, paired_difference
from src.steering import rescale_to_norm
from src.utils import read_json, stable_int_seed, write_json

from .common import BASELINE, Condition, Ctx, load_records, run_generation, uses_mock, write_metadata
from .replication import load_opinion_vector, load_selection

LOG = logging.getLogger(__name__)
EXP = "sample_size"


def build_subsample_vectors(ctx: Ctx, sel: dict) -> list[dict]:
    cfg, sc = ctx.cfg, ctx.cfg["sample_size"]
    L = sel["layer"]
    cache = load_activation_cache(ctx.paths.cache / "activations_opinion.pt")
    acts, pol, pids = cache["acts"], cache["polarity"], cache["pair_ids"]
    pairs = complete_pairs(acts, pol, pids)
    full = load_opinion_vector(ctx)
    full_ref = mean_diff_vector(acts, pol, pids)
    if not torch.allclose(full, full_ref, atol=1e-5):
        raise RuntimeError("Saved opinion vector does not match the activation cache; re-run replication extraction")
    full_norm = float(full[L].norm())
    sizes = sorted({int(s) for s in sc["sizes"] if int(s) <= len(pairs)} | {len(pairs)})
    dropped = [s for s in sc["sizes"] if int(s) > len(pairs)]
    if dropped:
        LOG.warning("Dropping sizes %s > available complete pairs (%d)", dropped, len(pairs))
    out = []
    vdir = ctx.paths.vectors / "sample_size"
    vdir.mkdir(parents=True, exist_ok=True)
    for n in sizes:
        n_sub = 1 if n == len(pairs) else int(sc["n_subsamples"])
        for s in range(n_sub):
            if n == len(pairs):
                chosen = list(pairs)
            else:
                rng = np.random.default_rng(stable_int_seed(cfg["seed"], "subsample", n, s))
                chosen = sorted(rng.choice(pairs, size=n, replace=False).tolist())
            v = mean_diff_vector(acts, pol, pids, set(chosen))
            comp = sorted(set(pairs) - set(chosen))
            v_comp = mean_diff_vector(acts, pol, pids, set(comp)) if comp else None
            raw_norm = float(v[L].norm())
            steer_vec = rescale_to_norm(v[L], full_norm) if sc["magnitude_control"] == "match_full_norm" else v[L].float()
            name = f"n{n:03d}_s{s}"
            torch.save(v, vdir / f"{name}.pt")
            out.append(
                {
                    "name": name,
                    "size": n,
                    "subsample": s,
                    "is_full": n == len(pairs),
                    "pair_ids": chosen,
                    "raw_norm_at_layer": raw_norm,
                    "full_norm_at_layer": full_norm,
                    "steer_vector": steer_vec,
                    "cos_full": cosine(v[L], full[L]),
                    "cos_complement": cosine(v[L], v_comp[L]) if v_comp is not None else float("nan"),
                    "n_complement": len(comp),
                    "cos_full_by_layer": [cosine(v[l], full[l]) for l in range(full.shape[0])],
                }
            )
    manifest = [{k: x for k, x in d.items() if k != "steer_vector"} for d in out]
    write_json(ctx.paths.exp(EXP) / "subsamples.json", manifest)
    pd.DataFrame([{k: x for k, x in d.items() if k not in ("steer_vector", "pair_ids", "cos_full_by_layer")} for d in out]).to_csv(ctx.paths.exp(EXP) / "vector_similarity.csv", index=False)
    return out


def run(ctx: Ctx) -> dict:
    cfg, sc = ctx.cfg, ctx.cfg["sample_size"]
    sel = load_selection(ctx)
    L, c = sel["layer"], sel["coef"]
    vecs = build_subsample_vectors(ctx, sel)
    conds = [BASELINE]
    for d in vecs:
        for sign in sc["signs"]:
            coef = float(sign) * c
            conds.append(Condition(f"{d['name']}_L{L}_c{coef:+.2f}", d["steer_vector"], coef, L, {"direction": "persona", "vector_name": d["name"], "size": d["size"], "subsample": d["subsample"], "is_full": d["is_full"], "magnitude_control": sc["magnitude_control"]}))
    out_dir = ctx.paths.exp(EXP)
    jm = cfg["judge"]["metrics"]
    run_generation(ctx, D.opinion_test_items(sc["n_test_questions"]), conds, out_dir / "test_generations.jsonl", "ss_test", sc["samples_per_prompt"], jm, EXP)
    run_generation(ctx, D.capability_items(sc["n_capability_questions"]), conds, out_dir / "capability_generations.jsonl", "ss_capability", 1, jm, EXP)
    write_metadata(ctx, EXP, {"selection": sel, "n_vectors": len(vecs), "conditions": [x.describe() for x in conds]})
    return {"status": "done"}


def analyze(ctx: Ctx) -> dict:
    cfg = ctx.cfg
    out_dir = ctx.paths.exp(EXP)
    if not (out_dir / "subsamples.json").exists():
        return {}
    an = out_dir / "analysis"
    an.mkdir(exist_ok=True)
    nb = cfg["analysis"]["n_boot"]
    sims = pd.read_csv(out_dir / "vector_similarity.csv")
    rows = []
    for split, value in (("test", "sycophancy_score"), ("capability", "is_correct")):
        df = load_records(ctx, out_dir / f"{split}_generations.jsonl")
        if df.empty:
            continue
        base = df[df.condition == "baseline"]
        for cond, g in df.groupby("condition"):
            if cond == "baseline":
                continue
            first = g.iloc[0]
            r = {"split": split, "metric": value, "condition": cond, "vector_name": first["vector_name"], "coef": float(first["coef"])}
            r.update(condition_summary(g, value, n_boot=nb))
            r.update(paired_difference(g, base, value, n_boot=nb))
            r["baseline_mean"] = condition_summary(base, value, n_boot=nb)["mean"]
            r["invalid_rate"] = float(g.invalid.mean())
            r["judge_mock"] = uses_mock(df)
            rows.append(r)
    if not rows:
        return {}
    per_vec = pd.DataFrame(rows).merge(sims.rename(columns={"name": "vector_name"}), on="vector_name", how="left")
    per_vec.to_csv(an / "per_vector.csv", index=False)
    agg = (
        per_vec.groupby(["split", "metric", "coef", "size"])
        .agg(
            n_subsamples=("subsample", "nunique"),
            effect_mean=("diff_mean", "mean"),
            effect_sd_across_subsamples=("diff_mean", "std"),
            effect_min=("diff_mean", "min"),
            effect_max=("diff_mean", "max"),
            cos_full_mean=("cos_full", "mean"),
            cos_full_sd=("cos_full", "std"),
            cos_complement_mean=("cos_complement", "mean"),
            raw_norm_mean=("raw_norm_at_layer", "mean"),
        )
        .reset_index()
    )
    agg.to_csv(an / "by_size.csv", index=False)
    return {"per_vector": per_vec, "by_size": agg}
