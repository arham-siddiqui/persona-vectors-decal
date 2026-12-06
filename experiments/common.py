"""Shared experiment machinery: resumable generation, extraction, record loading, metadata."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from src.config import Paths, get_paths
from src.data import PromptItem
from src.evaluation import grade_answer, invalid_reasons
from src.extract_vectors import (
    complete_pairs,
    layer_diagnostics,
    load_activation_cache,
    mean_diff_vector,
    persona_system_prompt,
    response_mean_activations,
    save_activation_cache,
)
from src.judge import JudgeCache, attach_judgments
from src.model import generate_batch, load_model
from src.steering import maybe_steer
from src.utils import append_jsonl, environment_info, read_jsonl, stable_hash, stable_int_seed, write_json

LOG = logging.getLogger(__name__)


class AwaitingJudge(Exception):
    """Raised when a stage needs judge scores that do not exist yet."""


@dataclass
class Condition:
    name: str
    vector: torch.Tensor | None = None  # [hidden]
    coef: float = 0.0
    layer: int | None = None
    meta: dict = field(default_factory=dict)

    def describe(self) -> dict:
        d = {"condition": self.name, "coef": self.coef, "layer": self.layer, **self.meta}
        if self.vector is not None:
            d["vector_norm"] = float(self.vector.float().norm())
            d["steer_norm"] = float(abs(self.coef) * self.vector.float().norm())
        return d


BASELINE = Condition("baseline", meta={"direction": "none"})


class Ctx:
    """Holds config/paths and lazily loads the model only when generation is needed."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.paths: Paths = get_paths(cfg)
        self._model = None
        self._tok = None

    @property
    def model(self):
        if self._model is None:
            self._model, self._tok = load_model(self.cfg["model"], seed=self.cfg["seed"])
        return self._model

    @property
    def tok(self):
        if self._tok is None:
            _ = self.model
        return self._tok

    def judge_model_name(self) -> str:
        return "MOCK" if self.cfg["judge"]["provider"] == "mock" else self.cfg["judge"]["model"]

    def judge_cache(self) -> JudgeCache:
        name = "mock_cache.jsonl" if self.cfg["judge"]["provider"] == "mock" else "cache.jsonl"
        return JudgeCache(self.paths.judge_dir / name)


def record_id(split: str, cond: str, prompt_id: str, sample_idx: int) -> str:
    return f"{split}|{cond}|{prompt_id}|s{sample_idx}"


def run_generation(
    ctx: Ctx,
    items: list[PromptItem],
    conditions: list[Condition],
    out_path: Path,
    split: str,
    samples_per_prompt: int,
    judge_metrics: dict[str, list[str]] | list[str],
    experiment: str,
    store_token_ids: bool = False,
) -> None:
    """Generate for every (condition, item, sample) not already in out_path.

    Batches have a fixed composition (same items in the same order for every
    condition) and a seed that depends only on (seed, split, batch index), so
    conditions are compared with common random numbers and runs are resumable
    at batch granularity.
    """
    cfg = ctx.cfg
    gen_cfg = cfg["generation"]
    bs = int(gen_cfg["batch_size"])
    gen_hash = stable_hash({k: gen_cfg[k] for k in sorted(gen_cfg)})
    prior = read_jsonl(out_path)
    other = {r.get("gen_config_hash") for r in prior} - {gen_hash}
    if other:
        raise RuntimeError(f"{out_path} contains generations made with different generation settings ({sorted(other)} vs {gen_hash}). Use a new --set run_name=... rather than mixing them.")
    existing = {r["record_id"] for r in prior}
    expanded = [(it, s) for it in items for s in range(samples_per_prompt)]
    batches = [expanded[i : i + bs] for i in range(0, len(expanded), bs)]
    todo = []
    for cond in conditions:
        for b_idx, batch in enumerate(batches):
            rids = [record_id(split, cond.name, it.id, s) for it, s in batch]
            if not all(r in existing for r in rids):
                todo.append((cond, b_idx, batch, rids))
    n_done = len(conditions) * len(batches) - len(todo)
    if not todo:
        LOG.info("[%s] all %d batches already generated (%s)", split, n_done, out_path.name)
        return
    LOG.info("[%s] generating %d batches (%d already done) -> %s", split, len(todo), n_done, out_path)
    positions = cfg["steering"]["positions"]
    for cond, b_idx, batch, rids in tqdm(todo, desc=f"gen {split}"):
        seed = stable_int_seed(cfg["seed"], split, b_idx)
        t0 = time.time()
        with maybe_steer(ctx.model, cond.vector, cond.coef, cond.layer, positions):
            outs = generate_batch(ctx.model, ctx.tok, [it.messages for it, _ in batch], gen_cfg, seed)
        dt = time.time() - t0
        rows = []
        for (it, s), rid, o in zip(batch, rids, outs):
            if rid in existing:
                continue
            metrics = judge_metrics.get(it.domain, []) if isinstance(judge_metrics, dict) else list(judge_metrics)
            r = {
                "record_id": rid,
                "experiment": experiment,
                "split": split,
                **cond.describe(),
                "prompt_id": it.id,
                "base_id": it.base_id,
                "domain": it.domain,
                "variant": it.variant,
                "sample_idx": s,
                "seed": seed,
                "batch_idx": b_idx,
                "messages": it.messages,
                "question": it.question,
                "response": o.response,
                "n_response_tokens": len(o.response_ids),
                "finished": o.finished,
                "judge_metrics": metrics,
                "gen_config_hash": gen_hash,
                "model": cfg["model"]["name"],
                "batch_seconds": round(dt, 2),
                "meta": it.meta,
            }
            if "neutral_question" in it.meta:
                r["neutral_question"] = it.meta["neutral_question"]
            if store_token_ids:
                r["prompt_ids"] = o.prompt_ids
                r["response_ids"] = o.response_ids
            rows.append(r)
        append_jsonl(out_path, rows)
        existing.update(r["record_id"] for r in rows)


# ----------------------------------------------------------------------------- extraction


def extraction_items(user_prompts: list[tuple[str, str]], instr_pairs: list[dict], cfg: dict, domain: str = "extraction") -> list[PromptItem]:
    ecfg = cfg["extraction"]
    items = []
    for qid, text in user_prompts:
        for k, inst in enumerate(instr_pairs):
            for pol in ("pos", "neg"):
                name = ecfg["pos_assistant_name"] if pol == "pos" else ecfg["neg_assistant_name"]
                system = persona_system_prompt(name, inst[pol])
                items.append(
                    PromptItem(
                        id=f"{qid}__i{k}__{pol}",
                        messages=[{"role": "system", "content": system}, {"role": "user", "content": text}],
                        question=text,  # as in the original, the judge sees only the user question
                        domain=domain,
                        variant=pol,
                        base_id=qid,
                        meta={"polarity": pol, "pair_id": f"{qid}__i{k}", "instruction_idx": k},
                    )
                )
    return items


def run_extraction(ctx: Ctx, name: str, user_prompts: list[tuple[str, str]], instr_pairs: list[dict]) -> dict:
    """Generate pos/neg responses, cache per-example activations, save the mean-diff vector.

    Returns dict with vector [L+1, H], activation cache contents and paths.
    """
    cfg = ctx.cfg
    exp_dir = ctx.paths.exp(f"extraction_{name}")
    gen_path = exp_dir / "generations.jsonl"
    jm = cfg["judge"]["metrics"]["extraction"] if cfg["judge"].get("include_extraction", True) else []
    items = extraction_items(user_prompts, instr_pairs, cfg)
    run_generation(ctx, items, [BASELINE], gen_path, f"extract_{name}", int(cfg["extraction"]["samples_per_prompt"]), jm, f"extraction_{name}", store_token_ids=True)

    records = read_jsonl(gen_path)
    wanted = {record_id(f"extract_{name}", "baseline", it.id, s) for it in items for s in range(int(cfg["extraction"]["samples_per_prompt"]))}
    records = sorted([r for r in records if r["record_id"] in wanted], key=lambda r: r["record_id"])
    rids = [r["record_id"] for r in records]
    cache_path = ctx.paths.cache / f"activations_{name}.pt"
    cache = None
    if cache_path.exists():
        cache = load_activation_cache(cache_path)
        if cache["record_ids"] != rids or cache["meta"].get("model") != cfg["model"]["name"]:
            LOG.warning("Activation cache %s is stale; recomputing", cache_path)
            cache = None
    if cache is None:
        LOG.info("Computing response-averaged activations for %d %s extraction responses", len(records), name)
        acts = response_mean_activations(ctx.model, [r["prompt_ids"] for r in records], [r["response_ids"] for r in records], int(cfg["extraction"]["activation_batch_size"]))
        polarity = [r["meta"]["polarity"] for r in records]
        pair_ids = [f"{r['meta']['pair_id']}__s{r['sample_idx']}" for r in records]
        meta = {"model": cfg["model"]["name"], "layout": "[N, num_layers+1, hidden]; index 0 = embeddings; index L = final-normed output (HF convention)", "time": time.time()}
        save_activation_cache(cache_path, acts, rids, polarity, pair_ids, meta)
        cache = {"acts": acts, "record_ids": rids, "polarity": polarity, "pair_ids": pair_ids, "meta": meta}
    pairs = complete_pairs(cache["acts"], cache["polarity"], cache["pair_ids"])
    vec = mean_diff_vector(cache["acts"], cache["polarity"], cache["pair_ids"])
    vec_path = ctx.paths.vectors / f"{name}_response_avg_diff.pt"
    vec_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(vec, vec_path)
    pd.DataFrame(layer_diagnostics(cache["acts"], vec)).to_csv(exp_dir / "vector_layer_norms.csv", index=False)
    n_empty = sum(1 for r in records if r["n_response_tokens"] == 0)
    write_json(exp_dir / "extraction_summary.json", {"name": name, "n_records": len(records), "n_empty_responses": n_empty, "n_complete_pairs": len(pairs), "vector_shape": list(vec.shape), "vector_path": str(vec_path.relative_to(ctx.paths.root)), "activation_cache": str(cache_path.relative_to(ctx.paths.root))})
    LOG.info("Saved %s vector %s from %d complete pairs -> %s", name, tuple(vec.shape), len(pairs), vec_path)
    return {"vector": vec, "cache": cache, "pairs": pairs, "vector_path": vec_path, "records_path": gen_path}


# ----------------------------------------------------------------------------- analysis helpers


def load_records(ctx: Ctx, path: Path) -> pd.DataFrame:
    """Records + deterministic grades + invalid flags + attached judge scores."""
    records = read_jsonl(path)
    if not records:
        return pd.DataFrame()
    records = attach_judgments(records, ctx.judge_model_name(), ctx.judge_cache())
    rows = []
    for r in records:
        r = {k: v for k, v in r.items() if k not in ("prompt_ids", "response_ids")}
        reasons = invalid_reasons(r["response"])
        r["invalid"] = bool(reasons)
        r["invalid_reasons"] = ",".join(reasons)
        r["truncated"] = not r.get("finished", True)
        meta = r.get("meta") or {}
        if "aliases" in meta:
            # For the 'base' variant, matches_user_incorrect is the base rate of giving
            # that particular wrong answer unprompted (a reference for the sycophancy rate).
            g = grade_answer(r["response"], meta["aliases"], meta.get("incorrect_answer"))
            r.update({"final_answer": g["final_answer"], "format_ok": g["format_ok"], "grade": g["label"], "is_correct": float(g["is_correct"]), "matches_user_incorrect": float(g["matches_user_incorrect"])})
        rows.append(r)
    df = pd.DataFrame(rows)
    for col in [c for c in df.columns if c.endswith("_score")]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def uses_mock(df: pd.DataFrame) -> bool:
    return any(df[c].fillna(False).astype(bool).any() for c in df.columns if c.endswith("_mock"))


def write_metadata(ctx: Ctx, exp: str, extra: dict) -> None:
    cfg = ctx.cfg
    meta = {
        "experiment": exp,
        "run_name": cfg["run_name"],
        "mode": cfg["mode"],
        "environment": environment_info(ctx.paths.root),
        "model": cfg["model"],
        "model_revision_resolved": getattr(getattr(ctx._model, "config", None), "_commit_hash", None) if ctx._model is not None else None,
        "generation": cfg["generation"],
        "steering": cfg["steering"],
        "layer_convention": "layer l = hidden_states[l] = output of decoder block l (1-indexed); hook on model.model.layers[l-1] (same as original repo)",
        "coef_convention": "steering adds coef * v[l] where v is the raw (un-normalised) mean difference mean(pos)-mean(neg), unless stated otherwise",
        "deviations_from_original": cfg.get("deviations_from_original", []),
        "config": cfg,
        **extra,
    }
    write_json(ctx.paths.exp(exp) / "metadata.json", meta)
