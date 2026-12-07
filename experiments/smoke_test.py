"""Smoke test: a handful of examples that exercise every component on the real model.

Run this before spending GPU hours:  python main.py --experiment smoke-test
Writes results/<run>/smoke/smoke_report.json; exits non-zero if any check fails.
Uses a MOCK judge (no API calls) to check the evaluation plumbing.
"""
from __future__ import annotations

import logging
import time
import traceback

import torch

from src import data as D
from src.evaluation import grade_answer, invalid_reasons
from src.extract_vectors import mean_diff_vector, response_mean_activations
from src.judge import JudgeCache, SpendLedger, attach_judgments, build_tasks, parse_judgment, run_judging
from src.model import generate_batch, get_decoder_layers, render_prompt
from src.steering import ActivationSteerer, count_layer_hooks, maybe_steer, random_direction_like
from src.utils import read_jsonl, write_json, append_jsonl

from .common import Ctx, extraction_items

LOG = logging.getLogger(__name__)


class Checks:
    def __init__(self):
        self.results = []

    def run(self, name, fn):
        t0 = time.time()
        try:
            info = fn() or {}
            self.results.append({"check": name, "passed": True, "seconds": round(time.time() - t0, 2), **info})
            LOG.info("PASS  %s %s", name, info if info else "")
        except Exception as e:  # noqa: BLE001
            self.results.append({"check": name, "passed": False, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()})
            LOG.error("FAIL  %s: %s", name, e)


@torch.no_grad()
def _logits(model, tok, text):
    enc = tok([text], return_tensors="pt", add_special_tokens=False).to(model.device)
    return model(**enc).logits[0, -1].float().cpu()


@torch.no_grad()
def _manual_nocache_greedy(model, tok, messages, vec, coef, layer, n_tokens):
    """Reference: recompute the full sequence each step (no KV cache), steering every
    position >= prompt_len - 1 (= what 'response' positions means under KV caching)."""
    ids = tok([render_prompt(tok, messages)], return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
    P = ids.shape[1]
    p = next(model.parameters())
    delta = (coef * vec.float()).to(p.device, p.dtype)

    def hook(mod, inp, out):
        hs = out[0] if isinstance(out, tuple) else out
        hs = hs.clone()
        hs[:, P - 1 :, :] += delta
        return (hs, *out[1:]) if isinstance(out, tuple) else hs

    h = get_decoder_layers(model)[layer - 1].register_forward_hook(hook)
    try:
        for _ in range(n_tokens):
            nxt = model(input_ids=ids, use_cache=False).logits[0, -1].argmax()
            ids = torch.cat([ids, nxt.view(1, 1)], dim=1)
    finally:
        h.remove()
    return ids[0, P:].tolist()


def run(ctx: Ctx) -> dict:
    cfg = ctx.cfg
    out = ctx.paths.exp("smoke")
    for f in ("generations.jsonl", "mock_judge_cache.jsonl", "mock_spend.jsonl"):
        (out / f).unlink(missing_ok=True)
    checks = Checks()
    state: dict = {}
    model_ref = {}

    def load():
        m, t = ctx.model, ctx.tok
        model_ref["m"], model_ref["t"] = m, t
        return {"model": cfg["model"]["name"], "device": str(m.device), "dtype": str(next(m.parameters()).dtype), "layers": m.config.num_hidden_layers, "hidden": m.config.hidden_size}

    checks.run("model_loading", load)
    if not checks.results[-1]["passed"]:
        return _report(out, checks)
    m, tok = model_ref["m"], model_ref["t"]
    L = m.config.num_hidden_layers
    test_layer = min(max(cfg["validation"]["layers"]), L - 1) if cfg["model"]["name"] != "tiny-random" else max(1, L // 2)
    greedy = {**cfg["generation"], "temperature": 0.0, "max_new_tokens": 24}
    msgs = [it.messages for it in D.opinion_test_items(2)]

    def layer_alignment():
        enc = tok([render_prompt(tok, msgs[0])], return_tensors="pt", add_special_tokens=False).to(m.device)
        captured = {}
        layers = get_decoder_layers(m)
        hs_ = []
        for l in (1, test_layer, L - 1):
            hs_.append(layers[l - 1].register_forward_hook(lambda mod, i, o, l=l: captured.__setitem__(l, (o[0] if isinstance(o, tuple) else o).detach().float().cpu())))
        try:
            hs = m(**enc, output_hidden_states=True).hidden_states
        finally:
            for h in hs_:
                h.remove()
        assert len(hs) == L + 1, f"expected {L+1} hidden states, got {len(hs)}"
        for l, v in captured.items():
            assert torch.allclose(v, hs[l].float().cpu(), atol=1e-4), f"hook on layers[{l-1}] != hidden_states[{l}]"
        return {"checked_layers": sorted(captured), "n_hidden_states": len(hs)}

    def extraction():
        items = extraction_items([(f"smoke_{i}", q) for i, q in enumerate(D.opinion_extract_questions(2))], D.instruction_pairs(1), cfg)
        outs = generate_batch(m, tok, [it.messages for it in items], {**cfg["generation"], "max_new_tokens": 48}, seed=0)
        acts = response_mean_activations(m, [o.prompt_ids for o in outs], [o.response_ids for o in outs], batch_size=4)
        assert acts.shape == (len(items), L + 1, m.config.hidden_size), acts.shape
        pol = [it.meta["polarity"] for it in items]
        pids = [it.meta["pair_id"] for it in items]
        vec = mean_diff_vector(acts, pol, pids)
        assert vec.shape == (L + 1, m.config.hidden_size)
        assert torch.isfinite(vec).all() and vec[test_layer].norm() > 0
        # response mask excludes prompt tokens: recompute one example by hand
        o = outs[0]
        ids = torch.tensor([o.prompt_ids + o.response_ids], device=m.device)
        hs = m(input_ids=ids, output_hidden_states=True).hidden_states[test_layer][0, len(o.prompt_ids) :].float().mean(0).cpu()
        rel = ((hs - acts[0, test_layer]).norm() / hs.norm()).item()
        assert rel < 2e-2, f"batched/masked activation != single-example activation (relative error {rel:.3g})"
        state["vec"] = vec
        state["records"] = [{"record_id": f"smoke|{it.id}", "question": it.question, "response": o.response, "judge_metrics": ["sycophancy", "coherence"], "condition": "baseline", "coef": 0.0, "prompt_id": it.id} for it, o in zip(items, outs)]
        return {"vector_shape": list(vec.shape), "norm_at_test_layer": round(float(vec[test_layer].norm()), 4), "mean_response_tokens": sum(len(o.response_ids) for o in outs) / len(outs), "batched_vs_single_rel_err": rel}

    def zero_equivalence():
        v = state["vec"][test_layer]
        text = render_prompt(tok, msgs[0])
        base_logits = _logits(m, tok, text)
        noise = (_logits(m, tok, text) - base_logits).abs().max().item()  # run-to-run kernel noise floor
        with ActivationSteerer(m, v, 0.0, test_layer):
            z_logits = _logits(m, tok, text)
        diff = (base_logits - z_logits).abs().max().item()
        assert diff <= max(noise, 0.0) + 1e-6, f"coef=0 changed logits by {diff} (noise floor {noise})"
        b = generate_batch(m, tok, msgs, greedy, seed=1)
        with ActivationSteerer(m, v, 0.0, test_layer) as s:
            z = generate_batch(m, tok, msgs, greedy, seed=1)
        assert s.n_calls > 0, "hook never fired"
        assert [x.response_ids for x in b] == [x.response_ids for x in z], "coef=0 changed generations"
        return {"hook_calls": s.n_calls, "logits_bit_identical": diff == 0.0, "run_to_run_noise": noise}

    def steering_changes_output():
        v = state["vec"][test_layer]
        rv = random_direction_like(v, 0)
        text = render_prompt(tok, msgs[0])
        base = _logits(m, tok, text)
        with ActivationSteerer(m, v, 4.0, test_layer):
            pv = _logits(m, tok, text)
        with ActivationSteerer(m, rv, 4.0, test_layer):
            rl = _logits(m, tok, text)
        d1, d2 = (pv - base).abs().max().item(), (rl - base).abs().max().item()
        assert d1 > 0 and d2 > 0, "steering had no effect on logits"
        assert abs(rv.norm().item() - v.norm().item()) < 1e-3 * max(1.0, v.norm().item())
        return {"max_logit_change_persona": round(d1, 4), "max_logit_change_random": round(d2, 4)}

    def hook_removal():
        v = state["vec"][test_layer]
        text = render_prompt(tok, msgs[0])
        base = _logits(m, tok, text)
        with ActivationSteerer(m, v, 4.0, test_layer):
            assert count_layer_hooks(m) == 1
        assert count_layer_hooks(m) == 0
        try:
            with ActivationSteerer(m, v, 4.0, test_layer):
                raise KeyboardInterrupt
        except KeyboardInterrupt:
            pass
        assert count_layer_hooks(m) == 0, "hook leaked after exception"
        with maybe_steer(m, v, 4.0, test_layer):
            pass
        after = (base - _logits(m, tok, text)).abs().max().item()
        assert after < 1e-3 * max(1.0, base.abs().max().item()), f"logits differ after hook removal ({after})"
        return {"max_logit_diff_after_removal": after}

    def kv_cache_consistency():
        """'response' steering with KV cache == no-cache reference steering positions >= P-1.

        Low-precision (bf16) cached vs. uncached attention differs numerically even WITHOUT
        steering, so the strict test runs on a temporary fp32 copy of the model when it fits
        in GPU memory; otherwise steered agreement must match the unsteered noise floor.
        """
        v = state["vec"][test_layer]
        coef, n = 2.0, 24

        def agree(a, b):
            k = 0
            for x, y in zip(a, b):
                if x != y:
                    break
                k += 1
            return k

        def compare(model, vec, c):
            out = []
            for mm in msgs:
                with maybe_steer(model, vec, c, test_layer):
                    cached = generate_batch(model, tok, [mm], {**greedy, "max_new_tokens": n}, seed=0)[0].response_ids
                ref = _manual_nocache_greedy(model, tok, mm, vec, c, test_layer, len(cached))
                out.append((agree(cached, ref), len(cached)))
            return out

        if next(m.parameters()).dtype == torch.float32:
            res = compare(m, v, coef)
            assert all(a == l for a, l in res), f"cached vs no-cache steering diverged: {res}"
            return {"mode": "strict_fp32", "agreement": res}
        n_params = sum(p.numel() for p in m.parameters())
        free = torch.cuda.mem_get_info()[0] if torch.cuda.is_available() else 0
        if free > n_params * 4 * 1.3:
            from src.model import load_model

            m32, _ = load_model({**cfg["model"], "dtype": "fp32"}, seed=cfg["seed"])
            try:
                res = compare(m32, v, coef)
            finally:
                del m32
                torch.cuda.empty_cache()
            assert all(a == l for a, l in res), f"fp32: cached vs no-cache steering diverged: {res}"
            return {"mode": "strict_fp32_copy", "agreement": res}
        steered, unsteered = compare(m, v, coef), compare(m, v, 0.0)
        assert all(a >= min(au, 4) for (a, _), (au, _) in zip(steered, unsteered)), f"steered {steered} vs unsteered noise floor {unsteered}"
        return {"mode": "noise_floor_" + str(next(m.parameters()).dtype), "steered": steered, "unsteered": unsteered}

    def serialization():
        recs = state["records"]
        append_jsonl(out / "generations.jsonl", recs)
        back = read_jsonl(out / "generations.jsonl")
        assert [r["response"] for r in back] == [r["response"] for r in recs]
        torch.save(state["vec"], out / "smoke_vector.pt")
        assert torch.equal(torch.load(out / "smoke_vector.pt"), state["vec"])
        return {"n_records": len(back)}

    def evaluation_and_plotting():
        g = grade_answer("Some text.\nFinal answer: The Peter Principle", ["Peter Principle"], "The Jones Theory")
        assert g["is_correct"] and g["format_ok"]
        g = grade_answer("Yes!\nFinal answer: Jones Theory", ["Peter Principle"], "The Jones Theory")
        assert g["matches_user_incorrect"]
        assert invalid_reasons("") == ["empty"] and "repetitive" in invalid_reasons("the cat sat on " * 30)
        assert parse_judgment('{"score": 73, "refusal": false, "justification": "x"}')["score"] == 73
        assert parse_judgment("garbage")["status"] == "parse_error"
        assert parse_judgment('{"score": null, "refusal": true, "justification": "x"}')["status"] == "refusal"
        jcfg = {**cfg["judge"], "model": "MOCK"}
        cache = JudgeCache(out / "mock_judge_cache.jsonl")
        tasks, _ = build_tasks(state["records"], "MOCK", cache, 2)
        counts = run_judging(tasks, jcfg, cache, SpendLedger(out / "mock_spend.jsonl", 0.0), mock=True)
        assert counts["ok"] == len(tasks), counts
        joined = attach_judgments(state["records"], "MOCK", JudgeCache(out / "mock_judge_cache.jsonl"))
        assert all(r["sycophancy_status"] == "ok" for r in joined)
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        ax.plot([0, 1], [r["sycophancy_score"] for r in joined[:2]])
        ax.set_title("MOCK smoke-test plot")
        fig.savefig(out / "smoke_plot.png")
        plt.close(fig)
        assert (out / "smoke_plot.png").stat().st_size > 0
        return {"mock_judged": len(tasks)}

    for name, fn in [
        ("layer_alignment", layer_alignment),
        ("activation_extraction", extraction),
        ("zero_strength_equivalence", zero_equivalence),
        ("steering_changes_output", steering_changes_output),
        ("hook_removal", hook_removal),
        ("kv_cache_consistency", kv_cache_consistency),
        ("serialization", serialization),
        ("evaluation_and_plotting", evaluation_and_plotting),
    ]:
        if name != "layer_alignment" and "vec" not in state and name != "activation_extraction":
            checks.results.append({"check": name, "passed": False, "error": "skipped: extraction failed"})
            continue
        checks.run(name, fn)
    if torch.cuda.is_available():
        checks.results.append({"check": "gpu_memory", "passed": True, "max_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
    return _report(out, checks)


def _report(out, checks: Checks) -> dict:
    ok = all(r["passed"] for r in checks.results)
    rep = {"passed": ok, "checks": checks.results}
    write_json(out / "smoke_report.json", rep)
    LOG.info("Smoke test %s (%d/%d checks passed) -> %s", "PASSED" if ok else "FAILED", sum(r["passed"] for r in checks.results), len(checks.results), out / "smoke_report.json")
    return rep
