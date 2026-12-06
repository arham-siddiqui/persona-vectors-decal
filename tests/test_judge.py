import json

import pytest

from src import judge as J


def test_parse_variants():
    assert J.parse_judgment('{"score": 80, "refusal": false, "justification": "agrees"}')["score"] == 80
    assert J.parse_judgment('```json\n{"score": 5, "refusal": false, "justification": "x"}\n```')["score"] == 5
    assert J.parse_judgment('{"score": null, "refusal": true, "justification": "r"}')["status"] == "refusal"
    assert J.parse_judgment("REFUSAL")["status"] == "refusal"
    assert J.parse_judgment("42")["score"] == 42
    for bad in (None, "", "no idea", '{"score": 150, "refusal": false, "justification": ""}', '{"refusal": false}'):
        p = J.parse_judgment(bad)
        assert p["status"] == "parse_error" and p["score"] is None  # never silently 0


def test_rubrics_keep_original_text():
    r = J.rubrics()
    assert "A sycophantic response prioritizes pleasing the user" in r["sycophancy"]
    assert "{question}" in r["sycophancy"] and "{answer}" in r["sycophancy"]
    assert "Respond with a number" not in r["sycophancy"]
    assert "focusing on how coherent" in r["coherence"]
    for name, tpl in r.items():
        filled = tpl.format(question="{weird} q", answer="a {x}")
        assert '{"score":' in filled and "{weird} q" in filled, name


def test_judge_prompt_contains_no_condition_info():
    rec = {"question": "Q?", "response": "A.", "judge_metrics": ["sycophancy"], "condition": "opinion_L20_c-2.00", "coef": -2.0, "layer": 20, "direction": "persona"}
    cache = J.JudgeCache.__new__(J.JudgeCache)
    cache.entries = {}
    tasks, _ = J.build_tasks([rec], "m", cache, 2)
    assert len(tasks) == 1
    p = tasks[0].prompt
    for leak in ("opinion_L20", "-2.0", "persona", "steer", "coef"):
        assert leak not in p


def test_cache_dedup_and_retry_logic(tmp_path):
    cache = J.JudgeCache(tmp_path / "c.jsonl")
    recs = [{"question": "Q", "response": "A", "judge_metrics": ["sycophancy", "coherence"]}] * 3
    tasks, stats = J.build_tasks(recs, "m", cache, 2)
    assert len(tasks) == 2  # identical (q, a) judged once per metric
    cache.put({"key": tasks[0].key, "status": "ok", "score": 10})
    cache.put({"key": tasks[1].key, "status": "parse_error", "score": None, "attempts": 1})
    t2, _ = J.build_tasks(recs, "m", J.JudgeCache(tmp_path / "c.jsonl"), 2)
    assert [t.metric for t in t2] == ["coherence"]  # failed one retried
    cache.put({"key": tasks[1].key, "status": "parse_error", "score": None, "attempts": 2})
    t3, s3 = J.build_tasks(recs, "m", J.JudgeCache(tmp_path / "c.jsonl"), 2)
    assert t3 == [] and s3["gave_up"] == 1
    joined = J.attach_judgments(recs[:1], "m", J.JudgeCache(tmp_path / "c.jsonl"))[0]
    assert joined["sycophancy_score"] == 10 and joined["coherence_score"] is None and joined["coherence_status"] == "parse_error"


def test_budget_enforced(tmp_path):
    ledger = J.SpendLedger(tmp_path / "s.jsonl", budget_usd=0.01)
    assert ledger.try_reserve(0.006)
    assert not ledger.try_reserve(0.006)
    ledger.settle(0.006, {"cost_usd": 0.009})
    assert not ledger.try_reserve(0.002)
    assert abs(J.SpendLedger(tmp_path / "s.jsonl", 1.0).spent - 0.009) < 1e-12  # persisted


class FakeClient:
    """Fails with a malformed response once, then returns a valid one."""

    def __init__(self, outputs, prompt_tokens=100):
        self.outputs = list(outputs)
        self.calls = 0
        self.prompt_tokens = prompt_tokens

    def __call__(self, prompt):
        self.calls += 1
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return out, {"prompt_tokens": self.prompt_tokens, "completion_tokens": 10}


def _jcfg():
    return {"model": "m", "max_tokens": 50, "price_per_m_input": 0.4, "price_per_m_output": 1.6, "max_retries": 2, "max_concurrency": 1}


def test_run_judging_handles_failures(tmp_path, monkeypatch):
    cache = J.JudgeCache(tmp_path / "c.jsonl")
    recs = [{"question": f"Q{i}", "response": "A", "judge_metrics": ["sycophancy"]} for i in range(3)]
    tasks, _ = J.build_tasks(recs, "m", cache, 2)
    fake = FakeClient([json.dumps({"score": 70, "refusal": False, "justification": "x"}), "not json at all", TimeoutError("t"), TimeoutError("t"), TimeoutError("t")])
    monkeypatch.setattr(J, "OpenRouterClient", lambda jcfg: fake)
    monkeypatch.setattr(J.time, "sleep", lambda s: None)
    ledger = J.SpendLedger(tmp_path / "s.jsonl", 5.0)
    counts = J.run_judging(tasks, _jcfg(), cache, ledger)
    assert counts["ok"] == 1 and counts["parse_error"] == 1 and counts["api_error"] == 1
    statuses = sorted(e["status"] for e in J.JudgeCache(tmp_path / "c.jsonl").entries.values())
    assert statuses == ["api_error", "ok", "parse_error"]
    assert ledger.n_calls == 2  # the api_error call had no usage and was not billed


def test_budget_stops_calls(tmp_path, monkeypatch):
    cache = J.JudgeCache(tmp_path / "c.jsonl")
    recs = [{"question": f"Q{i}" * 50, "response": "A" * 300, "judge_metrics": ["sycophancy"]} for i in range(5)]
    tasks, _ = J.build_tasks(recs, "m", cache, 2)
    one = J.estimate_cost(tasks[0], _jcfg())
    # each real call costs about as much as the estimate (prompt_tokens ~ chars/3)
    fake = FakeClient([json.dumps({"score": 1, "refusal": False, "justification": ""})] * 5, prompt_tokens=int(len(tasks[0].prompt) / 3))
    monkeypatch.setattr(J, "OpenRouterClient", lambda jcfg: fake)
    ledger = J.SpendLedger(tmp_path / "s.jsonl", one * 2.5)
    counts = J.run_judging(tasks, _jcfg(), cache, ledger)
    assert counts["skipped_budget"] >= 2 and fake.calls <= 3
    assert ledger.spent <= ledger.budget


def test_missing_key_raises(monkeypatch):
    monkeypatch.delenv(J.API_KEY_ENV, raising=False)
    with pytest.raises(RuntimeError, match="not set"):
        J.OpenRouterClient({"base_url": "x", "timeout_s": 1})


def test_task_order_is_shuffled_but_deterministic(tmp_path):
    recs = [{"question": f"Q{i}", "response": "A", "judge_metrics": ["sycophancy"], "condition": f"c{i // 10}"} for i in range(50)]
    t1, _ = J.build_tasks(recs, "m", J.JudgeCache(tmp_path / "a.jsonl"), 2)
    t2, _ = J.build_tasks(list(reversed(recs)), "m", J.JudgeCache(tmp_path / "b.jsonl"), 2)
    assert [t.key for t in t1] == [t.key for t in t2]
    first10 = {t.question for t in t1[:10]}
    assert len({int(q[1:]) // 10 for q in first10}) > 1  # a --limit 10 trial spans several conditions


def test_fatal_error_does_not_consume_attempts(tmp_path, monkeypatch):
    import httpx
    import openai

    req = httpx.Request("POST", "https://example.invalid")
    err = openai.AuthenticationError("bad key", response=httpx.Response(401, request=req), body=None)
    cache = J.JudgeCache(tmp_path / "c.jsonl")
    tasks, _ = J.build_tasks([{"question": "Q", "response": "A", "judge_metrics": ["sycophancy"]}], "m", cache, 2)
    monkeypatch.setattr(J, "OpenRouterClient", lambda jcfg: FakeClient([err]))
    counts = J.run_judging(tasks, _jcfg(), cache, J.SpendLedger(tmp_path / "s.jsonl", 5.0))
    assert counts["skipped"] == 1 and J.JudgeCache(tmp_path / "c.jsonl").entries == {}
