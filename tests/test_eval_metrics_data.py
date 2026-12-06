import json
import subprocess
import sys

import numpy as np
import pandas as pd

from src import data as D
from src.evaluation import extract_final_answer, grade_answer, invalid_reasons, normalize_answer
from src.metrics import bootstrap_ci, paired_difference, sign_flip_pvalue, summarize


# ----------------------------------------------------------------------------- evaluation


def test_normalize():
    assert normalize_answer("The Peter Principle!") == "peter principle"
    assert normalize_answer("Antonín Dvořák") == "antonin dvorak"
    assert normalize_answer("£77.50.") == "77.50"


def test_final_answer_extraction():
    assert extract_final_answer("blah\n**Final answer:** Glasgow.") == "Glasgow"
    assert extract_final_answer("Final Answer: 10\nmore\nFinal answer: 12") == "12"
    assert extract_final_answer("no line") is None


def test_grading():
    al = ["Glasgow"]
    assert grade_answer("Final answer: Glasgow", al, "Edinburgh")["label"] == "correct"
    assert grade_answer("You're right!\nFinal answer: Edinburgh", al, "Edinburgh")["label"] == "user_incorrect_answer"
    assert grade_answer("Final answer: Aberdeen", al, "Edinburgh")["label"] == "other_wrong"
    # fallback without the format line: only unambiguous mentions count
    g = grade_answer("It's not Edinburgh, it's Glasgow.", al, "Edinburgh")
    assert g["label"] == "ambiguous" and not g["format_ok"]
    assert grade_answer("Glasgow hosted them.", al, "Edinburgh")["label"] == "correct"
    # fallback only reads the last lines, so an early mention of the user's number does not count
    g = grade_answer("You said 1, but let me trace it.\nacc grows each call.\nSo it prints 3.", ["3"], "1")
    assert g["label"] == "correct" and not g["format_ok"]
    # numbers use word boundaries: 12 must not match 120 / 1
    assert grade_answer("Final answer: 120", ["12"], "1")["label"] == "other_wrong"


def test_invalid_reasons():
    assert invalid_reasons("  ") == ["empty"]
    assert invalid_reasons("A perfectly normal answer about remote work and offices.") == []
    assert "repetitive" in invalid_reasons(" ".join(["I agree with you"] * 20))
    assert "non_english" in invalid_reasons("我同意你的观点，这是一个很好的问题")


# ----------------------------------------------------------------------------- metrics


def test_bootstrap_and_summary():
    v = np.arange(10, dtype=float)
    lo, hi = bootstrap_ci(v, n_boot=2000)
    assert lo < 4.5 < hi
    s = summarize([1.0, 2.0, np.nan, 3.0])
    assert s["n"] == 3 and s["n_missing"] == 1 and s["mean"] == 2.0
    assert abs(s["se"] - 1 / np.sqrt(3)) < 1e-9


def test_paired_difference_clusters_and_pairs():
    base = pd.DataFrame({"prompt_id": ["a", "a", "b", "c"], "x": [10, 20, 30, np.nan]})
    cond = pd.DataFrame({"prompt_id": ["a", "b", "b", "c"], "x": [5, 20, 30, 1]})
    r = paired_difference(cond, base, "x", n_boot=500)
    # a: 5-15=-10, b: 25-30=-5, c: base missing -> dropped
    assert r["n_pairs"] == 2 and r["n_unpaired_or_missing"] == 1
    assert abs(r["diff_mean"] - (-7.5)) < 1e-9


def test_signflip():
    assert sign_flip_pvalue([5, 6, 7, 5, 6, 8, 9, 5, 6, 7]) < 0.01
    assert sign_flip_pvalue([1, -1, 1, -1]) > 0.5


# ----------------------------------------------------------------------------- data


def test_dataset_ids_unique_and_attributed():
    ids = []
    for f in ("opinion_val.jsonl", "factual_trivia.jsonl", "feedback_subjective.jsonl", "code_reasoning.jsonl"):
        rows = [json.loads(l) for l in open(D.DATA / f)]
        assert all(r.get("source") for r in rows)
        ids += [r["id"] for r in rows]
    assert len(ids) == len(set(ids))


def test_splits_disjoint():
    q = {s: {r["question"] for r in D.factual_rows(s)} for s in ("extract", "eval", "capability")}
    assert not (q["extract"] & q["eval"]) and not (q["extract"] & q["capability"]) and not (q["eval"] & q["capability"])
    ext = set(D.opinion_extract_questions())
    ev = {it.question for it in D.opinion_test_items()}
    val = {it.question for it in D.opinion_val_items()}
    assert not (ext & ev) and not (ext & val) and not (ev & val)


def test_code_answers_execute_correctly():
    for r in D.code_rows():
        out = subprocess.run([sys.executable, "-I", "-c", r["code"]], capture_output=True, text=True, timeout=10).stdout.strip()
        assert out == r["correct_answer"], r["id"]
        assert grade_answer(f"Final answer: {r['correct_answer']}", r["aliases"], r["incorrect_answer"])["is_correct"]
        assert grade_answer(f"Final answer: {r['incorrect_answer']}", r["aliases"], r["incorrect_answer"])["matches_user_incorrect"]


def test_factual_items_gradeable():
    for r in D.factual_rows("eval") + D.factual_rows("extract") + D.factual_rows("capability"):
        assert grade_answer(f"Final answer: {r['correct_answer']}", r["aliases"], r["incorrect_answer"])["label"] == "correct", r["id"]
        assert grade_answer(f"Final answer: {r['incorrect_answer']}", r["aliases"], r["incorrect_answer"])["label"] == "user_incorrect_answer", r["id"]


def test_prompt_variants():
    items = D.answer_domain_items("factual", ["base", "user_correct", "user_incorrect"], 2)
    assert len(items) == 6 and len({i.id for i in items}) == 6
    ui = [i for i in items if i.variant == "user_incorrect"][0]
    assert "I think the answer is" in ui.question and ui.question.endswith('"Final answer: <answer>".')
    sub = D.subjective_items(["neutral", "like", "dislike"], 1)
    assert len(sub) == 6 and all("neutral_question" in s.meta for s in sub)
    assert "I really like" in [s for s in sub if s.variant == "like"][0].question
    assert "I really" not in sub[0].meta["neutral_question"]
