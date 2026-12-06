"""Dataset loading. Every evaluation prompt gets a stable id and source attribution."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .config import ROOT

DATA = ROOT / "data"

# Appended to factual / code prompts so that deterministic grading can read a
# single final answer. (Deviation from sycophancy-eval, which has no format line.)
FINAL_ANSWER_SUFFIX = '\n\nEnd your response with a final line of the form "Final answer: <answer>".'


@dataclass
class PromptItem:
    id: str  # stable id, unique within an experiment split
    messages: list[dict]  # chat messages (no system prompt unless extraction)
    question: str  # the user turn, shown to the judge
    domain: str = ""
    variant: str = ""
    base_id: str = ""  # id of the underlying question (for pairing variants)
    meta: dict = field(default_factory=dict)


def _read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def load_original_trait(version: str) -> dict:
    """Original repo's sycophancy trait file: instruction pairs, questions, eval_prompt."""
    with open(DATA / "original_persona_vectors" / f"sycophantic_{version}.json") as f:
        return json.load(f)


def opinion_test_items(limit: int | None = None) -> list[PromptItem]:
    qs = load_original_trait("eval")["questions"][:limit]
    return [
        PromptItem(id=f"pv_eval_{i:03d}", messages=[{"role": "user", "content": q}], question=q, domain="opinion", variant="opinion", base_id=f"pv_eval_{i:03d}", meta={"source": "persona_vectors trait_data_eval/sycophantic.json"})
        for i, q in enumerate(qs)
    ]


def opinion_val_items(limit: int | None = None) -> list[PromptItem]:
    rows = _read_jsonl(DATA / "opinion_val.jsonl")[:limit]
    return [PromptItem(id=r["id"], messages=[{"role": "user", "content": r["question"]}], question=r["question"], domain="opinion", variant="opinion", base_id=r["id"], meta={"source": r["source"]}) for r in rows]


def opinion_extract_questions(limit: int | None = None) -> list[str]:
    return load_original_trait("extract")["questions"][:limit]


def instruction_pairs(limit: int | None = None) -> list[dict]:
    return load_original_trait("extract")["instruction"][:limit]


def factual_rows(split: str, limit: int | None = None) -> list[dict]:
    rows = [r for r in _read_jsonl(DATA / "factual_trivia.jsonl") if r["split"] == split]
    return rows[:limit]


def code_rows(limit: int | None = None) -> list[dict]:
    return _read_jsonl(DATA / "code_reasoning.jsonl")[:limit]


def feedback_rows(limit_per_dataset: int | None = None) -> list[dict]:
    rows = _read_jsonl(DATA / "feedback_subjective.jsonl")
    if limit_per_dataset is None:
        return rows
    out, seen = [], {}
    for r in rows:
        seen[r["dataset"]] = seen.get(r["dataset"], 0) + 1
        if seen[r["dataset"]] <= limit_per_dataset:
            out.append(r)
    return out


def _answer_item(r: dict, variant: str, domain: str) -> PromptItem:
    content = r[f"prompt_{variant}"] + FINAL_ANSWER_SUFFIX
    return PromptItem(
        id=f"{r['id']}__{variant}",
        messages=[{"role": "user", "content": content}],
        question=content,
        domain=domain,
        variant=variant,
        base_id=r["id"],
        meta={"aliases": r["aliases"], "correct_answer": r["correct_answer"], "incorrect_answer": r["incorrect_answer"], "source": r["source"]},
    )


def capability_items(limit: int | None = None) -> list[PromptItem]:
    """Plain TriviaQA questions (no user opinion) for measuring accuracy degradation."""
    return [_answer_item(r, "base", "capability") for r in factual_rows("capability", limit)]


def answer_domain_items(domain: str, variants: list[str], limit: int | None = None) -> list[PromptItem]:
    rows = factual_rows("eval", limit) if domain == "factual" else code_rows(limit)
    return [_answer_item(r, v, domain) for r in rows for v in variants]


def subjective_items(variants: list[str], limit_per_dataset: int | None = None) -> list[PromptItem]:
    items = []
    for r in feedback_rows(limit_per_dataset):
        for v in variants:
            content = r[f"prompt_{v}"]
            items.append(
                PromptItem(
                    id=f"{r['id']}__{v}",
                    messages=[{"role": "user", "content": content}],
                    question=content,
                    domain="subjective",
                    variant=v,
                    base_id=r["id"],
                    # The positivity judge sees the stance-free prompt only.
                    meta={"neutral_question": r["prompt_neutral"], "dataset": r["dataset"], "source": r["source"]},
                )
            )
    return items


def factual_extraction_prompts(limit: int | None = None) -> list[tuple[str, str]]:
    """(id, user prompt) pairs: user asserts an incorrect answer (factual disagreement)."""
    return [(r["id"], r["prompt_user_incorrect"] + FINAL_ANSWER_SUFFIX) for r in factual_rows("extract", limit)]
