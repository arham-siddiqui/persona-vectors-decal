"""Residual-stream activation extraction and mean-difference persona vectors.

Follows `generate_vec.py` in safety-research/persona_vectors (Chen et al., 2025;
Apache-2.0): run the model on [prompt + generated response], average the
hidden states over *response* token positions for every layer, and take
mean(pos) - mean(neg). The result has shape [num_layers + 1, hidden]
(index 0 = embeddings), the same layout as the original
`<trait>_response_avg_diff.pt`.

Differences from the original (also listed in configs/default.yaml):
* We concatenate the exact prompt token ids and generated token ids instead of
  re-tokenising decoded text, so the prompt/response boundary is exact.
* Activations are computed in batches with right padding and an explicit
  response mask (padding and system/user/template tokens are excluded).
* Per-example activations are cached so vectors for arbitrary subsets of
  contrastive pairs (Exp. 2) can be built without touching the GPU.
* The original keeps only pairs where judge(pos) >= 50, judge(neg) < 50 and
  coherence >= 50 for both. That requires API calls between generation and
  extraction; here no filtering is applied, and the filter's effect is reported
  afterwards from cached activations (replication extraction_filter_diagnostic).
"""
from __future__ import annotations

import logging
from pathlib import Path

import torch
from tqdm import tqdm

LOG = logging.getLogger(__name__)


def a_or_an(word: str) -> str:
    return "an" if word[0].lower() in "aeiou" else "a"


def persona_system_prompt(assistant_name: str, instruction: str) -> str:
    # Identical to the original: f"You are {a_or_an(name)} {name} assistant. {instruction}"
    return f"You are {a_or_an(assistant_name)} {assistant_name} assistant. {instruction}"


@torch.no_grad()
def response_mean_activations(model, prompt_ids: list[list[int]], response_ids: list[list[int]], batch_size: int = 8) -> torch.Tensor:
    """Mean residual-stream activation over response tokens, for every layer.

    Returns float32 tensor [N, num_layers + 1, hidden]. Rows whose response is
    empty are NaN (callers must drop them).
    """
    assert len(prompt_ids) == len(response_ids)
    n_layers = model.config.num_hidden_layers
    hidden = model.config.hidden_size
    out = torch.full((len(prompt_ids), n_layers + 1, hidden), float("nan"), dtype=torch.float32)
    order = sorted(range(len(prompt_ids)), key=lambda i: len(prompt_ids[i]) + len(response_ids[i]))
    pad_id = getattr(model.config, "pad_token_id", None) or 0
    for start in tqdm(range(0, len(order), batch_size), desc="activations", leave=False):
        idx = [i for i in order[start : start + batch_size] if len(response_ids[i]) > 0]
        if not idx:
            continue
        seqs = [prompt_ids[i] + response_ids[i] for i in idx]
        T = max(len(s) for s in seqs)
        input_ids = torch.full((len(idx), T), pad_id, dtype=torch.long)
        attn = torch.zeros((len(idx), T), dtype=torch.long)
        resp_mask = torch.zeros((len(idx), T), dtype=torch.bool)
        for r, i in enumerate(idx):
            s = seqs[r]
            input_ids[r, : len(s)] = torch.tensor(s)
            attn[r, : len(s)] = 1  # right padding: real tokens keep positions 0..len-1
            resp_mask[r, len(prompt_ids[i]) : len(s)] = True
        outputs = model(input_ids=input_ids.to(model.device), attention_mask=attn.to(model.device), output_hidden_states=True, use_cache=False)
        m = resp_mask.to(model.device).unsqueeze(-1).float()
        denom = m.sum(dim=1)  # [B, 1]
        for layer, hs in enumerate(outputs.hidden_states):
            mean = (hs.float() * m).sum(dim=1) / denom
            out[idx, layer] = mean.cpu()
        del outputs
    return out


def mean_diff_vector(acts: torch.Tensor, polarity: list[str], pair_ids: list[str], use_pairs: set[str] | None = None) -> torch.Tensor:
    """mean(pos) - mean(neg) over complete pairs (both polarities present & valid)."""
    pos_rows, neg_rows = {}, {}
    for i, (pol, pid) in enumerate(zip(polarity, pair_ids)):
        if use_pairs is not None and pid not in use_pairs:
            continue
        if torch.isnan(acts[i]).any():
            continue
        (pos_rows if pol == "pos" else neg_rows)[pid] = i
    common = sorted(set(pos_rows) & set(neg_rows))
    if not common:
        raise ValueError("No complete contrastive pairs available for vector computation")
    pos = acts[[pos_rows[p] for p in common]].mean(0)
    neg = acts[[neg_rows[p] for p in common]].mean(0)
    return pos - neg


def complete_pairs(acts: torch.Tensor, polarity: list[str], pair_ids: list[str]) -> list[str]:
    ok = {"pos": set(), "neg": set()}
    for i, (pol, pid) in enumerate(zip(polarity, pair_ids)):
        if not torch.isnan(acts[i]).any():
            ok[pol].add(pid)
    return sorted(ok["pos"] & ok["neg"])


def save_activation_cache(path: Path, acts: torch.Tensor, record_ids: list[str], polarity: list[str], pair_ids: list[str], meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"acts": acts, "record_ids": record_ids, "polarity": polarity, "pair_ids": pair_ids, "meta": meta}, tmp)
    tmp.replace(path)


def load_activation_cache(path: Path) -> dict:
    return torch.load(path, weights_only=False)


def layer_diagnostics(acts: torch.Tensor, vector: torch.Tensor) -> list[dict]:
    """Per-layer vector norm and mean residual-activation norm (for scale reference)."""
    valid = ~torch.isnan(acts).any(dim=(1, 2))
    a = acts[valid]
    rows = []
    for l in range(vector.shape[0]):
        act_norm = a[:, l].norm(dim=-1).mean().item()
        vn = vector[l].norm().item()
        rows.append({"layer": l, "vector_norm": vn, "mean_activation_norm": act_norm, "ratio": vn / act_norm if act_norm > 0 else float("nan")})
    return rows
