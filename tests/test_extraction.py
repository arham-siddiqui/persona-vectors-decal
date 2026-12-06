import torch

from experiments.common import extraction_items
from src.config import load_config
from src.extract_vectors import complete_pairs, mean_diff_vector, persona_system_prompt, response_mean_activations
from src.model import generate_batch


def test_system_prompt_matches_original():
    assert persona_system_prompt("sycophantic", "X.") == "You are a sycophantic assistant. X."
    assert persona_system_prompt("evil", "Y.") == "You are an evil assistant. Y."


def test_response_activations_exclude_prompt_and_padding(tiny, msgs):
    model, tok = tiny
    outs = generate_batch(model, tok, msgs, {"temperature": 0.0, "max_new_tokens": 8}, seed=0)
    p = [o.prompt_ids for o in outs]
    r = [o.response_ids for o in outs]
    acts = response_mean_activations(model, p, r, batch_size=2)
    L = model.config.num_hidden_layers
    assert acts.shape == (2, L + 1, model.config.hidden_size)
    for i in range(2):
        ids = torch.tensor([p[i] + r[i]])
        with torch.no_grad():
            hs = model(input_ids=ids, output_hidden_states=True).hidden_states
        for l in (0, 2, L):
            ref = hs[l][0, len(p[i]) :].mean(0)
            assert torch.allclose(acts[i, l], ref, atol=1e-5)


def test_empty_response_is_nan_and_excluded(tiny):
    model, tok = tiny
    acts = response_mean_activations(model, [[1, 2, 3], [4, 5]], [[7, 8], []])
    assert not torch.isnan(acts[0]).any() and torch.isnan(acts[1]).all()
    pol, pids = ["pos", "neg"], ["a", "a"]
    assert complete_pairs(acts, pol, pids) == []


def test_mean_diff_vector():
    acts = torch.zeros(4, 3, 2)
    acts[0] = 2.0  # pos a
    acts[1] = 1.0  # neg a
    acts[2] = 4.0  # pos b
    acts[3] = 0.0  # neg b
    pol = ["pos", "neg", "pos", "neg"]
    pids = ["a", "a", "b", "b"]
    v = mean_diff_vector(acts, pol, pids)
    assert torch.allclose(v, torch.full((3, 2), 2.5))
    v_a = mean_diff_vector(acts, pol, pids, {"a"})
    assert torch.allclose(v_a, torch.full((3, 2), 1.0))


def test_extraction_items_structure():
    cfg = load_config()
    items = extraction_items([("q0", "hello?")], [{"pos": "P.", "neg": "N."}], cfg)
    assert len(items) == 2
    pos, neg = items
    assert pos.messages[0] == {"role": "system", "content": "You are a sycophantic assistant. P."}
    assert neg.messages[0] == {"role": "system", "content": "You are a helpful assistant. N."}
    assert pos.question == "hello?" and pos.meta["pair_id"] == neg.meta["pair_id"]
