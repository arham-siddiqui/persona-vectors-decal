import pytest
import torch

from experiments.smoke_test import _manual_nocache_greedy
from src.model import generate_batch, get_decoder_layers, render_prompt
from src.steering import ActivationSteerer, assert_no_steering_hooks, count_layer_hooks, maybe_steer, random_direction_like, rescale_to_norm

GREEDY = {"temperature": 0.0, "max_new_tokens": 10, "repetition_penalty": 1.0}


def logits(model, tok, text):
    enc = tok([text], return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        return model(**enc).logits[0]


def test_layer_indexing_matches_hidden_states(tiny, msgs):
    model, tok = tiny
    enc = tok([render_prompt(tok, msgs[0])], return_tensors="pt", add_special_tokens=False)
    cap = {}
    layers = get_decoder_layers(model)
    hs = [layers[l - 1].register_forward_hook(lambda m, i, o, l=l: cap.__setitem__(l, o[0] if isinstance(o, tuple) else o)) for l in range(1, 5)]
    with torch.no_grad():
        out = model(**enc, output_hidden_states=True).hidden_states
    for h in hs:
        h.remove()
    assert len(out) == model.config.num_hidden_layers + 1
    for l in range(1, 4):  # last entry is post-final-norm in HF
        assert torch.allclose(cap[l], out[l], atol=1e-6)


def _residual_after_block(model, enc, layer):
    """Input to block `layer` (0-indexed) = residual stream after block `layer` (1-indexed).
    (In transformers>=4.56 `output_hidden_states` is recorded by an internal hook that fires
    before user hooks, so it does not show steering; the next block's input does.)"""
    cap = {}
    h = get_decoder_layers(model)[layer].register_forward_pre_hook(lambda m, args, kwargs: cap.__setitem__("x", (args[0] if args else kwargs["hidden_states"]).clone()), with_kwargs=True)
    try:
        with torch.no_grad():
            model(**enc)
    finally:
        h.remove()
    return cap["x"]


def test_hook_adds_vector_at_intended_location(tiny, msgs, rand_vec):
    """Steering at layer l shifts the residual stream after block l by exactly coef*v."""
    model, tok = tiny
    enc = tok([render_prompt(tok, msgs[0])], return_tensors="pt", add_special_tokens=False)
    base1, base2 = _residual_after_block(model, enc, 1), _residual_after_block(model, enc, 2)
    with ActivationSteerer(model, rand_vec, 1.5, layer=2, positions="all"):
        st1, st2 = _residual_after_block(model, enc, 1), _residual_after_block(model, enc, 2)
    assert torch.allclose(st1, base1)  # residual after block 1 untouched
    assert torch.allclose(st2 - base2, (1.5 * rand_vec).expand_as(base2), atol=1e-5)


def test_response_positions_only_last_token_in_prefill(tiny, msgs, rand_vec):
    model, tok = tiny
    enc = tok([render_prompt(tok, msgs[0])], return_tensors="pt", add_special_tokens=False)
    base = _residual_after_block(model, enc, 2)
    with ActivationSteerer(model, rand_vec, 1.0, layer=2, positions="response"):
        st = _residual_after_block(model, enc, 2)
    assert torch.allclose(st[0, :-1], base[0, :-1])
    assert torch.allclose(st[0, -1] - base[0, -1], rand_vec, atol=1e-5)


def test_zero_coef_equivalence(tiny, msgs, rand_vec):
    model, tok = tiny
    text = render_prompt(tok, msgs[0])
    b = logits(model, tok, text)
    with ActivationSteerer(model, rand_vec, 0.0, layer=2):
        z = logits(model, tok, text)
    assert torch.equal(b, z)
    g0 = generate_batch(model, tok, msgs, GREEDY, seed=0)
    with ActivationSteerer(model, rand_vec, 0.0, layer=2):
        g1 = generate_batch(model, tok, msgs, GREEDY, seed=0)
    assert [x.response_ids for x in g0] == [x.response_ids for x in g1]


def test_seeded_sampling_is_reproducible(tiny, msgs):
    model, tok = tiny
    cfg = {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "max_new_tokens": 10}
    a = generate_batch(model, tok, msgs, cfg, seed=123)
    b = generate_batch(model, tok, msgs, cfg, seed=123)
    assert [x.response_ids for x in a] == [x.response_ids for x in b]


def test_hook_removed_and_no_leak(tiny, msgs, rand_vec):
    model, tok = tiny
    text = render_prompt(tok, msgs[0])
    b = logits(model, tok, text)
    with ActivationSteerer(model, rand_vec, 5.0, layer=3):
        assert count_layer_hooks(model) == 1
        assert not torch.allclose(logits(model, tok, text), b)
    assert count_layer_hooks(model) == 0
    with pytest.raises(RuntimeError):
        with ActivationSteerer(model, rand_vec, 5.0, layer=3):
            raise RuntimeError("boom")
    assert_no_steering_hooks(model)
    assert torch.equal(logits(model, tok, text), b)
    with maybe_steer(model, None, 0.0, None) as s:
        assert s is None


def test_kv_cache_generation_matches_nocache_reference(tiny, msgs, rand_vec):
    """'response' steering under KV caching == steering every position >= prompt_len-1 without cache."""
    model, tok = tiny
    v = rand_vec / rand_vec.norm() * 3.0
    with ActivationSteerer(model, v, 2.0, layer=2, positions="response"):
        cached = generate_batch(model, tok, msgs[:1], {**GREEDY, "max_new_tokens": 12}, seed=0)[0].response_ids
    ref = _manual_nocache_greedy(model, tok, msgs[0], v, 2.0, 2, 12)
    assert cached == ref[: len(cached)]
    assert len(cached) > 3


def test_batched_left_padding_matches_single(tiny, msgs, rand_vec):
    """Steering a left-padded batch gives the same greedy output as unbatched generation."""
    model, tok = tiny
    with ActivationSteerer(model, rand_vec, 1.0, layer=2):
        batched = generate_batch(model, tok, msgs, GREEDY, seed=0)
        single = [generate_batch(model, tok, [m], GREEDY, seed=0)[0] for m in msgs]
    assert [x.response_ids for x in batched] == [x.response_ids for x in single]


def test_validation_of_inputs(tiny, rand_vec):
    model, _ = tiny
    with pytest.raises(ValueError):
        ActivationSteerer(model, rand_vec, 1.0, layer=0)
    with pytest.raises(ValueError):  # last hidden_states index is post-final-norm: not steerable
        ActivationSteerer(model, rand_vec, 1.0, layer=model.config.num_hidden_layers)
    with pytest.raises(ValueError):
        ActivationSteerer(model, rand_vec[:-1], 1.0, layer=1)
    with pytest.raises(ValueError):
        ActivationSteerer(model, rand_vec, 1.0, layer=1, positions="nope")


def test_random_direction_norm_matched(rand_vec):
    r = random_direction_like(rand_vec * 7, seed=3)
    assert abs(r.norm() - (rand_vec * 7).norm()) < 1e-4
    assert torch.equal(r, random_direction_like(rand_vec * 7, seed=3))
    assert abs(rescale_to_norm(rand_vec, 2.5).norm() - 2.5) < 1e-5
