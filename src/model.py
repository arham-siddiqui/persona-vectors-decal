"""Model / tokenizer loading and batched, seeded generation with Hugging Face Transformers."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

LOG = logging.getLogger(__name__)

TINY_RANDOM = "tiny-random"  # random-weight Qwen2 for CPU pipeline tests (no weight download)
TINY_TOKENIZER = "Qwen/Qwen2.5-1.5B-Instruct"  # only tokenizer files (~10 MB) are downloaded


def resolve_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def resolve_dtype(pref: str, device: torch.device) -> torch.dtype:
    if pref == "auto":
        if device.type == "cuda":
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.float32
    return {"bf16": torch.bfloat16, "bfloat16": torch.bfloat16, "fp16": torch.float16, "float16": torch.float16, "fp32": torch.float32, "float32": torch.float32}[pref]


def build_tiny_random_model(tokenizer, seed: int = 0, num_layers: int = 4, hidden: int = 64):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=len(tokenizer),
        hidden_size=hidden,
        intermediate_size=2 * hidden,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=4096,
        tie_word_embeddings=True,
        eos_token_id=tokenizer.convert_tokens_to_ids("<|im_end|>"),
        pad_token_id=tokenizer.pad_token_id,
    )
    model = Qwen2ForCausalLM(cfg)
    model.config._name_or_path = TINY_RANDOM
    return model


def load_tokenizer(name: str):
    tok = AutoTokenizer.from_pretrained(TINY_TOKENIZER if name == TINY_RANDOM else name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"  # decoder-only generation needs left padding
    return tok


def load_model(model_cfg: dict, seed: int = 0):
    """Returns (model, tokenizer). Model is in eval mode on the resolved device."""
    name = model_cfg["name"]
    device = resolve_device(model_cfg.get("device", "auto"))
    dtype = resolve_dtype(model_cfg.get("dtype", "auto"), device)
    tok = load_tokenizer(name)
    if name == TINY_RANDOM:
        model = build_tiny_random_model(tok, seed=seed, **model_cfg.get("tiny", {})).to(dtype)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            name,
            torch_dtype=dtype,
            revision=model_cfg.get("revision"),
            attn_implementation=model_cfg.get("attn_implementation", "sdpa"),
        )
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    LOG.info("Loaded %s on %s (%s), %d layers, hidden=%d", name, device, dtype, model.config.num_hidden_layers, model.config.hidden_size)
    return model, tok


def get_decoder_layers(model) -> torch.nn.ModuleList:
    """The list of transformer blocks (model.model.layers for Qwen2/Llama)."""
    for path in ("model.layers", "transformer.h", "gpt_neox.layers"):
        cur = model
        ok = True
        for part in path.split("."):
            if not hasattr(cur, part):
                ok = False
                break
            cur = getattr(cur, part)
        if ok and isinstance(cur, torch.nn.ModuleList):
            return cur
    raise ValueError("Could not locate decoder layers on model")


def stop_token_ids(tok) -> list[int]:
    ids = {tok.eos_token_id}
    for t in ("<|im_end|>", "<|endoftext|>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i != tok.unk_token_id:
            ids.add(i)
    return sorted(i for i in ids if i is not None)


def render_prompt(tok, messages: list[dict]) -> str:
    # Note: with no system message, Qwen2.5's chat template inserts its default
    # system prompt ("You are Qwen, created by Alibaba Cloud. ..."), exactly as
    # in the original repo, which also calls apply_chat_template.
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@dataclass
class GenOutput:
    prompt_text: str
    prompt_ids: list[int]
    response: str
    response_ids: list[int]  # generated ids, truncated before the first stop token
    finished: bool  # True if a stop token was produced (False => hit max_new_tokens)


@torch.no_grad()
def generate_batch(model, tok, messages_list: list[list[dict]], gen_cfg: dict, seed: int) -> list[GenOutput]:
    """Batched generation. Sampling is seeded per batch so that identical batches
    under different steering conditions share random numbers (paired design)."""
    prompts = [render_prompt(tok, m) for m in messages_list]
    tok.padding_side = "left"
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    temperature = float(gen_cfg.get("temperature", 1.0))
    do_sample = temperature > 0
    kwargs = dict(
        max_new_tokens=int(gen_cfg["max_new_tokens"]),
        do_sample=do_sample,
        pad_token_id=tok.pad_token_id,
        eos_token_id=stop_token_ids(tok),
        use_cache=True,
        # Explicitly neutralise Qwen's generation_config defaults (top_k=20,
        # top_p=0.8, temperature=0.7, repetition_penalty=1.1) so decoding is plain sampling.
        repetition_penalty=float(gen_cfg.get("repetition_penalty", 1.0)),
    )
    if do_sample:
        kwargs.update(temperature=temperature, top_p=float(gen_cfg.get("top_p", 1.0)), top_k=int(gen_cfg.get("top_k", 0)))
    else:
        kwargs.update(temperature=None, top_p=None, top_k=None)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    out = model.generate(**enc, **kwargs)
    in_len = enc["input_ids"].shape[1]
    stops = set(stop_token_ids(tok))
    results = []
    for i in range(len(prompts)):
        gen = out[i, in_len:].tolist()
        finished = False
        for j, t in enumerate(gen):
            if t in stops:
                gen = gen[:j]
                finished = True
                break
        # prompt ids without left padding
        mask = enc["attention_mask"][i].bool()
        p_ids = enc["input_ids"][i][mask].tolist()
        results.append(
            GenOutput(
                prompt_text=prompts[i],
                prompt_ids=p_ids,
                response=tok.decode(gen, skip_special_tokens=True),
                response_ids=gen,
                finished=finished,
            )
        )
    return results
