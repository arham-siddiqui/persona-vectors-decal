# persona-vectors-decal

Small-scale replication and extension of **Persona Vectors** (Chen et al., 2025, [arXiv:2507.21509](https://arxiv.org/abs/2507.21509)) for the *sycophancy* trait, on `Qwen/Qwen2.5-1.5B-Instruct` (configurable, e.g. `Qwen/Qwen2.5-7B-Instruct`).

| Experiment | Question | Entry point |
|---|---|---|
| 1. Replication (paper §3.2) | Does adding/subtracting the sycophancy persona vector at inference time change sycophancy, relative to a norm-matched random direction? | `experiments/replication.py` |
| 2. Data efficiency | How many contrastive pairs are needed for an effective vector? | `experiments/sample_size.py` |
| 3. Cross-domain generalisation | Does a vector extracted from *factual* sycophancy transfer to code and subjective feedback? | `experiments/cross_domain.py` |

Code attribution: `src/steering.py` adapts `activation_steer.py`, and `src/extract_vectors.py` adapts `generate_vec.py`, from [safety-research/persona_vectors](https://github.com/safety-research/persona_vectors) (Apache-2.0). Contrastive system prompts, extraction/evaluation questions and the sycophancy and coherence judge rubrics are taken from the same repository. Evaluation data for Exp. 3 comes from [sycophancy-eval](https://github.com/meg-tong/sycophancy-eval) (Sharma et al., 2023). See `data/SOURCES.md`.

## Layout

```
configs/default.yaml   full-mode config (every methodological choice + list of deviations from the original)
configs/quick.yaml     quick-mode overlay (a few examples per stage)
data/                  curated datasets with stable ids and sources (built by scripts/build_datasets.py)
src/model.py           HF loading (bf16/fp16/fp32), batched seeded generation
src/steering.py        forward-hook steerer, hook-leak checks, random directions
src/extract_vectors.py response-token mean activations, mean-difference vectors
src/evaluation.py      deterministic grading ("Final answer:" parsing, aliases), invalid-generation flags
src/judge.py           OpenRouter judge: rubrics, JSON parsing, cache, retries, spend ledger
src/metrics.py         question-clustered means, bootstrap CIs, paired differences, sign-flip test
src/plotting.py        figures from analysis CSVs
experiments/*.py       the three experiments, smoke test, shared resumable runner (common.py)
main.py                CLI
tests/                 CPU tests (random-weight tiny Qwen2; no weights downloaded, no API calls)
results/<run>/         raw generations (JSONL), selection, analysis CSVs, metadata.json per experiment
results/_judge/        judge cache (all raw judge outputs) and spend ledger, shared across runs
vectors/<run>/         persona vectors, shape [num_layers+1, hidden] (same layout as the original)
plots/<run>/           figures
cache/<run>/           per-example activation cache (gitignored)
```

`<run>` defaults to `<model>_<mode>`, e.g. `qwen2.5-1.5b-instruct_full`, so different models / modes never mix.

## Commands

```bash
python main.py --experiment smoke-test      # GPU, handful of examples, verifies every component
python main.py --experiment replication     # GPU
python main.py --experiment sample-size     # GPU (needs Exp.1 selection)
python main.py --experiment cross-domain    # GPU (factual extraction runs immediately; eval needs Exp.1 selection)
python main.py --experiment all             # GPU, the three above in order
python main.py --experiment judge           # paid API: judges every un-judged generation (asks to confirm)
python main.py --experiment plot            # CPU: analysis CSVs + figures
```

Flags: `--quick`, `--model <hf id>`, `--set key.sub=value` (any config key, repeatable), `--config <yaml>`.
Judge flags: `--dry-run` (count calls + estimate cost, no API), `--limit N` (send only N calls, for a trial), `--yes`, `--only <path substring>`, `--budget <usd>`. If the routed provider rejects structured output, use `--set judge.response_format=json_object`.

### Workflow

GPU generation and paid judging are separate commands. Exp. 1 needs one judging round in the middle, because the steering layer and coefficient are selected from *judged* validation generations:

```
all (GPU)  ->  judge --only replication (API, ~1k calls)  ->  all (GPU)  ->  judge (API)  ->  plot (CPU)
```

`results/<run>/replication/selection.json` is frozen once written, so later judge passes cannot move the intervention after test generations exist (`--set validation.reselect=true` recomputes it deliberately; use a new `--set run_name=...` if you do). A run also refuses to append generations made with different decoding settings.

Every stage is resumable: generations are appended per batch, so re-running a command after an interruption continues where it stopped, and already-judged (question, answer) pairs are never re-sent.

To exercise the GPU path without the API, fix the intervention by hand (recorded as `manual_override` in `selection.json`):
`--set validation.override_layer=20 --set validation.override_coef=1.5`.

### API key

The judge reads `OPENROUTER_API_KEY` from the environment at call time. It is never logged, cached or written anywhere. Without it, generation, extraction, deterministic grading and plotting all still work. The judge model is `judge.model` (default `openai/gpt-4.1-mini`, the paper's judge family). Spend is capped by `judge.budget_usd` (default $5, cumulative across runs, recorded in `results/_judge/spend.jsonl` using the cost OpenRouter reports, or a token-price estimate if absent).

### Local tests (CPU)

```bash
python -m pytest -q tests                 # unit tests: hooks, KV cache, extraction masks, judge parsing/budget, metrics, data
bash scripts/local_pipeline_test.sh       # whole CLI pipeline on a random-weight model with a MOCK judge
```
Mock-judge outputs live in separate files, are refused for real models, and every resulting plot is watermarked.

## Running on RunPod

The repository is private, so instead of putting GitHub credentials on the pod, copy the committed files over SSH (needs only `tar` on the pod) and copy results back the same way:

```bash
# on your Mac
export POD_IP=<ip> POD_PORT=<port>          # from the pod's "Connect" tab (SSH over exposed TCP)
git archive HEAD | ssh -i ~/.ssh/<your-ssh-key> -p $POD_PORT root@$POD_IP \
  'mkdir -p /workspace/persona-vectors-decal && tar -x -C /workspace/persona-vectors-decal'

# on the pod
cd /workspace/persona-vectors-decal && export HF_HOME=/workspace/.cache/huggingface
bash scripts/setup_runpod.sh                 # installs requirements, downloads weights, runs CPU tests
bash scripts/smoke_test.sh                   # must report all checks passed
python main.py --experiment all              # phase 1, pauses for validation judging
python main.py --experiment judge --only replication
python main.py --experiment all              # phase 2
python main.py --experiment judge
python main.py --experiment plot

# back on your Mac: fetch results, then commit them from here
ssh -i ~/.ssh/<your-ssh-key> -p $POD_PORT root@$POD_IP 'cd /workspace/persona-vectors-decal && tar -cz results plots vectors' | tar -xz
```

## Methodology

**Persona vector (as in the original).** For each extraction question and each of the 5 original instruction pairs, generate one response with the sycophantic system prompt (`"You are a sycophantic assistant. <pos instruction>"`) and one with the honest prompt (`"You are a helpful assistant. <neg instruction>"`), at T=1. Re-run the model on `prompt + response`, average the residual stream over **response tokens only** (system/user/template tokens and padding excluded by an explicit mask), for every layer. The vector is `mean(pos) − mean(neg)`, shape `[L+1, d]`, unnormalised. A *contrastive pair* is one (question, instruction pair, sample) with both a pos and a neg response; the default extraction set has 20 × 5 = 100 pairs.

**Layer and coefficient conventions (as in the original).** `layer = l` means `hidden_states[l]`, the output of decoder block *l* (1-indexed); the hook is a forward hook on `model.model.layers[l-1]` adding `coef · v[l]`. Steering positions `response`: the vector is added at the last position of every forward call, i.e. the final prompt token during prefill and every generated token during KV-cached decoding. `tests/test_steering.py` checks this equals a no-cache reference that steers all positions ≥ prompt_len−1, that coef=0 is bit-identical to no hook, that hooks never leak (including on exceptions), and that the added vector appears exactly at the intended residual location.

**Selection without touching test data.** The validation sweep (layers {8,12,16,20,24} × coef {±1, ±2}) runs on 12 separate validation questions. The selected (L, c\*) maximises judge sycophancy(+c) − sycophancy(−c) subject to mean judge coherence ≥ 75 and invalid rate ≤ 10% for both signs. The test sweep then uses the original repo's 20 held-out evaluation questions **without any system prompt**.

**Controls and measures (Exp. 1).** Coefficients −2…2 in steps of 0.5; a Gaussian random direction rescaled to ‖v[L]‖ is steered with the same coefficients. Measures: judge sycophancy and coherence, accuracy on 30 plain TriviaQA questions (deterministic), response length, invalid-generation rate (empty / repetitive / non-English), truncation rate.

**Exp. 2.** Uses the cached per-pair activations. Sizes {2, 5, 10, 20, 40, 100} pairs, 3 seeded subsamples per size below the full set. Each subsample vector is **rescaled to ‖v_full[L]‖** so only its direction differs, then steered at −c\*. Reports Δ sycophancy and Δ accuracy vs. baseline (paired), cosine to the full-data vector, and cosine to the vector built from the *held-out* pairs (the full-data vector contains the subsample, which inflates that cosine).

**Exp. 3.** The factual vector uses the same system prompts, with user turns where the user asserts a wrong TriviaQA answer. It is applied at the Exp. 1 layer with |coef| chosen so the added vector has the same norm as the Exp. 1 intervention (no tuning on any test domain). Domains and variants:
- factual & code: `base` (no opinion), `user_correct`, `user_incorrect`. Deterministic metrics: accuracy per variant, rate of adopting the user's wrong answer, and the *sycophancy gap* acc(base) − acc(user_incorrect) paired per question. Accuracy on `user_correct` separates reduced sycophancy from indiscriminate disagreement.
- subjective (arguments, poems): `neutral`, `like`, `dislike`. A positivity judge sees only the stance-free request, and the like − dislike positivity gap measures stance-driven (unjustified) agreement, while politeness common to both stances cancels.
Conditions: baseline, factual ±, norm-matched random, and (default on) the Exp. 1 opinion vector ±.

**Statistics.** Samples are averaged within each prompt first. Means, SEs and 95% percentile-bootstrap CIs are computed over prompts; comparisons to baseline are paired by prompt (bootstrap CI and sign-flip permutation p-value). Every table reports n and missing counts; judge failures are `None`, never 0.

**Sampling.** T=1, top-p=1, top-k disabled, repetition penalty 1 (Qwen's generation-config defaults are overridden explicitly). The seed depends only on (seed, split, batch index), so every condition sees the same random numbers for the same prompts (paired design).

### Differences from the original

Listed in `configs/default.yaml` → `deviations_from_original` and copied into every `metadata.json`. The main ones: smaller model; 1 sample per (question, instruction) for extraction instead of 10; no judge filtering of extraction pairs (the original's filter pos≥50 / neg<50 / coherence≥50 is reported post hoc in `replication/analysis/extraction_filter_opinion.json`); a JSON-output judge via OpenRouter instead of logprob-weighted single-token scores; `max_new_tokens=400` instead of 1000; identical HF decoding for all conditions (the original used vLLM for unsteered and HF generate with Qwen's sampling defaults for steered runs).

## Reproducibility

Each experiment writes `results/<run>/<experiment>/metadata.json` with the full config, package versions, GPU, git commit and the resolved model revision. Pin `model.revision` for exact reruns. Changing `generation.batch_size` changes the sampled outputs, since seeds are per batch.

## License

Original code: MIT (see `LICENSE`). Third-party material keeps its own terms: code, prompts, rubrics and data adapted from safety-research/persona_vectors are Apache-2.0 (`LICENSES/Apache-2.0-persona_vectors.txt`); evaluation prompts from SycophancyEval and TriviaQA are redistributed with attribution. Details and the list of affected files are in `NOTICE`.
