"""Entry point.

GPU (no API key needed):
  python main.py --experiment smoke-test
  python main.py --experiment replication      # stage A; re-run after judging for stage C
  python main.py --experiment sample-size
  python main.py --experiment cross-domain
  python main.py --experiment all
Paid API (reads OPENROUTER_API_KEY from the environment; asks for confirmation):
  python main.py --experiment judge [--dry-run] [--yes] [--only replication]
CPU:
  python main.py --experiment plot

Common flags: --quick (small sizes), --model <hf id>, --set key.sub=value, --config path.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys

from src.config import load_config
from src.utils import seed_everything, setup_logging

LOG = logging.getLogger("main")
EXPERIMENTS = ["smoke-test", "replication", "sample-size", "cross-domain", "all", "judge", "plot"]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Persona vectors (sycophancy) replication + extensions")
    ap.add_argument("--experiment", required=True, choices=EXPERIMENTS)
    ap.add_argument("--config", default=None, help="YAML config (default configs/default.yaml)")
    ap.add_argument("--quick", action="store_true", help="overlay configs/quick.yaml (few examples)")
    ap.add_argument("--model", default=None, help="shortcut for --set model.name=...")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override any config key (repeatable)")
    # judge options
    ap.add_argument("--dry-run", action="store_true", help="judge: only count pending calls and estimate cost")
    ap.add_argument("--yes", action="store_true", help="judge: skip the interactive confirmation")
    ap.add_argument("--only", default=None, help="judge: only generation files whose path contains this substring")
    ap.add_argument("--budget", type=float, default=None, help="judge: override judge.budget_usd (cumulative)")
    ap.add_argument("--limit", type=int, default=None, help="judge: only send the first N pending calls (cheap trial run)")
    ap.add_argument("--allow-mock", action="store_true", help="permit judge.provider=mock for a real model (testing only)")
    return ap.parse_args(argv)


def build_cfg(args) -> dict:
    overrides = list(args.set)
    if args.model:
        overrides.append(f"model.name={args.model}")
    if args.budget is not None:
        overrides.append(f"judge.budget_usd={args.budget}")
    return load_config(args.config, quick=args.quick, overrides=overrides)


# ----------------------------------------------------------------------------- judge


def generation_files(ctx, only: str | None, include_extraction: bool):
    files = sorted(p for p in ctx.paths.results.rglob("*generations*.jsonl") if "smoke" not in p.parts)
    if not include_extraction:
        files = [p for p in files if not p.parent.name.startswith("extraction_")]
    if only:
        files = [p for p in files if only in str(p.relative_to(ctx.paths.results))]
    return files


def cmd_judge(ctx, args) -> int:
    from src.judge import API_KEY_ENV, JudgeCache, SpendLedger, build_tasks, estimate_cost, run_judging
    from src.utils import read_jsonl

    cfg = ctx.cfg
    jcfg = dict(cfg["judge"])
    mock = jcfg["provider"] == "mock"
    if mock and cfg["model"]["name"] != "tiny-random" and not args.allow_mock:
        LOG.error("judge.provider=mock is only for pipeline tests (tiny-random model). Pass --allow-mock to override.")
        return 2
    if mock:
        jcfg["model"] = "MOCK"
    files = generation_files(ctx, args.only, jcfg.get("include_extraction", True))
    if not files:
        LOG.error("No generation files under %s. Run the GPU experiments first.", ctx.paths.results)
        return 1
    records = [r for f in files for r in read_jsonl(f)]
    cache = ctx.judge_cache()
    tasks, stats = build_tasks(records, jcfg["model"], cache, int(jcfg["max_attempts_per_item"]))
    ledger = SpendLedger(ctx.paths.judge_dir / ("mock_spend.jsonl" if mock else "spend.jsonl"), 1e9 if mock else jcfg["budget_usd"])
    if args.limit is not None:
        tasks = tasks[: args.limit]
    est = sum(estimate_cost(t, jcfg) for t in tasks) if not mock else 0.0
    by_metric = {}
    for t in tasks:
        by_metric[t.metric] = by_metric.get(t.metric, 0) + 1
    print(f"\nJudge model        : {jcfg['model']} via {jcfg['base_url'] if not mock else 'MOCK'}")
    print(f"Generation files   : {len(files)}")
    for f in files:
        print(f"  - {f.relative_to(ctx.paths.root)}")
    print(f"Records            : {stats['records']}")
    print(f"Already judged     : {stats['already_ok']}   gave up (max attempts): {stats['gave_up']}")
    print(f"Pending calls      : {len(tasks)}  {by_metric}")
    print(f"Est. cost (upper)  : ${est:.3f}   spent so far: ${ledger.spent:.4f}   budget: ${ledger.budget:.2f}\n")
    if args.dry_run or not tasks:
        return 0
    if not mock:
        if not os.environ.get(API_KEY_ENV):
            LOG.error("%s is not set. Export it in your shell (never commit it), then re-run.", API_KEY_ENV)
            return 2
        if not args.yes:
            ans = input(f"Make up to {len(tasks)} paid API calls (est. <= ${est:.2f})? [y/N] ").strip().lower()
            if ans not in ("y", "yes"):
                print("Aborted; no API calls made.")
                return 0
    counts = run_judging(tasks, jcfg, cache, ledger, mock=mock)
    LOG.info("Judge results: %s", counts)
    print(f"Tokens so far: prompt={ledger.prompt_tokens} completion={ledger.completion_tokens} calls={ledger.n_calls} spent=${ledger.spent:.4f}")
    return 0


# ----------------------------------------------------------------------------- plot


def cmd_plot(ctx) -> int:
    from experiments import cross_domain, replication, sample_size
    from src import plotting
    from src.utils import read_json

    paths = ctx.paths
    replication.analyze(ctx)
    sample_size.analyze(ctx)
    cross_domain.analyze(ctx)
    sel_p = paths.results / "replication" / "selection.json"
    sel = read_json(sel_p) if sel_p.exists() else None
    plotting.plot_replication(paths.results / "replication", paths.plots, sel)
    plotting.plot_vector_norms(paths.results, paths.plots)
    plotting.plot_sample_size(paths.results / "sample_size", paths.plots)
    plotting.plot_cross_domain(paths.results / "cross_domain", paths.plots)
    LOG.info("Analysis CSVs in %s/*/analysis, plots in %s", paths.results, paths.plots)
    return 0


# ----------------------------------------------------------------------------- main


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = build_cfg(args)
    from experiments.common import AwaitingJudge, Ctx

    ctx = Ctx(cfg)
    setup_logging(ctx.paths.logs, args.experiment)
    seed_everything(cfg["seed"])
    LOG.info("run=%s mode=%s model=%s", cfg["run_name"], cfg["mode"], cfg["model"]["name"])
    try:
        if args.experiment == "smoke-test":
            from experiments import smoke_test

            return 0 if smoke_test.run(ctx)["passed"] else 1
        if args.experiment == "judge":
            return cmd_judge(ctx, args)
        if args.experiment == "plot":
            return cmd_plot(ctx)

        from experiments import cross_domain, replication, sample_size

        todo = {"replication": [replication], "sample-size": [sample_size], "cross-domain": [cross_domain], "all": [replication, sample_size, cross_domain]}[args.experiment]
        status = {}
        for mod in todo:
            name = mod.__name__.split(".")[-1]
            try:
                status[name] = mod.run(ctx).get("status")
            except AwaitingJudge as e:
                status[name] = "awaiting_judge"
                LOG.warning("%s needs the Exp.1 layer/coef selection: %s", name, e)
        LOG.info("Status: %s", status)
        if "awaiting_judge" in status.values():
            LOG.warning("Next step: `python main.py --experiment judge --only replication` then re-run this command.")
        elif args.experiment == "all":
            LOG.info("All generation finished. Next: `python main.py --experiment judge`, then `--experiment plot`.")
        return 0
    except KeyboardInterrupt:
        LOG.warning("Interrupted. Completed batches are saved; re-run the same command to resume.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
