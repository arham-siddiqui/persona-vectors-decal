#!/usr/bin/env bash
# GPU generation for all three experiments. Resumable: re-running skips finished batches.
#
# Phase 1 (no API): extraction + validation sweep (+ factual extraction), then pauses.
# You then judge the validation set (paid; prompts for confirmation):
#     python main.py --experiment judge --only replication
# Phase 2 (no API): re-run this script -> test sweep, Exp. 2, Exp. 3 generation.
# Afterwards: python main.py --experiment judge   and   python main.py --experiment plot
#
# Set AUTO_JUDGE=1 to run the judge non-interactively between phases (uses
# OPENROUTER_API_KEY from the environment; still capped by judge.budget_usd).
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=${HF_HOME:-/workspace/.cache/huggingface}
[[ -f .venv/bin/activate ]] && source .venv/bin/activate
python main.py --experiment all "$@"
if [[ "${AUTO_JUDGE:-0}" == "1" ]]; then
  python main.py --experiment judge --only replication --yes "$@"
  python main.py --experiment all "$@"
  python main.py --experiment judge --yes "$@"
  python main.py --experiment plot "$@"
fi
