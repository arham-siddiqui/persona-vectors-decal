#!/usr/bin/env bash
# GPU smoke test on the real model (a handful of examples, no API calls).
# Extra args are passed through, e.g.  bash scripts/smoke_test.sh --model Qwen/Qwen2.5-7B-Instruct
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=${HF_HOME:-/workspace/.cache/huggingface}
[[ -f .venv/bin/activate ]] && source .venv/bin/activate
python main.py --experiment smoke-test "$@"
