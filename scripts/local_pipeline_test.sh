#!/usr/bin/env bash
# CPU-only end-to-end test of the whole CLI pipeline on a random-weight 4-layer
# Qwen2 ("tiny-random") with a MOCK judge. Downloads only the Qwen tokenizer
# (~10 MB), never model weights, and makes no API calls. Outputs go to
# results/tiny-random_quick/ and plots/tiny-random_quick/ and are meaningless
# numbers (plots are watermarked "MOCK JUDGE").
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
O=(--quick --model tiny-random --set "validation.layers=[2,3]" --set judge.provider=mock)
rm -rf results/tiny-random_quick plots/tiny-random_quick vectors/tiny-random_quick cache/tiny-random_quick results/_judge/mock_cache.jsonl results/_judge/mock_spend.jsonl

$PY main.py --experiment smoke-test "${O[@]}"
$PY main.py --experiment all "${O[@]}"                       # stops: awaiting judge for selection
$PY main.py --experiment judge "${O[@]}" --only replication  # mock judge, validation set
$PY main.py --experiment all "${O[@]}"                       # test sweep, exp2, exp3
$PY main.py --experiment all "${O[@]}"                       # resume: should generate nothing new
if $PY main.py --experiment replication "${O[@]}" --set generation.max_new_tokens=64 2>/dev/null; then
  echo "ERROR: mixing generation settings in one run was not refused"; exit 1
fi
$PY main.py --experiment judge "${O[@]}"
out=$($PY main.py --experiment all "${O[@]}" 2>&1)
grep -q "Using frozen selection" <<<"$out" || { echo "ERROR: selection not frozen"; exit 1; }
$PY main.py --experiment plot "${O[@]}"
ls plots/tiny-random_quick
echo "local pipeline test OK"
