#!/usr/bin/env bash
# One-time setup on a RunPod GPU pod (PyTorch template). Run from the repo root:
#   bash scripts/setup_runpod.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=${HF_HOME:-/workspace/.cache/huggingface}   # persistent volume
mkdir -p "$HF_HOME"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available())"
# Recent images mark the system Python as externally managed (PEP 668), so use a venv
# that still sees the image's preinstalled CUDA torch.
if [[ ! -x .venv/bin/python ]]; then
  python -m venv --system-site-packages .venv
fi
source .venv/bin/activate
pip install --upgrade pip -q
pip install -r requirements.txt -q
python -c "import torch, transformers, openai; print('torch', torch.__version__, '| transformers', transformers.__version__, '| openai', openai.__version__, '| bf16', torch.cuda.is_bf16_supported())"
MODEL=${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}
python -c "from huggingface_hub import snapshot_download; p = snapshot_download('$MODEL', allow_patterns=['*.json','*.safetensors','*.txt','*.model','merges.txt','vocab.json']); print('weights at', p)"
python -m pytest -q tests
echo "Setup done. In new shells run: source .venv/bin/activate && export HF_HOME=$HF_HOME. Next: bash scripts/smoke_test.sh"
