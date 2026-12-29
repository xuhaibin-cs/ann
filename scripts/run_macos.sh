#!/usr/bin/env bash
set -euo pipefail

source .venv/bin/activate
export RESEARCH_DEVICE=mps
export PYTORCH_ENABLE_MPS_FALLBACK=1
python -c "from miniann_transformer.accelerator import accelerator_info; info = accelerator_info(); assert info['device'] == 'mps', info; print(info)"
python -m visualizer.server
