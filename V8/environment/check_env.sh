#!/usr/bin/env bash
set -eu
python3 --version
python3 -c "import torch, triton; print(torch.__version__, triton.__version__); print(torch.cuda.is_available())"
