#!/usr/bin/env bash
# Remote RTX 5090 (Blackwell) environment setup.  Run from /root/WPS.
set -euo pipefail

CONDA_BIN=/root/miniconda3/bin/conda
ENV_PY=/root/miniconda3/envs/ESMENV/bin/python

if [[ -x "$ENV_PY" ]]; then
  echo "Reusing existing ESMENV: $($ENV_PY --version)"
else
  "$CONDA_BIN" env create -f environment_remote_ESMENV.yml
fi

# CUDA 12.8 wheels provide Blackwell (sm_120) support.  CUDA 12.4 / Torch 2.6
# from the local RTX 4060 environment would not be an appropriate server GPU build.
# This project does not import torchvision or torchaudio.  Installing only
# torch avoids their unrelated Pillow/Numpy downloads from the CUDA wheel index.
"$ENV_PY" -m pip install --index-url https://download.pytorch.org/whl/cu128 \
  --no-deps torch==2.7.1+cu128
"$ENV_PY" -m pip install --index-url https://pypi.org/simple \
  filelock fsspec jinja2 networkx sympy typing_extensions triton==3.3.1 \
  nvidia-cuda-nvrtc-cu12==12.8.61 \
  nvidia-cuda-runtime-cu12==12.8.57 \
  nvidia-cuda-cupti-cu12==12.8.57 \
  nvidia-cudnn-cu12==9.7.1.26 \
  nvidia-cublas-cu12==12.8.3.14 \
  nvidia-cufft-cu12==11.3.3.41 \
  nvidia-curand-cu12==10.3.9.55 \
  nvidia-cusolver-cu12==11.7.2.55 \
  nvidia-cusparse-cu12==12.5.7.53 \
  nvidia-cusparselt-cu12==0.6.3 \
  nvidia-nccl-cu12==2.26.2 \
  nvidia-nvtx-cu12==12.8.55 \
  nvidia-nvjitlink-cu12==12.8.61 \
  nvidia-cufile-cu12==1.13.0.11
"$ENV_PY" -m pip install --index-url https://pypi.org/simple \
  torch-geometric==2.8.0.post1 numpy==2.4.4 pandas==2.3.3 scipy==1.17.1 \
  scikit-learn==1.8.0 matplotlib==3.10.8 seaborn==0.13.2 networkx==3.6.1 xlrd==2.0.2

"$ENV_PY" - <<'PY'
import pandas, sklearn, torch, torch_geometric
assert torch.cuda.is_available(), "CUDA is unavailable in ESMENV"
device = torch.cuda.get_device_name(0)
tensor = torch.ones(8, device="cuda")
assert float(tensor.sum().cpu()) == 8.0
print({
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "gpu": device,
    "torch_geometric": torch_geometric.__version__,
    "pandas": pandas.__version__,
    "sklearn": sklearn.__version__,
})
PY
