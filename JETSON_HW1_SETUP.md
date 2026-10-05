# HW1: train on Jetson, evaluate on the laptop

Local LIBERO simulation is now installed and verified on the Jetson too; see
[JETSON_LIBERO_SETUP.md](JETSON_LIBERO_SETUP.md) for activation and checks.

Use the existing Python 3.10 `roble` environment, which already sees the
system-wide Jetson Torch 2.8.0, torchvision 0.23.0, and torchaudio 2.8.0.
Do not run the original README's Torch install commands or install the full
`requirements.txt` in this environment.

## Install training dependencies

```bash
conda activate roble
# Run from this repository’s root directory.
python -m pip freeze > /tmp/roble-before-hw1.txt
# Shadow the newer system fsspec locally; do not try to uninstall it.
python -m pip install --ignore-installed --no-deps fsspec==2025.9.0
python -m pip install -c constraints-jetson.txt -r requirements-jetson-hw1.txt
python -m pip check
```

These constraints match this Jetson's currently visible package versions.
Use them for subsequent pip installs in this environment too. They prevent
version changes through dependency resolution, but do not prevent an explicit
force-reinstall of the same version. The targeted `--ignore-installed --no-deps`
command above is only for fsspec: the system version is newer than datasets
permits, and installing a local copy avoids a permission error uninstalling the
system copy. Do not use `--ignore-installed` on the full requirements file,
`--force-reinstall`, or `sudo pip` here.

The requirements also install `distro` for the existing `jetson-stats` package.
W&B is pinned to 0.24.2 to accept modern API keys (longer than 40 characters).
Setuptools remains at 80.9.0 for the existing robotics dependency stack.

## Verify the environment

Run this in a normal terminal on the Jetson, where GPU device access is available:

```bash
python - <<'PY'
import sys
import torch
import torchvision
from torchvision.transforms import v2
import hydra, omegaconf, dill, datasets, cv2, h5py, gymnasium, wandb
from transformers import T5Tokenizer, T5ForConditionalGeneration
from PIL import Image
from pympler import asizeof

print('Python:', sys.executable)
print('Torch:', torch.__version__, torch.__file__)
print('torchvision:', torchvision.__version__, torchvision.__file__)
print('CUDA build:', torch.version.cuda)
assert torch.cuda.is_available(), 'CUDA is not accessible in this terminal'
print('GPU:', torch.cuda.get_device_name(0))
print('CUDA result:', torch.ones(1, device='cuda') * 2)
PY
```

Torch should still load from `/usr/local/lib/python3.10/dist-packages`.

## Start with a small training check

```bash
WANDB_MODE=offline python hw1/mini_grp.py \
  'simEval=[]' \
  dataset.num_episodes=0 \
  dataset.buffer_size=1000 \
  dataset.encode_with_t5=false \
  batch_size=8 \
  n_embd=128 n_head=8 n_blocks=2 \
  max_iters=5 eval_interval=5 eval_iters=1 \
  experiment.name=jetson_hw1_smoke
```

This uses the existing Hugging Face dataset setting, so downloading the dataset
needs network access and adequate disk space. It does not load the Mila `/network`
TFDS paths. The current loader only imports TFDS when `num_episodes > 0`.
Leave that value at zero for this workflow; enabling TFDS requires additional
dependencies that are deliberately omitted here.

Offline W&B logging avoids requiring a login for the initial check. `testing=true`
is not needed. The smoke command deliberately selects a smaller model than the
assignment configuration; use your intended experiment settings for final runs.
Unfinished homework TODOs can still prevent training even after imports succeed.

The trainer writes `miniGRP.pth` and `grp_model.py` beside the `.hydra` directory
in Hydra's run output folder (normally `outputs/<date>/<time>/`). Sync that whole
run folder to the laptop. The laptop evaluator still needs its old hardcoded
checkpoint path adjusted and the saved run configuration loaded or reproduced.
This setup does not modify the laptop's working simulator environment.

After a successful install, capture the resolved environment for reproducibility:

```bash
python -m pip freeze > requirements-jetson-hw1-resolved.txt
```

Keep this resolved file as a record; it includes Jetson-specific Torch versions
and is not a laptop installation recipe. Prefer the same Torch and dill versions
on both machines when loading this project's full-model pickle checkpoints.
