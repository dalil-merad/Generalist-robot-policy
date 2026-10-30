"""Local metric histories and evaluation checkpoints for HW1 training."""

import json
from pathlib import Path
import shutil

import dill
import torch


def append_metrics(log_dir, metrics):
    """Append and flush one JSONL record, including when W&B is disabled."""
    path = Path(log_dir) / "metrics.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as output:
        output.write(json.dumps(metrics, allow_nan=False) + "\n")


def save_checkpoint(model, log_dir, step):
    """Keep each scheduled model and maintain the existing latest-model path."""
    directory = Path(log_dir)
    checkpoint = directory / "checkpoints" / f"step_{step:06d}.pth"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model, checkpoint, pickle_module=dill)
    shutil.copyfile(checkpoint, directory / "miniGRP.pth")
    shutil.copyfile(Path(__file__).resolve().parents[1] / "grp_model.py", directory / "grp_model.py")
    return checkpoint
