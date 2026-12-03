"""Step 10 training and evaluation on a Modal GPU instead of Colab.

The volume is mounted where Colab has Drive, so asr/train.py and asr/experiments.py run unchanged and
downloads, checkpoints, the final model, log posteriors and plots stay on the volume.

From the repo root (log in once with `uvx --python 3.12 modal token new`):
    uvx --python 3.12 modal run --detach modal_train.py                 (4000 steps)
    uvx --python 3.12 modal run --detach modal_train.py --steps 12000   (continue to 12000)
--detach: keeps training when the laptop sleeps. Running it again resumes from the last checkpoint.

Evaluate the trained model (asr/experiments.py; the LMs go on the volume once, from the published repo):
    uvx --from huggingface_hub hf download USER/wav2vec2-base-10h --include "lm/*" --local-dir hub
    uvx --python 3.12 modal volume put speech-recognition hub/lm lm
    uvx --python 3.12 modal run modal_train.py::experiments --args "sweep"
    uvx --python 3.12 modal run modal_train.py::experiments --args "test 1.0 4"
"""
import os
import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).parent
DRIVE = "/content/drive/MyDrive/speech-recognition"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "build-essential")
    .pip_install("torch==2.8.0", "matplotlib")
    .pip_install_from_requirements(HERE / "requirements.txt")
    .pip_install("https://github.com/kpu/kenlm/archive/4cb443e60b7bf2c0ddf3c745378f76cb59e254e5.zip")
    .env({"PYTHONUNBUFFERED": "1"})
    .add_local_dir(HERE / "asr", "/root/asr", ignore=["__pycache__"])
)
app = modal.App("asr-train", image=image)
volume = modal.Volume.from_name("speech-recognition", create_if_missing=True)


@app.function(gpu="A10", cpu=4, memory=16384, volumes={DRIVE: volume}, timeout=6 * 60 * 60)  # 6 h: caps the cost
def train(steps: int = 4000):
    subprocess.run(["python", "-m", "asr.train", "robust-ami", str(steps)], cwd="/root", check=True)


@app.function(gpu="A10", cpu=4, memory=16384, volumes={DRIVE: volume}, timeout=2 * 60 * 60)
def experiments(args: str):
    env = {**os.environ, "ASR_MODEL": f"{DRIVE}/w2v2-robust-ami/final"}
    subprocess.run(["python", "-m", "asr.experiments", *args.split()], cwd="/root", env=env, check=True)
