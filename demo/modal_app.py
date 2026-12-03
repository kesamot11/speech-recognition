"""Deploy the Gradio demo (app.py) on Modal: a public HTTPS link, free within Modal's monthly credits.

The image is built once: dependencies, then both acoustic models and the 3-gram LM are downloaded
into it, so a cold start only loads them from disk. The container sleeps after 5 idle minutes.

From the repo root, after `pip install modal` and `modal token new` (log in in the browser):
    MY_REPO=USER/ee554-wav2vec2-base-10h modal deploy demo/modal_app.py
"""
import os
from pathlib import Path

import modal

MY_REPO = os.environ["MY_REPO"]  # the Hub repo from `python -m asr.publish model ...`
HUBERT = "facebook/hubert-large-ls960-ft"
HERE = Path(__file__).parent


def download():
    from huggingface_hub import snapshot_download

    snapshot_download(HUBERT, ignore_patterns=["*.h5"])
    snapshot_download(MY_REPO, ignore_patterns=["lm/4gram.binary"])


image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "build-essential")
    .pip_install_from_requirements(HERE / "requirements.txt")
    .env({"MY_REPO": MY_REPO})
    .run_function(download)
    .add_local_dir(HERE.parent / "asr", "/root/asr", ignore=["__pycache__"])
    .add_local_file(HERE / "app.py", "/root/app.py")
)
app = modal.App("ee554-asr-demo", image=image)


@app.function(cpu=2, memory=4096, max_containers=1, scaledown_window=5 * 60)
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def web():
    import gradio as gr
    from fastapi import FastAPI

    from app import demo

    return gr.mount_gradio_app(FastAPI(), demo, path="/")
