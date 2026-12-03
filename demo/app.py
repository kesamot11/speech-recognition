"""Gradio demo: a CTC acoustic model + my prefix beam search + my KenLM n-gram LM.

Deployed on Modal by modal_app.py. MY_REPO (env) is the Hub repo with my fine-tuned model
and the LMs; locally it can be a directory with the same layout.
Locally, from the repo root:  MY_REPO=USER/ee554-wav2vec2-base-10h PYTHONPATH=. python demo/app.py
"""
import functools
import json
import os
from pathlib import Path

import gradio as gr
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoFeatureExtractor, AutoModelForCTC, AutoTokenizer

from asr import data
from asr.beam import make_bonus, prefix_beam_search
from asr.ctc import greedy_decode
from asr.lm import scorer

MY_REPO = os.environ.get("MY_REPO", "")
MODELS = {"HuBERT-large (Facebook, fine-tuned on 960 h)": "facebook/hubert-large-ls960-ft"}
if MY_REPO:
    MODELS["My wav2vec2-base (fine-tuned on 10 h)"] = MY_REPO
MAX_SECONDS = 30

INTRO = """# Speech recognition: CTC + my own beam search and n-gram LM
Built for EPFL EE-554. The acoustic model turns every 20 ms of audio into letter probabilities (CTC).
**The decoders and the language model are mine**: greedy decoding, CTC prefix beam search, and shallow fusion
with a KenLM 3-gram (`score = ln P_acoustic + alpha · ln P_LM + beta · #words`).
[Code, results and experiments on GitHub](https://github.com/kesamot11/speech-recognition).

Both acoustic models were trained on **audiobooks**: expect clear, read English to work much better
than spontaneous or accented speech.
"""


def fetch(repo, name):
    """A file of a Hub repo, or of a local directory with the same layout."""
    return str(Path(repo) / name) if Path(repo).is_dir() else hf_hub_download(repo, name)


@functools.lru_cache(maxsize=None)
def acoustic(repo):
    fe = AutoFeatureExtractor.from_pretrained(repo)
    model = AutoModelForCTC.from_pretrained(repo).eval()
    if repo == MY_REPO:  # my vocab.json: the id -> symbol list
        vocab = json.loads(Path(fetch(repo, "vocab.json")).read_text())
    else:  # Facebook's models spell in capitals; the LM is lowercase
        tok = AutoTokenizer.from_pretrained(repo)
        vocab = [t.lower() if len(t) == 1 else t for t in tok.convert_ids_to_tokens(list(range(len(tok))))]
    return fe, model, vocab, model.config.pad_token_id


@functools.lru_cache(maxsize=None)
def lm():
    return scorer(fetch(MY_REPO, "lm/3gram.binary"))


def transcribe(path, model_name, alpha, beta, width):
    if path is None:
        raise gr.Error("Record or upload some audio first.")
    audio = data.load_any(path)[: MAX_SECONDS * data.SR]
    fe, model, vocab, blank = acoustic(MODELS[model_name])
    x = fe(audio, sampling_rate=data.SR, return_tensors="pt").input_values
    with torch.inference_mode():
        lp = model(x).logits[0].float().log_softmax(-1).numpy()

    width = int(width)
    greedy = greedy_decode(lp, vocab, blank)
    no_lm = prefix_beam_search(lp, vocab, width, blank=blank)[0][0]
    nbest = prefix_beam_search(lp, vocab, width, make_bonus(lm(), alpha, beta), blank)
    path = "".join("_" if i == blank else "·" if vocab[i] == "|" else vocab[i] for i in np.argmax(lp, 1))
    return greedy, no_lm, nbest[0][0], [[t, round(float(s), 2)] for t, s in nbest[:5]], path


with gr.Blocks(title="EE-554 ASR demo") as demo:
    gr.Markdown(INTRO)
    with gr.Row():
        with gr.Column():
            audio = gr.Audio(sources=["microphone", "upload"], type="filepath", label=f"English speech (max {MAX_SECONDS} s)")
            model = gr.Dropdown(list(MODELS), value=next(iter(MODELS)), label="Acoustic model")
            alpha = gr.Slider(0, 2, 0.75, step=0.05, label="alpha: LM weight")
            beta = gr.Slider(-2, 5, 3.0, step=0.25, label="beta: word insertion bonus")
            width = gr.Slider(1, 64, 16, step=1, label="beam width")
            button = gr.Button("Transcribe", variant="primary")
        with gr.Column():
            out_greedy = gr.Textbox(label="Greedy: best path, collapsed")
            out_beam = gr.Textbox(label="Prefix beam search, no LM")
            out_lm = gr.Textbox(label="Prefix beam search + 3-gram LM")
            out_nbest = gr.Dataframe(headers=["hypothesis", "score (ln)"], label="n-best list, beam + LM")
            out_path = gr.Textbox(label="Best path: one symbol per 20 ms frame (_ blank, · word separator)", lines=4)
    button.click(transcribe, [audio, model, alpha, beta, width], [out_greedy, out_beam, out_lm, out_nbest, out_path])

if __name__ == "__main__":
    demo.launch()
