"""Greedy vs prefix beam search (without / with the LM) vs pyctcdecode, on dev-clean.

- The acoustic model runs once over dev-clean and its log posteriors (T, V) per
  utterance are saved on Drive (next to the model). Every decoder then gets the
  *same* log posteriors, so WER differences come from the decoder alone. Decoding
  needs no GPU, and asr/experiments.py reuses the file.
- Decoders, from dumb to smart:
    greedy                 best path, collapse
    beam search, no LM     sums over paths per prefix; usually ~ the same as greedy,
                           since the fine-tuned model's posteriors are very peaky
    beam search + LM       + alpha * ln P_LM(word | history) + beta per word
    pyctcdecode + LM       the reference implementation of the same algorithm
- asr.beam vs pyctcdecode: same alpha, beta, beam width, token_min_logp, same KenLM.
  Expect close WERs and mostly identical outputs, not 100%: pyctcdecode also drops
  beams more than 10 nats behind the best one (beam_prune_logp) and handles the
  word boundary slightly differently.

Run on Colab:
  python -m asr.decode              (first 200 dev-clean utterances)
  python -m asr.decode 0            (all 2703)
  python -m asr.decode 200 32 0.5 1.5 4    (limit, beam width, alpha, beta, LM order)
The first run computes the log posteriors (GPU: ~2 min, CPU: much slower), later runs load them.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from asr import data, text
from asr.beam import TOKEN_MIN_LOGP, make_bonus, prefix_beam_search
from asr.ctc import greedy_decode
from asr.lm import OUT as LM_DIR, scorer
from asr.wer import align, corpus_wer, format_alignment

# ASR_MODEL=<dir> python -m asr.experiments ...  evaluates another model, e.g. .../w2v2-robust-ami/final
MODEL_DIR = Path(os.environ.get("ASR_MODEL", "/content/drive/MyDrive/speech-recognition/w2v2-base-10h/final"))
BEAM, ALPHA, BETA, ORDER = 16, 0.5, 1.5, 4  # alpha, beta: pyctcdecode's defaults; tuned in asr/experiments.py


def acoustic_model(model_dir=MODEL_DIR):
    """The fine-tuned model as a function: 16 kHz audio (numpy) -> (T, V) log posteriors."""
    import torch
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

    device = "cuda" if torch.cuda.is_available() else "cpu"
    fe = Wav2Vec2FeatureExtractor.from_pretrained(model_dir)
    model = Wav2Vec2ForCTC.from_pretrained(model_dir).to(device).eval()

    def log_posteriors(audio):
        x = fe(audio, sampling_rate=data.SR, return_tensors="pt").input_values
        with torch.inference_mode():
            return model(x.to(device)).logits[0].float().log_softmax(-1).cpu().numpy()

    return log_posteriors


def posteriors(split="dev-clean", model_dir=MODEL_DIR):
    """(list of (T, V) log posteriors, list of normalised references) for a split.

    The first call runs the model over the split and saves them on Drive; later calls load them.
    """
    path = model_dir.parent / f"logprobs-{split}.npz"
    if not path.exists():
        items = data.read_corpus(data.download(split))
        model, lps, start = acoustic_model(model_dir), [], time.time()
        for k, it in enumerate(items):
            lps.append(model(data.load_audio(it["path"])))
            if (k + 1) % 500 == 0:
                print(f"{k + 1}/{len(items)} utterances, {time.time() - start:.0f} s")
        np.savez(path, lp=np.concatenate(lps), lens=[len(lp) for lp in lps],
                 refs=[text.normalize(it["text"]) for it in items])
        print("saved", path)
    f = np.load(path)
    return np.split(f["lp"], np.cumsum(f["lens"])[:-1]), [str(r) for r in f["refs"]]


def run(name, decode, lps, refs):
    start = time.time()
    hyps = [" ".join(decode(lp).split()) for lp in lps]
    res = corpus_wer(refs, hyps)
    print(f"{name:24s} WER {res['wer']:6.2%}  (S={res['S']} D={res['D']} I={res['I']})"
          f"  {time.time() - start:6.1f} s")
    return hyps


def main(limit=200, beam=BEAM, alpha=ALPHA, beta=BETA, order=ORDER, model_dir=MODEL_DIR, lm_dir=LM_DIR):
    lps, refs = posteriors("dev-clean", model_dir)
    lps, refs = lps[:limit or None], refs[:limit or None]
    vocab = json.loads((model_dir / "vocab.json").read_text())
    lm_path = lm_dir / f"{order}gram.binary"
    bonus = make_bonus(scorer(lm_path), alpha, beta)
    print(f"{len(refs)} dev-clean utterances | beam width {beam}, alpha {alpha}, beta {beta}, {order}-gram\n")

    greedy = run("greedy", lambda lp: greedy_decode(lp, vocab), lps, refs)
    run("beam search, no LM", lambda lp: prefix_beam_search(lp, vocab, beam)[0][0], lps, refs)
    mine = run("beam search + LM", lambda lp: prefix_beam_search(lp, vocab, beam, bonus)[0][0], lps, refs)

    from pyctcdecode import build_ctcdecoder
    labels = ["" if i == 0 else " " if s == text.SEP else s for i, s in enumerate(vocab)]
    ref_dec = build_ctcdecoder(labels, str(lm_path), alpha=alpha, beta=beta)
    theirs = run("pyctcdecode + LM", lambda lp: ref_dec.decode(lp, beam_width=beam, token_min_logp=TOKEN_MIN_LOGP),
                 lps, refs)
    print(f"\nasr.beam == pyctcdecode on {sum(a == b for a, b in zip(mine, theirs))}/{len(refs)} utterances")

    fixed = [(r, g, y) for r, g, y in zip(refs, greedy, mine) if g != r and y == r]
    broke = sum(g == r and y != r for r, g, y in zip(refs, greedy, mine))
    print(f"the LM fixed {len(fixed)} utterances greedy got wrong, and broke {broke} it got right")
    for r, g, y in sorted(fixed, key=lambda f: len(f[0]))[:3]:  # shortest, so they fit on screen
        print("\ngreedy vs reference:\n" + format_alignment(align(r.split(), g.split())))


if __name__ == "__main__":
    args = sys.argv[1:]
    main(*(f(a) for f, a in zip((int, int, float, float, int), args)))
