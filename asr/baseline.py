"""Step 3 baseline: a pretrained CTC model + YOUR greedy decoder + YOUR WER.

Plumbing, but read the loop: audio -> model -> logits (T, V) -> log_softmax ->
your greedy_decode -> normalise -> your corpus_wer. That's the whole recogniser
without a language model. The model (wav2vec2-base fine-tuned on 960 h of
LibriSpeech by Facebook) is someone else's: this step checks *your* decoder and
WER on a model with a known result before you train your own in step 4.

Run on Colab:  python -m asr.baseline          (all of dev-clean, a few minutes on a T4)
               python -m asr.baseline 100      (first 100 utterances, quick check)
               python -m asr.baseline 0 /content/drive/MyDrive/ee554-asr/w2v2-base-10h/final
                                               (YOUR step-4 model; 0 = all utterances)
"""
import json
import sys
import time
from pathlib import Path

import torch
from transformers import Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

from asr import data, text
from asr.ctc import best_path, greedy_decode
from asr.wer import align, corpus_wer, format_alignment

MODEL = "facebook/wav2vec2-base-960h"


def load_vocab(model_name):
    """id -> symbol list: your vocab.json for your own model, the tokenizer's for a hub model."""
    if Path(model_name).is_dir():
        return json.loads((Path(model_name) / "vocab.json").read_text())
    tok = Wav2Vec2CTCTokenizer.from_pretrained(model_name)
    return tok.convert_ids_to_tokens(list(range(len(tok))))


def main(limit=None, model_name=MODEL, split="dev-clean", cache=data.CACHE, data_dir=data.DATA):
    items = data.read_corpus(data.download(split, cache, data_dir))[:limit]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fe = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
    model = Wav2Vec2ForCTC.from_pretrained(model_name).to(device).eval()
    vocab = load_vocab(model_name)
    blank = model.config.pad_token_id  # HF calls the CTC blank "<pad>"; yours is "<blank>", id 0
    print(f"model vocab ({len(vocab)}), blank={blank}:", " ".join(vocab))

    refs, hyps, start = [], [], time.time()
    for k, it in enumerate(items):  # ponytail: batch of 1 = no padding to strip; batch if speed matters
        x = fe(data.load_audio(it["path"]), sampling_rate=data.SR, return_tensors="pt").input_values
        with torch.inference_mode():
            log_probs = model(x.to(device)).logits[0].log_softmax(-1).cpu().numpy()  # (T, V)
        hyp = greedy_decode(log_probs, vocab, blank)
        refs.append(text.normalize(it["text"]))
        hyps.append(text.normalize(hyp))
        if k == 0:
            path = best_path(log_probs)
            print(f"\n{it['id']}: T={len(path)} frames for {len(x[0]) / data.SR:.1f} s")
            print("best path:", "".join("_" if i == blank else vocab[i] for i in path[:100]), "...")
            print("collapsed:", hyp, "\n")
        if (k + 1) % 500 == 0:
            print(f"{k + 1}/{len(items)} utterances, {time.time() - start:.0f} s")

    res = corpus_wer(refs, hyps)
    print(f"\n{split}: {len(items)} utts in {time.time() - start:.0f} s | "
          f"WER {res['wer']:.2%}  (S={res['S']} D={res['D']} I={res['I']} N={res['N']})")
    wrong = sorted((p for p in zip(refs, hyps) if p[0] != p[1]), key=lambda p: len(p[0]))
    for r, h in wrong[:3]:  # the 3 shortest utterances with errors, so they fit on screen
        print("\n" + format_alignment(align(r.split(), h.split())))


if __name__ == "__main__":
    main(int(sys.argv[1]) or None if len(sys.argv) > 1 else None, *sys.argv[2:3])
