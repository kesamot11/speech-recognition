"""Step 0 smoke test: versions, device, one wav2vec2-CTC forward pass.

Run:  python -m asr.smoke
"""
import sys

import numpy as np
import torch
import transformers
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

MODEL = "facebook/wav2vec2-base-960h"  # already CTC fine-tuned; we reuse it in step 3
SR = 16_000


def main():
    print(f"python {sys.version.split()[0]} | torch {torch.__version__} | "
          f"transformers {transformers.__version__} | numpy {np.__version__}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", torch.cuda.get_device_name(0) if device == "cuda" else "cpu")

    proc = Wav2Vec2Processor.from_pretrained(MODEL)
    model = Wav2Vec2ForCTC.from_pretrained(MODEL).to(device).eval()

    audio = 0.01 * np.random.default_rng(0).standard_normal(SR).astype(np.float32)  # 1 s of quiet noise
    x = proc(audio, sampling_rate=SR, return_tensors="pt").input_values.to(device)
    with torch.no_grad():
        logits = model(x).logits[0]  # (T frames, V symbols), unnormalised
    T, V = logits.shape
    blank = proc.tokenizer.pad_token_id  # HF calls the CTC blank "<pad>"
    post = logits.softmax(-1)            # per-frame posteriors P(symbol | frame)

    print(f"logits: T={T} frames for 1 s (~{1000 // T} ms/frame), V={V} symbols")
    print(f"blank id={blank} {proc.tokenizer.convert_ids_to_tokens(blank)!r}, "
          f"frames with argmax=blank: {(post.argmax(-1) == blank).float().mean():.0%}")
    assert (T, V) == (49, 32), (T, V)
    print("SMOKE OK")


if __name__ == "__main__":
    main()
