"""Publish to the Hugging Face Hub: a fine-tuned model + the LMs (the demo, demo/, downloads them from there).

Log in first, with a *write* token (Colab: `from huggingface_hub import notebook_login; notebook_login()`,
a laptop: `uvx --from huggingface_hub hf auth login`). Then:
  python -m asr.publish RUN USER/REPO [MODEL_DIR] [LM_DIR]
      model + vocab.json + lm/3gram.binary + lm/4gram.binary + a model card
  python -m asr.publish base-10h USER/ee554-wav2vec2-base-10h          (Colab, step 9)
  python -m asr.publish robust-ami USER/ee554-wav2vec2-robust-ami DIR LM_DIR   (step 10, model from Modal)
MODEL_DIR, LM_DIR default to the Drive paths. Only huggingface_hub is needed.
"""
import sys
from pathlib import Path

from huggingface_hub import HfApi

DRIVE = Path("/content/drive/MyDrive/ee554-asr")
GITHUB = "https://github.com/kesamot11/speech-recognition"
RUNS = {
    "base-10h": dict(
        base="facebook/wav2vec2-base",
        datasets="- librispeech_asr",
        title="wav2vec2-base fine-tuned with CTC on 10 h of LibriSpeech (Libri-light)",
        about="`facebook/wav2vec2-base` fine-tuned with CTC on characters on Libri-light's 10 h labelled set\n"
              "(4000 steps, 38 min on a Colab T4), for EPFL EE-554.",
        results="| LibriSpeech test-clean, WER % | greedy | beam 16 + 4-gram LM (alpha 0.75, beta 3) |\n"
                "|---|---|---|\n"
                "| this model | 11.62 | 8.04 |",
    ),
    "robust-ami": dict(
        base="facebook/wav2vec2-large-robust",
        datasets="- librispeech_asr\n- edinburghcstr/ami",
        title="wav2vec2-large-robust fine-tuned with CTC on LibriSpeech 10 h + AMI meetings",
        about="`facebook/wav2vec2-large-robust` fine-tuned with CTC on characters on Libri-light's 10 h labelled set\n"
              "plus ~20 h of AMI meetings (headset microphones, segments of 1 s or more), 12000 steps, batch 8,\n"
              "1 h 50 min on a Modal A10, for EPFL EE-554. Made for spontaneous and accented speech, where the\n"
              "audiobook-only model breaks down.",
        results="| WER %, beam 16, alpha 1.0, beta 4 (tuned on dev-clean) | dev-clean | test-clean | AMI dev | AMI test |\n"
                "|---|---|---|---|---|\n"
                "| greedy | 15.18 | 15.21 | 16.47 | 25.59 |\n"
                "| beam, no LM | 14.56 | 14.51 | 15.78 | 25.01 |\n"
                "| beam + 4-gram LM | 7.75 | 7.78 | 15.70 | 26.07 |\n\n"
                "AMI: individual headset microphones, the first shard of each split (dev ~1.8 h). The LM is trained on\n"
                "book text, so it helps a lot on audiobooks and not at all on meetings (fillers, broken sentences).",
    ),
}

CARD = """---
language: en
license: apache-2.0
library_name: transformers
pipeline_tag: automatic-speech-recognition
base_model: {base}
datasets:
{datasets}
metrics:
- wer
---

# {title}

{about} Decoders and n-gram LM: {github}

{results}

Files:
- the model (`config.json`, `model.safetensors`, `preprocessor_config.json`)
- `vocab.json`: the **id -> symbol list** (id 0 = CTC blank `<blank>`, `|` = word separator).
  It is a list, not a Hugging Face tokenizer, so decode with the code from the GitHub repo.
- `lm/3gram.binary`, `lm/4gram.binary`: KenLM word LMs trained on 1/10 of the LibriSpeech LM corpus
  (dev-clean perplexity 225 / 211)

```python
import json
import torch
from huggingface_hub import hf_hub_download
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC
from asr.ctc import greedy_decode  # from {github}

repo = "{repo}"
fe = Wav2Vec2FeatureExtractor.from_pretrained(repo)
model = Wav2Vec2ForCTC.from_pretrained(repo).eval()
vocab = json.load(open(hf_hub_download(repo, "vocab.json")))
x = fe(audio_16khz, sampling_rate=16000, return_tensors="pt").input_values
with torch.inference_mode():
    log_probs = model(x).logits[0].log_softmax(-1).numpy()
print(greedy_decode(log_probs, vocab))
```
"""


def model(run, repo, model_dir=None, lm_dir=DRIVE / "lm"):
    model_dir, lm_dir = Path(model_dir or DRIVE / f"w2v2-{run}" / "final"), Path(lm_dir)
    card = CARD.format(**RUNS[run], github=GITHUB, repo=repo)
    api = HfApi()
    api.create_repo(repo, exist_ok=True)
    api.upload_folder(repo_id=repo, folder_path=model_dir, allow_patterns=["*.json", "*.safetensors"])
    for order in (3, 4):
        api.upload_file(path_or_fileobj=lm_dir / f"{order}gram.binary", path_in_repo=f"lm/{order}gram.binary",
                        repo_id=repo)
    api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=repo)
    print(f"https://huggingface.co/{repo}")


if __name__ == "__main__":
    model(*sys.argv[1:])
