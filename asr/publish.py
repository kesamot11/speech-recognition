"""Publish to the Hugging Face Hub: the fine-tuned model + the LMs, and the Gradio demo Space.

Log in first, with a *write* token (Colab):
    from huggingface_hub import notebook_login; notebook_login()
Then:
  python -m asr.publish model USER/ee554-wav2vec2-base-10h
      model + vocab.json + lm/3gram.binary + lm/4gram.binary + a model card
  python -m asr.publish space USER/ee554-asr-demo USER/ee554-wav2vec2-base-10h
      the demo: space/ + the asr/ package; the Space reads the model repo for my model and the LM
"""
import sys
from pathlib import Path

from huggingface_hub import HfApi

from asr.decode import MODEL_DIR
from asr.lm import OUT as LM_DIR

ROOT = Path(__file__).resolve().parent.parent

CARD = """---
language: en
license: apache-2.0
library_name: transformers
pipeline_tag: automatic-speech-recognition
base_model: facebook/wav2vec2-base
datasets:
- librispeech_asr
metrics:
- wer
---

# wav2vec2-base fine-tuned with CTC on 10 h of LibriSpeech (Libri-light)

`facebook/wav2vec2-base` fine-tuned with CTC on characters on Libri-light's 10 h labelled set
(4000 steps, 38 min on a Colab T4), for EPFL EE-554. Decoders and n-gram LM: {github}

| LibriSpeech test-clean, WER % | greedy | beam 16 + 4-gram LM (alpha 0.75, beta 3) |
|---|---|---|
| this model | 11.62 | 8.04 |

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
GITHUB = "https://github.com/kesamot11/speech-recognition"


def model(repo, model_dir=MODEL_DIR, lm_dir=LM_DIR):
    api = HfApi()
    api.create_repo(repo, exist_ok=True)
    api.upload_folder(repo_id=repo, folder_path=model_dir, allow_patterns=["*.json", "*.safetensors"])
    for order in (3, 4):
        api.upload_file(path_or_fileobj=lm_dir / f"{order}gram.binary", path_in_repo=f"lm/{order}gram.binary",
                        repo_id=repo)
    card = CARD.replace("{github}", GITHUB).replace("{repo}", repo)
    api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=repo)
    print(f"https://huggingface.co/{repo}")


def space(repo, model_repo):
    api = HfApi()
    api.create_repo(repo, repo_type="space", space_sdk="gradio", exist_ok=True)
    api.add_space_variable(repo, "MY_REPO", model_repo)
    api.upload_folder(repo_id=repo, repo_type="space", folder_path=ROOT / "space")
    api.upload_folder(repo_id=repo, repo_type="space", folder_path=ROOT / "asr", path_in_repo="asr",
                      allow_patterns=["*.py"])
    print(f"https://huggingface.co/spaces/{repo}  (building takes ~5-10 min; see its Logs tab)")


if __name__ == "__main__":
    {"model": model, "space": space}[sys.argv[1]](*sys.argv[2:])
