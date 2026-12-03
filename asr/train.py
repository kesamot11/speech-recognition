"""Fine-tune a pretrained wav2vec 2.0 with CTC: wav2vec2-base on 10 h (steps 4-9), or
wav2vec2-large-robust on 10 h + AMI meetings (step 10).

- The pretrained model is SSL-pretrained only: wav2vec2-base learned from 960 h of
  audio with NO transcripts. We put a new, randomly initialised linear layer on
  top (768 -> len(vocab) = 29 symbols) and train everything except the
  CNN feature encoder with CTC on 10 h of transcribed speech.
- collate(): pad_labels and num_frames (asr.ctc) build the CTC targets and lengths.
- CTCTrainer.compute_loss(): logits -> log_softmax -> torch's ctc_loss. That's
  the loss asr.ctc.ctc_forward computes for one utterance.
- ShowProgress: every EVAL_EVERY steps, the best path of one dev utterance before
  and after collapsing, plus greedy WER on DEV_UTTS dev utterances. Expect a
  phase where the model outputs only blanks (the loss sits around 3) before
  letters appear: blank is the easiest way to be "mostly right" early on.

- Step 10, robust-ami: wav2vec2-large-robust was pretrained (no transcripts) on audiobooks AND
  conversational, noisy and telephone speech; we fine-tune it on LibriSpeech 10 h + ~20 h of AMI
  meetings, so it hears spontaneous, accented speech in training. Large = 24 layers x 1024
  (317 M parameters vs 95 M): gradient checkpointing (recompute activations in the backward
  pass) fits it on a T4, at ~1/3 more time.

Run on Colab:  python -m asr.train             (base-10h)
               python -m asr.train robust-ami  (step 10; 4000 steps = 36 min on an A10)
               python -m asr.train robust-ami 12000   (more steps: resumes from the last checkpoint)
Checkpoints go to Drive every 500 steps; re-running resumes from the last one. Raising the
step count continues the linear learning-rate decay over the new total (from 4000 of 12000
steps: back up to ~7e-5).
The final model + vocab land in <run dir>/final, ready for `python -m asr.baseline 0 <run dir>/final`.
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from transformers import (Trainer, TrainerCallback, TrainingArguments,
                          Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC)

from asr import data, text
from asr.ctc import best_path, greedy_decode, min_frames, num_frames, pad_labels
from asr.wer import corpus_wer

DRIVE = Path("/content/drive/MyDrive/speech-recognition")
RUNS = {  # name: (pretrained model, training sets, output dir)
    "base-10h": ("facebook/wav2vec2-base", ["train-10h"], DRIVE / "w2v2-base-10h"),
    "robust-ami": ("facebook/wav2vec2-large-robust", ["train-10h", "ami-train"], DRIVE / "w2v2-robust-ami"),
}
# Knobs (calibrated for a free T4; ~1 h for 4000 steps, see README):
MAX_STEPS = 4000
BATCH = 8          # lower to 4 if CUDA runs out of memory
LR = 1e-4
WARMUP = 500
MAX_SECONDS = 20   # drops 1 training utterance (24.5 s); memory grows with length
EVAL_EVERY = 500
DEV_UTTS = 200


class Utterances(torch.utils.data.Dataset):
    def __init__(self, items, vocab, fe):
        self.items, self.vocab, self.fe = items, vocab, fe

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        it = self.items[k]
        x = self.fe(data.load_audio(it["path"]), sampling_rate=data.SR).input_values[0]  # zero mean, unit var
        return {"input_values": x, "labels": text.encode(text.normalize(it["text"]), self.vocab)}


def collate(batch):
    """Pad a batch: audio with zeros, labels with -100, plus the true lengths for CTC."""
    n = [len(b["input_values"]) for b in batch]
    audio = np.zeros((len(batch), max(n)), np.float32)
    for k, b in enumerate(batch):
        audio[k, :n[k]] = b["input_values"]
    labels, label_lengths = pad_labels([b["labels"] for b in batch])
    return {"input_values": torch.from_numpy(audio),
            "attention_mask": torch.from_numpy((np.arange(max(n)) < np.array(n)[:, None]).astype(np.int64)),
            "labels": torch.from_numpy(labels),
            "label_lengths": torch.tensor(label_lengths),
            "input_lengths": torch.tensor([num_frames(k) for k in n])}


class CTCTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # Large models (layer norm in the CNN) must be told where the zero padding is; base models
        # (group norm) were trained without the mask and work better without it.
        mask = inputs["attention_mask"] if model.config.feat_extract_norm == "layer" else None
        logits = model(inputs["input_values"], attention_mask=mask).logits  # (B, T, V)
        assert logits.shape[1] == inputs["input_lengths"].max(), "num_frames disagrees with the model"
        log_probs = logits.float().log_softmax(-1).transpose(0, 1)    # (T, B, V): ctc_loss wants time first
        loss = F.ctc_loss(log_probs, inputs["labels"], inputs["input_lengths"], inputs["label_lengths"],
                          blank=0, reduction="mean", zero_infinity=True)
        return (loss, logits) if return_outputs else loss


class ShowProgress(TrainerCallback):
    def __init__(self, devs, vocab, fe):
        self.devs, self.vocab, self.fe = devs, vocab, fe  # devs: {name: utterances}

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step % EVAL_EVERY and state.global_step != 1:
            return
        model.eval()
        for name, dev in self.devs.items():
            refs, hyps = [text.normalize(it["text"]) for it in dev], []
            with torch.inference_mode():
                for k, it in enumerate(dev):
                    x = self.fe(data.load_audio(it["path"]), sampling_rate=data.SR, return_tensors="pt").input_values
                    lp = model(x.to(model.device)).logits[0].float().log_softmax(-1).cpu().numpy()
                    hyps.append(greedy_decode(lp, self.vocab))
                    if k == 0:
                        path = "".join("_" if i == 0 else self.vocab[i] for i in best_path(lp))
                        print(f"\n[step {state.global_step}] {name} best path: {path[:120]}")
                        print(f"[step {state.global_step}] collapsed: {hyps[0]!r}")
                        print(f"[step {state.global_step}] reference: {refs[0]!r}")
            print(f"[step {state.global_step}] greedy WER on {len(dev)} {name} utts: "
                  f"{corpus_wer(refs, hyps)['wer']:.1%}\n")
        model.train()


def main(run="base-10h", max_steps=MAX_STEPS, batch=BATCH, dev_utts=DEV_UTTS, cache=data.CACHE, data_dir=data.DATA):
    base, train_sets, out = RUNS[run]
    large = "large" in base
    train_items = [it for name in train_sets for it in data.read_corpus(data.download(name, cache, data_dir))]
    devs = {name: data.read_corpus(data.download(name, cache, data_dir))[:dev_utts]
            for name in ["dev-clean"] + ["ami-dev"] * ("ami-train" in train_sets)}

    vocab = text.build_vocab([text.normalize(it["text"]) for it in train_items])
    keep = []
    for it in train_items:  # too few frames for the labels = infinite CTC loss: drop
        samples = sf.info(it["path"]).frames
        labels = text.encode(text.normalize(it["text"]), vocab)
        if samples <= MAX_SECONDS * data.SR and num_frames(samples) >= min_frames(labels):
            keep.append(it)
    print(f"vocab ({len(vocab)}): {' '.join(vocab)}")
    print(f"training on {len(keep)}/{len(train_items)} utterances")

    fe = Wav2Vec2FeatureExtractor.from_pretrained(base)
    model = Wav2Vec2ForCTC.from_pretrained(
        base, vocab_size=len(vocab), pad_token_id=0,   # pad_token_id = the CTC blank
        mask_time_prob=0.05, layerdrop=0.05)           # regularisation: 10 h is little data
    model.freeze_feature_encoder()                     # the CNN is already good; saves memory

    out.mkdir(parents=True, exist_ok=True)
    (out / "vocab.json").write_text(json.dumps(vocab))
    args = TrainingArguments(
        output_dir=str(out / "checkpoints"), max_steps=max_steps, per_device_train_batch_size=batch,
        learning_rate=LR, warmup_steps=WARMUP, weight_decay=0.005,
        fp16=torch.cuda.is_available(), use_cpu=not torch.cuda.is_available(), logging_steps=50, save_steps=500,
        save_total_limit=1 if large else 2,  # a large checkpoint with optimizer state is ~3.8 GB of Drive
        gradient_checkpointing=large,
        dataloader_num_workers=2, remove_unused_columns=False, report_to="none")
    trainer = CTCTrainer(model=model, args=args, train_dataset=Utterances(keep, vocab, fe),
                         data_collator=collate, callbacks=[ShowProgress(devs, vocab, fe)])
    trainer.train(resume_from_checkpoint=any((out / "checkpoints").glob("checkpoint-*")))

    final = out / "final"
    model.save_pretrained(final)
    fe.save_pretrained(final)
    (final / "vocab.json").write_text(json.dumps(vocab))
    print("saved", final)


if __name__ == "__main__":
    main(*sys.argv[1:2], *map(int, sys.argv[2:3]))
