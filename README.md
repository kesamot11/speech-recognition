# English ASR from the decoder up: wav2vec 2.0 + CTC + my own beam search and n-gram LM

[![tests](https://github.com/kesamot11/speech-recognition/actions/workflows/tests.yml/badge.svg)](https://github.com/kesamot11/speech-recognition/actions/workflows/tests.yml)

**[▶ Live demo](https://kesamot11--asr-demo-web.modal.run/)**: record yourself and compare greedy, beam search and beam + LM side by side (first load ~20 s while the server wakes up). My models and LMs on Hugging Face: [large, LibriSpeech + meetings](https://huggingface.co/kesamot11/wav2vec2-robust-ami), [base, 10 h](https://huggingface.co/kesamot11/wav2vec2-base-10h).

[![The demo: my Czech-accented "the weather in Lausanne was terrible this morning…"; the LM fixes wether, terible, instad](docs/demo.png)](https://kesamot11--asr-demo-web.modal.run/)

The acoustic model is
a pretrained self-supervised model fine-tuned with CTC. **The algorithms around it I wrote
myself**: text normalisation, WER, greedy CTC decoding, the CTC forward algorithm, perplexity,
and CTC prefix beam search with a word n-gram LM (shallow fusion with alpha and beta).

| LibriSpeech test-clean (WER %) | greedy | beam 16, no LM | beam 16 + 4-gram LM |
|---|---|---|---|
| wav2vec2-base, fine-tuned by me on 10 h | 11.62 | 11.47 | **8.04** |

Fine-tuned for 38 minutes on a free Colab T4. The wav2vec 2.0 paper reports ≈11.1 without an LM
for the same setup (BASE, 10 h labelled).

```
 audio 16 kHz ─► CNN feature encoder ─► Transformer ─► linear + log_softmax ─► (T, 29) log posteriors
                 (7 conv layers:                        one row per 20 ms frame:
                  20 ms hop, 25 ms window)              blank, ', a-z, | (word separator)
                                                                │
              ┌──────────────── greedy: argmax per frame, collapse ◄─┤
              │                                                      │
              │   prefix beam search: sum over paths per prefix,  ◄──┘
              │   + alpha·ln P_LM(word | history) + beta at every "|"  ◄── KenLM 4-gram
              ▼
            text ─► normalise ─► WER (edit distance DP: S, D, I)
```

## What I wrote

| file | mine | supporting code |
|---|---|---|
| [asr/text.py](asr/text.py) | `normalize`, `build_vocab`, `encode`, `decode` | |
| [asr/wer.py](asr/wer.py) | edit-distance table, backtrace, corpus WER | alignment printing |
| [asr/ctc.py](asr/ctc.py) | greedy decoding, `num_frames`, `min_frames`, `pad_labels`, `ctc_forward` (α-recursion) | |
| [asr/lm.py](asr/lm.py) | `perplexity` | streaming the LM corpus, `lmplz`, KenLM scorer |
| [asr/beam.py](asr/beam.py) | `beam_step`, `prune`, `prefix_beam_search`, `make_bonus` | `_add` |
| [asr/data.py](asr/data.py), [baseline.py](asr/baseline.py), [train.py](asr/train.py), [decode.py](asr/decode.py), [experiments.py](asr/experiments.py) | | all |

Every algorithm I wrote has unit tests in [tests/](tests). Two of them check my code against an
independent computation:
- `ctc_forward` vs `torch.nn.functional.ctc_loss`
- `prefix_beam_search` with an unpruned beam vs `ctc_forward`: the beam search's score for a text
  must be exactly P(text), the sum over all its paths.

## Results

**Baseline.** Facebook's `wav2vec2-base-960h` (fine-tuned on 960 h) with my greedy decoder:
3.17 % on dev-clean. This checks my decoder and WER on a model with a known result.

**Fine-tuning.** I fine-tuned `wav2vec2-base` (SSL-pretrained on 960 h of audio, no transcripts)
on Libri-light's 10 h labelled set:
- CTC on 29 characters, CNN frozen
- 4000 steps, batch 8, lr 1e-4, 500 warm-up steps
- regularisation: time masking 0.05, LayerDrop 0.05

Final training loss 0.067, **11.56 % on dev-clean (greedy)**. Most errors are words spelt as they sound:
*gospal, appossal, egs, rols, ilustration*.

**Language model.** KenLM, modified Kneser-Ney, trained on every 10th sentence of the LibriSpeech LM
corpus (≈4 M of 40 M sentences, normalised like the transcripts). n-grams of order 3 and above that occur only
once are pruned.

| | perplexity on dev-clean | OOV rate |
|---|---|---|
| 3-gram | 225 | 0.31 % |
| 4-gram | 211 | 0.31 % |

**Prefix beam search + LM**, dev-clean, defaults alpha 0.5 and beta 1.5:

| decoder | WER % | S | D | I |
|---|---|---|---|---|
| greedy | 11.56 | 5573 | 328 | 390 |
| beam 16, no LM | 11.44 | 5520 | 314 | 391 |
| beam 16 + 4-gram (mine) | 8.19 | 3807 | 321 | 327 |
| pyctcdecode + same 4-gram | 7.76 | 3600 | 223 | 400 |

- The LM fixed 329 utterances that greedy got wrong, and broke 2.
- Mine and pyctcdecode give the same output on 74 % of utterances. pyctcdecode additionally prunes beams
  far behind the best one and scores the word boundary differently. Where the two differ, my decoder usually
  has the higher score under its own objective, so it isn't failing to find its best hypothesis.

**Tuning.** All tuning is on dev-clean; test-clean was run once, with the winners.

![alpha x beta](docs/alpha_beta.png)

At alpha 0.75, beta trades deletions for insertions:

| beta | S | D | I | WER % |
|---|---|---|---|---|
| 0 | 726 | 102 | 41 | 8.91 |
| 1 | 722 | 92 | 44 | 8.80 |
| 2 | 718 | 81 | 47 | 8.67 |
| **3** | 715 | **71** | **51** | **8.58** |
| 4 | 716 | 68 | 59 | 8.64 |

![beam width](docs/beam_width.png)

Final, beam 16, alpha 0.75, beta 3:

| decoder | dev-clean | test-clean |
|---|---|---|
| greedy | 11.56 | 11.62 |
| beam, no LM | 11.44 | 11.47 |
| beam + 3-gram | 7.94 | 8.05 |
| beam + 4-gram | 7.94 | **8.04** |

**My own voice.** I recorded a 13 s clip on my phone: spontaneous, Czech-accented English.
The reference was *"yo hello hello uh my name is tom i'm here in lausanne and yeah i'm doing good yeah yeah"*.
All CTC models below use my decoder and my 4-gram (alpha 0.75, beta 3). It is one 19-word clip, so
1 word = 5 %.

| acoustic model | training speech | greedy | + my LM |
|---|---|---|---|
| mine, wav2vec2-base | 10 h audiobooks | 84 % | 63 % |
| **mine, wav2vec2-large-robust** (below) | 10 h audiobooks + 20 h meetings | **21 %** | **21 %** |
| wav2vec2-base-960h | 960 h audiobooks | 53 % | 68 % |
| wav2vec2-large-xlsr-53-english | Common Voice EN | 53 % | 58 % |
| wav2vec2-large-960h-lv60-self | 60 k h unlabelled + 960 h | 37 % | 47 % |
| **hubert-large-ls960-ft** | 60 k h unlabelled + 960 h | 37 % | **32 %** |
| whisper-small (not CTC, its own decoder) | 680 k h from the web | 5 % | |

**My model for real speech.** My 10 h model only ever heard read audiobooks. To make it work on my voice I
fine-tuned `wav2vec2-large-robust` (pretrained on audiobooks, telephone and noisy speech) on the same 10 h plus
~20 h of the [AMI meeting corpus](https://huggingface.co/datasets/edinburghcstr/ami): spontaneous, often
non-native English from headset microphones, segments of 1 s or more.
- 12000 steps, batch 8, gradient checkpointing, fp16: 1 h 50 min on a Modal A10 (≈ $2.5)
- after 4000 steps it was still at 30 % on dev-clean: a large model outputs only blanks for longer, and each
  utterance had been seen 1.5 times (the 10 h model: 11 times). Continuing to 12000 steps brought it to 15 %.

Beam 16, alpha 1.0, beta 4 (tuned on dev-clean), WER %:

| decoder | dev-clean | test-clean | AMI dev | AMI test |
|---|---|---|---|---|
| greedy | 15.18 | 15.21 | 16.47 | 25.59 |
| beam, no LM | 14.56 | 14.51 | 15.78 | 25.01 |
| beam + 4-gram | 7.75 | **7.78** | **15.70** | 26.07 |

- On my clip: 84 % → **21 %**. The 4 errors left: *yo → your*, *uh → um*, an extra *uh*, *lausanne → loan*.
- With the LM it beats my 10 h model on test-clean too (7.78 vs 8.04), though only a third of its training audio is LibriSpeech.
- The LM is trained on book text, so it does nothing on meetings (dev) and slightly hurts on AMI test: fillers,
  restarts and *yeah yeah* are not in books. A domain mismatch in the LM, not only in the acoustic model.
- AMI test is 9 points worse than dev: each is the first shard of its split, so a few meetings and speakers.

**10 more sentences of mine**, read from a script (casual wording, but read, not improvised): phone microphone,
89 s, 183 words. Each model with its own alpha and beta (10 h: 0.75 / 3, large: 1.0 / 4):

| WER % | spontaneous clip (19 words) | 10 read sentences: greedy | + 4-gram |
|---|---|---|---|
| mine, 10 h audiobooks | 84 / 63 | 24.6 | 21.3 |
| mine, 10 h audiobooks + 20 h meetings | **21** / **21** | 26.8 | **18.0** |

- On read speech the gap almost closes: it is what the 10 h model was trained on. The large model wins where speech
  gets spontaneous.
- The large model's greedy output misspells more (*studdy, mettro, ammasing*) and the LM fixes most of it
  (26.8 → 18.0); the 10 h model gains little from the LM here (24.6 → 21.3).
- What neither model gets: names and words not in English books (*EPFL, Lausanne, svíčková*), and *GPU*.

## What each knob does

| knob | what it is | what I saw |
|---|---|---|
| **alpha** | LM weight in `score = ln P_ac + alpha · ln P_LM + beta · #words` | 0 → 0.75: 12.6 → 8.9 % (at beta 0). Beyond that, WER rises again (1.5: 9.2 %): the LM starts overriding correct acoustics, and since every word costs alpha · ln P_LM < 0, dropping words starts to pay. |
| **beta** | word insertion bonus. With a minus sign it is the "word insertion penalty" of HMM decoders: same parameter, opposite sign convention | It counters the LM's per-word cost. As beta goes up, D goes down and I goes up; best where D + I is smallest. A larger alpha wants a larger beta. Without an LM (alpha = 0), beta only adds words and hurts. |
| **beam width** | number of prefixes kept after each frame | Big gains up to about 16 (1 → 16: 13.4 → 8.6 %), then only −0.1 to −0.2 per doubling at twice the time. Time is linear in width, not exponential: pruning makes every frame cost width × symbols. Width 1 + LM is *worse* than no LM: a prefix in the middle of a word hasn't paid its LM cost yet, so it always beats the one that just paid, and with one slot there is no recovery. |
| **LM order** | words of history (n − 1) | 3-gram = 4-gram here (7.94 vs 7.94). The LM mostly fixes spelling within a word, where knowing which words exist is enough. The 4-gram's lower perplexity (211 vs 225) doesn't turn into lower WER. |
| **token_min_logp** | per frame, try only symbols with log P > −5 | CTC posteriors are peaky (1–2 symbols per frame pass), so the search is fast in pure Python (dev-clean in about 2 min). |
| **training data** | hours and *diversity* | 10 h → 960 h of audiobooks: 84 → 53 % on my voice. Audiobooks → web-scale speech (Whisper): 5 %. The domain matters: speaker, style, microphone, vocabulary. |

## Run it

Laptop (unit tests only, no GPU): `pip install -r requirements-local.txt && pytest`.

Colab (free T4): open [notebooks/colab.ipynb](notebooks/colab.ipynb) and run the sections in order:

| step | command |
|---|---|
| data | `python -m asr.data` |
| baseline | `python -m asr.baseline` |
| fine-tune | `python -m asr.train` |
| LM | `python -m asr.lm 4` |
| decoders | `python -m asr.decode 0` |
| experiments | `python -m asr.experiments sweep \| beam \| test \| mine` |
| model + LMs to the Hub | `python -m asr.publish base-10h USER/wav2vec2-base-10h` |
| demo on Modal | `HF_USER=USER modal deploy demo/modal_app.py` |

Checkpoints, LMs, log posteriors and plots are kept on Google Drive.
