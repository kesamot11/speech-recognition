# Plan

English ASR for EE-554: pretrained SSL model (wav2vec 2.0) fine-tuned with CTC on
characters, my own decoders (greedy, prefix beam search + n-gram LM), my own WER.

**Me** = I write it from a skeleton with TODOs + tests. **Plumbing** = provided.

| # | Step | Me | Status |
|---|------|----|--------|
| 0 | Repo, Colab notebook, smoke test | | done |
| 1 | Data (Libri-light 10 h, dev-clean, test-clean); text normalisation + character vocab with blank | normalise, vocab, encode/decode | done |
| 2 | WER: edit distance DP, S/D/I counts + backtrace | all | done |
| 3 | Baseline: pretrained `wav2vec2-base-960h` + my greedy decoder → WER on dev-clean | greedy CTC decoding | done: 3.17% WER dev-clean |
| 4 | Fine-tune `wav2vec2-base` with CTC; log loss; print per-frame argmax before/after collapse | CTC labels/lengths; CTC forward algorithm (α-recursion) vs `torch` ctc_loss | done: 11.56% WER dev-clean (greedy, 4000 steps, 38 min on T4) |
| 5 | Train a 3/4-gram KenLM on LibriSpeech LM text | perplexity | done: PPL dev-clean 3-gram ~225, 4-gram ~211, OOV 0.31% |
| 6 | CTC prefix beam search + LM (alpha, beta), check against pyctcdecode | all | done: dev-clean greedy 11.56%, beam 11.44%, beam+4-gram 8.19% (pyctcdecode 7.76%), beam 16, alpha 0.5, beta 1.5 |
| 7 | Experiments: greedy vs beam vs beam+LM; sweep alpha, beta, beam width; own recordings | | done: alpha 0.75, beta 3, beam 16 (tuned on dev); test-clean greedy 11.62% -> beam+4-gram 8.04% (3-gram 8.05%); own recording 84% -> 63% |
| 8 | README: results + what each knob does (exam revision) | | done: README.md + docs/ plots |
| 9 | Demo + CV polish: Gradio app on Modal (HF Spaces now need PRO for Gradio), CI tests badge, model on HF Hub. Demo acoustic model: `facebook/hubert-large-ls960-ft` (best CTC on my own voice: 37% greedy, 32% with my beam + 4-gram; my 10 h model 84%/63%) + my decoder + my LM | done | live: https://kesamot11--ee554-asr-demo-web.modal.run |
| 10 | My model on real speech: fine-tune `wav2vec2-large-robust` on LibriSpeech 10 h + ~20 h AMI meetings; compare with the 10 h model on LibriSpeech, AMI and my own recordings | record 5-10 test sentences | trained, published, in the demo: test-clean 7.78 %, AMI dev 15.7 %, my clip 84 % → 21 % |
