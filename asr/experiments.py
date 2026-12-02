"""Step 7: experiments. Plumbing: you run them, and explaining the results is the exam part.

Read this:
- Tune on dev, report on test. alpha, beta and the beam width are hyperparameters:
  we pick them on dev-clean, then run test-clean ONCE with the winners. Picking them
  on test would make the test WER too optimistic: you'd have fitted the test set.
- The sweeps use the first N_DEV dev-clean utterances, so each takes ~5-10 min on a
  CPU runtime. They reuse the saved log posteriors from step 6 (no GPU needed).
- What to look at:
    sweep  alpha x beta. alpha = LM weight, beta = word insertion bonus. Look at how
           D and I move with beta: too small -> deletions, too big -> insertions.
    beam   beam width 1 ... 64: WER vs time. Where does a wider beam stop paying off?
    test   the final table, dev and test: greedy / beam / beam + 3-gram / beam + 4-gram.
    mine   your own recordings: quiet, noisy, accented. How far is that from LibriSpeech?

Run on Colab:
  python -m asr.experiments sweep                  (~10 min)
  python -m asr.experiments beam  ALPHA BETA       (~5 min)
  python -m asr.experiments test  ALPHA BETA       (~15 min; first time also runs the model on test-clean: GPU)
  python -m asr.experiments mine  ALPHA BETA       (audio files in Drive: ee554-asr/my-recordings)
Plots land in Drive: ee554-asr/results/.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from asr import data, text
from asr.beam import make_bonus, prefix_beam_search
from asr.ctc import greedy_decode
from asr.decode import BEAM, MODEL_DIR, acoustic_model, posteriors
from asr.lm import OUT as LM_DIR, scorer
from asr.wer import corpus_wer

N_DEV = 500
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]
BETAS = [0.0, 1.0, 2.0, 3.0, 4.0]
WIDTHS = [1, 2, 4, 8, 16, 32, 64]
RESULTS = Path("/content/drive/MyDrive/ee554-asr/results")
MINE = Path("/content/drive/MyDrive/ee554-asr/my-recordings")


def evaluate(decode, lps, refs):
    """WER dict (wer, S, D, I, N) + seconds for one decoder over a list of utterances."""
    start = time.time()
    res = corpus_wer(refs, [" ".join(decode(lp).split()) for lp in lps])
    return res, time.time() - start


def beam_lm(vocab, lm, alpha, beta, width=BEAM):
    bonus = make_bonus(lm, alpha, beta)
    return lambda lp: prefix_beam_search(lp, vocab, width, bonus)[0][0]


def sweep(model_dir=MODEL_DIR, lm_dir=LM_DIR, out=RESULTS, n=N_DEV):
    lps, refs = posteriors("dev-clean", model_dir)
    lps, refs = lps[:n], refs[:n]
    vocab = json.loads((model_dir / "vocab.json").read_text())
    lm = scorer(lm_dir / "4gram.binary")
    print(f"alpha x beta on {len(refs)} dev-clean utterances, beam {BEAM}, 4-gram. WER %:\n")
    print("alpha \\ beta " + "".join(f"{b:>8}" for b in BETAS))
    table = {}
    for a in ALPHAS:
        for b in BETAS:
            table[a, b] = evaluate(beam_lm(vocab, lm, a, b), lps, refs)[0]
        print(f"{a:>12} " + "".join(f"{100 * table[a, b]['wer']:8.2f}" for b in BETAS), flush=True)

    best = min(table, key=lambda k: table[k]["wer"])
    print(f"\nbest: alpha {best[0]}, beta {best[1]}: WER {table[best]['wer']:.2%}")
    print(f"\nat alpha {best[0]}, how beta trades deletions for insertions:")
    for b in BETAS:
        r = table[best[0], b]
        print(f"  beta {b:3}: S={r['S']:4d} D={r['D']:4d} I={r['I']:4d}   WER {r['wer']:.2%}")

    import matplotlib.pyplot as plt
    wer = np.array([[100 * table[a, b]["wer"] for b in BETAS] for a in ALPHAS])
    fig, ax = plt.subplots(figsize=(6, 4.5))
    im = ax.imshow(wer, cmap="RdYlGn_r")  # green = low WER
    ax.set(xticks=range(len(BETAS)), xticklabels=BETAS, yticks=range(len(ALPHAS)), yticklabels=ALPHAS,
           xlabel="beta (word insertion bonus)", ylabel="alpha (LM weight)",
           title=f"WER % on {len(refs)} dev-clean utts, beam {BEAM}, 4-gram")
    for i in range(len(ALPHAS)):
        for j in range(len(BETAS)):
            ax.text(j, i, f"{wer[i, j]:.1f}", ha="center", va="center")
    fig.colorbar(im)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "alpha_beta.png", dpi=150, bbox_inches="tight")
    print("\nsaved", out / "alpha_beta.png")


def beam_widths(alpha, beta, model_dir=MODEL_DIR, lm_dir=LM_DIR, out=RESULTS, n=N_DEV):
    lps, refs = posteriors("dev-clean", model_dir)
    lps, refs = lps[:n], refs[:n]
    vocab = json.loads((model_dir / "vocab.json").read_text())
    lm = scorer(lm_dir / "4gram.binary")
    evaluate(beam_lm(vocab, lm, alpha, beta, 1), lps, refs)  # warm the LM cache, so timings compare
    print(f"beam width on {len(refs)} dev-clean utterances, alpha {alpha}, beta {beta}, 4-gram:\n")
    rows = []
    for w in WIDTHS:
        res, secs = evaluate(beam_lm(vocab, lm, alpha, beta, w), lps, refs)
        rows.append((w, 100 * res["wer"], secs))
        print(f"  width {w:3d}: WER {res['wer']:6.2%}  {secs:6.1f} s", flush=True)

    import matplotlib.pyplot as plt
    w, wer, secs = zip(*rows)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(w, wer, "o-", color="C0")
    ax.set(xscale="log", xticks=w, xticklabels=w, xlabel="beam width", ylabel="WER %",
           title=f"{len(refs)} dev-clean utts, alpha {alpha}, beta {beta}")
    ax2 = ax.twinx()
    ax2.plot(w, secs, "s--", color="C1")
    ax2.set_ylabel("decoding time, s", color="C1")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "beam_width.png", dpi=150, bbox_inches="tight")
    print("\nsaved", out / "beam_width.png")


def test(alpha, beta, model_dir=MODEL_DIR, lm_dir=LM_DIR):
    vocab = json.loads((model_dir / "vocab.json").read_text())
    decoders = {
        "greedy": lambda lp: greedy_decode(lp, vocab),
        "beam, no LM": lambda lp: prefix_beam_search(lp, vocab, BEAM)[0][0],
        "beam + 3-gram": beam_lm(vocab, scorer(lm_dir / "3gram.binary"), alpha, beta),
        "beam + 4-gram": beam_lm(vocab, scorer(lm_dir / "4gram.binary"), alpha, beta),
    }
    splits = ["dev-clean", "test-clean"]
    results = {s: {} for s in splits}
    for s in splits:
        lps, refs = posteriors(s, model_dir)
        for name, dec in decoders.items():
            results[s][name] = evaluate(dec, lps, refs)[0]
            print(f"{s:10s} {name:14s} WER {results[s][name]['wer']:6.2%}", flush=True)

    print(f"\nWER %, beam {BEAM}, alpha {alpha}, beta {beta} (tuned on dev-clean):\n")
    print(f"| decoder | {' | '.join(splits)} |\n|---|{'---|' * len(splits)}")
    for name in decoders:
        print(f"| {name} | " + " | ".join(f"{100 * results[s][name]['wer']:.2f}" for s in splits) + " |")


def read_any(path):
    """Any audio file (m4a, mp3, wav, ...) -> 16 kHz mono float32, via ffmpeg."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(data.SR),
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32)


def mine(alpha, beta, folder=MINE, model_dir=MODEL_DIR, lm_dir=LM_DIR):
    """Your recordings: every audio file in `folder`; name.txt next to name.m4a = its reference."""
    files = sorted(f for f in folder.iterdir() if f.suffix != ".txt" and not f.name.startswith("."))
    model = acoustic_model(model_dir)
    vocab = json.loads((model_dir / "vocab.json").read_text())
    with_lm = beam_lm(vocab, scorer(lm_dir / "4gram.binary"), alpha, beta)
    refs, greedy, beam = [], [], []
    for f in files:
        audio = read_any(f)
        lp = model(audio)
        g, b = greedy_decode(lp, vocab), with_lm(lp)
        print(f"\n{f.name} ({len(audio) / data.SR:.1f} s)\n  greedy:    {g}\n  beam + LM: {b}")
        if f.with_suffix(".txt").exists():
            ref = text.normalize(f.with_suffix(".txt").read_text())
            print(f"  reference: {ref}")
            print(f"  WER greedy {corpus_wer([ref], [g])['wer']:.1%}, beam + LM {corpus_wer([ref], [b])['wer']:.1%}")
            refs.append(ref), greedy.append(g), beam.append(b)
    if refs:
        print(f"\nall {len(refs)} with a reference: WER greedy {corpus_wer(refs, greedy)['wer']:.2%}, "
              f"beam + LM {corpus_wer(refs, beam)['wer']:.2%}")


if __name__ == "__main__":
    cmd, nums = sys.argv[1], [float(x) for x in sys.argv[2:]]
    {"sweep": sweep, "beam": beam_widths, "test": test, "mine": mine}[cmd](*nums)
