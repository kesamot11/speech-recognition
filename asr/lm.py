"""Step 5: a word n-gram language model (LM) with KenLM.

Plumbing, except perplexity() at the bottom (YOU). Read this, it's the lecture part:
- The acoustic model gives P(audio | text) frame by frame and knows nothing about
  words: it writes "gospal" and "appossal" because they sound right. An LM gives
  P(text): how likely this word sequence is in English, regardless of the audio.
- n-gram LM: P(w1 ... wN) = product of P(w_i | the n-1 previous words). A 4-gram
  model uses 3 words of history: P("gospel" | "welcome his"). The probabilities
  come from counts in a big text corpus (here: LibriSpeech's LM text, 40 M
  sentences from books that are not in dev/test).
- Smoothing: most 4-grams never occur in the corpus, even sensible ones. KenLM's
  lmplz uses modified Kneser-Ney: it takes some probability mass from the seen
  n-grams and gives it to unseen ones by *backing off* to a shorter history
  (4-gram -> 3-gram -> ... -> unigram). A word never seen at all (OOV, like
  "gospal") gets the tiny <unk> probability.
- Perplexity = how surprised the LM is by a text (lower = better), see perplexity().
- The LM text is normalised with YOUR text.normalize, the same as the transcripts,
  so the LM's words are exactly the words your decoder can spell.
- KenLM stores log10 probabilities. The ARPA file is the readable text format
  (one line per n-gram: log10 prob, n-gram, log10 backoff weight); the .binary is
  the same model in a fast-loading form, used by the decoders in step 6.

Run on Colab:  python -m asr.lm 4      (or 3: order of the n-gram model)
The binary lands on Drive (OUT/4gram.binary); the corpus and the ARPA stay on /content.
"""
import gzip
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

from asr import data, text

LM_TEXT = "https://www.openslr.org/resources/11/librispeech-lm-norm.txt.gz"
EVERY = 10   # keep every 10th sentence (~4 M of 40 M): smaller = better LM but slower and bigger
KENLM_BIN = Path("/content/kenlm/build/bin")  # lmplz + build_binary, built by the notebook cell
WORK_DIR = Path("/content/lm")                # big, rebuildable files: off Drive
OUT = Path("/content/drive/MyDrive/ee554-asr/lm")

EXAMPLES = [  # your step-4 model's errors on dev-clean, and the right words
    "we are glad to welcome his gospel",
    "we are glad to welcome his gospal",
    "mister quilter is the apostle of the middle classes",
    "mister quilter is the appossal of the middle classes",
    "the cat sat on the mat",
    "the mat sat on the cat",
    "mat the on sat cat the",
]


def corpus(path, every=EVERY):
    """Every `every`-th sentence of the LM text, normalised. Streams the 1.4 GB .gz: nothing big on disk.

    Why not just the first N lines: the file is sorted alphabetically, so they'd all start with "a".
    """
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    with gzip.open(urllib.request.urlopen(LM_TEXT), "rt") as src, open(part, "w") as dst:
        for k, line in enumerate(src):
            if (k + 1) % 5_000_000 == 0:
                print(f"{k + 1:,} of ~40 M sentences read")
            if k % every == 0 and (words := text.normalize(line)):
                dst.write(words + "\n")
    part.rename(path)
    return path


def build(order, corpus_path, bin_dir=KENLM_BIN, work=WORK_DIR, out=OUT):
    """lmplz counts n-grams + Kneser-Ney -> ARPA; build_binary -> fast binary on Drive."""
    arpa, binary = work / f"{order}gram.arpa", work / f"{order}gram.binary"
    prune = ["0", "0"] + ["1"] * (order - 2)  # drop 3+-grams seen only once: much smaller, barely worse
    subprocess.run([bin_dir / "lmplz", "-o", str(order), "--prune", *prune, "-S", "40%", "-T", str(work),
                    "--text", corpus_path, "--arpa", arpa], check=True)
    subprocess.run([bin_dir / "build_binary", "trie", arpa, binary], check=True)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(binary, out / binary.name)
    return out / binary.name


def report(model_path, dev_root):
    """Perplexity on dev-clean transcripts + how the LM scores the EXAMPLES."""
    import kenlm  # pip module from the notebook cell

    lm = kenlm.Model(str(model_path))
    refs = [text.normalize(it["text"]) for it in data.read_corpus(dev_root)]
    scores = [s for r in refs for s in lm.full_scores(r)]  # (log10 p, n-gram length used, is OOV) per word + </s>
    print(f"\n{lm.order}-gram on dev-clean: {len(scores):,} tokens, "
          f"OOV {sum(oov for _, _, oov in scores) / len(scores):.2%}")
    try:
        print(f"perplexity: {perplexity([p for p, _, _ in scores]):.1f}")
    except NotImplementedError:
        print("perplexity: TODO in asr/lm.py")

    print("\nlog10 P(sentence), higher = more likely English:")
    for s in EXAMPLES:
        print(f"{lm.score(s):8.2f}  {s}")

    print("\nword by word (n = how many words of the n-gram were found, OOV = never seen):")
    for s in EXAMPLES[:2]:
        for w, (p, n, oov) in zip(s.split() + ["</s>"], lm.full_scores(s)):
            print(f"  {w:10s} log10 p = {p:6.2f}   n = {n}{'   OOV' if oov else ''}")
        print()


def scorer(model_path):
    """The LM as the function step 6's beam search wants: lm(history, word) -> ln P(word | history).

    history: tuple of the previous words of the sentence, word: a word or "</s>".
    Natural log (KenLM gives log10, x ln 10), so alpha means the same as in pyctcdecode.
    Only the last order-1 words matter, so the history is cut to them: cache hits.
    """
    import functools
    import math

    import kenlm

    model = kenlm.Model(str(model_path))
    n = model.order - 1

    @functools.lru_cache(maxsize=1_000_000)
    def score(history, word):
        state, out = kenlm.State(), kenlm.State()
        model.BeginSentenceWrite(state)  # <s>: drops out of a full history by itself
        for w in history:
            model.BaseScore(state, w, out)
            state, out = out, state
        return model.BaseScore(state, word, out) * math.log(10)

    return lambda history, word: score(history[-n:], word)


def main(order=4, every=EVERY, work=WORK_DIR, out=OUT):
    binary = out / f"{order}gram.binary"
    if not binary.exists():
        binary = build(order, corpus(work / f"corpus-every{every}.txt", every), work=work, out=out)
    report(binary, data.download("dev-clean"))


# ===========================================================================
# Step 5 (YOU): perplexity.
#
# - An LM assigns each word of a text a probability P(w_i | history). The
#   per-word average of -log P says how surprised the LM is on average.
# - Perplexity = 10 ** (that average), with log10 since KenLM uses log10.
#   Equivalently: 1 / geometric mean of the word probabilities.
# - Meaning: "the LM is as unsure as if it had to pick uniformly among PPL
#   words at every step". An LM that gives every word P = 1/1000 has PPL 1000.
#
# Run the tests:  pytest tests/test_lm.py -v
# ===========================================================================


def perplexity(log10_probs):
    """Perplexity from the log10 probability of every token of a text (all sentences together)."""
    res = 10 ** (-sum(log10_probs) / len(log10_probs))
    return res


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
