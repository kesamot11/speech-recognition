"""Step 3 (YOU): greedy CTC decoding.

THE IDEA
- The acoustic model gives, for every 20 ms frame t, a posterior P(symbol | frame t)
  over the V output symbols, blank included: a (T, V) matrix. We get log
  posteriors (log_softmax of the logits).
- A *path* picks one symbol per frame, e.g. for "hello" over 12 frames:
      h h _ e _ l l _ l o o _          (_ = blank)
  The CTC collapse function maps a path to a label sequence in two steps,
  in this order:
      1. merge consecutive repeats:  h _ e _ l _ l o _
      2. remove blanks:              h e l l o
  The order matters: the blank between the two l's is what keeps them apart.
  Removing blanks first would give "helo".
- Greedy (best path) decoding: take the most probable symbol in each frame
  (argmax), then collapse. CTC assumes frames are independent given the audio,
  so the per-frame argmax *is* the single most probable path.
- But it is an approximation: the most probable *path* is not always the most
  probable *label sequence*, because a labelling's probability is the sum over
  all of its paths (see test_greedy_is_best_path_not_best_labelling). Prefix
  beam search (step 6) sums over paths properly and adds the language model.
- argmax of logits = argmax of posteriors = argmax of log posteriors (softmax
  and log are monotonic), so greedy decoding doesn't care which one you pass.

Run the tests:  pytest tests/test_ctc.py -v
Hints: at the bottom of this file. Read them only if you are stuck.
"""
import numpy as np

from asr.text import decode


def best_path(log_probs):
    """(T, V) array -> list of T ints: the most probable symbol id in each frame."""
    return np.argmax(log_probs, axis=1).tolist()
    


def collapse(ids, blank=0):
    """CTC collapse: merge consecutive repeats, then remove blanks.

    >>> collapse([0, 1, 1, 0, 2, 2, 0, 2])
    [1, 2, 2]
    """
    if not ids:
      return []
    repeats_gone = []
    repeats_gone.append(ids[0])
    for i in range(1, len(ids)):
      if ids[i] != ids[i-1]:
        repeats_gone.append(ids[i])
    res = []
    for entry in repeats_gone:
      if entry != blank:
        res.append(entry)
    return res


def greedy_decode(log_probs, vocab, blank=0):
    """(T, V) log posteriors -> text: best path, collapse, ids -> characters.

    `vocab` is the id -> symbol list (yours from step 1, or a pretrained model's).
    Words are separated by single spaces, no leading/trailing space.
    """
    path = best_path(log_probs)
    ids = collapse(path, blank)
    return " ".join(decode(ids, vocab).split())


# ===========================================================================
# Step 4 (YOU), part A: CTC targets and lengths. Training uses these three.
#
# - The CNN at the bottom of wav2vec2 turns raw samples into frames: 7 conv
#   layers, each giving L_out = floor((L_in - kernel) / stride) + 1. The loss
#   must know how many frames each utterance really has (a padded batch is as
#   long as its longest member).
# - CTC can only align T frames to L labels if T is big enough: every label
#   needs a frame, and two equal neighbours ("ll") need a blank frame between
#   them, or the collapse would merge them. Utterances that violate this have
#   probability 0, so loss = infinity: we drop them before training.
# - A batch holds label sequences of different lengths. They are padded to a
#   rectangle with -100 (the PyTorch/HF "ignore" convention) and the real
#   lengths are passed separately; -100 is not a valid id, so a bug that reads
#   padding as a label crashes loudly instead of training on garbage.
#
# Run the tests:  pytest tests/test_ctc_targets.py -v
# ===========================================================================

CONV_KERNELS = (10, 3, 3, 3, 3, 2, 2)  # wav2vec2 feature encoder
CONV_STRIDES = (5, 2, 2, 2, 2, 2, 2)


def num_frames(num_samples):
    """Number of CTC frames the model outputs for `num_samples` audio samples (0 if too short).

    >>> num_frames(16000)
    49
    """
    L_curr = num_samples
    for i in range(len(CONV_KERNELS)):
      L_curr = (L_curr - CONV_KERNELS[i]) // CONV_STRIDES[i] + 1
    return max(L_curr, 0)


def min_frames(labels):
    """Fewest frames CTC needs to emit `labels`: one per label + one blank per repeated pair.

    >>> min_frames([1, 2, 2, 3])   # "abbc" -> a b _ b c
    5
    """
    if len(labels) <= 1:
      return len(labels)
    res = 1
    for i in range(1, len(labels)):
      if labels[i] == labels[i-1]:
        res += 1
      res += 1
    return res


def pad_labels(seqs, pad=-100):
    """List of label lists -> (int64 array of shape (B, longest), list of lengths).

    >>> pad_labels([[1, 2, 3], [4]])
    (array([[   1,    2,    3],
           [   4, -100, -100]]), [3, 1])
    """
    lengths = [len(s) for s in seqs]
    longest = max(lengths, default=0)
    lists = np.full((len(seqs), longest), pad, dtype=np.int64)
    for i, s in enumerate(seqs):
      lists[i, :len(s)] = s
    return lists, lengths


# ===========================================================================
# Step 4 (YOU), part B: the CTC forward algorithm = the CTC loss.
#
# - CTC training maximises P(labels | audio) = the SUM over all paths that
#   collapse to the labels of the product of the per-frame posteriors.
#   The loss is -log of that. There are exponentially many paths, so we use
#   dynamic programming (like WER, but summing instead of taking a min).
# - Put a blank around and between the labels: "cat" -> z = _ c _ a _ t _
#   (length S = 2L + 1). A valid path walks through z from left to right,
#   one position per frame. alpha[t][s] = total probability of all path
#   beginnings over frames 0..t that end at z[s].
# - Into position s at frame t you can come from:
#       s     (stay: same symbol again, it will be merged)
#       s - 1 (advance by one)
#       s - 2 (skip the blank in between), ONLY if z[s] is not blank and
#             z[s] != z[s-2] (skipping the blank between two equal labels
#             would merge them: "ll" -> "l")
#   then multiply by the posterior of z[s] at frame t.
# - Start: frame 0 can only be z[0] (leading blank) or z[1] (first label).
#   End: the path must finish at z[S-1] (trailing blank) or z[S-2] (last label).
# - Probabilities of 300 frames multiply to ~1e-600, which is 0 in float64.
#   So work with log probabilities: products become sums, and a sum of
#   probabilities becomes np.logaddexp (log(e^a + e^b), computed safely).
#   log(0) = -np.inf stands for "impossible".
#
# Run the tests:  pytest tests/test_ctc_forward.py -v
# ===========================================================================


def ctc_forward(log_probs, labels, blank=0):
    """-log P(labels | audio) for one utterance. np.inf if impossible.

    log_probs: (T, V) log posteriors. labels: list of ids (no blanks).
    """
    z = []
    for l in labels:
      z.append(blank)
      z.append(l)
    z.append(blank)
    T = len(log_probs)
    S = len(z)
    alpha = np.full((T, S), -np.inf)
    alpha[0, 0] = log_probs[0, z[0]]
    if S > 1:
      alpha[0, 1] = log_probs[0, z[1]]
    for t in range(1, T):
      for s in range(S):
        a = alpha[t-1, s]
        if s > 0 and z[s] != z[s-1]: a = np.logaddexp(a, alpha[t-1, s-1])
        if s > 1 and z[s] != blank and z[s] != z[s-2]: a = np.logaddexp(a, alpha[t-1, s-2])
        alpha[t, s] = a + log_probs[t, z[s]]
    if S == 1: return -alpha[T-1, 0]
    return -np.logaddexp(alpha[T-1, S-1], alpha[T-1, S-2])


# ---------------------------------------------------------------------------
# HINTS (only if stuck)
#
# best_path:
#   - np.argmax(a, axis=1) gives the argmax of each row; .tolist() makes it a
#     plain Python list.
#
# collapse:
#   - Walk through ids remembering the previous id. Keep an id only if it is
#     different from the previous one (that's the merge) AND it is not blank.
#   - The "previous" must be updated on every frame, blanks included.
#
# greedy_decode:
#   - Chain the three: best_path -> collapse -> decode (from asr.text).
#   - A path can start or end with "|" (silence at the edges), which decode
#     turns into a leading/trailing space: you've already done the fix for
#     that in normalize().
#
# num_frames:
#   - Start with L = num_samples, apply the formula once per (kernel, stride)
#     pair (zip(CONV_KERNELS, CONV_STRIDES)). `//` is floor division.
#   - Very short inputs can go negative on the way: clamp the result with max(0, ...).
#   - Check by hand: 400 samples (25 ms, the receptive field) -> 1 frame.
#
# min_frames:
#   - len(labels) + how many k have labels[k] == labels[k-1].
#
# pad_labels:
#   - np.full((B, longest), pad, dtype=np.int64), then copy each sequence into
#     the start of its row: out[k, :len(s)] = s.
#   - max() of an empty list fails: use max(lengths, default=0).
#
# ctc_forward:
#   - z = [blank]; for each label append it and then a blank.
#   - alpha = np.full((T, S), -np.inf). Set alpha[0][0] and alpha[0][1]
#     (if S > 1) from log_probs[0].
#   - for t in 1..T-1, for s in 0..S-1:
#       a = alpha[t-1][s]
#       if s >= 1: a = np.logaddexp(a, alpha[t-1][s-1])
#       if <skip allowed>: a = np.logaddexp(a, alpha[t-1][s-2])
#       alpha[t][s] = a + log_probs[t][z[s]]      (log of a product = sum)
#   - Result: -np.logaddexp(alpha[T-1][S-1], alpha[T-1][S-2]); careful when
#     S == 1 (no labels: only the all-blank path).
#   - Before coding, do the 2-frame example from test_ctc_forward.py on paper:
#     T=2, labels=[a], P(blank)=0.6 in both frames -> P = 0.64.
# ---------------------------------------------------------------------------
