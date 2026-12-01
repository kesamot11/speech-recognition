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
# ---------------------------------------------------------------------------
