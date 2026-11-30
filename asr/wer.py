"""Step 2 (YOU): word error rate via edit distance.

THE IDEA
- WER = (S + D + I) / N: the fewest word substitutions, deletions and insertions
  that turn the reference (what was said, N words) into the hypothesis (what the
  recogniser output), divided by N. It can exceed 100% (lots of insertions).
- "Fewest" is found with dynamic programming. table[i][j] = edit distance between
  the first i reference words and the first j hypothesis words. Each cell is
  reached from one of three neighbours, one per edit type:
      diagonal  (i-1, j-1): match (cost 0) or Substitution (cost 1)
      up        (i-1, j)  : Deletion  (a reference word is missing in hyp, cost 1)
      left      (i, j-1)  : Insertion (an extra word in hyp, cost 1)
  table[n][m] is the total number of errors.
- The table only gives the *number*. To know *which* words were S/D/I, walk back
  from (n, m) to (0, 0), each time moving to a neighbour that explains the
  current value: the backtrace.
- Several alignments can have the same minimal cost: the WER is unique, the
  S/D/I split is not. That's why we fix a tie-breaking order (see align()).
- Corpus WER = total errors / total reference words, NOT the mean of the
  per-utterance WERs (short utterances would count as much as long ones).

Run the tests:  pytest tests/test_wer.py -v
Hints: at the bottom of this file. Read them only if you are stuck.
"""


def edit_table(ref, hyp):
    """DP table for word lists `ref` (length n) and `hyp` (length m).

    Returns a list of n+1 rows, each a list of m+1 ints, where table[i][j] is
    the edit distance between ref[:i] and hyp[:j].

    >>> edit_table(["a", "b"], ["a", "c", "b"])
    [[0, 1, 2, 3], [1, 0, 1, 2], [2, 1, 1, 1]]
    """
    n = len(ref)
    m = len(hyp)
    res = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
      res[i][0] = i
    for j in range(m + 1):
      res[0][j] = j
    for i in range(1, n+1):
      for j in range(1, m+1):
        res[i][j] = min(res[i-1][j-1] + (0 if ref[i-1] == hyp[j-1] else 1), res[i-1][j] + 1, res[i][j-1] + 1)
    return res


def align(ref, hyp):
    """Backtrace: the optimal alignment as a list of (op, ref_word, hyp_word).

    op is "C" (correct), "S", "D" or "I"; the missing side is None:
        ("C", "turn", "turn"), ("S", "light", "lights"), ("D", "on", None), ("I", None, "on")
    Returned in reading order (first word first).

    Tie-breaking, at each cell (i, j) going back, take the first that applies:
      1. "C" if ref[i-1] == hyp[j-1] and table[i][j] == table[i-1][j-1]
      2. "S" if table[i][j] == table[i-1][j-1] + 1
      3. "D" if table[i][j] == table[i-1][j] + 1
      4. "I" otherwise
    (Mind the edges: at i == 0 only "I" is possible, at j == 0 only "D".)
    """
    table = edit_table(ref, hyp)
    i = len(ref)
    j = len(hyp)
    res = []
    while i > 0 or j > 0:
      if i> 0 and j >0 and ref[i-1] == hyp[j-1] and table[i][j] == table[i-1][j-1]:
        res.append(("C", ref[i-1], hyp[j-1]))
        i -= 1
        j -= 1
      elif i > 0 and j > 0 and table[i][j] == table[i-1][j-1] + 1:
        res.append(("S", ref[i-1], hyp[j-1]))
        i -= 1
        j -= 1
      elif i > 0 and table[i][j] == table[i-1][j] + 1:
        res.append(("D", ref[i-1], None))
        i -= 1
      else:
        res.append(("I", None, hyp[j-1]))
        j -= 1
    return res[::-1]
        
          


def wer(ref, hyp):
    """WER of one utterance. `ref` and `hyp` are normalised strings.

    Returns {"S": .., "D": .., "I": .., "N": len(ref words), "wer": (S+D+I)/N}.
    """
    ops = align(ref.split(), hyp.split())
    res = {}
    s = 0
    d = 0
    i = 0
    for entry in ops:
      next = entry[0]
      if next == "S":
        s += 1
      elif next == "D":
        d += 1
      elif next == "I":
        i += 1
    res["S"] = s
    res["D"] = d
    res["I"] = i
    n = len(ref.split())
    res["N"] = n
    res["wer"] = (s+d+i) / n
    return res


def corpus_wer(refs, hyps):
    """WER over a whole test set: sum S, D, I and N over utterances, then divide.

    Same dict format as wer(). Raises ValueError if refs and hyps differ in length.
    """
    if len(refs) != len(hyps):
      raise ValueError("lengths do not match")
    s = 0
    d = 0
    i = 0
    n = 0
    for r, h in zip(refs, hyps):
      one_wer = wer(r, h)
      s += one_wer["S"]
      d += one_wer["D"]
      i += one_wer["I"]
      n += one_wer["N"]
    return {"S": s, "D": d, "I": i, "N": n, "wer": (s + d + i) / n}



def format_alignment(ops):
    """Provided (display only): sclite-style view of an alignment.

    REF: turn on the light  **
    HYP: turn ** the lights on
              D      S      I
    """
    rows = [[], [], []]
    for op, r, h in ops:
        r, h = r or "*" * len(h), h or "*" * len(r)
        w = max(len(r), len(h))
        rows[0].append(r.ljust(w))
        rows[1].append(h.ljust(w))
        rows[2].append(("" if op == "C" else op).ljust(w))
    return "\n".join(p + " ".join(row).rstrip() for p, row in zip(["REF: ", "HYP: ", "     "], rows))


# ---------------------------------------------------------------------------
# HINTS (only if stuck)
#
# edit_table:
#   - Fill row 0 and column 0 first: turning i words into 0 words takes
#     i deletions; turning 0 words into j words takes j insertions.
#   - Then fill row by row, i from 1 to n, j from 1 to m. The cell is the min
#     over the three neighbours, each plus its cost. The diagonal costs
#     0 if ref[i-1] == hyp[j-1] else 1 (table index i means "i words",
#     so the i-th word is ref[i-1]).
#   - Try it by hand first on ["a","b"] vs ["a","c","b"] and compare with the
#     docstring: this exact table is a classic exam question.
#
# align:
#   - i, j = n, m; while i > 0 or j > 0: pick the op with the rules above,
#     append it, move to that neighbour. Then reverse the list.
#
# wer / corpus_wer:
#   - str.split() gives the words. Count ops with a Counter or a loop.
#   - corpus_wer can call wer() and add up the counts.
# ---------------------------------------------------------------------------
