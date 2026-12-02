"""Step 6 (YOU): CTC prefix beam search + a word n-gram LM (shallow fusion).

THE IDEA
- Greedy follows the single best *path*. But P(text) is the SUM over all paths that
  collapse to that text (your step-4 forward algorithm). Prefix beam search keeps
  the `beam_width` most probable *prefixes* (texts so far, e.g. "the ca") and, frame
  by frame, sums the probability of all paths that lead to each of them.
- For every prefix it keeps TWO numbers (natural log):
      p_b   P(paths so far that give this prefix and END IN BLANK)
      p_nb  P(paths so far that give this prefix and END IN ITS LAST CHARACTER)
  Why two: the collapse rule. Next frame says "a", prefix is "ca":
      path ...a + a  -> merged, still "ca"
      path ..._ + a  -> "caa"
  They are the last two groups of your step-4 alpha table for that prefix:
  p_nb = alpha[t, S-2] (last label), p_b = alpha[t, S-1] (final blank).
- One frame = for every prefix and every symbol c, send the prefix's probability
  times P(c | frame t) to the prefix it becomes. "times" = + in log space, and when
  two ways land on the same new prefix their probabilities add = np.logaddexp.
- The word separator "|" (vocab SEP) appends a space: a word is finished. That's
  where the LM comes in (shallow fusion), as an extra term in the log score:
      + alpha * ln P_LM(word | previous words) + beta
  alpha = LM weight; beta = word insertion bonus (the LM makes every word cost
  something, so without beta the search prefers fewer words).
- At the end the last word has no "|" after it: it gets its LM term then, and every
  hypothesis gets the end-of-sentence term P_LM("</s>" | all its words).
- Pruning: after every frame keep only the beam_width best prefixes, by
  logaddexp(p_b, p_nb). And only symbols with log P > TOKEN_MIN_LOGP are tried
  (already done for you): most frames have 1-2 such symbols, so it's fast.

Run the tests:  pytest tests/test_beam.py -v       (one piece at a time: -k step, -k prune, ...)
Hints: at the bottom of this file. Read them only if you are stuck.
"""
import numpy as np

from asr.text import SEP

NEG_INF = -np.inf          # log(0)
TOKEN_MIN_LOGP = -5.0      # skip symbols with P < e^-5 = 0.7% in a frame (pyctcdecode's default)


def no_lm(words):
    """bonus() without an LM: no extra score."""
    return 0.0


def _add(beams, prefix, k, logp):
    """beams[prefix][k] += exp(logp), in log space. k = 0 for p_b, 1 for p_nb. Creates the prefix if new."""
    if prefix not in beams:
        beams[prefix] = [NEG_INF, NEG_INF]
    beams[prefix][k] = np.logaddexp(beams[prefix][k], logp)


# ===========================================================================
# Piece 1: one frame.
# ===========================================================================

def beam_step(beams, lp_t, vocab, blank=0, bonus=no_lm, symbols=None):
    """One frame of prefix beam search. Returns the new {prefix: (p_b, p_nb)}, not pruned.

    beams    {prefix: (p_b, p_nb)}, prefix = text so far with spaces, e.g. "the ca"
    lp_t     (V,) log posteriors of this frame
    vocab    id -> symbol; vocab[c] == SEP means "append a space"
    bonus    bonus(words) -> LM term to add when the last of `words` has just been finished
    symbols  ids to try (None = all)

    Rule for "|": at the start (prefix "") or right after another "|" it would make
    an empty word, so there it acts like a blank.

    >>> beam_step({"": (0.0, -inf)}, np.log([0.6, 0.4]), ["<blank>", "a"])
    {"": (log 0.6, -inf), "a": (-inf, log 0.4)}
    """
    if symbols is None:
        symbols = range(len(vocab))
    new = {}
    for prefix, (p_b, p_nb) in beams.items():
        for c in symbols:
            ch = " " if vocab[c] == SEP else vocab[c]
            if c == blank or (ch == " " and (prefix == "" or prefix.endswith(" "))):
                _add(new, prefix, 0, np.logaddexp(p_b, p_nb) + lp_t[c])
            elif prefix.endswith(ch):
                _add(new, prefix, 1, p_nb + lp_t[c])
                _add(new, prefix + ch, 1, p_b + lp_t[c])
            elif ch == " ":
                _add(new, prefix + ch, 1, np.logaddexp(p_b, p_nb) + lp_t[c] + bonus(prefix.split()))
            else:
                _add(new, prefix + ch, 1, np.logaddexp(p_b, p_nb) + lp_t[c])
    return {prefix: tuple(p) for prefix, p in new.items()}

# ===========================================================================
# Piece 2: keep the best.
# ===========================================================================

def prune(beams, beam_width):
    """The beam_width prefixes with the highest total logaddexp(p_b, p_nb), values unchanged."""
    key=lambda kv: np.logaddexp(kv[1][0], kv[1][1])
    sorted_beams = sorted(beams.items(), key=key, reverse=True)
    return dict(sorted_beams[:beam_width])


# ===========================================================================
# Piece 3: the whole search.
# ===========================================================================

def prefix_beam_search(log_probs, vocab, beam_width=16, bonus=no_lm, blank=0, token_min_logp=TOKEN_MIN_LOGP):
    """(T, V) log posteriors -> n-best list [(text, score), ...], best first, each text once.

    Start: only the empty prefix, which ends in blank with probability 1.
    Every frame: beam_step, then prune.
    End, for every prefix: score = logaddexp(p_b, p_nb), plus the last word's bonus if
    the prefix doesn't end with a space, plus the "</s>" bonus. Texts are the words
    joined by single spaces; two prefixes with the same text ("cat" and "cat ") are
    the same hypothesis: add their probabilities.
    """
    beams = {"": (0.0, NEG_INF)}
    for lp_t in log_probs:
        symbols = [c for c in range(len(vocab)) if lp_t[c] > token_min_logp] or [int(np.argmax(lp_t))]
        beams = beam_step(beams, lp_t, vocab, blank, bonus, symbols)
        beams = prune(beams, beam_width)
    final = {}
    for prefix, (p_b, p_nb) in beams.items():
        score = np.logaddexp(p_b, p_nb)
        words = prefix.split()
        if words and not prefix.endswith(" "):
            score += bonus(words)
        score += bonus(words + ["</s>"])
        text = " ".join(words)
        final[text] = np.logaddexp(final.get(text, NEG_INF), score)
    return sorted(final.items(), key=lambda kv: kv[1], reverse=True)



# ===========================================================================
# Piece 4: the LM term, alpha and beta.
# ===========================================================================

def make_bonus(lm, alpha, beta):
    """bonus(words) for beam_step: alpha * lm(previous words as a tuple, last word) + beta.

    lm(history, word) -> ln P(word | history), e.g. asr.lm.scorer("4gram.binary").
    The "</s>" bonus is make_bonus(...)(words + ["</s>"]): its beta is the same for
    every hypothesis, so it doesn't change the ranking.
    """
    def bonus(words):
        return alpha * lm(tuple(words[:-1]), words[-1]) + beta
    return bonus


# ---------------------------------------------------------------------------
# Hints. Read only if stuck.
#
# beam_step:
#   - Two loops: for prefix, (p_b, p_nb) in beams.items(): / for c in symbols:
#   - ch = " " if vocab[c] == SEP else vocab[c]   (what c appends to the text)
#   - Four cases, check them in this order:
#       1. c is blank, or ch is a space that would make an empty word
#          -> the prefix stays, ends in blank:   _add(new, prefix, 0, ...)
#       2. ch == the prefix's last character (prefix.endswith(ch))
#          -> two _add calls: one stays (merge), one grows (only via p_b)
#       3. ch is a space (a word is finished): prefix + " ", + bonus(prefix.split())
#       4. any other character: prefix + ch
#   - "probability of the prefix" = np.logaddexp(p_b, p_nb).
#   - Check against test_step_second_frame_is_the_alpha_table by hand: it's
#     the 2-frame "a" example from step 4.
#
# prune:
#   - sorted(beams.items(), key=..., reverse=True)[:beam_width], back to a dict.
#
# prefix_beam_search:
#   - Loop body: one line, beams = prune(beam_step(...), beam_width).
#   - End: a dict text -> score, np.logaddexp when a text is already there;
#     prefix.split() gives the words; then sort by score, highest first.
# ---------------------------------------------------------------------------
