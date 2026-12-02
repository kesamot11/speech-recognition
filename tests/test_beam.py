import math

import numpy as np
import pytest

from asr.beam import beam_step, make_bonus, prefix_beam_search, prune
from asr.ctc import ctc_forward
from asr.text import build_vocab

NEG = -np.inf
AB = ["<blank>", "a"]                       # the step-4 example: just blank and "a"
SEPV = ["<blank>", "a", "b", "|"]           # with the word separator


def ln(*p):
    with np.errstate(divide="ignore"):  # log(0) = -inf is fine
        return np.log(np.array(p, dtype=float))


def approx_beams(got, want):
    """Compare {prefix: (p_b, p_nb)} dicts as probabilities (exp), -inf = 0.

    Prefixes with probability 0 (both -inf) don't matter: keeping them or not is up to you.
    """
    got = {k: v for k, v in got.items() if max(v) > NEG}
    assert set(got) == set(want), f"prefixes {sorted(got)} != {sorted(want)}"
    for k in want:
        assert np.exp(got[k]) == pytest.approx(np.exp(want[k]), abs=1e-9), f"prefix {k!r}"


# ---- piece 1: beam_step ------------------------------------------------------

def test_step_first_frame():
    # P(_) = 0.6, P(a) = 0.4: "" ends in blank, "a" ends in "a"
    got = beam_step({"": (0.0, NEG)}, ln(0.6, 0.4), AB)
    approx_beams(got, {"": (ln(0.6)[0], NEG), "a": (NEG, ln(0.4)[0])})


def test_step_second_frame_is_the_alpha_table():
    # Same numbers as step 4's alpha table at t = 1: 0.36, 0.40, 0.24.
    # "a" ends in a:      aa (merged) 0.16 + _a 0.24 = 0.40  -> p_nb
    # "a" ends in blank:  a_ 0.24                            -> p_b
    beams = {"": (ln(0.6)[0], NEG), "a": (NEG, ln(0.4)[0])}
    got = beam_step(beams, ln(0.6, 0.4), AB)
    approx_beams(got, {"": (ln(0.36)[0], NEG), "a": (ln(0.24)[0], ln(0.40)[0])})


def test_step_repeat_needs_blank_to_double():
    # "a" with p_b = 0.3, p_nb = 0.2; frame: P(_) = 0.5, P(a) = 0.5
    #   blank:          "a"  p_b  = (0.3 + 0.2) * 0.5 = 0.25
    #   a after a:      "a"  p_nb = 0.2 * 0.5 = 0.10      (merged)
    #   a after blank:  "aa" p_nb = 0.3 * 0.5 = 0.15
    got = beam_step({"a": tuple(ln(0.3, 0.2))}, ln(0.5, 0.5), AB)
    approx_beams(got, {"a": tuple(ln(0.25, 0.10)), "aa": (NEG, ln(0.15)[0])})


def test_step_new_char_takes_both():
    # "a" -> "ab" from both endings: (0.3 + 0.2) * 1.0
    got = beam_step({"a": tuple(ln(0.3, 0.2))}, ln(0, 0, 1, 0), SEPV)
    approx_beams(got, {"ab": (NEG, ln(0.5)[0])})


def test_step_separator_becomes_space():
    got = beam_step({"ab": tuple(ln(0.3, 0.2))}, ln(0, 0, 0, 1), SEPV)
    approx_beams(got, {"ab ": (NEG, ln(0.5)[0])})


def test_step_empty_word_separator_is_like_blank():
    # "|" at the start or after "|" would make an empty word: it acts as a blank
    approx_beams(beam_step({"": (0.0, NEG)}, ln(0, 0, 0, 1), SEPV), {"": (0.0, NEG)})
    got = beam_step({"a ": tuple(ln(0.3, 0.2))}, ln(0, 0, 0, 1), SEPV)
    approx_beams(got, {"a ": (ln(0.5)[0], NEG)})


def test_step_bonus_only_when_a_word_ends():
    calls = []

    def bonus(words):
        calls.append(list(words))
        return -2.0

    got = beam_step({"ab": tuple(ln(0.3, 0.2))}, ln(0.5, 0.2, 0.1, 0.2), SEPV, bonus=bonus)
    assert calls == [["ab"]]                                   # once, with the finished word
    assert got["ab "][1] == pytest.approx(np.log(0.5 * 0.2) - 2.0)
    assert got["aba"][1] == pytest.approx(np.log(0.5 * 0.2))  # letters: no bonus


def test_step_symbols_limits_the_loop():
    got = beam_step({"": (0.0, NEG)}, ln(0.6, 0.4), AB, symbols=[1])
    approx_beams(got, {"a": (NEG, ln(0.4)[0])})


# ---- piece 2: prune ----------------------------------------------------------

def test_prune_keeps_best_total():
    beams = {"x": tuple(ln(0.1, 0.1)), "y": (NEG, ln(0.3)[0]), "z": tuple(ln(0.25, 0.0))}
    assert set(prune(beams, 2)) == {"y", "z"}  # totals: x 0.2, y 0.3, z 0.25
    assert prune(beams, 2)["z"] == beams["z"]  # values unchanged
    assert set(prune(beams, 10)) == {"x", "y", "z"}


# ---- piece 3: prefix_beam_search ---------------------------------------------

def test_search_beats_greedy():
    # Greedy gives "" (best path __ = 0.36), but P("a") = 0.64 (step 3's last test)
    nbest = prefix_beam_search(ln([0.6, 0.4], [0.6, 0.4]), AB, beam_width=4)
    assert nbest[0][0] == "a"
    assert nbest[0][1] == pytest.approx(np.log(0.64))
    assert nbest[1][0] == ""
    assert nbest[1][1] == pytest.approx(np.log(0.36))


def random_log_probs(T, V, seed):
    x = np.random.default_rng(seed).normal(size=(T, V))
    return x - np.logaddexp.reduce(x, axis=1, keepdims=True)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_search_equals_ctc_forward(seed):
    # Wide enough beam = nothing pruned: every score is the exact P(text) = sum
    # over all its paths, which is what your ctc_forward computes (as -log).
    vocab = ["<blank>", "a", "b"]
    lp = random_log_probs(5, 3, seed)
    nbest = prefix_beam_search(lp, vocab, beam_width=1000, token_min_logp=-np.inf)
    for text, score in nbest:
        labels = [vocab.index(ch) for ch in text]
        assert score == pytest.approx(-ctc_forward(lp, labels)), text


def test_search_all_texts_sum_to_one():
    nbest = prefix_beam_search(random_log_probs(4, 4, 3), SEPV, beam_width=1000, token_min_logp=-np.inf)
    assert sum(math.exp(s) for _, s in nbest) == pytest.approx(1.0)


def test_search_best_first_and_no_duplicates():
    nbest = prefix_beam_search(random_log_probs(6, 4, 4), SEPV, beam_width=8)
    scores = [s for _, s in nbest]
    assert scores == sorted(scores, reverse=True)
    texts = [t for t, _ in nbest]
    assert len(texts) == len(set(texts))
    assert all(t == " ".join(t.split()) for t in texts)  # no leading/trailing/double spaces


def test_search_hello_there():
    from test_ctc import VOCAB, frames  # pytest puts tests/ on sys.path (no __init__.py there)
    nbest = prefix_beam_search(frames("__|hh_e_ll_lo||_tt_hhe_r_e|_"), VOCAB, beam_width=8)
    assert nbest[0][0] == "hello there"


# ---- piece 4: the LM: alpha and beta -----------------------------------------

CAT = build_vocab(["cat cot"])  # ['<blank>', 'a', 'c', 'o', 't', '|']


def cat_frames():
    # c, then a (0.45) vs o (0.55), then t: the acoustics prefer "cot"
    p = np.full((3, len(CAT)), 1e-6)
    p[0, CAT.index("c")] = 1
    p[1, CAT.index("a")], p[1, CAT.index("o")] = 0.45, 0.55
    p[2, CAT.index("t")] = 1
    return np.log(p / p.sum(1, keepdims=True))


def cat_lm(history, word):
    return {"cat": np.log(0.1), "cot": np.log(0.001)}.get(word, 0.0)


def test_bonus_formula():
    calls = []

    def lm(history, word):
        calls.append((history, word))
        return -4.0

    assert make_bonus(lm, alpha=0.5, beta=1.5)(["we", "are", "glad"]) == pytest.approx(0.5 * -4.0 + 1.5)
    assert calls == [(("we", "are"), "glad")]  # history is a tuple


def test_alpha_zero_is_acoustics_only():
    assert prefix_beam_search(cat_frames(), CAT, bonus=make_bonus(cat_lm, 0.0, 0.0))[0][0] == "cot"


def test_alpha_lets_the_lm_fix_the_word():
    assert prefix_beam_search(cat_frames(), CAT, bonus=make_bonus(cat_lm, 1.0, 0.0))[0][0] == "cat"


def test_last_word_and_end_of_sentence_are_scored():
    calls = []

    def lm(history, word):
        calls.append((history, word))
        return 0.0

    prefix_beam_search(cat_frames(), CAT, beam_width=1, bonus=make_bonus(lm, 1.0, 0.0))
    assert ((), "cot") in calls             # the last word has no "|" after it
    assert (("cot",), "</s>") in calls      # and then the sentence ends


def test_beta_is_a_word_insertion_bonus():
    # a, then "|" (0.4) vs blank (0.6), then b: "ab" (0.6) vs "a b" (0.4).
    # An LM that likes every word equally (log P = 0): only beta decides.
    p = np.full((3, 4), 1e-9)
    p[0, 1] = 1
    p[1, 3], p[1, 0] = 0.4, 0.6
    p[2, 2] = 1
    lp = np.log(p / p.sum(1, keepdims=True))

    def flat(history, word):
        return 0.0

    assert prefix_beam_search(lp, SEPV, bonus=make_bonus(flat, 1.0, 0.0))[0][0] == "ab"
    assert prefix_beam_search(lp, SEPV, bonus=make_bonus(flat, 1.0, 1.0))[0][0] == "a b"
