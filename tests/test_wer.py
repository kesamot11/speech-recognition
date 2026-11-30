import random

import pytest

from asr.wer import align, corpus_wer, edit_table, wer


# ---- edit_table -------------------------------------------------------------

def test_table_small():
    assert edit_table(["a", "b"], ["a", "c", "b"]) == [[0, 1, 2, 3],
                                                       [1, 0, 1, 2],
                                                       [2, 1, 1, 1]]


def test_table_edges():
    assert edit_table([], ["x", "y"]) == [[0, 1, 2]]          # 2 insertions
    assert edit_table(["x", "y"], []) == [[0], [1], [2]]      # 2 deletions
    assert edit_table([], []) == [[0]]


def test_table_identical_is_zero_on_diagonal():
    w = "the cat sat".split()
    t = edit_table(w, w)
    assert [t[i][i] for i in range(4)] == [0, 0, 0, 0]


# ---- align ------------------------------------------------------------------

def test_align_identical():
    assert align(["a", "b"], ["a", "b"]) == [("C", "a", "a"), ("C", "b", "b")]


def test_align_deletion():
    assert align("a b c".split(), "a c".split()) == [("C", "a", "a"), ("D", "b", None), ("C", "c", "c")]


def test_align_insertion():
    assert align("a c".split(), "a b c".split()) == [("C", "a", "a"), ("I", None, "b"), ("C", "c", "c")]


def test_align_substitution():
    assert align("a b c".split(), "a x c".split()) == [("C", "a", "a"), ("S", "b", "x"), ("C", "c", "c")]


def test_align_empty_sides():
    assert align([], ["x"]) == [("I", None, "x")]
    assert align(["x"], []) == [("D", "x", None)]


def test_align_light_example():
    # Two optimal alignments cost 3: {D on, S light/lights, I on} or {S, S, S}.
    # The tie-breaking rule (prefer the diagonal) picks S, S, S.
    ops = align("turn on the light".split(), "turn the lights on".split())
    assert ops == [("C", "turn", "turn"), ("S", "on", "the"), ("S", "the", "lights"), ("S", "light", "on")]


def test_align_invariants_random():
    """On random sentences: the alignment spells out ref and hyp, and its cost is the table's."""
    rng = random.Random(0)
    for _ in range(300):
        ref = rng.choices("abc", k=rng.randint(0, 6))
        hyp = rng.choices("abc", k=rng.randint(0, 6))
        ops = align(ref, hyp)
        assert [r for _, r, _ in ops if r is not None] == ref
        assert [h for _, _, h in ops if h is not None] == hyp
        for op, r, h in ops:
            assert (op == "C") == (r == h), (op, r, h)
            assert (op == "D") == (h is None) and (op == "I") == (r is None)
        assert sum(op != "C" for op, _, _ in ops) == edit_table(ref, hyp)[-1][-1]


# ---- wer --------------------------------------------------------------------

def test_wer_light_example():
    assert wer("turn on the light", "turn the lights on") == {"S": 3, "D": 0, "I": 0, "N": 4, "wer": 0.75}


def test_wer_perfect():
    assert wer("the cat sat", "the  cat sat")["wer"] == 0.0  # extra space is not an error


def test_wer_all_deleted():
    assert wer("the cat sat", "") == {"S": 0, "D": 3, "I": 0, "N": 3, "wer": 1.0}


def test_wer_can_exceed_100_percent():
    assert wer("hi", "oh hi there you") == {"S": 0, "D": 0, "I": 3, "N": 1, "wer": 3.0}


def test_corpus_wer_is_not_mean_of_utterances():
    refs = ["a b c d", "e"]
    hyps = ["a b c d", "x"]  # utterance WERs: 0.0 and 1.0 -> mean would be 0.5
    assert corpus_wer(refs, hyps) == {"S": 1, "D": 0, "I": 0, "N": 5, "wer": pytest.approx(0.2)}


def test_corpus_wer_length_mismatch():
    with pytest.raises(ValueError):  # zip() would silently drop the extra ref
        corpus_wer(["a b", "c"], ["a b"])
