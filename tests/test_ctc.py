import numpy as np
import pytest

from asr.ctc import best_path, collapse, greedy_decode
from asr.text import build_vocab

VOCAB = build_vocab(["hello there"])  # ['<blank>', 'e', 'h', 'l', 'o', 'r', 't', '|']


def frames(path, vocab=VOCAB, p=0.9):
    """Fake (T, V) log posteriors whose best path is `path` ('_' = blank, '|' = space)."""
    ids = [0 if c == "_" else vocab.index(c) for c in path]
    probs = np.full((len(ids), len(vocab)), (1 - p) / (len(vocab) - 1))
    probs[np.arange(len(ids)), ids] = p
    return np.log(probs)


# ---- best_path ----------------------------------------------------------------

def test_best_path():
    lp = np.log(np.array([[0.7, 0.2, 0.1],
                          [0.1, 0.1, 0.8],
                          [0.3, 0.4, 0.3]]))
    assert best_path(lp) == [0, 2, 1]


def test_best_path_returns_plain_ints():
    assert all(type(i) is int for i in best_path(frames("h_e")))


# ---- collapse -----------------------------------------------------------------

@pytest.mark.parametrize("ids, expected", [
    ([0, 1, 1, 0, 2, 2, 0, 2], [1, 2, 2]),
    ([1, 1, 1], [1]),                 # repeats merge
    ([1, 0, 1], [1, 1]),              # ...unless a blank separates them ("ll")
    ([0, 0, 0], []),                  # silence
    ([], []),
    ([2, 3, 2], [2, 3, 2]),           # nothing to merge or remove
])
def test_collapse(ids, expected):
    assert collapse(ids) == expected


def test_collapse_order_merge_then_remove():
    # Removing blanks first would give [1] and lose the double letter.
    assert collapse([1, 1, 0, 1]) == [1, 1]


def test_collapse_other_blank_id():
    assert collapse([3, 3, 5, 3, 5], blank=5) == [3, 3]


# ---- greedy_decode ------------------------------------------------------------

def test_greedy_hello():
    assert greedy_decode(frames("hh_e_ll_lo__"), VOCAB) == "hello"


def test_greedy_two_words_and_edge_silence():
    assert greedy_decode(frames("__|hh_e_ll_lo||_tt_hhe_r_e|_"), VOCAB) == "hello there"


def test_greedy_logits_or_posteriors_same_result():
    lp = frames("hh_e_ll_lo__")
    logits = lp * 3.0 + 7.0  # any monotonic transform keeps the argmax
    assert greedy_decode(np.exp(lp), VOCAB) == greedy_decode(logits, VOCAB) == "hello"


def test_greedy_is_best_path_not_best_labelling():
    # 2 frames, symbols {blank, a}, P(blank)=0.6 in each frame.
    # Best path: "_ _" (0.36) -> "".
    # But P("a") = P(aa) + P(a_) + P(_a) = 0.16 + 0.24 + 0.24 = 0.64 > 0.36.
    # Greedy returns "" anyway: it only follows the single best path.
    vocab = ["<blank>", "a", "|"]
    lp = np.log(np.array([[0.6, 0.4, 0.0001], [0.6, 0.4, 0.0001]]))
    assert greedy_decode(lp, vocab) == ""
