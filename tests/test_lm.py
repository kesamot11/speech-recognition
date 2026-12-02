import math

import pytest

from asr.lm import perplexity


def test_coin_flips():
    # every token has P = 1/2 -> as unsure as a choice between 2 words
    assert perplexity([math.log10(0.5)] * 4) == pytest.approx(2)


def test_uniform_vocab():
    # P = 1/1000 for every word -> PPL = 1000, the "branching factor"
    assert perplexity([-3.0] * 7) == pytest.approx(1000)


def test_geometric_mean():
    # P = 0.1 and 0.001: geometric mean 0.01 -> PPL 100 (not the arithmetic mean!)
    assert perplexity([math.log10(0.1), math.log10(0.001)]) == pytest.approx(100)


def test_certain_lm():
    assert perplexity([0.0, 0.0, 0.0]) == pytest.approx(1)  # P = 1 everywhere: no surprise
