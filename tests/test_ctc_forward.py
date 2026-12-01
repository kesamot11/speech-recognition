import itertools

import numpy as np
import pytest

from asr.ctc import collapse, ctc_forward


def brute_force(log_probs, labels):
    """The definition: sum over ALL T^V paths that collapse to `labels`. Only for tiny T."""
    T, V = log_probs.shape
    total = -np.inf
    for path in itertools.product(range(V), repeat=T):
        if collapse(list(path)) == labels:
            total = np.logaddexp(total, sum(log_probs[t, s] for t, s in enumerate(path)))
    return -total


def random_log_probs(rng, T, V):
    p = rng.random((T, V)) + 0.05
    return np.log(p / p.sum(axis=1, keepdims=True))


def test_two_frames_by_hand():
    # P(blank)=0.6, P(a)=0.4 in both frames.
    lp = np.log(np.array([[0.6, 0.4], [0.6, 0.4]]))
    assert ctc_forward(lp, [1]) == pytest.approx(-np.log(0.16 + 0.24 + 0.24))  # aa, a_, _a
    assert ctc_forward(lp, []) == pytest.approx(-np.log(0.36))                 # __


def test_impossible_is_inf():
    lp = np.log(np.array([[0.6, 0.4], [0.6, 0.4]]))
    assert ctc_forward(lp, [1, 1]) == np.inf  # "aa" needs a _ a = 3 frames, we have 2


def test_repeated_label_needs_the_blank():
    # T=3 is exactly enough for "aa": the only path is a _ a.
    lp = random_log_probs(np.random.default_rng(1), 3, 2)
    assert ctc_forward(lp, [1, 1]) == pytest.approx(-(lp[0, 1] + lp[1, 0] + lp[2, 1]))


def test_matches_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(60):
        T, V = rng.integers(1, 6), 3
        labels = rng.integers(1, V, size=rng.integers(0, 4)).tolist()
        lp = random_log_probs(rng, T, V)
        expected = brute_force(lp, labels)
        if expected == np.inf:
            assert ctc_forward(lp, labels) == np.inf, (T, labels)
        else:
            assert ctc_forward(lp, labels) == pytest.approx(expected), (T, labels)


def test_long_utterance_does_not_underflow():
    # 2000 frames: in plain probabilities the product is ~1e-2000 = 0.0 -> -log 0 = inf.
    rng = np.random.default_rng(0)
    lp = random_log_probs(rng, 2000, 5)
    loss = ctc_forward(lp, rng.integers(1, 5, size=100).tolist())
    assert np.isfinite(loss) and loss > 0


def test_matches_torch_ctc_loss():
    torch = pytest.importorskip("torch")  # skipped on the laptop; runs on Colab
    rng = np.random.default_rng(0)
    T, V, labels = 50, 6, [1, 2, 2, 3, 5, 1, 4, 4, 4, 2]
    lp = random_log_probs(rng, T, V)
    expected = torch.nn.functional.ctc_loss(
        torch.tensor(lp).unsqueeze(1),  # (T, batch=1, V)
        torch.tensor([labels]), torch.tensor([T]), torch.tensor([len(labels)]),
        blank=0, reduction="sum").item()
    assert ctc_forward(lp, labels) == pytest.approx(expected)
