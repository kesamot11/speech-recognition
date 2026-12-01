import numpy as np
import pytest

from asr.ctc import min_frames, num_frames, pad_labels


@pytest.mark.parametrize("samples, frames", [
    (16000, 49),      # 1 s -> 49 frames (~20 ms each)
    (32000, 99),
    (93680, 292),     # the first dev-clean utterance: 5.9 s, T=292 in step 3
    (400, 1),         # 25 ms = receptive field of one frame
    (399, 0),
    (0, 0),
])
def test_num_frames(samples, frames):
    assert num_frames(samples) == frames


@pytest.mark.parametrize("labels, frames", [
    ([], 0),
    ([1], 1),
    ([1, 2, 3], 3),
    ([1, 1], 3),           # a _ a
    ([1, 1, 1], 5),        # a _ a _ a
    ([1, 2, 2, 3], 5),
    ([2, 1, 3, 3, 4], 6),  # "hello" with VOCAB from test_ctc.py: h e l _ l o
])
def test_min_frames(labels, frames):
    assert min_frames(labels) == frames


def test_pad_labels():
    padded, lengths = pad_labels([[1, 2, 3], [4]])
    assert padded.tolist() == [[1, 2, 3], [4, -100, -100]]
    assert padded.dtype == np.int64  # torch's ctc_loss wants integer targets
    assert lengths == [3, 1]


def test_pad_labels_empty_and_custom_pad():
    padded, lengths = pad_labels([[], [5]], pad=0)
    assert padded.tolist() == [[0], [5]]
    assert lengths == [0, 1]
