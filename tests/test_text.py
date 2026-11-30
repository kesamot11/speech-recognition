import pytest

from asr.text import BLANK, SEP, build_vocab, decode, encode, normalize


@pytest.mark.parametrize("raw, expected", [
    ("Turn ON the light!", "turn on the light"),
    ("MISTER QUILTER IS THE APOSTLE", "mister quilter is the apostle"),  # LibriSpeech style
    ("  it's   a\ttest \n", "it's a test"),
    ("Hello, world... (really)?", "hello world really"),
    ("well-known", "well known"),
    ("it’s", "it's"),                 # curly apostrophe from phones / web text
    ("Café NAÏVE", "cafe naive"),
    ("room 101", "room"),                  # digits dropped: write numbers as words
    ("", ""),
])
def test_normalize(raw, expected):
    assert normalize(raw) == expected


def test_normalize_is_idempotent():
    for s in ["Turn ON the light!", "it’s  well-known", "Café"]:
        assert normalize(normalize(s)) == normalize(s)


def test_vocab_small():
    assert build_vocab(["ab", "b a"]) == [BLANK, "a", "b", SEP]


def test_vocab_always_has_blank_first_and_separator():
    v = build_vocab(["it's"])  # no space anywhere, SEP still needed by the decoder
    assert v == [BLANK, "'", "i", "s", "t", SEP]


def test_vocab_full_alphabet():
    v = build_vocab(["the quick brown fox jumps over the lazy dog", "don't"])
    assert v[0] == BLANK
    assert len(v) == 29 == len(set(v))  # blank + 26 letters + ' + |
    assert " " not in v


VOCAB = [BLANK, "a", "b", SEP]


def test_encode():
    assert encode("a b", VOCAB) == [1, 3, 2]
    assert encode("ab ba", VOCAB) == [1, 2, 3, 2, 1]


def test_encode_never_emits_blank():
    v = build_vocab(["hello world"])
    assert 0 not in encode("hello world", v)  # blank is not a label, only a frame output


def test_encode_unknown_char():
    with pytest.raises(KeyError):
        encode("abc", VOCAB)


def test_decode():
    assert decode([1, 3, 2], VOCAB) == "a b"


def test_roundtrip():
    s = "turn on the light don't"
    v = build_vocab([s])
    assert decode(encode(s, v), v) == s
