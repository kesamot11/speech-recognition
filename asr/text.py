

"""Step 1 (YOU): text normalisation + the CTC output vocabulary.

THE IDEA
- The acoustic model outputs, for every 20 ms frame, a posterior over a fixed set
  of output symbols. Here those symbols are characters. Row i of the output layer
  means symbol vocab[i], so the vocabulary is a list and the index *is* the id.
- CTC adds one extra symbol, the BLANK: "no new character in this frame". It is
  what lets the model stay silent between characters and separate repeated letters
  ("ll" in "hello" must be l, blank, l). By convention it is id 0, which is also
  torch's ctc_loss default. The blank is never part of a transcript, only of the
  per-frame outputs.
- The space becomes a visible word-separator symbol "|". In step 6 the beam
  search applies the word-level LM score exactly when "|" is emitted.
- Normalisation maps every transcript (training labels, references, your own
  recordings, LM text) to the same small alphabet, so WER counts real
  recognition errors, not "Light." vs "light".

Run the tests:  pytest tests/test_text.py -v
Hints: at the bottom of this file. Read them only if you are stuck.
"""
import unicodedata
import re


BLANK = "<blank>"
SEP = "|"  # word separator, stands for the space


def normalize(text):
    """Map raw text to lowercase a-z, apostrophe and single spaces.

    Rules, in order:
      1. Curly apostrophe (U+2019) becomes "'"; accents are dropped ("é" -> "e").
      2. Lowercase.
      3. Every character that is not a-z or "'" becomes a space
         (punctuation, hyphens, digits, tabs, newlines...).
      4. Runs of spaces collapse to one; no leading/trailing space.

    >>> normalize("Turn ON the light!")
    'turn on the light'
    """
    text = text.replace("\u2019", "'")
    text = unicodedata.normalize("NFKD", text)
    text = "".join([c for c in text if unicodedata.combining(c) == 0])
    text = text.lower()
    text = re.sub(r"[^a-z']+", " ", text)
    text = text.split()
    return " ".join(text)


def build_vocab(texts):
    """Output symbol list for CTC, from normalised texts.

    vocab[0] is BLANK. After it come, sorted, every character that occurs in
    `texts` with the space replaced by SEP, and SEP itself even if no text has
    a space. No space character, no duplicates.

    >>> build_vocab(["ab", "b a"])
    ['<blank>', 'a', 'b', '|']
    """
    result = [BLANK]
    res = set()
    res.add(SEP)
    for t in texts:
        for letter in t:
            if letter == " ":
                res.add(SEP)
            else:
              res.add(letter)
    result = result + sorted(res)
    return result



def encode(text, vocab):
    """Normalised text -> list of symbol ids (the CTC target sequence).

    Spaces become SEP. An unknown character raises KeyError.

    >>> encode("a b", ['<blank>', 'a', 'b', '|'])
    [1, 3, 2]
    """
    map_vocab = {}
    for i, l in enumerate(vocab):
      map_vocab[l] = i
    res = []
    for l in text:
      if l == " ":
        res.append(map_vocab.get("|"))
      else:
        res.append(map_vocab[l])
    return res


def decode(ids, vocab):
    """Inverse of encode: ids -> text, SEP back to space.

    No CTC collapsing here: merging repeats and dropping blanks is the greedy
    decoder's job (step 3).

    >>> decode([1, 3, 2], ['<blank>', 'a', 'b', '|'])
    'a b'
    """
    res = ""
    for idx in ids:
      if vocab[idx] == SEP:
        res += " "
      else:
        res += vocab[idx]
    return res