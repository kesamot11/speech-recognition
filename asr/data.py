"""Corpus download + reading.

An ASR corpus is just a list of (audio file, transcript) pairs.
LibriSpeech layout (Libri-light's 10 h split uses the same one):
    <speaker>/<chapter>/<speaker>-<chapter>-<utt>.flac      16 kHz mono audio
    <speaker>/<chapter>/<speaker>-<chapter>.trans.txt       "<utt-id> TRANSCRIPT IN CAPS" per line

Run on Colab:  python -m asr.data      (downloads, extracts, prints corpus stats)
"""
import subprocess
import sys
from pathlib import Path

SR = 16_000
SPLITS = {
    # Libri-light "10 h" labelled set: the exact split the wav2vec 2.0 paper fine-tunes on.
    # 9 h + 6 x 10 min folds, mixing LibriSpeech "clean" and "other" (harder) speech.
    "train-10h": "https://dl.fbaipublicfiles.com/librilight/data/librispeech_finetuning.tgz",
    "dev-clean": "https://www.openslr.org/resources/12/dev-clean.tar.gz",
    "test-clean": "https://www.openslr.org/resources/12/test-clean.tar.gz",
}
CACHE = Path("/content/drive/MyDrive/ee554-asr/downloads")  # archives: survive runtime resets
DATA = Path("/content/data")  # extracted files: local disk (Drive is slow for many small files)


def download(name, cache=CACHE, data=DATA):
    """Fetch the archive once into `cache`, extract it into data/<name>. Returns that dir."""
    archive, out = cache / f"{name}.tgz", data / name
    if (out / ".done").exists():
        return out
    cache.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        part = archive.with_suffix(".part")  # a disconnect mid-download leaves only the .part
        subprocess.run(["curl", "-L", "--fail", "-#", "-o", str(part), SPLITS[name]], check=True)
        part.rename(archive)
    if not (out / ".done").exists():
        out.mkdir(parents=True, exist_ok=True)
        subprocess.run(["tar", "xzf", str(archive), "-C", str(out)], check=True)
        (out / ".done").touch()
    return out


def read_corpus(root):
    """All utterances under `root` as dicts {id, path, text}, sorted by id."""
    items = []
    for trans in sorted(Path(root).rglob("*.trans.txt")):
        for line in trans.read_text().splitlines():
            utt, text = line.split(" ", 1)
            items.append({"id": utt, "path": str(trans.with_name(f"{utt}.flac")), "text": text})
    return items


def load_audio(path):
    """Waveform as float32 numpy array in [-1, 1]."""
    import soundfile as sf  # here, not at the top: the laptop test venv has no soundfile

    audio, sr = sf.read(path, dtype="float32")
    assert sr == SR, f"{path}: {sr} Hz, expected {SR}"
    return audio


def load_any(path):
    """Any audio file (m4a, mp3, webm, wav, ...) -> 16 kHz mono float32, via ffmpeg."""
    import numpy as np

    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR),
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32)


def main(cache=CACHE, data=DATA):
    import soundfile as sf

    from asr import text

    corpora = {name: read_corpus(download(name, cache, data)) for name in SPLITS}
    for name, items in corpora.items():
        secs = sum(sf.info(it["path"]).duration for it in items)
        chars = sum(len(it["text"]) for it in items)
        print(f"{name:10s} {len(items):5d} utts  {secs / 3600:4.1f} h  "
              f"{chars / secs:4.1f} chars/s vs 50 CTC frames/s")
    ex = corpora["dev-clean"][0]
    print("example:", ex["id"], "|", ex["text"])

    vocab = text.build_vocab([text.normalize(it["text"]) for it in corpora["train-10h"]])
    print(f"vocab ({len(vocab)}):", " ".join(vocab))
    print("normalised:", text.normalize(ex["text"]))
    print("encoded   :", text.encode(text.normalize(ex["text"]), vocab)[:20], "...")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:3]))  # optional overrides: python -m asr.data CACHE DATA
