"""Pinned Tiny Shakespeare corpus and chronological character splits."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import torch
from torch import Tensor


SOURCE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/"
    "370cbcd448eb7daf32f21a6be560b70e0b33c4e3/data/tinyshakespeare/input.txt"
)
SOURCE_SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"


@dataclass(frozen=True)
class Corpus:
    train: Tensor
    validation: Tensor
    test: Tensor
    vocab_size: int
    unknown_counts: dict[str, int]


def split_corpus(text: str) -> Corpus:
    """Split the source 90/5/5 before constructing a training-only vocabulary."""
    train_end = len(text) * 90 // 100
    validation_end = len(text) * 95 // 100
    training, validation, test = text[:train_end], text[train_end:validation_end], text[validation_end:]
    vocabulary = {symbol: index for index, symbol in enumerate(sorted(set(training)))}
    unknown_id = len(vocabulary)

    def encode(segment: str) -> Tensor:
        return torch.tensor([vocabulary.get(symbol, unknown_id) for symbol in segment], dtype=torch.long)

    train_ids, validation_ids, test_ids = encode(training), encode(validation), encode(test)
    return Corpus(
        train_ids, validation_ids, test_ids, unknown_id + 1,
        {
            "validation": int((validation_ids == unknown_id).sum()),
            "test": int((test_ids == unknown_id).sum()),
        },
    )


def load_corpus(path: Path) -> Corpus:
    if path.is_file():
        content = path.read_bytes()
    else:
        with urlopen(SOURCE_URL, timeout=45) as response:
            content = response.read()

    actual = sha256(content).hexdigest()
    if actual != SOURCE_SHA256:
        raise ValueError(f"Tiny Shakespeare SHA-256 mismatch at {path}: {actual}")
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
            temporary.write(content)
        cache = Path(temporary.name)
        try:
            cache.replace(path)
        finally:
            cache.unlink(missing_ok=True)
    return split_corpus(content.decode("utf-8"))
