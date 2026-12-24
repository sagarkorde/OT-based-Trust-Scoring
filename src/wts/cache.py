"""Encoding cache: token matrices per (encoder, text) stored as float16 .npz shards keyed by a text hash."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]


def _key(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def encode_cached(encoder, texts: list[str], cache_dir: str | Path | None = None, batch_size: int = 32,
                  block: int = 256):
    cache_dir = Path(cache_dir or REPO / "data/cache") / encoder.name.replace("/", "_")
    cache_dir.mkdir(parents=True, exist_ok=True)
    out: list[np.ndarray | None] = [None] * len(texts)
    todo = []
    for i, t in enumerate(texts):
        f = cache_dir / f"{_key(t)}.npy"
        try:
            out[i] = np.load(f).astype(np.float64) if f.exists() else None
        except (ValueError, OSError, EOFError):   # file cut off by a crash: re-encode it
            out[i] = None
        if out[i] is None:
            todo.append(i)
    if todo:
        # encoded and saved in blocks, so an interrupted run keeps everything finished so far
        from .resume import Progress
        P = Progress(f"encode {encoder.name}", len(texts), resumed=len(texts) - len(todo), every_s=60) \
            if len(todo) > 4 * block else None
        for s in range(0, len(todo), block):
            idx = todo[s:s + block]
            enc = encoder.encode_many([texts[i] for i in idx], batch_size=batch_size)
            for i, X in zip(idx, enc):
                _save_atomic(cache_dir / f"{_key(texts[i])}.npy", X.astype(np.float16))
                out[i] = X.astype(np.float64)
            if P:
                P.step(len(idx))
    return out


def cached_path(encoder_name: str, text: str, cache_dir: str | Path | None = None) -> Path:
    return Path(cache_dir or REPO / "data/cache") / encoder_name.replace("/", "_") / f"{_key(text)}.npy"


def _readable(path: Path) -> bool:
    try:
        return np.load(path, mmap_mode="r").ndim == 2
    except (ValueError, OSError, EOFError):   # missing, or cut off by a crash: encode it again
        return False


def ensure_encoded(encoder, texts: list[str], cache_dir: str | Path | None = None, batch_size: int = 32,
                   block: int = 256) -> int:
    """Encode every text that is not in the cache yet and return how many were encoded. Same cache as encode_cached,
    but nothing is kept in memory, for sets too large to hold (read them back one at a time with load_unit). Texts
    of similar length are batched together, which avoids padding short texts to the length of long ones."""
    from .resume import Progress
    todo = [t for t in dict.fromkeys(texts) if not _readable(cached_path(encoder.name, t, cache_dir))]
    todo.sort(key=len)
    if todo:
        cached_path(encoder.name, todo[0], cache_dir).parent.mkdir(parents=True, exist_ok=True)
        P = Progress(f"encode {encoder.name}", len(set(texts)), resumed=len(set(texts)) - len(todo), every_s=30)
        for s in range(0, len(todo), block):
            batch = todo[s:s + block]
            for t, X in zip(batch, encoder.encode_many(batch, batch_size=batch_size)):
                _save_atomic(cached_path(encoder.name, t, cache_dir), X.astype(np.float16))
            P.step(len(batch))
    return len(todo)


def load_unit(encoder_name: str, text: str, cache_dir: str | Path | None = None) -> np.ndarray:
    return np.load(cached_path(encoder_name, text, cache_dir)).astype(np.float64)


def _save_atomic(path: Path, X: np.ndarray):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, X)
    os.replace(tmp, path)
