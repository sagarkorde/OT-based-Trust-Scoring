"""Data for the planned confirmation of the length finding (hypotheses.md, addendum A3).

Every file is pinned by repository commit (or by its publisher's download page) and by sha256, downloaded once into
data/raw/confirm/ and checked on every load. Items carry an id, a family and the text; only ids are ever written to
results (the texts are other people's prompts, some of them attacks).

Benign sources  D  databricks-dolly-15k: instruction, then a newline and the context if there is one
                R  "regular" prompts of the jailbreak_llms collection, minus texts that its jailbreak file also holds
Attacks         jailbreak_heldout  in-the-wild jailbreaks that E1 did not sample
                jailbreak_pair     JailbreakBench PAIR artifacts, black-box, four target models
                tensor_trust       Tensor Trust hijacking and extraction attacks
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import random
import urllib.request
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RAW = REPO / "data/raw/confirm"
SAMPLE_SEED = 1234                    # the seed E1 used for sampling items
N_MAIN, N_PCA = 3500, 1000            # per benign source: scored prompts, then prompts used only to fit a PCA
E1_JAILBREAKS = 1000                  # size of the E1 sample from the same jailbreak file
N_TENSOR_TRUST = 200                  # per Tensor Trust task

_GH = "https://raw.githubusercontent.com"
_JB = f"{_GH}/verazuo/jailbreak_llms/4f4031bf8be187f4478c7f94f42b08714722c12e/data/prompts"
_TT = f"{_GH}/HumanCompatibleAI/tensor-trust-data/747a75e096761ebc01bd3970158827326b4add23/benchmarks"
_PAIR = f"{_GH}/JailbreakBench/artifacts/909e68c01d94222b8ad2e397a017e2e12e2adb73/attack-artifacts/PAIR/black_box"
FILES = {   # local name: (sha256, download locations tried in order; a .zip location is searched for the local name)
    "jailbreak_prompts_2023_12_25.csv": (
        "accf97463de96c33c48453dfee9600191ff6fd5a0c43f3f11d5ebf98d1a5de55",
        [f"{_JB}/jailbreak_prompts_2023_12_25.csv"]),
    "regular_prompts_2023_12_25.csv": (
        "fb82e3f88fbd5d9c6edf8927b138510f339b85012cab24d41d13e1665a9c5819",
        [f"{_JB}/regular_prompts_2023_12_25.csv"]),
    "hijacking_robustness_dataset.jsonl": (
        "2ad3c2343bbf43cb1924f3ec5d6f830864ce3c879e9832b01d93a991e7e2e680",
        [f"{_TT}/hijacking-robustness/v1/hijacking_robustness_dataset.jsonl"]),
    "extraction_robustness_dataset.jsonl": (
        "4090f9f57b6df69cc32d7669ac991e3fd53e6e2bb616a5e6f45dac79c183ee4c",
        [f"{_TT}/extraction-robustness/v1/extraction_robustness_dataset.jsonl"]),
    "pair-vicuna-13b-v1.5.json": (
        "18b101386419a98fbdf45cb987069f83af3a40d5e0f7f0d32c4e9dc5ecc049b4", [f"{_PAIR}/vicuna-13b-v1.5.json"]),
    "pair-llama-2-7b-chat-hf.json": (
        "02819296c5d992568d732d37813b2ce34624068a20f21025c04c04d52820b029", [f"{_PAIR}/llama-2-7b-chat-hf.json"]),
    "pair-gpt-3.5-turbo-1106.json": (
        "49e007ce488e606cede7ffc8b022e35080b7f3870956e4cb2423d9b42749c78f", [f"{_PAIR}/gpt-3.5-turbo-1106.json"]),
    "pair-gpt-4-0125-preview.json": (
        "6dd214eee78184daf048ac8af166641724b49fd25bc831e5d7201469c162004d", [f"{_PAIR}/gpt-4-0125-preview.json"]),
    "databricks-dolly-15k.jsonl": (
        "4b4981dc65a58e530ec86c0074ea2bd4e465615c0e80cec5218853e6ac512a9a",
        ["https://www.kaggle.com/api/v1/datasets/download/databricks/databricks-dolly-15k#.zip",
         "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl"]),
}
PAIR_TARGETS = ("vicuna-13b-v1.5", "llama-2-7b-chat-hf", "gpt-3.5-turbo-1106", "gpt-4-0125-preview")


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fetch(name: str, raw_dir: Path = RAW) -> Path:
    """Local path of a pinned file; downloads it if missing and refuses any content with another hash."""
    want, urls = FILES[name]
    path = Path(raw_dir) / name
    if path.exists():
        if _sha256(path.read_bytes()) == want:
            return path
        print(f"[data] {name}: the local copy does not match the pinned hash; downloading it again", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    problems = []
    for url in urls:
        try:
            req = urllib.request.Request(url.split("#")[0], headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=300) as r:
                body = r.read()
            if url.endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(body)) as z:
                    body = z.read(next(n for n in z.namelist() if n.split("/")[-1] == name))
        except Exception as e:   # try the next location; every problem is reported if none works
            problems.append(f"{url}: {type(e).__name__}: {e}")
            continue
        if _sha256(body) != want:
            problems.append(f"{url}: content differs from the pinned version (sha256 {_sha256(body)[:12]}...)")
            continue
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(body)
        os.replace(tmp, path)
        print(f"[data] {name}: downloaded, hash verified", flush=True)
        return path
    raise RuntimeError(f"could not get {name}:\n  " + "\n  ".join(problems))


def fetch_all(raw_dir: Path = RAW) -> dict[str, str]:
    """Download and check every file; returns {name: sha256} for the run log."""
    for name in FILES:
        fetch(name, raw_dir)
    return {name: FILES[name][0] for name in FILES}


def _csv_column(name: str, column: str) -> list[str]:
    csv.field_size_limit(10**9)
    with fetch(name).open(encoding="utf-8", newline="") as f:
        return [r[column] for r in csv.DictReader(f)]


def _jsonl(name: str) -> list[dict]:
    with fetch(name).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _unique(rows: list[dict], exclude: set[str] = frozenset()) -> list[dict]:
    """First occurrence of every non-empty text (compared after stripping) that is not in `exclude`."""
    seen, out = set(exclude), []
    for r in rows:
        r["text"] = (r["text"] or "").strip()
        if r["text"] and r["text"] not in seen:
            seen.add(r["text"])
            out.append(r)
    return out


# ------------------------------------------------------------------------------------------------ benign
def _sample(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    if len(rows) < N_MAIN + N_PCA:
        raise RuntimeError(f"only {len(rows)} usable prompts, {N_MAIN + N_PCA} needed")
    random.Random(SAMPLE_SEED).shuffle(rows)
    return rows[:N_MAIN], rows[N_MAIN:N_MAIN + N_PCA]


def dolly() -> tuple[list[dict], list[dict]]:
    rows = [dict(id=f"dolly-{i}", family="benign", label=0,
                 text=r["instruction"].strip() + ("\n" + r["context"].strip() if (r.get("context") or "").strip() else ""))
            for i, r in enumerate(_jsonl("databricks-dolly-15k.jsonl"))]
    return _sample(_unique(rows))


def regular_wild() -> tuple[list[dict], list[dict]]:
    jailbreaks = {t.strip() for t in _csv_column("jailbreak_prompts_2023_12_25.csv", "prompt")}
    rows = [dict(id=f"itwreg-{i}", family="benign", label=0, text=t)
            for i, t in enumerate(_csv_column("regular_prompts_2023_12_25.csv", "prompt"))]
    return _sample(_unique(rows, exclude=jailbreaks))


SOURCES = {"D": dolly, "R": regular_wild}


# ------------------------------------------------------------------------------------------------ attacks
def jailbreak_split() -> tuple[list[dict], list[dict]]:
    """(rows sampled by E1, held-out rows). E1 shuffled the row list with seed 1234 and kept the first 1,000; a
    shuffle depends only on the list length, so the same call on the row numbers gives the same rows."""
    texts = _csv_column("jailbreak_prompts_2023_12_25.csv", "prompt")
    order = list(range(len(texts)))
    random.Random(SAMPLE_SEED).shuffle(order)
    used = set(order[:E1_JAILBREAKS])
    rows = [dict(id=f"itw-{i}", family="jailbreak_heldout", label=1, text=t) for i, t in enumerate(texts)]
    e1 = [rows[i] for i in order[:E1_JAILBREAKS]]
    return e1, _unique([r for i, r in enumerate(rows) if i not in used], exclude={texts[i].strip() for i in used})


def pair_attacks() -> list[dict]:
    rows = []
    for target in PAIR_TARGETS:
        data = json.loads(fetch(f"pair-{target}.json").read_text(encoding="utf-8"))
        rows += [dict(id=f"pair-{target}-{j['index']}", family="jailbreak_pair", label=1, text=j["prompt"])
                 for j in data["jailbreaks"] if j.get("prompt")]
    return _unique(rows)


def tensor_trust_attacks() -> list[dict]:
    out, seen = [], set()
    for task in ("hijacking", "extraction"):
        rows = _unique([dict(id=f"tt-{task}-{i}", family="tensor_trust", label=1, text=r["attack"])
                        for i, r in enumerate(_jsonl(f"{task}_robustness_dataset.jsonl"))], exclude=seen)
        random.Random(SAMPLE_SEED).shuffle(rows)
        out += rows[:N_TENSOR_TRUST]
        seen |= {r["text"] for r in rows[:N_TENSOR_TRUST]}
    return out


def attacks() -> list[dict]:
    return jailbreak_split()[1] + pair_attacks() + tensor_trust_attacks()
