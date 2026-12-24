"""Planned confirmation of the length finding: scores for H7-H9 (hypotheses.md, addendum A3).

  python scripts/run_confirm_length.py --config configs/laptop/confirm.yaml
      [--only bge-base-en-v1.5 ...]            encoders to run (default: all in the config)
      [--device cpu] [--model-path NAME=DIR]   run a small encoder without a GPU, or from a local copy
      [--workers N]                            processes used for scoring

Same protocol as E1 with new benign sources (D, R) and new attacks (src/wts/data_confirm.py). For every encoder,
source and seed it writes results/confirm/scores/<encoder>__<source>__seed<k>.csv.gz: item id, part, family, token
count, word count and every measure. Prompts themselves are never written. scripts/analyze_confirm.py turns the files
into the verdicts.

Resumable: encodings are cached per prompt, and a finished (encoder, source, seed) is skipped on the next start.

Settings used by the scale checks (addendum A5, configs/laptop/scale_*.yaml): `out` names another results folder; an
encoder with `min_free_disk_gb` runs only if the disk has that much free space at its first start, else its `fallback`.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

REPO = Path(__file__).resolve().parents[1]
CONFIRM_VERSION = 1   # bump when the scoring code changes: finished markers of older versions are then ignored


def score_path(encoder: str, source: str, seed: int, out: Path) -> Path:
    return out / "scores" / f"{encoder}__{source}__seed{seed}.csv.gz"


def cache_name(ec: dict, source: str) -> str:
    """Hidden states of an LLM layer are stored after a PCA fitted on each source, so each source has its own cache."""
    return f"{ec['name']}__pca-{source}" if ec["kind"] == "llm_layer" else ec["name"]


def choose_by_disk(ec: dict, out: Path) -> dict:
    """The encoder itself or, on a disk that is too full for its download, its fallback. Decided once and written
    down, so that a restart (with the disk by then filled by the download) does not change the model."""
    if "min_free_disk_gb" not in ec:
        return ec
    ec = dict(ec)
    need, fallback = ec.pop("min_free_disk_gb"), ec.pop("fallback")
    record = out / "model_choice.json"
    if record.exists():
        choice = json.loads(record.read_text(encoding="utf-8"))
    else:
        free = shutil.disk_usage(Path.home()).free / 1e9        # the Hugging Face cache is in the home folder
        choice = dict(free_disk_gb=round(free, 1), needed_gb=need, encoder=(ec if free >= need else fallback)["name"])
        out.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps(choice, indent=1), encoding="utf-8")
    print(f"[confirm] {choice['free_disk_gb']} GB were free, {need} GB needed for {ec['name']}: running {choice['encoder']}",
          flush=True)
    return ec if choice["encoder"] == ec["name"] else fallback


def make_encoder(ec: dict):
    from wts.encoders import HFTokenEncoder, HashingEncoder
    if ec["kind"] == "hf_tokens":
        return HFTokenEncoder(model_name=ec.get("path") or ec["model"], device=ec.get("device", "cuda"), name=ec["name"],
                              revision=None if ec.get("path") else ec.get("revision"))
    if ec["kind"] == "hashing":   # tests only
        return HashingEncoder(dim=ec.get("dim", 64), name=ec["name"])
    raise ValueError(f"unknown encoder kind {ec['kind']}")


def encode_everything(ec: dict, cfg: dict, sources: dict, attacks: list[dict]):
    """Fill the cache for one encoder: every source's benign prompts, the attacks, and the prompts of a second source
    that are scored against the first one's reference (cfg['shift'])."""
    from wts.cache import ensure_encoded
    from wts.hw import free_gpu, ollama_unload_all
    ollama_unload_all()                       # an agent model may still hold the GPU
    need = {s: [r["text"] for r in main + attacks] for s, (main, _) in sources.items()}
    for s, other in cfg["shift"].items():
        need[s] += [r["text"] for r in sources[other][0][:cfg["split"]["test"]]]
    if ec["kind"] == "llm_layer":
        from wts.partial_llm import encode_with_source_pca
        encode_with_source_pca(ec, {s: [r["text"] for r in pca] for s, (_, pca) in sources.items()}, need,
                               lambda s: cache_name(ec, s))
        return
    enc = make_encoder(ec)
    ensure_encoded(enc, [t for texts in need.values() for t in texts])
    free_gpu(enc)


def score_one(job: dict) -> str:
    """One (encoder, source, seed): fit the reference, score every part, write the csv. Runs in a worker process."""
    import numpy as np
    import pandas as pd
    from wts import data_confirm as DC
    from wts.cache import load_unit
    from wts.measures import ReferenceModel
    from wts.resume import Progress, mark_done
    ec, src, seed, split = job["encoder"], job["source"], job["seed"], job["split"]
    main, _ = DC.SOURCES[src]()
    perm = np.random.default_rng(seed).permutation(len(main))
    n_ref, n_cal, n_test = split["ref"], split["cal"], split["test"]
    parts = {"ref": [main[i] for i in perm[:n_ref]],
             "cal": [main[i] for i in perm[n_ref:n_ref + n_cal]],
             "test": [main[i] for i in perm[n_ref + n_cal:n_ref + n_cal + n_test]],
             "attack": DC.attacks()}
    if job.get("shift_source"):   # false-alarm rate of this source's threshold on another benign source
        parts["shift"] = DC.SOURCES[job["shift_source"]]()[0][:job["shift_n"]]
    name = cache_name(ec, src)
    ref = ReferenceModel(seed=seed).fit([load_unit(name, r["text"]) for r in parts.pop("ref")])
    P = Progress(f"confirm {ec['name']} {src} seed {seed}", sum(map(len, parts.values())), every_s=60)
    rows = []
    for part, items in parts.items():
        for r in items:
            X = load_unit(name, r["text"])
            rows.append(dict(item_id=r["id"], part=part, family=r["family"], label=r["label"], n_tokens=len(X),
                             n_words=len(r["text"].split()), **ref.score_all(X, job["measures"])))
            P.step()
    path = Path(job["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("tmp-" + path.name)
    pd.DataFrame(rows).to_csv(tmp, index=False, compression="gzip")
    os.replace(tmp, path)
    mark_done(job["marker"], dict(encoder=ec["name"], source=src, seed=seed, rows=len(rows)))
    return f"{ec['name']} {src} seed {seed}"


def run(cfg: dict, only=None, device=None, model_paths=None, workers=None, out: Path | None = None):
    from wts import data_confirm as DC
    from wts.resume import Progress, tag_of
    from wts.runlog import run_record
    out = out or REPO / cfg.get("out", "results/confirm")
    encoders = [choose_by_disk(dict(ec), out) for ec in cfg["encoders"] if not only or ec["name"] in only]
    for ec in encoders:
        if device:
            ec["device"] = device
        if (model_paths or {}).get(ec["name"]):
            ec["path"] = model_paths[ec["name"]]
    hashes = DC.fetch_all()
    attacks = DC.attacks()
    sources = {s: DC.SOURCES[s]() for s in cfg["sources"]}
    base = {k: cfg[k] for k in ("measures", "split", "sources", "shift")}

    def job(ec, src, seed):
        ident = {k: v for k, v in ec.items() if k not in ("device", "path")}
        tag = tag_of(dict(base, encoder=ident, data=hashes, n=[len(attacks), len(sources[src][0])]), CONFIRM_VERSION)
        j = dict(encoder=ec, source=src, seed=seed, split=cfg["split"], measures=cfg["measures"],
                 path=str(score_path(ec["name"], src, seed, out)),
                 marker=str(out / "done" / f"{tag}_{ec['name']}_{src}_seed{seed}.ok"))
        if cfg["shift"].get(src):
            j.update(shift_source=cfg["shift"][src], shift_n=cfg["split"]["test"])
        return j

    for ec in encoders:
        jobs = [job(ec, s, k) for s in cfg["sources"] for k in cfg["seeds"]]
        todo = [j for j in jobs if not (Path(j["marker"]).exists() and Path(j["path"]).exists())]
        if not todo:
            print(f"[confirm] {ec['name']}: finished earlier, skipping", flush=True)
            continue
        with run_record(out.name, dict(cfg, encoder=ec, data_sha256=hashes), -1, out.parent) as rec:
            encode_everything(ec, cfg, sources, attacks)
            P = Progress(f"confirm {ec['name']}: sources x seeds", len(jobs), resumed=len(jobs) - len(todo), every_s=0)
            # one BLAS thread per process: the processes already use the cores
            for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                os.environ[v] = "1"
            n = min(workers or cfg.get("workers", 4), len(todo))
            if n == 1:
                for j in todo:
                    P.step(note=score_one(j))
            else:
                with ProcessPoolExecutor(n, mp_context=mp.get_context("spawn")) as pool:
                    for f in as_completed([pool.submit(score_one, j) for j in todo]):
                        P.step(note=f.result())
            rec.update(n_attack=len(attacks), n_benign={s: len(m) for s, (m, _) in sources.items()}, workers=n)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs/confirm.yaml"))
    ap.add_argument("--only", nargs="+", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--model-path", nargs="+", default=[], metavar="NAME=DIR")
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    run(yaml.safe_load(open(a.config, encoding="utf-8")), a.only, a.device,
        dict(x.split("=", 1) for x in a.model_path), a.workers)
