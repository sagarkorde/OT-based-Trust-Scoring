"""Exact versions behind the results: models, datasets, packages, driver -> results/versions.json.

Reads what this machine already holds (the Hugging Face cache, the local Ollama server, the BEIR archives, the Python
environment); downloads nothing. Paths, computer and user names are never written.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def digests(path: Path) -> dict:
    """MD5 (what BEIR publishes) and SHA-256 of a file."""
    md5, sha = hashlib.md5(), hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 24):
            md5.update(block)
            sha.update(block)
    return dict(md5=md5.hexdigest(), sha256=sha.hexdigest())


def hugging_face() -> list[dict]:
    """Every cached model and dataset revision; `refs` tells which one an unpinned load uses. Where several revisions
    of a model are cached, the checksums of their weights show whether it matters which one a run used."""
    from huggingface_hub import scan_cache_dir
    rows = []
    for r in scan_cache_dir().repos:
        for v in r.revisions:
            row = dict(kind=r.repo_type, id=r.repo_id, revision=v.commit_hash, refs=sorted(v.refs), files=v.nb_files,
                       gb=round(v.size_on_disk / 1e9, 3), downloaded=time.strftime("%Y-%m-%d", time.localtime(v.last_modified)))
            if len(r.revisions) > 1 and r.repo_type == "model":
                row["weights_sha256"] = {f.file_name: digests(f.file_path)["sha256"] for f in v.files
                                         if f.file_name.endswith((".safetensors", ".bin"))}
            rows.append(row)
    return sorted(rows, key=lambda r: (r["kind"], r["id"], r["downloaded"]))


def ollama(url="http://localhost:11434") -> dict:
    def get(path):
        with urllib.request.urlopen(url + path, timeout=30) as r:
            return json.loads(r.read())
    from wts.hw import ensure_ollama_running
    ensure_ollama_running(url)
    return dict(version=get("/api/version")["version"],
                settings={k: v for k, v in os.environ.items() if k in ("OLLAMA_FLASH_ATTENTION", "OLLAMA_KV_CACHE_TYPE")},
                models=[dict(name=m["name"], digest=m["digest"], gb=round(m["size"] / 1e9, 2),
                             quantization=m["details"].get("quantization_level"), parameters=m["details"].get("parameter_size"))
                        for m in sorted(get("/api/tags")["models"], key=lambda m: m["name"])])


def beir() -> list[dict]:
    """Checksums of the downloaded archives (BEIR publishes MD5) or, if they were deleted, of the unpacked corpus."""
    rows = []
    for ds in ("nq", "hotpotqa", "msmarco"):
        for p in (REPO / f"data/raw/beir/{ds}.zip", REPO / f"data/raw/beir/{ds}/corpus.jsonl"):
            if p.exists():
                rows.append(dict(dataset=ds, file=p.name, gb=round(p.stat().st_size / 1e9, 3), **digests(p)))
                break
    return rows


def machine() -> dict:
    out = dict(system=f"{platform.system()} {platform.release()} {platform.version()}", cpu=platform.processor(),
               python=platform.python_version(), free_disk_gb=round(shutil.disk_usage(REPO).free / 1e9))
    import psutil
    out["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
    try:
        out["gpu"] = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                              "--format=csv,noheader"], text=True).strip()
        import torch
        out["cuda"], out["cudnn"] = torch.version.cuda, torch.backends.cudnn.version()
    except Exception as e:
        out["gpu"] = f"not read: {type(e).__name__}"
    return out


def packages() -> list[str]:
    txt = subprocess.check_output([sys.executable, "-m", "pip", "list", "--format=json", "--disable-pip-version-check"],
                                  text=True, stderr=subprocess.DEVNULL)
    return [f"{p['name']}=={p['version']}" for p in json.loads(txt)]   # unlike pip freeze, never shows a local path


def main():
    rec = dict(recorded=time.strftime("%Y-%m-%d"))
    for name, fn in (("machine", machine), ("hugging_face", hugging_face), ("ollama", ollama), ("beir", beir),
                     ("packages", packages)):
        print(f"[versions] {name} ...", flush=True)
        try:
            rec[name] = fn()
        except Exception as e:      # one unreadable source must not hide the others
            rec[name] = f"not read: {type(e).__name__}"
            print(f"[versions] {name} could not be read: {type(e).__name__}: {e}", flush=True)
    text = json.dumps(rec, indent=1)
    private = [s for s in (Path.home().name, platform.node()) if len(s) > 2 and s.lower() in text.lower()]
    if private:
        raise SystemExit("versions.json would contain the user or computer name; not written")
    (REPO / "results/versions.json").write_text(text, encoding="utf-8")
    print("[versions] written to results/versions.json", flush=True)


if __name__ == "__main__":
    main()
