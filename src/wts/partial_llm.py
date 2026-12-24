"""Hidden states of one LLM layer from only the first blocks of the checkpoint.

The prompt score reads the output of decoder block k. The blocks after it, the final norm and the LM head play no
part, so they are neither downloaded nor loaded. On an 8 GB GPU this
  - leaves room for the activations (E1 held the whole 4-bit model, and Windows then spilled into slow shared memory),
  - makes uncompressed 16-bit weights and larger models possible (addendum A5): blocks that do not fit on the GPU stay
    in RAM and are copied in one at a time while a batch passes through.
Block k of a causal decoder never depends on later blocks, so the values are those of the full model
(tests/test_partial_llm.py; scripts/check_partial_llm.py repeats the check on the real 4-bit model).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from .cache import _readable, _save_atomic, cached_path
from .encoders import PCAProjector

REPO = Path(__file__).resolve().parents[2]


# ------------------------------------------------------------------------------------------------ checkpoint
def _hub_file(model: str, name: str, revision: str | None) -> Path | None:
    """A file of a local model folder or of the Hugging Face cache (downloaded if missing); None if it does not exist."""
    if Path(model).is_dir():
        p = Path(model) / name
        return p if p.exists() else None
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError
    try:
        return Path(hf_hub_download(model, name, revision=revision))
    except EntryNotFoundError:
        return None


def needed_tensors(weight_map: dict[str, str], n_blocks: int) -> dict[str, str]:
    """The token embedding and decoder blocks 0 .. n_blocks - 1."""
    block = re.compile(r"^(?:model\.)?layers\.(\d+)\.")
    keep = {}
    for name, shard in weight_map.items():
        m = block.match(name)
        if (m and int(m.group(1)) < n_blocks) or re.match(r"^(?:model\.)?embed_tokens\.", name):
            keep[name] = shard
    return keep


def missing_gb(model: str, n_blocks: int, revision: str | None = None) -> float:
    """Download size (GB) of the shards that partial_checkpoint would still have to fetch."""
    from huggingface_hub import HfApi, try_to_load_from_cache
    index = _hub_file(model, "model.safetensors.index.json", revision)
    shards = set(needed_tensors(json.loads(index.read_text())["weight_map"], n_blocks).values())
    todo = [s for s in shards if not isinstance(try_to_load_from_cache(model, s, revision=revision), str)]
    if not todo:
        return 0.0
    sizes = {f.path: f.size for f in HfApi().get_paths_info(model, todo, revision=revision)}
    return sum(sizes.values()) / 1e9


def partial_checkpoint(model: str, n_blocks: int, revision: str | None = None, out: Path | None = None) -> Path:
    """Folder that from_pretrained can load as an n_blocks-deep model. It holds a config and a shard index; the index
    points at the shards in the Hugging Face cache, of which only the needed ones are downloaded."""
    index = _hub_file(model, "model.safetensors.index.json", revision)
    if index is None:   # a checkpoint small enough for one file
        single = _hub_file(model, "model.safetensors", revision)
        from safetensors import safe_open
        with safe_open(single, "pt") as f:
            weight_map = {k: "model.safetensors" for k in f.keys()}
    else:
        weight_map = json.loads(index.read_text())["weight_map"]
    keep = needed_tensors(weight_map, n_blocks)
    config = json.loads(_hub_file(model, "config.json", revision).read_text())
    if n_blocks > config["num_hidden_layers"]:
        raise ValueError(f"{model} has {config['num_hidden_layers']} blocks, {n_blocks} asked for")
    local = {s: str(_hub_file(model, s, revision).resolve()) for s in sorted(set(keep.values()))}
    config["num_hidden_layers"] = n_blocks
    for k in ("layer_types", "max_window_layers"):   # per-layer settings, derived again from the new depth
        config.pop(k, None)
    out = out or REPO / "data/models" / f"{model.rstrip('/').split('/')[-1]}-first{n_blocks}-{(revision or 'main')[:8]}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(config, indent=1))
    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {k: local[s] for k, s in keep.items()}}))
    return out


# ------------------------------------------------------------------------------------------------ model
class FirstBlocks:
    """The first n_blocks of a causal LLM. states(texts) yields, for each text, the output of the last of them."""

    def __init__(self, model: str, n_blocks: int, quant: str = "bf16", revision: str | None = None,
                 device: str | None = None, max_length: int = 1024, batch_tokens: int = 8192,
                 resident_blocks: int | None = None, reserve_gb: float = 2.5):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch, self.n_blocks, self.max_length = torch, n_blocks, max_length
        self.batch_tokens = batch_tokens
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model, revision=revision)
        self.tok.padding_side = "right"   # positions count from the first token, so padding must come after the text
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.quant = quant
        path = partial_checkpoint(model, n_blocks, revision)
        if self.device == "cuda":
            free, total = torch.cuda.mem_get_info()
            # beyond this limit PyTorch raises an error that _run handles, instead of spilling into shared memory
            torch.cuda.set_per_process_memory_fraction(max(0.3, (free - 0.3 * 2**30) / total))
        if quant == "4bit":
            from transformers import BitsAndBytesConfig
            self.model = AutoModel.from_pretrained(path, device_map={"": 0}, quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True))
            self.resident = n_blocks
        else:
            self.model = AutoModel.from_pretrained(path, torch_dtype=dict(bf16=torch.bfloat16, fp16=torch.float16,
                                                                          fp32=torch.float32)[quant])
            self._place(resident_blocks, reserve_gb)
        self.model.eval()
        self.model.norm = torch.nn.Identity()   # not part of block k's output

    def _place(self, resident_blocks, reserve_gb):
        """Embedding on the CPU; as many blocks as fit on the GPU stay there, the rest is copied in when needed."""
        torch, layers = self.torch, self.model.layers
        size = sum(p.numel() * p.element_size() for p in layers[0].parameters())
        if resident_blocks is None:
            resident_blocks = self.n_blocks
            if self.device == "cuda":
                resident_blocks = int(max(0, torch.cuda.mem_get_info()[0] - reserve_gb * 2**30) // size)
        self.resident = min(resident_blocks, self.n_blocks)
        self.model.rotary_emb.to(self.device)
        for i, block in enumerate(layers):
            if i < self.resident:
                block.to(self.device)
            else:
                self._stream(block)

    def _stream(self, block):
        block.register_forward_pre_hook(self._copy_in)
        block.register_forward_hook(self._copy_out)

    def _evict(self, n: int = 2) -> bool:
        """Move n more blocks to RAM for good, to make room for a very long text. False if there is none to move."""
        if self.quant == "4bit" or not self.resident:
            return False
        for block in self.model.layers[max(0, self.resident - n):self.resident]:
            self._stream(block.to("cpu"))
        self.resident = max(0, self.resident - n)
        return True

    def _copy_in(self, block, _args):
        for t in (*block.parameters(), *block.buffers()):
            t.in_ram = t.data
            t.data = t.data.to(self.device, copy=True)

    @staticmethod
    def _copy_out(block, _args, _output):
        for t in (*block.parameters(), *block.buffers()):   # the copy in RAM was never changed: just point back to it
            t.data = t.in_ram
            del t.in_ram

    def _run(self, texts: list[str]) -> list[np.ndarray]:
        torch = self.torch
        enc = self.tok(texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt",
                       add_special_tokens=False)
        ids, mask = enc["input_ids"], enc["attention_mask"]
        if ids.shape[1] == 0:
            raise ValueError("a text without tokens")
        try:
            with torch.no_grad():
                emb = self.model.embed_tokens(ids.to(self.model.embed_tokens.weight.device)).to(self.device)
                h = self.model(inputs_embeds=emb, attention_mask=mask.to(self.device), use_cache=False).last_hidden_state
                return [h[j][mask[j].bool().to(h.device)].float().cpu().numpy() for j in range(len(texts))]
        except torch.cuda.OutOfMemoryError:
            pass
        emb = h = None   # noqa: F841  (free what this attempt still holds)
        if len(texts) == 1:
            if not self._evict():
                raise RuntimeError(f"out of GPU memory on one text of {ids.shape[1]} tokens")
            torch.cuda.empty_cache()
            return self._run(texts)
        torch.cuda.empty_cache()
        k = len(texts) // 2
        return self._run(texts[:k]) + self._run(texts[k:])

    def token_counts(self, texts: list[str]) -> np.ndarray:
        return np.array([len(x) for x in self.tok(texts, truncation=True, max_length=self.max_length,
                                                  add_special_tokens=False)["input_ids"]])

    def states(self, texts: list[str]):
        """Yields (index, tokens x width matrix), shortest texts first, in batches of at most batch_tokens tokens."""
        n = self.token_counts(texts)
        order = [int(i) for i in np.argsort(n, kind="stable")]
        s = 0
        while s < len(order):
            e = s + 1
            while e < len(order) and (e + 1 - s) * n[order[e]] <= self.batch_tokens:
                e += 1
            batch = order[s:e]
            for i, h in zip(batch, self._run([texts[i] for i in batch])):
                yield i, h
            s = e


# ------------------------------------------------------------------------------------------------ PCA per source
def fit_pca(llm: FirstBlocks, texts: list[str], n_components: int, max_tokens: int = 50000, seed: int = 0) -> PCAProjector:
    """PCA on a uniform sample of max_tokens token vectors, drawn before encoding so that only the sample is kept."""
    n = llm.token_counts(texts)
    start = np.concatenate([[0], np.cumsum(n)])
    total = int(start[-1])
    pick = np.sort(np.random.default_rng(seed).choice(total, min(max_tokens, total), replace=False))
    rows = [None] * len(texts)
    for i, h in llm.states(texts):
        rows[i] = h[pick[np.searchsorted(pick, start[i]):np.searchsorted(pick, start[i + 1])] - start[i]].astype(np.float32)
    return PCAProjector(n_components=n_components, max_fit_tokens=max_tokens, seed=seed).fit([r for r in rows if len(r)])


def encode_with_source_pca(ec: dict, pca_texts: dict[str, list[str]], need: dict[str, list[str]], cache_name):
    """Fill the unit cache of an LLM-layer encoder. Every benign source has its own PCA (fitted on pca_texts[source],
    prompts used for nothing else) and its own cache folder cache_name(source), holding the texts of need[source].
    A text that several sources need passes through the model once."""
    from .hw import free_gpu
    from .resume import Progress
    pca_file = {s: cached_path(cache_name(s), "", None).with_name("_pca.npz") for s in need}
    todo: dict[str, list[str]] = {}   # text -> sources that still lack it
    for s, texts in need.items():
        for t in dict.fromkeys(texts):
            if not _readable(cached_path(cache_name(s), t)):
                todo.setdefault(t, []).append(s)
    if not todo:
        return
    llm = FirstBlocks(ec["model"], ec["layer"], quant=ec["quant"], revision=ec.get("revision"), device=ec.get("device"),
                      batch_tokens=ec.get("batch_tokens", 8192))
    print(f"[encode] {ec['name']}: first {ec['layer']} blocks, {ec['quant']}, {llm.resident} of them kept on the "
          f"{llm.device}", flush=True)
    pca = {}
    for s in need:
        if pca_file[s].exists():
            z = np.load(pca_file[s])
            pca[s] = PCAProjector(n_components=len(z["components"]), mean_=z["mean"], components_=z["components"])
            continue
        print(f"[encode] {ec['name']}: fitting the PCA of source {s} on {len(pca_texts[s])} prompts", flush=True)
        pca[s] = fit_pca(llm, pca_texts[s], ec["pca_dim"])
        pca_file[s].parent.mkdir(parents=True, exist_ok=True)
        tmp = pca_file[s].with_name("_pca.tmp.npz")
        np.savez(tmp, mean=pca[s].mean_, components=pca[s].components_)
        tmp.replace(pca_file[s])
    n_all = len({t for texts in need.values() for t in texts})
    P = Progress(f"encode {ec['name']}", n_all, resumed=n_all - len(todo), every_s=30)
    texts = list(todo)
    for i, h in llm.states(texts):
        for s in todo[texts[i]]:
            _save_atomic(cached_path(cache_name(s), texts[i]), pca[s].transform(h).astype(np.float16))
        P.step()
    free_gpu(llm)
