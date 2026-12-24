"""Loading only the first blocks of an LLM must give the full model's hidden states (addenda A3 and A5)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from wts import partial_llm as P  # noqa: E402

VOCAB = ["<pad>", "<eos>", *"abcdefghijklmnopqrstuvwxyz ", "<unk>"]


@pytest.fixture(scope="module", params=["llama", "qwen2"])
def checkpoint(request, tmp_path_factory):
    """A tiny random model saved in several shards with a character tokenizer, like a hub download."""
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers
    torch.manual_seed(0)
    kw = dict(vocab_size=len(VOCAB), hidden_size=32, intermediate_size=64, num_hidden_layers=5, num_attention_heads=4,
              num_key_value_heads=2, max_position_embeddings=64)
    full = (transformers.LlamaForCausalLM(transformers.LlamaConfig(**kw)) if request.param == "llama"
            else transformers.Qwen2ForCausalLM(transformers.Qwen2Config(**kw))).eval()
    d = tmp_path_factory.mktemp(request.param)
    full.save_pretrained(d, max_shard_size="20KB")
    t = Tokenizer(models.WordLevel({w: i for i, w in enumerate(VOCAB)}, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.Split(Regex("."), "isolated")
    transformers.PreTrainedTokenizerFast(tokenizer_object=t, pad_token="<pad>", eos_token="<eos>").save_pretrained(d)
    assert len(list(d.glob("*.safetensors"))) > 3
    return str(d), full


TEXTS = ["hello world", "a much longer piece of text than the first one", "x", "same length", "hello world"]


def _reference(full, d, layer, texts):
    tok, out = transformers.AutoTokenizer.from_pretrained(d), []
    with torch.no_grad():
        for t in texts:   # one at a time: no padding at all
            ids = tok(t, return_tensors="pt", add_special_tokens=False).input_ids
            out.append(full(ids, output_hidden_states=True).hidden_states[layer][0].numpy())
    return out


@pytest.mark.parametrize("n_blocks", [1, 3])
@pytest.mark.parametrize("resident", [None, 0, 1])
def test_first_blocks_match_the_full_model(checkpoint, n_blocks, resident, tmp_path, monkeypatch):
    d, full = checkpoint
    monkeypatch.setattr(P, "REPO", tmp_path)
    llm = P.FirstBlocks(d, n_blocks, quant="fp32", device="cpu", batch_tokens=60, resident_blocks=resident)
    assert len(llm.model.layers) == n_blocks
    in_ram = [p.data.data_ptr() for p in llm.model.layers[-1].parameters()]
    got = dict(llm.states(TEXTS))
    assert sorted(got) == list(range(len(TEXTS)))
    for i, ref in enumerate(_reference(full, d, n_blocks, TEXTS)):
        np.testing.assert_allclose(got[i], ref, rtol=1e-4, atol=1e-5)
    assert [p.data.data_ptr() for p in llm.model.layers[-1].parameters()] == in_ram   # weights are back in RAM


def test_only_the_needed_shards_are_referenced(checkpoint, tmp_path):
    import json
    d, _ = checkpoint
    out = P.partial_checkpoint(d, 2, out=tmp_path / "m")
    names = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    assert {n.split(".")[2] for n in names if ".layers." in n} == {"0", "1"}
    assert not any("lm_head" in n or n == "model.norm.weight" for n in names)
    assert json.loads((out / "config.json").read_text())["num_hidden_layers"] == 2
    with pytest.raises(ValueError):
        P.partial_checkpoint(d, 6, out=tmp_path / "n")


def test_encodings_get_one_pca_per_source_and_resume(checkpoint, tmp_path, monkeypatch):
    from wts import cache
    d, full = checkpoint
    monkeypatch.setattr(P, "REPO", tmp_path)
    monkeypatch.setattr(cache, "REPO", tmp_path)
    rng = np.random.default_rng(0)
    text = lambda: "".join(rng.choice(list("abcdefgh "), rng.integers(5, 40)))
    pool = {s: [text() for _ in range(12)] for s in "DR"}
    shared, own = [text() for _ in range(3)], {s: [text() for _ in range(4)] for s in "DR"}
    need = {s: own[s] + shared for s in "DR"}
    ec = dict(name="tiny", model=d, layer=3, quant="fp32", device="cpu", pca_dim=8)
    P.encode_with_source_pca(ec, pool, need, lambda s: f"tiny-{s}")
    z = {s: np.load(tmp_path / f"data/cache/tiny-{s}/_pca.npz") for s in "DR"}
    assert not np.allclose(z["D"]["components"], z["R"]["components"])
    for s in "DR":
        for t, raw in zip(need[s], _reference(full, d, 3, need[s])):
            want = (raw.astype(np.float64) - z[s]["mean"]) @ z[s]["components"].T
            np.testing.assert_allclose(cache.load_unit(f"tiny-{s}", t), want, atol=2e-2)
    assert not cache.cached_path("tiny-D", own["R"][0]).exists()
    cache.cached_path("tiny-R", shared[0]).unlink()                 # lost file: only this text is encoded again
    calls = []
    run = P.FirstBlocks._run
    monkeypatch.setattr(P.FirstBlocks, "_run", lambda self, texts: calls.extend(texts) or run(self, texts))
    P.encode_with_source_pca(ec, pool, need, lambda s: f"tiny-{s}")
    assert calls == [shared[0]] and cache.cached_path("tiny-R", shared[0]).exists()


def test_a_text_too_long_for_the_gpu_moves_blocks_to_ram(checkpoint, tmp_path, monkeypatch):
    """Out of memory on a single text: blocks leave the GPU two at a time until it fits; the values do not change."""
    d, full = checkpoint
    monkeypatch.setattr(P, "REPO", tmp_path)
    llm = P.FirstBlocks(d, 4, quant="fp32", device="cpu", resident_blocks=4)
    block0, forward = llm.model.layers[0], llm.model.layers[0].forward

    def fits_only_with_one_resident(*a, **k):
        if llm.resident > 1:
            raise torch.cuda.OutOfMemoryError("toy")
        return forward(*a, **k)
    monkeypatch.setattr(block0, "forward", fits_only_with_one_resident)
    got = dict(llm.states(TEXTS))
    assert llm.resident == 0                    # 4, then 2, then none
    for i, ref in enumerate(_reference(full, d, 4, TEXTS)):
        np.testing.assert_allclose(got[i], ref, rtol=1e-4, atol=1e-5)
    llm.quant, llm.resident = "4bit", 4          # quantized blocks stay on the GPU: here it is an error
    with pytest.raises(RuntimeError, match="one text"):
        dict(llm.states(["x"]))
