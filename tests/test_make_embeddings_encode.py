"""make_embeddings.py encoder (step 4-2) and tools/check_author_embeddings.py, with a tiny random RoBERTa
and a word-level tokenizer built in the test: nothing is downloaded. Skipped without torch / transformers."""

import dataclasses
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
import huggingface_hub  # noqa: E402  (installed with transformers)
import numpy as np  # noqa: E402
from huggingface_hub.errors import LocalEntryNotFoundError  # noqa: E402

import make_embeddings as me  # noqa: E402
from test_make_embeddings import GOOD  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import check_author_embeddings as ca  # noqa: E402

SPECIAL = ["<s>", "<pad>", "</s>", "<unk>"]
WORDS = "a b c d e f g h book novel author reader".split()
TEXTS = ["a book", "the novel by an author", "c", "a b c d e f g h", "reader reader book"]
SETTINGS = me.Settings(**{**GOOD, "max_length": 16, "batch_size": 2})


def tiny_model(seed=0, pooler=True):
    torch.manual_seed(seed)
    config = transformers.RobertaConfig(vocab_size=len(SPECIAL) + len(WORDS), hidden_size=8, num_hidden_layers=1,
                                        num_attention_heads=2, intermediate_size=16, max_position_embeddings=20,
                                        pad_token_id=1, bos_token_id=0, eos_token_id=2)
    return transformers.RobertaModel(config, add_pooling_layer=pooler).eval()


def tiny_tokenizer():
    """<s> words </s>, one token per known word (others <unk>), at most 16 tokens."""
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    tk = Tokenizer(models.WordLevel({w: i for i, w in enumerate(SPECIAL + WORDS)}, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tk.post_processor = processors.TemplateProcessing(single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)])
    return transformers.PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<s>", eos_token="</s>",
                                                pad_token="<pad>", unk_token="<unk>", model_max_length=16)


def tiny_encoder(**model_args) -> me.Encoder:
    return me.Encoder(tiny_tokenizer(), tiny_model(**model_args), "cpu", 8, Path("unused"))


# ---------------------------------------------------------------- pooling and encoding

def test_pool_three_ways():
    hidden = torch.tensor([[[1., 2.], [3., 4.], [100., 100.]],      # third token is padding
                           [[5., 6.], [7., 8.], [9., 10.]]])
    out = SimpleNamespace(last_hidden_state=hidden, pooler_output=torch.tensor([[0.1, 0.2], [0.3, 0.4]]))
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    assert me.pool(out, mask, "cls").tolist() == [[1., 2.], [5., 6.]]
    assert me.pool(out, mask, "mean").tolist() == [[2., 3.], [7., 8.]]
    assert me.pool(out, mask, "pooler") is out.pooler_output


def test_encode_shape_dtype_and_token_counts():
    vectors, counts = me.encode(tiny_encoder(), TEXTS, SETTINGS)
    assert vectors.shape == (5, 8) and vectors.dtype == np.float32
    assert counts == [4, 7, 3, 10, 5]                               # words + <s> + </s>


@pytest.mark.parametrize("pooling", me.POOLINGS)
def test_encode_does_not_depend_on_batching(pooling):
    """Padding is masked out, so a text gets the same vector alone or in any batch (design 5.5)."""
    encoder, settings = tiny_encoder(), dataclasses.replace(SETTINGS, pooling=pooling)
    runs = [me.encode(encoder, TEXTS, dataclasses.replace(settings, batch_size=b))[0] for b in (1, 2, 5)]
    assert all(np.allclose(runs[0], r, atol=1e-5) for r in runs[1:])


def test_encode_cls_is_the_first_token_of_the_last_layer():
    encoder = tiny_encoder()
    vectors, _ = me.encode(encoder, TEXTS, SETTINGS)
    for text, vector in zip(TEXTS, vectors):
        with torch.no_grad():
            alone = encoder.model(**encoder.tokenizer([text], return_tensors="pt")).last_hidden_state[0, 0]
        assert np.allclose(vector, alone.numpy(), atol=1e-5)


def test_encode_normalize():
    vectors, _ = me.encode(tiny_encoder(), TEXTS, dataclasses.replace(SETTINGS, normalize=True))
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)


def test_encode_cuts_long_texts_and_counts_them():
    long_text = " ".join(["book"] * 20)
    vectors, counts = me.encode(tiny_encoder(), [long_text, " ".join(["book"] * 14)], SETTINGS)
    assert counts == [22, 16]                                       # the count is before cutting
    assert np.allclose(vectors[0], vectors[1], atol=1e-5)           # cut to <s> + 14 words + </s>


def test_encode_empty_and_progress():
    vectors, counts = me.encode(tiny_encoder(), [], SETTINGS)
    assert vectors.shape == (0, 8) and counts == []
    seen = []
    me.encode(tiny_encoder(), TEXTS, SETTINGS, progress=seen.append)
    assert seen == [2, 4, 5]


# ---------------------------------------------------------------- loading

def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_model_dir(folder: Path, model, safetensors=False) -> Path:
    """A model folder as the Hugging Face cache would hold it. Returns the weights file."""
    model.config.save_pretrained(folder)
    tiny_tokenizer().save_pretrained(folder)
    state = {k: v.contiguous() for k, v in model.state_dict().items()}
    if safetensors:
        from safetensors.torch import save_file
        save_file(state, folder / "model.safetensors")
        return folder / "model.safetensors"
    torch.save(state, folder / "pytorch_model.bin")
    return folder / "pytorch_model.bin"


@pytest.fixture
def model_dir(tmp_path, monkeypatch) -> Path:
    monkeypatch.setattr(me, "model_files", lambda settings: tmp_path)
    return tmp_path


def settings_for(weights: Path, **changes) -> me.Settings:
    return dataclasses.replace(SETTINGS, weights_file=weights.name, weights_sha256=sha256(weights), **changes)


def test_load_encoder(model_dir):
    weights = save_model_dir(model_dir, tiny_model())
    encoder = me.load_encoder(settings_for(weights), device="cpu")
    assert (encoder.dim, encoder.device, encoder.weights_path) == (8, "cpu", weights)
    assert not encoder.model.training
    assert np.allclose(me.encode(encoder, TEXTS, SETTINGS)[0], me.encode(tiny_encoder(), TEXTS, SETTINGS)[0], atol=1e-5)


def test_load_encoder_wrong_hash(model_dir):
    weights = save_model_dir(model_dir, tiny_model())
    with pytest.raises(ValueError, match="해시가 설정과 다릅니다"):
        me.load_encoder(dataclasses.replace(settings_for(weights), weights_sha256="0" * 64), device="cpu")


def test_load_encoder_max_length_over_model_limit(model_dir):
    weights = save_model_dir(model_dir, tiny_model())
    with pytest.raises(ValueError, match="입력 상한 16"):
        me.load_encoder(settings_for(weights, max_length=17), device="cpu")


def test_load_encoder_stops_on_layers_missing_from_the_weights(model_dir):
    """transformers would fill them with random values. Here the weights file has no pooler."""
    weights = save_model_dir(model_dir, tiny_model(pooler=False))
    with pytest.raises(ValueError, match="가중치 파일에 없는 층이 있습니다.*pooler.dense"):
        me.load_encoder(settings_for(weights, pooling="pooler"), device="cpu")


def test_load_encoder_missing_pooler_is_fine_when_not_used(model_dir):
    weights = save_model_dir(model_dir, tiny_model(pooler=False))
    for pooling in ("cls", "mean"):
        me.load_encoder(settings_for(weights, pooling=pooling), device="cpu")


def test_load_encoder_stops_on_missing_encoder_layers(model_dir):
    model = tiny_model()
    weights = save_model_dir(model_dir, model)
    state = torch.load(weights)
    del state["encoder.layer.0.output.dense.weight"]
    torch.save(state, weights)
    with pytest.raises(ValueError, match="encoder.layer.0.output.dense.weight"):
        me.load_encoder(settings_for(weights), device="cpu")


def test_load_encoder_loads_only_the_checked_weights_file(model_dir):
    """Another weights file in the same cache folder (here a .safetensors of a different model) is never
    loaded in place of the checked .bin."""
    weights = save_model_dir(model_dir, tiny_model(seed=0))
    save_model_dir(model_dir, tiny_model(seed=1), safetensors=True)
    encoder = me.load_encoder(settings_for(weights), device="cpu")
    expected = tiny_model(seed=0).embeddings.word_embeddings.weight
    assert torch.equal(encoder.model.embeddings.word_embeddings.weight, expected)


# ---------------------------------------------------------------- finding the model files

def fake_hub(monkeypatch, folder: Path, local_ok: bool, download=None):
    calls = []

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        if kwargs.get("local_files_only"):
            if not local_ok:
                raise LocalEntryNotFoundError("not cached")
            return str(folder)
        if download:
            raise download
        (folder / "pytorch_model.bin").write_bytes(b"weights")
        return str(folder)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    return calls


def test_model_files_from_cache(tmp_path, monkeypatch):
    (tmp_path / "pytorch_model.bin").write_bytes(b"weights")
    calls = fake_hub(monkeypatch, tmp_path, local_ok=True)
    assert me.model_files(SETTINGS) == tmp_path
    assert [c.get("local_files_only", False) for c in calls] == [True]
    assert calls[0]["revision"] == GOOD["revision"]
    assert calls[0]["allow_patterns"] == ["*.json", "*.txt", "*.model", "pytorch_model.bin"]


def test_model_files_downloads_when_not_cached(tmp_path, monkeypatch):
    calls = fake_hub(monkeypatch, tmp_path, local_ok=False)
    assert me.model_files(SETTINGS) == tmp_path
    assert [c.get("local_files_only", False) for c in calls] == [True, False]


def test_model_files_cached_without_weights_downloads(tmp_path, monkeypatch):
    calls = fake_hub(monkeypatch, tmp_path, local_ok=True)          # cache has the folder but not the weights
    assert me.model_files(SETTINGS) == tmp_path and len(calls) == 2


def test_model_files_download_fails(tmp_path, monkeypatch):
    fake_hub(monkeypatch, tmp_path, local_ok=False, download=OSError("no network"))
    with pytest.raises(ValueError, match="모델을 받을 수 없습니다.*no network"):
        me.model_files(SETTINGS)


# ---------------------------------------------------------------- tools/check_author_embeddings.py

def test_compare():
    a = np.array([[1., 0.], [0., 2.]], dtype=np.float32)
    r = ca.compare(a, a * 2)                                        # same directions, twice as long
    assert r["cos_median"] == pytest.approx(1.0) and r["cos_min"] == pytest.approx(1.0)
    assert (r["norm_ours"], r["norm_theirs"]) == (pytest.approx(1.5), pytest.approx(3.0))
    assert ca.compare(a, -a)["cos_median"] == pytest.approx(-1.0)


def test_author_sample(tmp_path):
    texts = {str(i): f"text {i}" for i in range(10, 20)}
    (tmp_path / "entity_llm_profiles.json").write_text(json.dumps(texts), encoding="utf-8")
    ids = np.array([str(i) for i in range(19, 9, -1)])               # npz rows in another order
    vectors = np.array([[float(i), 0.] for i in range(19, 9, -1)], dtype=np.float32)
    np.savez(tmp_path / "entity_embeddings.npz", ids=ids, embeddings=vectors)
    got_ids, got_texts, got_vectors = ca.author_sample(tmp_path, "entity", 4, seed=1)
    assert got_ids == sorted(got_ids, key=int) and len(got_ids) == 4
    assert got_texts == [f"text {i}" for i in got_ids]
    assert got_vectors[:, 0].tolist() == [float(i) for i in got_ids]
    assert ca.author_sample(tmp_path, "entity", 4, seed=1)[0] == got_ids
