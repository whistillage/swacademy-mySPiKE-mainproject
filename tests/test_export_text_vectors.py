"""tools/export_text_vectors.py on a toy run trained on the CPU, and tools/project_text.py with a tiny random
RoBERTa (nothing is downloaded). Skipped without the training packages (requirements-gpu.txt) and transformers."""

import dataclasses
import json
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
for _name in ("scipy", "torch_scatter", "torch_geometric", "tensorboard", "transformers"):
    pytest.importorskip(_name)

import huggingface_hub  # noqa: E402
import make_embeddings as me  # noqa: E402
import make_profiles as mp  # noqa: E402
import train as tr  # noqa: E402
from test_make_embeddings_encode import SETTINGS, TEXTS, save_model_dir, tiny_encoder, tiny_model  # noqa: E402
from test_train import DIM, N_ITEMS, N_USERS, NO_TEXT, TOY, Ours, write_config  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import export_embeddings as ee  # noqa: E402
import export_text_vectors as et  # noqa: E402
import project_text as pt  # noqa: E402

ITEM_IDS = [f"0{i}9" for i in range(N_ITEMS)]
ENCODER = {"model": "toy/encoder", "revision": "r0", "weights_file": "pytorch_model.bin", "weights_sha256": "0" * 64,
           "pooling": "cls", "normalize": False, "max_length": 16, "dtype": "float32"}
PROMPT = "Describe the product in one paragraph."


def jsonl(path: Path, rows: list):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def trained(tmp_path: Path, config: dict = TOY):
    """A toy domain whose profile has item texts ("profile <idx>") and item stage records, and one finished run.
    The toy text vector of item i is [i, i, ...] (test_train.Ours)."""
    ours = Ours(tmp_path)
    (ours.prep / "user_list.csv").write_text("user_id,user_idx\n" + "".join(f"U{u},{u}\n" for u in range(N_USERS)))
    (ours.prep / "item_list.csv").write_text(
        "item_id,item_idx,node_idx,name\n" + "".join(f"{ITEM_IDS[i]},{i},{i},Item {i}\n" for i in reversed(range(N_ITEMS))))
    for folder, word in (("raw", "raw"), ("llm", "profile")):
        jsonl(ours.profile / folder / f"item_{folder}_profiles.jsonl",
              [{"item_idx": i, "item_id": ITEM_IDS[i], "text": f"{word} {i}"} for i in range(N_ITEMS)])
    stages = {"item_raw": {"config": {"seed": 2020, "item_review_cap": 5}, "stats": {"items_without_reviews": 1}},
              "item_llm": {"config": {"model": "toy-llm", "max_tokens": 9}, "prompt": PROMPT}}
    (ours.profile / "meta.json").write_text(json.dumps(
        {"domain": "toy", "prep_version": "v1", "prep_meta_sha256": mp.file_hash(ours.prep / "meta.json"), "stages": stages}))
    ours.write_emb_meta(config={**ENCODER, "batch_size": 64, "source": "llm"},
                        inputs={"meta.json": mp.file_hash(ours.profile / "meta.json"),
                                "llm/item_llm_profiles.jsonl": mp.file_hash(ours.profile / "llm" / "item_llm_profiles.jsonl")})
    assert tr.main(ours.args(write_config(tmp_path / "toy.json", config))) == 0
    [run] = list((ours.domain / "train").iterdir())
    return ours, run


@pytest.fixture
def fake_encoder(monkeypatch):
    """TextProjector.encode without an encoder: "profile <i>" -> item i's toy text vector."""
    monkeypatch.setattr(pt.TextProjector, "encode",
                        lambda self, texts: np.array([[float(t.split()[1])] * DIM for t in texts], dtype=np.float32))


def by_hand(state: dict, x) -> np.ndarray:
    """relu(x W1' + b1) W2' + b2, length 1, in float64 numpy."""
    w = {k: state[f"gcn.text_entity_proj.{k}"].double().numpy() for k in ("0.weight", "0.bias", "3.weight", "3.bias")}
    v = np.maximum(x @ w["0.weight"].T + w["0.bias"], 0) @ w["3.weight"].T + w["3.bias"]
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_export(tmp_path, fake_encoder):
    ours, run = trained(tmp_path)
    assert ee.main([str(run), "--device", "cpu"]) == 0                  # export/item_ids.txt is compared too
    assert et.main([str(run), "--examples", f"{ITEM_IDS[3]},{ITEM_IDS[0]}", "--device", "cpu"]) == 0
    out = run / "export_text"
    assert sorted(p.name for p in out.iterdir()) == sorted([*et.FILES, "manifest.json"])

    vectors = np.fromfile(out / "item_text_emb.f32", dtype="<f4").reshape(N_ITEMS, -1)
    state = torch.load(run / "best.pth", map_location="cpu")
    text = np.array([[float(i)] * DIM for i in range(N_ITEMS)])
    assert vectors.shape == (N_ITEMS, TOY["embedding_size"])
    assert np.allclose(vectors, by_hand(state, text), atol=1e-6)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-6)
    assert (out / "item_ids.txt").read_text(encoding="utf-8").splitlines() == ITEM_IDS     # item_idx order

    weights, settings = pt.read_weights(out / "text_proj_item.npz")
    assert settings == ENCODER
    for key, name in (("w1", "0.weight"), ("b1", "0.bias"), ("w2", "3.weight"), ("b2", "3.bias")):
        assert np.array_equal(weights[key], state[f"gcn.text_entity_proj.{name}"].numpy())
    assert (out / "project_text.py").read_bytes() == (Path(pt.__file__)).read_bytes()

    md = (out / "profile_prompt.md").read_text(encoding="utf-8")
    assert PROMPT in md and '"model": "toy-llm"' in md and "최대 5개" in md and "2020:item:<item_id>" in md
    assert md.index("Item 3") < md.index("raw 3") < md.index("profile 3") < md.index("Item 0") < md.index("raw 0")
    assert "Item 1 " not in md

    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert (m["modelVersion"], m["dataset"], m["dim"], m["normalized"], m["score"]) == \
        (run.name, "toy", TOY["embedding_size"], True, "cosine")
    assert m["items"]["rows"] == N_ITEMS and m["profilePrompt"]["examples"] == [ITEM_IDS[3], ITEM_IDS[0]]
    assert m["projection"]["shapes"] == {"w1": [DIM, DIM], "b1": [DIM], "w2": [TOY["embedding_size"], DIM],
                                         "b2": [TOY["embedding_size"]]}
    assert "마지막 층 출력" in m["method"] and "L2 정규화" in m["method"] and "정규화 안 함" in m["method"]
    assert m["check"]["fromWeights"]["maxAbsDiff"] <= et.WEIGHTS_TOLERANCE
    assert m["check"]["fromTexts"]["maxAbsDiff"] <= et.TEXTS_TOLERANCE
    assert m["sha256"] == {name: mp.file_hash(out / name) for name in et.FILES}

    assert et.main([str(run), "--examples", ITEM_IDS[0], "--device", "cpu"]) == 2          # only once


def test_text_free_run_is_refused(tmp_path, capsys):
    _, run = trained(tmp_path, {**TOY, **NO_TEXT})
    assert et.main([str(run), "--examples", ITEM_IDS[0], "--device", "cpu"]) == 2
    assert "투영망이 학습되지 않았습니다" in capsys.readouterr().out


@pytest.mark.parametrize("examples, message", [("nope", "item_list에 없는"), (f"{ITEM_IDS[0]},{ITEM_IDS[0]}", "서로 다른")])
def test_bad_examples(tmp_path, fake_encoder, capsys, examples, message):
    _, run = trained(tmp_path)
    assert et.main([str(run), "--examples", examples, "--device", "cpu"]) == 2
    assert message in capsys.readouterr().out and not (run / "export_text").exists()


def test_a_failed_check_leaves_nothing(tmp_path, fake_encoder, monkeypatch, capsys):
    _, run = trained(tmp_path)
    monkeypatch.setattr(et, "TEXTS_TOLERANCE", -1.0)                     # no difference passes
    assert et.main([str(run), "--examples", ITEM_IDS[0], "--device", "cpu"]) == 3
    assert "프로필 글로 다시 계산한 벡터가" in capsys.readouterr().out
    assert sorted(p.name for p in run.iterdir()) == ["best.pth", "meta.json", "tensorboard", "train.log"]


def test_profile_texts_not_the_embedded_ones(tmp_path, fake_encoder, capsys):
    ours, run = trained(tmp_path)
    jsonl(ours.profile / "llm" / "item_llm_profiles.jsonl",
          [{"item_idx": i, "item_id": ITEM_IDS[i], "text": f"profile {i} again"} for i in range(N_ITEMS)])
    assert et.main([str(run), "--examples", ITEM_IDS[0], "--device", "cpu"]) == 3
    assert "임베딩을 만든 파일이 아닙니다" in capsys.readouterr().out


# ---------------------------------------------------------------- project_text.py alone

def weights_file(path: Path, settings: dict, dim_in=8, dim_out=4) -> Path:
    rng = np.random.default_rng(0)
    w = {"w1": rng.normal(size=(dim_in, dim_in)), "b1": rng.normal(size=dim_in),
         "w2": rng.normal(size=(dim_out, dim_in)), "b2": rng.normal(size=dim_out)}
    np.savez(path, **{k: v.astype(np.float32) for k, v in w.items()}, encoder=np.array(json.dumps(settings)))
    return path


@pytest.mark.parametrize("pooling", me.POOLINGS)
def test_encode_matches_make_embeddings(tmp_path, pooling):
    """The shipped encoder step gives make_embeddings.py's vectors (same pooling, cutting, batches)."""
    s = dataclasses.replace(SETTINGS, pooling=pooling)
    encoder = tiny_encoder()
    settings = {k: getattr(s, k) for k in ENCODER}
    projector = pt.TextProjector(weights_file(tmp_path / "w.npz", settings), device="cpu", batch_size=s.batch_size,
                                 encoder=(encoder.tokenizer, encoder.model))
    assert np.array_equal(projector.encode(TEXTS), me.encode(encoder, TEXTS, s)[0])


def test_cli(tmp_path, monkeypatch):
    weights = save_model_dir(tmp_path / "hub", tiny_model())
    settings = {**{k: getattr(SETTINGS, k) for k in ENCODER}, "weights_file": weights.name,
                "weights_sha256": pt.sha256(weights)}
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kw: str(weights.parent))
    w = weights_file(tmp_path / "w.npz", settings)
    jsonl(tmp_path / "in.jsonl", [{"id": f"0{k}", "text": t} for k, t in enumerate(TEXTS)])
    assert pt.main([str(w), str(tmp_path / "in.jsonl"), str(tmp_path / "out"), "--device", "cpu"]) == 0

    got = np.fromfile(tmp_path / "out.f32", dtype="<f4").reshape(len(TEXTS), -1)
    encoder = tiny_encoder()
    expected = pt.TextProjector(w, device="cpu", encoder=(encoder.tokenizer, encoder.model)).vectors(TEXTS)
    assert got.shape == (len(TEXTS), 4) and np.allclose(got, expected, atol=1e-6)
    assert np.allclose(np.linalg.norm(got, axis=1), 1.0, atol=1e-6)
    assert (tmp_path / "out_ids.txt").read_text(encoding="utf-8").splitlines() == [f"0{k}" for k in range(len(TEXTS))]

    weights_file(w, {**settings, "weights_sha256": "0" * 64})                       # not the named encoder
    assert pt.main([str(w), str(tmp_path / "in.jsonl"), str(tmp_path / "out2"), "--device", "cpu"]) == 2
    (tmp_path / "bad.jsonl").write_text('{"id": "x"}\n', encoding="utf-8")
    assert pt.main([str(w), str(tmp_path / "bad.jsonl"), str(tmp_path / "out3"), "--device", "cpu"]) == 2
