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
from test_train import AUX_IDS, DIM, N_ENTITIES, N_ITEMS, N_USERS, NO_TEXT, TOY, Ours, write_config  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import export_embeddings as ee  # noqa: E402
import export_text_vectors as et  # noqa: E402
import project_text as pt  # noqa: E402

ITEM_IDS = [f"0{i}9" for i in range(N_ITEMS)]
USER_IDS = [f"U{u}" for u in range(N_USERS)]
ENCODER = {"model": "toy/encoder", "revision": "r0", "weights_file": "pytorch_model.bin", "weights_sha256": "0" * 64,
           "pooling": "cls", "normalize": False, "max_length": 16, "dtype": "float32"}
PROMPT = "Describe the product in one paragraph."
USER_PROMPT = "Describe the shopper's taste in one paragraph."
AUX_PROMPT = "Describe what the entity means for the products."


def jsonl(path: Path, rows: list):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def trained(tmp_path: Path, config: dict = TOY):
    """A toy domain whose profile has item, user and aux texts ("profile <n>", raw: "raw <idx>" / "user raw <idx>" /
    "aux raw <idx>") and their stage records, and one finished run. The toy text vector of item i (user u) is
    [i, i, ...], of aux a [8 + a, ...] (its node number, test_train.Ours): aux a's profile is "profile <8 + a>"."""
    ours = Ours(tmp_path)
    (ours.prep / "user_list.csv").write_text(
        "user_id,user_idx\n" + "".join(f"{USER_IDS[u]},{u}\n" for u in reversed(range(N_USERS))))
    (ours.prep / "item_list.csv").write_text(
        "item_id,item_idx,node_idx,name\n" + "".join(f"{ITEM_IDS[i]},{i},{i},Item {i}\n" for i in reversed(range(N_ITEMS))))
    for folder, word in (("raw", "raw"), ("llm", "profile")):
        jsonl(ours.profile / folder / f"item_{folder}_profiles.jsonl",
              [{"item_idx": i, "item_id": ITEM_IDS[i], "text": f"{word} {i}"} for i in range(N_ITEMS)])
        jsonl(ours.profile / folder / f"user_{folder}_profiles.jsonl",
              [{"user_idx": u, "user_id": USER_IDS[u], "text": f"{'user raw' if folder == 'raw' else word} {u}"}
               for u in range(N_USERS)])
        jsonl(ours.profile / folder / f"aux_{folder}_profiles.jsonl",
              [{"aux_idx": a, "aux_id": AUX_IDS[a], "text": f"aux raw {a}" if folder == "raw" else f"profile {N_ITEMS + a}"}
               for a in range(N_ENTITIES)])
    stages = {"item_raw": {"config": {"seed": 2020, "item_review_cap": 5}, "stats": {"items_without_reviews": 1}},
              "item_llm": {"config": {"model": "toy-llm", "max_tokens": 9}, "prompt": PROMPT},
              "aux_raw": {"config": {"seed": 2020, "aux_item_cap": 4}, "domain_file": {"aux_items_word": "products"},
                          "stats": {"aux_sampled": 1}},
              "aux_llm": {"config": {"model": "toy-llm", "max_tokens": 5}, "prompt": AUX_PROMPT},
              "user_raw": {"config": {"seed": 2020, "user_item_cap": 5, "user_review_mode": "all"},
                           "stats": {"users_sampled": 2}},
              "user_llm": {"config": {"model": "toy-llm", "max_tokens": 7}, "prompt": USER_PROMPT}}
    (ours.profile / "meta.json").write_text(json.dumps(
        {"domain": "toy", "prep_version": "v1", "prep_meta_sha256": mp.file_hash(ours.prep / "meta.json"), "stages": stages}))
    ours.write_emb_meta(config={**ENCODER, "batch_size": 64, "source": "llm"},
                        inputs={"meta.json": mp.file_hash(ours.profile / "meta.json"),
                                **{f"llm/{s}_llm_profiles.jsonl": mp.file_hash(ours.profile / "llm" / f"{s}_llm_profiles.jsonl")
                                   for s in ("item", "aux", "user")}})
    assert tr.main(ours.args(write_config(tmp_path / "toy.json", config))) == 0
    [run] = list((ours.domain / "train").iterdir())
    return ours, run


@pytest.fixture
def fake_encoder(monkeypatch):
    """TextProjector.encode without an encoder: "profile <i>" -> item (user) i's toy text vector."""
    monkeypatch.setattr(pt.TextProjector, "encode",
                        lambda self, texts: np.array([[float(t.split()[1])] * DIM for t in texts], dtype=np.float32))


def by_hand(state: dict, x, proj: str = "text_entity_proj") -> np.ndarray:
    """relu(x W1' + b1) W2' + b2, length 1, in float64 numpy."""
    w = {k: state[f"gcn.{proj}.{k}"].double().numpy() for k in ("0.weight", "0.bias", "3.weight", "3.bias")}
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
    encoder = np.fromfile(out / "item_text_encoder.f32", dtype="<f4").reshape(N_ITEMS, -1)
    assert np.array_equal(encoder, text.astype(np.float32))            # the run's text vectors, item_idx order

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
    assert m["check"]["encoderFromFile"] == {"maxAbsDiff": 0.0}
    assert m["encoderVectors"] == {"vectors": "item_text_encoder.f32", "rows": N_ITEMS, "dim": DIM, "normalized": False,
                                   "score": "cosine", "note": et.ENCODER_NOTE}
    assert m["sha256"] == {name: mp.file_hash(out / name) for name in et.FILES}
    assert "item_text_encoder.f32" in m["sha256"]

    assert et.main([str(run), "--examples", ITEM_IDS[0], "--device", "cpu"]) == 2          # only once


def test_export_user(tmp_path, fake_encoder):
    """--entity user: the user text projection, beside the item export; the manifest points to the item side."""
    ours, run = trained(tmp_path)
    assert ee.main([str(run), "--device", "cpu"]) == 0                  # export/user_ids.txt is compared too
    assert et.main([str(run), "--examples", ITEM_IDS[0], "--device", "cpu"]) == 0
    assert et.main([str(run), "--entity", "user", "--examples", f"{USER_IDS[3]},{USER_IDS[0]}", "--device", "cpu"]) == 0
    out = run / "export_text_user"
    assert sorted(p.name for p in out.iterdir()) == sorted([*et.USER.files, "manifest.json"])
    assert et.USER.files == ("user_text_emb.f32", "user_ids.txt", "text_proj_user.npz", "project_text.py",
                             "profile_prompt.md", "user_text_encoder.f32")

    vectors = np.fromfile(out / "user_text_emb.f32", dtype="<f4").reshape(N_USERS, -1)
    state = torch.load(run / "best.pth", map_location="cpu")
    text = np.array([[float(u)] * DIM for u in range(N_USERS)])
    encoder = np.fromfile(out / "user_text_encoder.f32", dtype="<f4").reshape(N_USERS, -1)
    assert np.array_equal(encoder, text.astype(np.float32))
    assert np.allclose(vectors, by_hand(state, text, "text_user_proj"), atol=1e-6)
    assert not np.allclose(vectors, by_hand(state, text), atol=1e-3)                     # not the item projection
    assert (out / "user_ids.txt").read_bytes() == (run / "export" / "user_ids.txt").read_bytes()
    assert (out / "user_ids.txt").read_text(encoding="utf-8").splitlines() == USER_IDS     # user_idx order
    weights, settings = pt.read_weights(out / "text_proj_user.npz")
    assert settings == ENCODER
    for key, name in (("w1", "0.weight"), ("b1", "0.bias"), ("w2", "3.weight"), ("b2", "3.bias")):
        assert np.array_equal(weights[key], state[f"gcn.text_user_proj.{name}"].numpy())
    projector = pt.TextProjector(out / "text_proj_user.npz", device="cpu")
    assert np.allclose(projector.vectors([f"profile {u}" for u in range(N_USERS)]), vectors, atol=1e-6)

    md = (out / "profile_prompt.md").read_text(encoding="utf-8")
    assert md.startswith("# 사용자 프로필 프롬프트") and USER_PROMPT in md and PROMPT not in md
    assert '"max_tokens": 7' in md and "2020:user:<user_id>" in md and mp.USER_HEAD in md and "User comments" in md
    assert "고른 사용자: 2명" in md
    assert md.index("(user_id U3)") < md.index("user raw 3") < md.index("profile 3") < md.index("(user_id U0)")
    assert "user raw 1" not in md and "Some users say" not in md

    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert (m["modelVersion"], m["normalized"], m["score"], m["users"]["rows"]) == (run.name, True, "cosine", N_USERS)
    assert "items" not in m and m["profilePrompt"]["examples"] == [USER_IDS[3], USER_IDS[0]]
    assert "사용자 텍스트 투영망" in m["method"] and "export_text/text_proj_item.npz" in m["scoreNote"]
    assert m["source"]["profileTexts"] == "llm/user_llm_profiles.jsonl" and m["projection"]["weights"] == "text_proj_user.npz"
    assert m["sha256"] == {name: mp.file_hash(out / name) for name in et.USER.files}
    item_manifest = json.loads((run / "export_text" / "manifest.json").read_text(encoding="utf-8"))
    assert "export_text_user/text_proj_user.npz" in item_manifest["scoreNote"]

    assert et.main([str(run), "--entity", "user", "--examples", USER_IDS[0], "--device", "cpu"]) == 2   # only once


def test_export_aux(tmp_path, fake_encoder):
    """--entity aux: the items' projection (one for every KG entity) on the aux rows of the entity text vectors."""
    ours, run = trained(tmp_path)
    assert ee.main([str(run), "--device", "cpu"]) == 0                  # export/aux_ids.txt is compared too
    assert et.main([str(run), "--examples", ITEM_IDS[0], "--device", "cpu"]) == 0
    assert et.main([str(run), "--entity", "aux", "--examples", f"{AUX_IDS[3]},{AUX_IDS[0]}", "--device", "cpu"]) == 0
    out = run / "export_text_aux"
    assert sorted(p.name for p in out.iterdir()) == sorted([*et.AUX.files, "manifest.json"])
    assert et.AUX.files == ("aux_text_emb.f32", "aux_ids.txt", "text_proj_aux.npz", "project_text.py",
                            "profile_prompt.md", "aux_text_encoder.f32")

    vectors = np.fromfile(out / "aux_text_emb.f32", dtype="<f4").reshape(N_ENTITIES, -1)
    state = torch.load(run / "best.pth", map_location="cpu")
    text = np.array([[float(N_ITEMS + a)] * DIM for a in range(N_ENTITIES)])
    assert np.allclose(vectors, by_hand(state, text), atol=1e-6)        # the item (entity) projection
    encoder = np.fromfile(out / "aux_text_encoder.f32", dtype="<f4").reshape(N_ENTITIES, -1)
    assert np.array_equal(encoder, text.astype(np.float32))            # the aux rows of the entity text vectors
    assert (out / "aux_ids.txt").read_bytes() == (run / "export" / "aux_ids.txt").read_bytes()
    assert (out / "aux_ids.txt").read_text(encoding="utf-8").splitlines() == AUX_IDS       # aux_idx order
    weights, settings = pt.read_weights(out / "text_proj_aux.npz")
    item_weights, _ = pt.read_weights(run / "export_text" / "text_proj_item.npz")
    assert settings == ENCODER and all(np.array_equal(weights[k], item_weights[k]) for k in ("w1", "b1", "w2", "b2"))
    projector = pt.TextProjector(out / "text_proj_aux.npz", device="cpu")
    assert np.allclose(projector.vectors([f"profile {N_ITEMS + a}" for a in range(N_ENTITIES)]), vectors, atol=1e-6)

    md = (out / "profile_prompt.md").read_text(encoding="utf-8")
    assert md.startswith("# aux 프로필 프롬프트") and AUX_PROMPT in md and PROMPT not in md and USER_PROMPT not in md
    assert '"max_tokens": 5' in md and "2020:aux:<aux_id>" in md and "sample(정렬한 목록, 4)" in md
    assert "is associated with the following products:" in md and "고른 aux: 1개" in md
    first, second = f"Aux 3, toy (brand, aux_id {AUX_IDS[3]})", f"Aux 0, toy (style, aux_id {AUX_IDS[0]})"
    assert md.index(first) < md.index("aux raw 3") < md.index(f"profile {N_ITEMS + 3}") < md.index(second)
    assert "aux raw 1" not in md

    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert (m["modelVersion"], m["normalized"], m["score"], m["auxs"]["rows"]) == (run.name, True, "cosine", N_ENTITIES)
    assert "items" not in m and m["profilePrompt"]["examples"] == [AUX_IDS[3], AUX_IDS[0]]
    assert "KG 노드(상품·aux 공용) 텍스트 투영망" in m["method"] and "export/aux_emb.f32와 다른 벡터" in m["vector"]
    assert "export_text/text_proj_item.npz" in m["scoreNote"] and "export_text_user/text_proj_user.npz" in m["scoreNote"]
    assert "text_proj_item.npz와 text_proj_aux.npz는 같은 가중치" in m["scoreNote"]
    assert m["source"]["profileTexts"] == "llm/aux_llm_profiles.jsonl" and m["projection"]["weights"] == "text_proj_aux.npz"
    assert m["check"]["fromTexts"]["maxAbsDiff"] <= et.TEXTS_TOLERANCE
    assert m["sha256"] == {name: mp.file_hash(out / name) for name in et.AUX.files}
    item_manifest = json.loads((run / "export_text" / "manifest.json").read_text(encoding="utf-8"))
    assert "export_text_aux/text_proj_aux.npz" in item_manifest["scoreNote"]

    assert et.main([str(run), "--entity", "aux", "--examples", AUX_IDS[0], "--device", "cpu"]) == 2     # only once


def test_aux_of_a_run_without_kg_is_refused(tmp_path, fake_encoder, capsys):
    _, run = trained(tmp_path, {**TOY, "kg": False})
    assert et.main([str(run), "--entity", "aux", "--examples", AUX_IDS[0], "--device", "cpu"]) == 2
    assert "KG를 쓰지 않은 학습이라 (설정 kg false) aux 노드가 없습니다" in capsys.readouterr().out
    assert not (run / "export_text_aux").exists()


def test_text_free_run_is_refused(tmp_path, capsys):
    _, run = trained(tmp_path, {**TOY, **NO_TEXT})
    assert et.main([str(run), "--examples", ITEM_IDS[0], "--device", "cpu"]) == 2
    assert "투영망이 학습되지 않았습니다" in capsys.readouterr().out


@pytest.mark.parametrize("entity, examples, message", [
    ("item", "nope", "item_list에 없는"), ("item", f"{ITEM_IDS[0]},{ITEM_IDS[0]}", "서로 다른"),
    ("user", ITEM_IDS[0], "user_list에 없는"),                                # an item id for the user side
    ("aux", ITEM_IDS[0], "aux_list에 없는"),                                  # and for the aux side
])
def test_bad_examples(tmp_path, fake_encoder, capsys, entity, examples, message):
    _, run = trained(tmp_path)
    assert et.main([str(run), "--entity", entity, "--examples", examples, "--device", "cpu"]) == 2
    assert message in capsys.readouterr().out
    assert not any((run / s.folder).exists() for s in et.SIDES.values())


def test_a_failed_check_leaves_nothing(tmp_path, fake_encoder, monkeypatch, capsys):
    _, run = trained(tmp_path)
    monkeypatch.setattr(et, "TEXTS_TOLERANCE", -1.0)                     # no difference passes
    assert et.main([str(run), "--examples", ITEM_IDS[0], "--device", "cpu"]) == 3
    assert "프로필 글로 다시 계산한 벡터가" in capsys.readouterr().out
    assert sorted(p.name for p in run.iterdir()) == ["best.pth", "meta.json", "tensorboard", "train.log"]


def test_encoder_vectors_that_do_not_read_back_leave_nothing(tmp_path, fake_encoder, monkeypatch, capsys):
    _, run = trained(tmp_path)
    write = et.write_files

    def write_then_change(folder, *args):
        write(folder, *args)
        encoder = np.fromfile(folder / "item_text_encoder.f32", dtype="<f4")
        encoder[-1] += 1.0
        encoder.tofile(folder / "item_text_encoder.f32")

    monkeypatch.setattr(et, "write_files", write_then_change)
    assert et.main([str(run), "--examples", ITEM_IDS[0], "--device", "cpu"]) == 3
    assert "item_text_encoder.f32를 다시 읽은 벡터가 학습의 텍스트 벡터와 다릅니다" in capsys.readouterr().out
    assert not (run / "export_text").exists()


def test_profile_texts_not_the_embedded_ones(tmp_path, fake_encoder, capsys):
    ours, run = trained(tmp_path)
    jsonl(ours.profile / "llm" / "item_llm_profiles.jsonl",
          [{"item_idx": i, "item_id": ITEM_IDS[i], "text": f"profile {i} again"} for i in range(N_ITEMS)])
    jsonl(ours.profile / "llm" / "user_llm_profiles.jsonl",
          [{"user_idx": u, "user_id": USER_IDS[u], "text": f"profile {u} again"} for u in range(N_USERS)])
    assert et.main([str(run), "--examples", ITEM_IDS[0], "--device", "cpu"]) == 3
    assert "임베딩을 만든 파일이 아닙니다" in capsys.readouterr().out
    assert et.main([str(run), "--entity", "user", "--examples", USER_IDS[0], "--device", "cpu"]) == 3
    assert "user_llm_profiles.jsonl이 없거나 임베딩을 만든 파일이 아닙니다" in capsys.readouterr().out
    jsonl(ours.profile / "llm" / "aux_llm_profiles.jsonl",
          [{"aux_idx": a, "aux_id": AUX_IDS[a], "text": f"profile {N_ITEMS + a} again"} for a in range(N_ENTITIES)])
    assert et.main([str(run), "--entity", "aux", "--examples", AUX_IDS[0], "--device", "cpu"]) == 3
    assert "aux_llm_profiles.jsonl이 없거나 임베딩을 만든 파일이 아닙니다" in capsys.readouterr().out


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

    assert pt.main([str(w), str(tmp_path / "in.jsonl"), str(tmp_path / "enc"), "--device", "cpu", "--encoder-only"]) == 0
    got = np.fromfile(tmp_path / "enc.f32", dtype="<f4").reshape(len(TEXTS), -1)    # step 1 only: the encoder's size
    expected = pt.TextProjector(w, device="cpu", encoder=(encoder.tokenizer, encoder.model)).encode(TEXTS)
    assert got.shape == (len(TEXTS), 8) and np.allclose(got, expected, atol=1e-6)
    assert (tmp_path / "enc_ids.txt").read_text(encoding="utf-8").splitlines() == [f"0{k}" for k in range(len(TEXTS))]

    weights_file(w, {**settings, "weights_sha256": "0" * 64})                       # not the named encoder
    assert pt.main([str(w), str(tmp_path / "in.jsonl"), str(tmp_path / "out2"), "--device", "cpu"]) == 2
    (tmp_path / "bad.jsonl").write_text('{"id": "x"}\n', encoding="utf-8")
    assert pt.main([str(w), str(tmp_path / "bad.jsonl"), str(tmp_path / "out3"), "--device", "cpu"]) == 2
