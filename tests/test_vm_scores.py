"""tools/vm_scores.py (vehicle_market rolling design 5.6) on the toy domain of the training tests, trained on the CPU
with a candidates file whose targets are scored by a model user, or by none (the cold-start route). Skipped
without the training packages (requirements-gpu.txt)."""

import csv
import json
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
for _name in ("scipy", "torch_scatter", "torch_geometric", "tensorboard"):
    pytest.importorskip(_name)

import make_profiles as mp  # noqa: E402
import train as tr  # noqa: E402
from test_train import DIM, N_ITEMS, NO_TEXT, TOY, Ours, write_candidates, write_config  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import export_embeddings as ee  # noqa: E402
import export_text_vectors as etv  # noqa: E402
import vm_scores as vs  # noqa: E402

USERS = ["MKT_AA", "MKT_BB", "MKT_CC", "MKT_DD_2025Q1", "MKT_DD_2025Q2", "MKT_EE"]
ENC_CONFIG = {"model": "toy-encoder", "max_length": 512}
CANDIDATES = [("MKT_AA", "MKT_AA_2025Q4", "I0", 1), ("MKT_AA", "MKT_AA_2025Q4", "I1", 0),
              ("MKT_AA", "MKT_AA_2025Q4", "X9", 0),                      # X9: not in the prep
              ("MKT_BB", "MKT_BB_2025Q4", "I2", 1), ("MKT_BB", "MKT_BB_2025Q4", "I3", 0),
              ("", "MKT_XX_2025Q4", "I4", 1), ("", "MKT_XX_2025Q4", "I5", 0), ("", "MKT_XX_2025Q4", "X9", 0),
              ("", "MKT_YY_2025Q4", "I6", 1), ("", "MKT_YY_2025Q4", "I7", 0)]
COLD_CONTEXT = {"MKT_XX_2025Q4": "Market profile: XX.", "MKT_YY_2025Q4": "Market profile: YY."}
USER_CONTEXT = {"MKT_AA": "a", "MKT_BB": "b", "MKT_CC": "c", "MKT_DD_2025Q1": "d1", "MKT_DD_2025Q2": "d2", "MKT_EE": ""}
# market context vectors: XX is nearest AA, then CC (DD's 2025Q1 user is nearer still, but DD stands as its
# latest user, 2025Q2); YY is nearest BB, then CC
CONTEXT_VECTORS = {"MKT_XX_2025Q4": [1, 0, 0], "MKT_YY_2025Q4": [0, 1, 0],
                   "MKT_AA": [1, 0.1, 0], "MKT_BB": [0.2, 1, 0], "MKT_CC": [1, 0.5, 0],
                   "MKT_DD_2025Q1": [1, 0, 0], "MKT_DD_2025Q2": [0, 0, 1]}
EXPECTED_NEIGHBORS = {"MKT_XX_2025Q4": ["MKT_AA", "MKT_CC"], "MKT_YY_2025Q4": ["MKT_BB", "MKT_CC"]}


def write_rows(path: Path, header: tuple, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def read_rows(path: Path) -> list:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save_npz(path: Path, ids: list, vectors):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, ids=np.array(ids, dtype=str), embeddings=np.array(vectors, dtype=np.float32))


class Cold:
    """The toy domain as tools/vm_rolling_data.py and vm_cold_profiles.py leave a folder: market user ids, an
    eval file with two targets of model users and two without, the contexts, the cold-start vectors and their
    record."""

    def __init__(self, root: Path):
        self.ours = o = Ours(root)
        self.domain = o.domain
        write_rows(o.prep / "user_list.csv", ("user_id", "user_idx"), [(u, k) for k, u in enumerate(USERS)])
        write_rows(o.prep / "item_list.csv", ("item_id", "item_idx", "node_idx", "name"),
                   [(f"I{i}", i, i, f"Item {i}") for i in range(N_ITEMS)])
        o.write_emb_meta(config=ENC_CONFIG)
        (self.domain / "eval").mkdir()
        self.eval = write_candidates(self.domain / "eval" / "c2025Q4.csv", CANDIDATES)
        write_rows(self.domain / "cold_context.csv", ("target_id", "text"), COLD_CONTEXT.items())
        write_rows(self.domain / "user_context.csv", ("user_id", "text"), USER_CONTEXT.items())
        self.folder = o.profile / "cold" / "emb" / "enc"
        rng = np.random.default_rng(0)
        self.profile_vectors = rng.normal(size=(2, DIM)).astype(np.float32)
        save_npz(self.folder / "cold_embeddings.npz", list(COLD_CONTEXT), self.profile_vectors)
        save_npz(self.folder / "cold_context_embeddings.npz", list(COLD_CONTEXT),
                 [CONTEXT_VECTORS[t] for t in COLD_CONTEXT])
        users = [u for u in USERS if USER_CONTEXT[u]]
        save_npz(self.folder / "user_context_embeddings.npz", users, [CONTEXT_VECTORS[u] for u in users])
        self.write_record()

    def write_record(self, **changes):
        hashes = {p.name: mp.file_hash(p) for p in self.folder.iterdir()}
        context_inputs = {"cold_context.csv": mp.file_hash(self.domain / "cold_context.csv"),
                          "user_context.csv": mp.file_hash(self.domain / "user_context.csv")}
        record = {"llm": {"inputs": {"cold_context.csv": context_inputs["cold_context.csv"]}, "count": 2,
                          "config": {"model": "toy-llm"}},
                  "emb": {"enc": {"status": "done", "config": ENC_CONFIG, "output": hashes["cold_embeddings.npz"]}},
                  "context_emb": {"enc": {"status": "done", "config": ENC_CONFIG, "inputs": context_inputs,
                                          "outputs": {n: hashes[n] for n in ("cold_context_embeddings.npz",
                                                                             "user_context_embeddings.npz")}}},
                  **changes}
        (self.ours.profile / "cold" / "meta.json").write_text(json.dumps(record), encoding="utf-8")

    def train(self, cfg: dict = None, candidates: bool = True) -> Path:
        config = write_config(self.domain.parent / "toy.json", cfg or {**TOY, "valid": "none", "epochs": 1})
        before = set((self.domain / "train").iterdir()) if (self.domain / "train").exists() else set()
        args = self.ours.args(config, *(["--candidates", str(self.eval)] if candidates else []))
        assert tr.main(args) == 0
        [run] = set((self.domain / "train").iterdir()) - before
        return run


@pytest.fixture
def toy(tmp_path) -> Cold:
    return Cold(tmp_path)


def cold(run: Path, *extra) -> int:
    return vs.main(["cold", str(run), "--device", "cpu", "--neighbors", "2", *extra])


def test_market_pool():
    assert vs.market_pool(["MKT_AA", "MKT_DD_2025Q2", "MKT_DD_2025Q1", "MKT_DD_2024Q4", "U7"]) == {
        "AA": "MKT_AA", "DD": "MKT_DD_2025Q2", "U7": "U7"}


def test_cold_scores(toy):
    """Text route: tools/export_text_vectors.py's computation (the item vectors it exports, the user weights it
    exports, project_text.py's formula). Similar markets: the 2 nearest by context, averaged."""
    run = toy.train()
    assert cold(run) == 0
    rows = read_rows(run / vs.COLD_SCORES)
    assert [(r["target_id"], r["method"], r["item_id"]) for r in rows] == [
        (t, m, i) for t, items in (("MKT_XX_2025Q4", ["I4", "I5", "X9"]), ("MKT_YY_2025Q4", ["I6", "I7"]))
        for m in ("text", "similar") for i in items]
    score = {(r["target_id"], r["method"], r["item_id"]): r["score"] for r in rows}
    assert score[("MKT_XX_2025Q4", "text", "X9")] == score[("MKT_XX_2025Q4", "similar", "X9")] == ""

    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    data = tr.load_data(toy.ours.inputs(), "cpu", meta["config"])
    items, _ = etv.projected_vectors(run, meta, data, "cpu", etv.ITEM)
    _, w = etv.projected_vectors(run, meta, data, "cpu", etv.USER)
    v = np.maximum(toy.profile_vectors @ w["w1"].T + w["b1"], 0) @ w["w2"].T + w["b2"]
    text = (v / np.linalg.norm(v, axis=1, keepdims=True)) @ items.T
    users, model_items, _ = ee.final_vectors(run, meta, data, "cpu")
    for k, (t, its) in enumerate((("MKT_XX_2025Q4", [4, 5]), ("MKT_YY_2025Q4", [6, 7]))):
        nearest = [USERS.index(u) for u in EXPECTED_NEIGHBORS[t]]
        similar = model_items.astype(np.float64) @ users[nearest].astype(np.float64).mean(axis=0)
        for i in its:
            assert float(score[(t, "text", f"I{i}")]) == pytest.approx(float(text[k, i]), abs=1e-5)
            assert float(score[(t, "similar", f"I{i}")]) == pytest.approx(float(similar[i]), abs=1e-5)

    record = json.loads((run / vs.COLD_RECORD).read_text(encoding="utf-8"))
    assert {t: [n["user_id"] for n in ns] for t, ns in record["neighbors"].items()} == EXPECTED_NEIGHBORS
    assert (record["methods"]["text"]["status"], record["methods"]["similar"]["status"]) == ("done", "done")
    assert record["methods"]["similar"]["pool_users"] == 4                # AA, BB, CC, DD's 2025Q2 user (EE: no context)
    assert (record["targets"], record["candidates_scored"], record["unknown_items"]) == (2, 5, 1)
    assert record["candidates"] == {"file": "c2025Q4.csv", "sha256": mp.file_hash(toy.eval)}
    assert record["output"] == {vs.COLD_SCORES: mp.file_hash(run / vs.COLD_SCORES)}

    assert cold(run) == 2                                                 # once


def test_a_text_free_run_has_no_text_route(toy, tmp_path):
    run = toy.train({**TOY, **NO_TEXT, "valid": "none", "epochs": 1})
    assert cold(run) == 0
    assert {r["method"] for r in read_rows(run / vs.COLD_SCORES)} == {"similar"}
    record = json.loads((run / vs.COLD_RECORD).read_text(encoding="utf-8"))
    assert record["methods"]["text"]["status"] == "skipped"
    assert vs.main(["collect", str(run), "--cold", "text", "--out", str(tmp_path / "a.csv")]) == 3
    assert vs.main(["collect", str(run), "--cold", "similar", "--out", str(tmp_path / "b.csv")]) == 0


@pytest.mark.parametrize("change, message", [
    (lambda c: write_rows(c.domain / "cold_context.csv", ("target_id", "text"), [("MKT_XX_2025Q4", "new")]),
     "프로필을 만든 cold_context.csv이 지금 폴더의 것과 다릅니다"),
    (lambda c: write_rows(c.domain / "user_context.csv", ("user_id", "text"), [("MKT_AA", "new")]),
     "시장 문맥 벡터를 만든 cold_context.csv, user_context.csv이 지금 폴더의 것과 다릅니다"),
    (lambda c: (c.folder / "user_context_embeddings.npz").unlink(), "user_context_embeddings.npz이 없거나"),
    (lambda c: c.write_record(emb={"enc": {"status": "done", "config": {"model": "other"}}}), "다른 인코더 설정"),
    (lambda c: (c.ours.profile / "cold" / "meta.json").unlink(), "콜드 스타트 프로필이 없습니다"),
])
def test_cold_inputs_must_be_this_folders(toy, capsys, change, message):
    run = toy.train()
    change(toy)
    assert cold(run) == 3
    assert message in capsys.readouterr().out
    assert not (run / vs.COLD_SCORES).exists()


def test_another_batch_size_is_the_same_encoder(toy):
    run = toy.train()
    hash_ = mp.file_hash(toy.folder / "cold_embeddings.npz")
    toy.write_record(emb={"enc": {"status": "done", "config": {**ENC_CONFIG, "batch_size": 7}, "output": hash_}})
    assert cold(run) == 0


def test_a_cold_target_without_vectors(toy, capsys):
    run = toy.train()
    save_npz(toy.folder / "cold_embeddings.npz", ["MKT_XX_2025Q4"], toy.profile_vectors[:1])
    toy.write_record()
    assert cold(run) == 3
    assert "콜드 스타트 프로필 벡터가 없는 대상이 있습니다: MKT_YY_2025Q4" in capsys.readouterr().out


def test_a_cold_target_with_an_empty_context_has_no_similar_score(toy, capsys):
    """vm_cold_profiles.py --empty-context (nomkt): the profile vector is there, the context vector is not."""
    run = toy.train()
    save_npz(toy.folder / "cold_context_embeddings.npz", ["MKT_XX_2025Q4"], [CONTEXT_VECTORS["MKT_XX_2025Q4"]])
    toy.write_record()
    assert cold(run) == 3                                   # YY's context is not empty: its vector must be there
    assert "시장 문맥 벡터가 없는 대상이 있습니다: MKT_YY_2025Q4" in capsys.readouterr().out

    write_rows(toy.domain / "cold_context.csv", ("target_id", "text"),
               [("MKT_XX_2025Q4", COLD_CONTEXT["MKT_XX_2025Q4"]), ("MKT_YY_2025Q4", "")])
    toy.write_record()
    assert cold(run) == 0
    score = {(r["target_id"], r["method"], r["item_id"]): r["score"] for r in read_rows(run / vs.COLD_SCORES)}
    assert score[("MKT_YY_2025Q4", "similar", "I6")] == score[("MKT_YY_2025Q4", "similar", "I7")] == ""
    assert score[("MKT_YY_2025Q4", "text", "I6")] and score[("MKT_XX_2025Q4", "similar", "I4")]
    record = json.loads((run / vs.COLD_RECORD).read_text(encoding="utf-8"))
    assert record["methods"]["similar"]["no_context"] == ["MKT_YY_2025Q4"]
    assert list(record["neighbors"]) == ["MKT_XX_2025Q4"]


def test_collect(toy, tmp_path):
    run = toy.train()
    assert cold(run) == 0
    model = read_rows(run / tr.SCORES_FILE)
    cold_rows = read_rows(run / vs.COLD_SCORES)
    out = tmp_path / "recommendations_eval.csv"
    assert vs.main(["collect", str(run), "--cold", "text", "--out", str(out)]) == 0
    assert read_rows(out) == [{"user_id": r["target_id"], "item_id": r["item_id"], "score": r["score"]}
                              for r in model + [r for r in cold_rows if r["method"] == "text"] if r["score"]]
    assert out.read_text(encoding="utf-8").splitlines()[0] == "user_id,item_id,score"
    record = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert record["runs"] == [{"run": str(run), "candidates": "c2025Q4.csv", "targets_model": 2, "targets_cold": 2,
                               "rows_model": 4, "rows_cold": 4}]
    assert (record["cold"], record["targets"], record["rows"]) == ("text", 4, 8)
    assert record["output"] == {out.name: mp.file_hash(out)}

    none = tmp_path / "none.csv"
    assert vs.main(["collect", str(run), "--cold", "none", "--out", str(none)]) == 0
    assert {r["user_id"] for r in read_rows(none)} == {"MKT_AA_2025Q4", "MKT_BB_2025Q4"}
    assert vs.main(["collect", str(run), "--cold", "none", "--out", str(none)]) == 2       # once


def test_collect_checks(toy, tmp_path, capsys):
    run = toy.train()
    out = str(tmp_path / "r.csv")
    assert vs.main(["collect", str(run), "--cold", "text", "--out", out]) == 3
    assert "콜드 스타트 점수가 없습니다" in capsys.readouterr().out
    assert vs.main(["collect", str(run), str(run), "--cold", "none", "--out", out]) == 3
    assert "같은 대상이 두 실행에 있습니다" in capsys.readouterr().out
    assert cold(run) == 0
    (run / vs.COLD_SCORES).write_text("target_id,method,item_id,score\n", encoding="utf-8")
    assert vs.main(["collect", str(run), "--cold", "text", "--out", out]) == 3
    assert "기록과 다르거나" in capsys.readouterr().out
    assert not Path(out).exists()


def test_a_run_without_candidates(toy, capsys):
    run = toy.train(candidates=False)
    assert cold(run) == 2
    assert "--candidates로 학습한 실행이 아닙니다" in capsys.readouterr().out
