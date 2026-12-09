"""tools/export_embeddings.py on a toy run trained on the CPU. Skipped without the training packages
(requirements-gpu.txt)."""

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
from test_train import (AUX_IDS, N_ENTITIES, N_ITEMS, N_USERS, RELATIONS, TOY, Ours, write_config,  # noqa: E402
                        write_interactions)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import export_embeddings as ee  # noqa: E402

USER_IDS = [f"U{u:02d}" for u in range(N_USERS)]
ITEM_IDS = [f"0{i}9" for i in range(N_ITEMS)]           # a leading zero, kept as text


def trained(tmp_path: Path, cfg: dict = TOY):
    """A toy domain with prep id lists (rows not in index order) and review times, and one finished 3-epoch
    run."""
    ours = Ours(tmp_path)
    (ours.prep / "user_list.csv").write_text(
        "user_id,user_idx\n" + "".join(f"{USER_IDS[u]},{u}\n" for u in reversed(range(N_USERS))))
    (ours.prep / "item_list.csv").write_text(
        "item_id,item_idx,node_idx,name\n" + "".join(f"{ITEM_IDS[i]},{i},{i},Item {i}\n" for i in reversed(range(N_ITEMS))))
    write_interactions(ours)
    assert tr.main(ours.args(write_config(tmp_path / "toy.json", cfg))) == 0
    [run] = list((ours.domain / "train").iterdir())
    return ours, run


def read_csv(file: Path) -> tuple:
    """(header, rows as tuples)."""
    with open(file, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    return tuple(rows[0]), [tuple(r) for r in rows[1:]]


def test_export(tmp_path):
    ours, run = trained(tmp_path)
    assert ee.main([str(run), "--device", "cpu", "--top", "2"]) == 0
    out = run / "export"
    assert sorted(p.name for p in out.iterdir()) == sorted([*ee.FILES, *ee.AUX_FILES, "manifest.json"])

    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    data = tr.load_data(ours.inputs(), "cpu")
    model_users, model_items, model_aux = ee.final_vectors(run, meta, data, "cpu")
    users = np.fromfile(out / "user_emb.f32", dtype="<f4").reshape(N_USERS, -1)
    items = np.fromfile(out / "item_emb.f32", dtype="<f4").reshape(N_ITEMS, -1)
    aux = np.fromfile(out / "aux_emb.f32", dtype="<f4").reshape(N_ENTITIES, -1)
    assert users.shape == (N_USERS, TOY["embedding_size"]) and aux.shape == (N_ENTITIES, TOY["embedding_size"])
    assert np.array_equal(users, model_users) and np.array_equal(items, model_items)
    assert np.array_equal(aux, model_aux)
    assert (out / "user_ids.txt").read_text(encoding="utf-8").splitlines() == USER_IDS     # index order
    assert (out / "item_ids.txt").read_text(encoding="utf-8").splitlines() == ITEM_IDS
    assert (out / "aux_ids.txt").read_text(encoding="utf-8").splitlines() == AUX_IDS       # = auxs.csv's rows

    purchases = (out / "purchases.txt").read_text(encoding="utf-8").splitlines()
    assert purchases == [" ".join(map(str, sorted(ee.bought(data, u)))) for u in range(N_USERS)]
    assert (purchases[0], purchases[5]) == ("0 1 2 3 4", "0 1 5 6 7")  # train, valid, test together, ascending

    assert read_csv(out / "items.csv") == (("item_id", "name"), [(ITEM_IDS[i], f"Item {i}") for i in range(N_ITEMS)])
    assert read_csv(out / "auxs.csv") == (("aux_id", "name", "aux_type"),
                                          [(a, f"Aux {n}, toy", a.split(":")[0]) for n, a in enumerate(AUX_IDS)])
    header, relations = read_csv(out / "relations.csv")
    assert header == ("relation", "head_type", "tail_type", "sentence", "reverse_sentence")
    assert relations == [(r, "item", "aux", f"{{head}} {r} {{tails}}", f"{{tail}} {r} of {{head}}") for r in RELATIONS]
    _, triples = read_csv(ours.prep / "kg.csv")                        # numbers back to the spec's ids
    assert read_csv(out / "kg.csv") == (("head_type", "head", "relation", "tail_type", "tail"),
                                        [("item", ITEM_IDS[int(h)], RELATIONS[int(r)], "aux", AUX_IDS[int(t) - N_ITEMS])
                                         for h, r, t in triples])

    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert (m["formatVersion"], m["modelVersion"], m["dataset"], m["dim"], m["dtype"], m["score"], m["normalized"]) == \
        (2, run.name, "toy", TOY["embedding_size"], "float32", "dot", False)
    assert m["attributes"]["rows"] == {"items.csv": N_ITEMS, "kg.csv": len(triples), "auxs.csv": N_ENTITIES,
                                       "relations.csv": len(RELATIONS)}
    assert m["source"]["test"] == meta["test"] and m["check"]["maxAbsDiff"] <= ee.TOLERANCE
    assert m["check"]["testFromFiles"] == pytest.approx(meta["test"], abs=ee.TOLERANCE)
    assert m["check"]["auxFromFiles"] == {"maxAbsDiff": 0.0}
    assert m["auxs"] == {"vectors": "aux_emb.f32", "ids": "aux_ids.txt", "rows": N_ENTITIES, "score": "cosine",
                         "note": ee.AUX_NOTE}
    assert m["sha256"] == {name: mp.file_hash(out / name) for name in (*ee.FILES, *ee.AUX_FILES)}

    with open(out / "sample_scores.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["user_row"]) for r in rows] == [0, 0, 2, 2, 4, 4]   # all users have 3 train items: rows 0, 2, 4
    for r in rows:
        u, i = int(r["user_row"]), int(r["item_row"])
        assert (r["user_id"], r["item_id"], r["item_name"]) == (USER_IDS[u], ITEM_IDS[i], f"Item {i}")
        assert i not in ee.bought(data, u)
        assert float(r["score"]) == pytest.approx(float(users[u].astype(np.float64) @ items[i]), abs=1e-6)
    for u in (0, 2, 4):                                                 # the best items the user has not bought
        left = sorted(set(range(N_ITEMS)) - ee.bought(data, u), key=lambda i: -float(users[u] @ items[i]))
        assert [int(r["item_row"]) for r in rows if int(r["user_row"]) == u] == left[:2]


def test_generate_is_the_users_and_items_of_generate_all(tmp_path):
    ours, run = trained(tmp_path)
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    data = tr.load_data(ours.inputs(), "cpu")
    from spike_model import SPiKE
    model = SPiKE({**meta["config"], **data.counts, "device": "cpu"}, data)
    model.load_state_dict(torch.load(run / "best.pth", map_location="cpu"))
    model.eval()
    with torch.no_grad():
        users, items = model.generate()
        all_users, entities = model.generate_all()
    assert entities.shape[0] == N_ITEMS + N_ENTITIES
    assert torch.equal(users, all_users) and torch.equal(items, entities[:N_ITEMS])


def test_export_of_a_run_without_kg_on_the_recent_history(tmp_path):
    """The run's options build the same model (the check passes), and purchases.txt still lists every train
    item, not only the recent ones it trained on. Without the KG the model has no aux nodes: no aux files."""
    _, run = trained(tmp_path, {**TOY, "kg": False, "history_days": 150})
    assert ee.main([str(run), "--device", "cpu"]) == 0
    m = json.loads((run / "export" / "manifest.json").read_text(encoding="utf-8"))
    assert m["check"]["maxAbsDiff"] <= ee.TOLERANCE
    assert (run / "export" / "purchases.txt").read_text(encoding="utf-8").splitlines()[0] == "0 1 2 3 4"
    assert sorted(p.name for p in (run / "export").iterdir()) == sorted([*ee.FILES, "manifest.json"])
    assert "auxs" not in m and "auxFromFiles" not in m["check"] and set(m["sha256"]) == set(ee.FILES)


def test_aux_vectors_that_do_not_read_back_leave_nothing(tmp_path, monkeypatch, capsys):
    _, run = trained(tmp_path)
    write = ee.write_files

    def write_then_change_aux(folder, *args):
        write(folder, *args)
        aux = np.fromfile(folder / "aux_emb.f32", dtype="<f4")
        aux[0] += 1.0
        aux.tofile(folder / "aux_emb.f32")

    monkeypatch.setattr(ee, "write_files", write_then_change_aux)
    assert ee.main([str(run), "--device", "cpu"]) == 3
    assert "aux_emb.f32를 다시 읽은 벡터가 모델 출력과 다릅니다" in capsys.readouterr().out
    assert not (run / "export").exists()


def test_a_run_without_test_scores(tmp_path, capsys):
    _, run = trained(tmp_path, {**TOY, "valid": "none"})
    assert ee.main([str(run), "--device", "cpu"]) == 2
    assert "test 점수가 없는 실행이라 (설정 valid none)" in capsys.readouterr().out


def test_export_once(tmp_path, capsys):
    _, run = trained(tmp_path)
    assert ee.main([str(run), "--device", "cpu"]) == 0
    assert ee.main([str(run), "--device", "cpu"]) == 2
    assert "이미 내보냈습니다" in capsys.readouterr().out


def test_a_failed_check_leaves_nothing(tmp_path, monkeypatch, capsys):
    _, run = trained(tmp_path)
    monkeypatch.setattr(ee, "TOLERANCE", -1.0)                          # no difference passes
    assert ee.main([str(run), "--device", "cpu"]) == 3
    assert "test 점수가 meta.json과 다릅니다" in capsys.readouterr().out
    assert sorted(p.name for p in run.iterdir()) == ["best.pth", "meta.json", "tensorboard", "train.log"]


def test_a_kg_node_not_in_the_lists(tmp_path, capsys):
    ours, run = trained(tmp_path)
    text = (ours.prep / "aux_list.csv").read_text()
    (ours.prep / "aux_list.csv").write_text(text.replace(f",{N_ITEMS},", f",{N_ITEMS + N_ENTITIES},"))  # aux 0 moved
    assert ee.main([str(run), "--device", "cpu"]) == 3
    assert "없는 번호가 있습니다" in capsys.readouterr().out
    assert not (run / "export").exists()


def test_inputs_changed_since_training(tmp_path, capsys):
    ours, run = trained(tmp_path)
    ours.write_prep_meta(note="remade")
    ours.chain()                                                        # consistent records, but not the run's
    assert ee.main([str(run), "--device", "cpu"]) == 3
    assert "학습 이후 입력이 바뀌었습니다" in capsys.readouterr().out
    assert not (run / "export").exists()


def test_not_a_finished_run(tmp_path, capsys):
    assert ee.main([str(tmp_path), "--device", "cpu"]) == 2
    assert "meta.json이 없습니다" in capsys.readouterr().out
