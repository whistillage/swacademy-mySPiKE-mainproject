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
from test_train import N_ITEMS, N_USERS, TOY, Ours, write_config  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import export_embeddings as ee  # noqa: E402

USER_IDS = [f"U{u:02d}" for u in range(N_USERS)]
ITEM_IDS = [f"0{i}9" for i in range(N_ITEMS)]           # a leading zero, kept as text


def trained(tmp_path: Path):
    """A toy domain with prep id lists (rows not in index order) and one finished 3-epoch run."""
    ours = Ours(tmp_path)
    (ours.prep / "user_list.csv").write_text(
        "user_id,user_idx\n" + "".join(f"{USER_IDS[u]},{u}\n" for u in reversed(range(N_USERS))))
    (ours.prep / "item_list.csv").write_text(
        "item_id,item_idx,node_idx,name\n" + "".join(f"{ITEM_IDS[i]},{i},{i},Item {i}\n" for i in reversed(range(N_ITEMS))))
    assert tr.main(ours.args(write_config(tmp_path / "toy.json", TOY))) == 0
    [run] = list((ours.domain / "train").iterdir())
    return ours, run


def test_export(tmp_path):
    ours, run = trained(tmp_path)
    assert ee.main([str(run), "--device", "cpu", "--top", "2"]) == 0
    out = run / "export"
    assert sorted(p.name for p in out.iterdir()) == sorted([*ee.FILES, "manifest.json"])

    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    data = tr.load_data(ours.inputs(), "cpu")
    model_users, model_items = ee.final_vectors(run, meta, data, "cpu")
    users = np.fromfile(out / "user_emb.f32", dtype="<f4").reshape(N_USERS, -1)
    items = np.fromfile(out / "item_emb.f32", dtype="<f4").reshape(N_ITEMS, -1)
    assert users.shape == (N_USERS, TOY["embedding_size"])
    assert np.array_equal(users, model_users) and np.array_equal(items, model_items)
    assert (out / "user_ids.txt").read_text(encoding="utf-8").splitlines() == USER_IDS     # index order
    assert (out / "item_ids.txt").read_text(encoding="utf-8").splitlines() == ITEM_IDS

    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert (m["modelVersion"], m["dataset"], m["dim"], m["dtype"], m["score"], m["normalized"]) == \
        (run.name, "toy", TOY["embedding_size"], "float32", "dot", False)
    assert m["source"]["test"] == meta["test"] and m["check"]["maxAbsDiff"] <= ee.TOLERANCE
    assert m["check"]["testFromFiles"] == pytest.approx(meta["test"], abs=ee.TOLERANCE)
    assert m["sha256"] == {name: mp.file_hash(out / name) for name in ee.FILES}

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
