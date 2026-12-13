"""tools/export_explain.py and tools/explain_measure.py on a toy run trained on the CPU. Skipped without the
training packages (requirements-gpu.txt)."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
for _name in ("scipy", "torch_scatter", "torch_geometric", "tensorboard"):
    pytest.importorskip(_name)
import scipy.sparse as sp  # noqa: E402

import make_profiles as mp  # noqa: E402
import train as tr  # noqa: E402
from test_export_embeddings import trained  # noqa: E402
from test_train import N_ENTITIES, N_ITEMS, N_USERS, RELATIONS, TOY  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import explain_measure as xm  # noqa: E402
import export_embeddings as ee  # noqa: E402
import export_explain as xe  # noqa: E402


def exported(tmp_path, cfg=TOY):
    ours, run = trained(tmp_path, cfg)
    assert ee.main([str(run), "--device", "cpu"]) == 0
    return ours, run


def model_of(ours, run):
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    data = tr.load_data(ours.inputs(), "cpu", meta["config"])
    return xe.load_model(run, meta, data, "cpu"), data


def test_explain(tmp_path):
    ours, run = exported(tmp_path)
    assert xe.main([str(run), "--device", "cpu"]) == 0
    out = run / "explain"
    assert sorted(p.name for p in out.iterdir()) == sorted([*xe.FILES, "manifest.json"])
    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    model, data = model_of(ours, run)
    dim, heads = TOY["embedding_size"], model.gcn.n_heads
    n_edges = 2 * 2 * N_ITEMS                                  # 2 triples per item, both directions
    assert (m["formatVersion"], m["modelVersion"], m["dataset"], m["dim"], m["heads"], m["hops"]) == \
        (1, run.name, "toy", dim, heads, 2)
    assert m["rows"] == {"users": N_USERS, "items": N_ITEMS, "aux": N_ENTITIES, "entities": N_ITEMS + N_ENTITIES,
                         "edges": n_edges, "edgeTypes": 2 * len(RELATIONS)}
    assert m["textRho"] == TOY["text_rho"] and m["formula"] == xe.FORMULA
    assert m["sha256"] == {name: mp.file_hash(out / name) for name in xe.FILES}
    assert m["bundle"]["sha256"] == {name: mp.file_hash(run / "export" / name) for name in xe.EXPORT_FILES}
    assert max(m["check"]["rebuiltMaxAbsDiff"].values()) <= xe.TOLERANCE
    assert set(m["check"]["rebuiltMaxAbsDiff"]) == {"users", "items", "aux", "hop1"}

    parts = xe.read_parts(out, data.counts, dim, heads)
    # the files are the model's own values
    assert np.array_equal(parts["entity_own.f32"], model.all_embed[N_USERS:].detach().numpy())
    assert np.array_equal(parts["user_own.f32"], model.all_embed[:N_USERS].detach().numpy())
    assert np.array_equal(parts["relation_emb.f32"], model.gcn.relation_emb.detach().numpy())
    assert np.array_equal(parts["edges.i32"], np.stack([*model.edge_index.numpy(), model.edge_type.numpy()], 1))
    assert parts["edge_coef.f32"].shape == (n_edges, 2, heads)
    # train_items.txt = the train pairs (3 per user), not purchases.txt (train, valid and test)
    assert parts["train_items"] == [sorted((u + k) % N_ITEMS for k in range(3)) for u in range(N_USERS)]

    # rebuilt from the files alone = the model's vectors, and a score splits exactly into its parts
    back = xe.rebuild(parts, N_ITEMS)
    with torch.no_grad():
        users, entities = model.generate_all()
    assert np.abs(back["users"] - users.numpy()).max() <= 1e-5
    assert np.abs(back["items"] - entities[:N_ITEMS].numpy()).max() <= 1e-5
    assert np.abs(back["aux"] - entities[N_ITEMS:].numpy()).max() <= 1e-5
    P = xe.Prop(model, data)
    o = P.run()
    u, b = 0, 6
    pieces = o["Up"][:, u] @ o["Ip"][:, b].T                    # [5 user parts, 5 item parts]
    assert float(pieces.sum()) == pytest.approx(float(users[u] @ entities[b]), abs=1e-5)


def test_explain_of_a_run_without_kg(tmp_path):
    """No KG: no edges, E1 = 0, the users get only their own vector and the hop-1 record."""
    ours, run = exported(tmp_path, {**TOY, "kg": False})
    assert xe.main([str(run), "--device", "cpu"]) == 0
    m = json.loads((run / "explain" / "manifest.json").read_text(encoding="utf-8"))
    assert (m["rows"]["edges"], m["rows"]["aux"]) == (0, 0)
    assert set(m["check"]["rebuiltMaxAbsDiff"]) == {"users", "items", "hop1"}
    assert (run / "explain" / "edges.i32").stat().st_size == 0


def test_train_items_repeat_a_pair_given_twice():
    ui = sp.coo_matrix(([1.0, 1.0, 1.0, 1.0], ([0, 0, 0, 2], [3, 1, 3, 0])), shape=(3, 4))   # (0, 3) twice
    assert xe.train_item_lines(SimpleNamespace(ui_mat=ui), 3) == "1 3 3\n\n0\n"


def test_explain_needs_the_export(tmp_path, capsys):
    _, run = trained(tmp_path)
    assert xe.main([str(run), "--device", "cpu"]) == 2
    assert "export/가 없습니다" in capsys.readouterr().out
    assert not (run / "explain").exists()


def test_explain_needs_two_hops(tmp_path, capsys):
    _, run = exported(tmp_path, {**TOY, "layer_num": 1})
    assert xe.main([str(run), "--device", "cpu"]) == 2
    assert "layer_num 2" in capsys.readouterr().out
    assert not (run / "explain").exists()


def test_explain_once(tmp_path, capsys):
    _, run = exported(tmp_path)
    assert xe.main([str(run), "--device", "cpu"]) == 0
    assert xe.main([str(run), "--device", "cpu"]) == 2
    assert "이미 내보냈습니다" in capsys.readouterr().out


def test_an_export_changed_since(tmp_path, capsys):
    _, run = exported(tmp_path)
    vectors = np.fromfile(run / "export" / "item_emb.f32", dtype="<f4")
    vectors[0] += 1.0
    vectors.tofile(run / "export" / "item_emb.f32")
    assert xe.main([str(run), "--device", "cpu"]) == 3
    assert "manifest의 해시와 다릅니다: ['item_emb.f32']" in capsys.readouterr().out
    assert not (run / "explain").exists()


def test_parts_that_do_not_rebuild_leave_nothing(tmp_path, monkeypatch, capsys):
    _, run = exported(tmp_path)
    parts_of = xe.parts_of

    def wrong_coef(model, data):
        parts = parts_of(model, data)
        parts["edge_coef.f32"] = parts["edge_coef.f32"] * 1.01
        return parts

    monkeypatch.setattr(xe, "parts_of", wrong_coef)
    assert xe.main([str(run), "--device", "cpu"]) == 3
    assert "부분으로 다시 만든 벡터가 export/와 다릅니다" in capsys.readouterr().out
    assert not (run / "explain").exists() and not (run / ".explain.tmp").exists()


def test_measure(tmp_path, capsys):
    _, run = trained(tmp_path)
    out = tmp_path / "toy.json"
    assert xm.main([str(run), "--device", "cpu", "--users", "4", "--cases", "0", "--out", str(out)]) == 0
    res = json.loads(out.read_text(encoding="utf-8"))
    assert res["pairs"] == 4 * 3                               # 8 items, 5 bought: 3 left per user
    assert res["score_rel_err_max"] < 1e-5
    assert max(res["check_vs_model"].values()) < 1e-5 and max(res["check_parts_sum"].values()) < 1e-5
    shares = sum(v["mean"] for v in res["user_side_shares"].values())
    assert shares == pytest.approx(1.0, abs=1e-3)
    assert res["cf_top"]["n"] == res["cf_random"]["n"] == 4 and "occlusion" not in res
    again = tmp_path / "again.json"                            # seeded: the same numbers
    assert xm.main([str(run), "--device", "cpu", "--users", "4", "--cases", "0", "--out", str(again)]) == 0
    strip = lambda r: {k: v for k, v in r.items() if not k.endswith("seconds")}   # noqa: E731
    assert strip(json.loads(again.read_text(encoding="utf-8"))) == strip(res)

    capsys.readouterr()
    assert xm.main(["--table", str(out), str(again)]) == 0
    text = capsys.readouterr().out
    assert text.startswith("| | toy | toy |\n|---|---|---|\n")
    assert "| 말로 풀 수 있는 몫 (기록 + 속성) | " in text and "| 문장 빼기: 점수 감소 (가장 큰 문장) | - | - |" in text


def test_measure_usage(capsys):
    assert xm.main([]) == 2
    assert "학습 실행 폴더나 --table을 주세요" in capsys.readouterr().out
