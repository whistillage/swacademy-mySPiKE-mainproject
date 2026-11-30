"""train.py and spike_model.py on toy data in the authors' format, on the CPU (no GPU or real data needed).
Skipped without the training packages (requirements-gpu.txt)."""

import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

import train as tr  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
AUTHOR_BOOK = {"seed": 2020, "lr": 0.0001, "weight_decay": 0.0, "epochs": 500, "batch_size": 1024, "eval_step": 10,
               "patience": 10, "topk": [10, 20, 40], "eval_batch_size": 1024, "layer_num": 2, "embedding_size": 64,
               "decay_weight": 1e-05, "node_dropout_rate": 0.5, "mess_dropout": True, "mess_dropout_rate": 0.1,
               "text_rho": 0.25, "align_coef": 5.0, "anchor_ratio": 0.1, "num_repeat": 8, "mae_msize": 256}
TOY = {**AUTHOR_BOOK, "epochs": 3, "batch_size": 4, "eval_step": 1, "topk": [2, 4], "eval_batch_size": 4,
       "embedding_size": 8, "anchor_ratio": 0.5, "num_repeat": 2, "mae_msize": 2}


def write_config(path: Path, data) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    return path


# ---------------------------------------------------------------- config file

def test_repo_config_is_the_authors_book_setting():
    assert tr.load_config(ROOT / "configs" / "train" / "spike.json") == AUTHOR_BOOK


@pytest.mark.parametrize("data, message", [
    ({**AUTHOR_BOOK, "tune": {}}, "알 수 없는 키"),
    ({"seed": 1}, "빠진 키"),
    ({**AUTHOR_BOOK, "epochs": 2.5}, "int"),
    ({**AUTHOR_BOOK, "mess_dropout": 1}, "bool"),
    ({**AUTHOR_BOOK, "topk": 10}, "list"),
    ({**AUTHOR_BOOK, "lr": 0}, "lr의 값은 0보다"),
    ({**AUTHOR_BOOK, "epochs": 0}, "1 이상"),
    ({**AUTHOR_BOOK, "patience": 0}, "1 이상"),
    ({**AUTHOR_BOOK, "weight_decay": -1}, "0 이상"),
    ({**AUTHOR_BOOK, "node_dropout_rate": 1.0}, "0 이상 1 미만"),
    ({**AUTHOR_BOOK, "anchor_ratio": 0}, "0보다 크고 1 이하"),
    ({**AUTHOR_BOOK, "embedding_size": 63}, "짝수"),
    ({**AUTHOR_BOOK, "topk": []}, "정수 목록"),
    ({**AUTHOR_BOOK, "topk": [10, 0]}, "정수 목록"),
    ({**AUTHOR_BOOK, "topk": [10, True]}, "정수 목록"),
    ([1], "JSON 객체"),
    ("{", "올바른 JSON"),
])
def test_bad_config(tmp_path, data, message):
    with pytest.raises(ValueError, match=message):
        tr.load_config(write_config(tmp_path / "bad.json", data))


def test_float_keys_take_integers(tmp_path):
    cfg = tr.load_config(write_config(tmp_path / "c.json", {**AUTHOR_BOOK, "align_coef": 5, "weight_decay": 0}))
    assert cfg["align_coef"] == 5.0 and isinstance(cfg["align_coef"], float)


# ---------------------------------------------------------------- data in the authors' format

N_USERS, N_ITEMS, N_ENTITIES, DIM = 6, 8, 6, 8


def write_author_data(folder: Path) -> Path:
    """6 users with 3 train and 2 test items each, 8 items, 6 other entities, 3 relations, 8-d text vectors."""
    folder.mkdir(parents=True)
    train = [[u] + [(u + k) % N_ITEMS for k in range(3)] for u in range(N_USERS)]
    test = [[u] + [(u + k) % N_ITEMS for k in range(3, 5)] for u in range(N_USERS)]
    (folder / "train.txt").write_text("".join(" ".join(map(str, r)) + "\n" for r in train))
    (folder / "test.txt").write_text("".join(" ".join(map(str, r)) + "\n" for r in test))
    kg = [(i, i % 3, N_ITEMS + i % N_ENTITIES) for i in range(N_ITEMS)]
    kg += [(i, (i + 1) % 3, N_ITEMS + (i + 2) % N_ENTITIES) for i in range(N_ITEMS)]
    (folder / "kg_final.txt").write_text("".join(f"{h} {r} {t}\n" for h, r, t in kg + kg[:2]))   # 2 duplicates
    rng = np.random.default_rng(0)
    for name, ids in (("user", range(N_USERS)), ("item", range(N_ITEMS)),
                      ("entity", range(N_ITEMS, N_ITEMS + N_ENTITIES))):
        ids = [str(i) for i in reversed(ids)]                          # rows not in id order
        vectors = np.array([[float(i)] * DIM for i in map(int, ids)], dtype=np.float32) + \
            rng.normal(0, 0.1, (len(ids), DIM)).astype(np.float32)
        np.savez(folder / f"{name}_embeddings.npz", ids=np.array(ids), embeddings=vectors)
    return folder


def test_read_cf_counts_an_item_once(tmp_path):
    (tmp_path / "t.txt").write_text("0 3 1 3\n1 2\n")
    assert sorted(tr.read_cf(tmp_path / "t.txt").tolist()) == [[0, 1], [0, 3], [1, 2]]


def test_full_kg_adds_inverse_relations_and_keeps_0_for_interact():
    kg = tr.full_kg(np.array([[0, 0, 5], [1, 1, 6], [0, 0, 5]], dtype=np.int32))
    assert sorted(map(tuple, kg.tolist())) == [(0, 1, 5), (1, 2, 6), (5, 3, 0), (6, 4, 1)]


def test_load_author_data(tmp_path):
    data = tr.load_author_data(write_author_data(tmp_path / "d"), "cpu")
    assert data.counts == {"user_num": 6, "item_num": 8, "entity_num": 14, "node_num": 20, "relation_num": 7}
    assert data.ui_mat.shape == (6, 8) and data.ui_mat.nnz == 18 and len(data.train_cf) == 18
    assert data.kg_edges.shape == (32, 3)                              # 16 unique triples, both directions
    rows = data.text_entity_emb[:, 0].round().tolist()                 # items, then entities, in id order
    assert rows == [float(i) for i in range(14)] and data.text_user_emb.shape == (6, DIM)
    assert data.select_set is data.test_set                           # the authors pick with the test set
    assert data.test_set[0][0] == [3, 4] and data.test_set[1][0] == [0, 1, 2]


# ---------------------------------------------------------------- evaluation

class ScoreModel:
    """generate() gives fixed user and item vectors; rating is their dot product."""

    def eval(self):
        pass

    def generate(self):
        users = torch.tensor([[5., 4., 3., 2.], [1., 4., 2., 3.]])
        return users, torch.eye(4)

    def rating(self, u, i):
        return u @ i.t()


def test_evaluate_leaves_history_out_and_averages_users():
    # user 0: item 0 seen -> ranking 1, 2, 3; answer {1}. user 1: item 1 seen -> ranking 3, 2, 0; answers {0, 3}
    loader = torch.utils.data.DataLoader(tr.EvalDataset({0: [1], 1: [0, 3]}, {0: [0], 1: [1]}), batch_size=1)
    result = tr.evaluate(ScoreModel(), loader, [1, 2], "cpu")
    ndcg2_user1 = 1 / (1 + 1 / np.log2(3))
    assert result["recall"].tolist() == pytest.approx([0.75, 0.75])
    assert result["ndcg"].tolist() == pytest.approx([1.0, (1 + ndcg2_user1) / 2])


# ---------------------------------------------------------------- a whole run on the CPU

@pytest.fixture
def run(tmp_path):
    pytest.importorskip("torch_scatter")
    pytest.importorskip("torch_geometric")
    pytest.importorskip("tensorboard")
    data = write_author_data(tmp_path / "data")
    config = write_config(tmp_path / "toy.json", TOY)

    def go(out="out", config=config):
        code = tr.main(["--author-data", str(data), "--config", str(config), "--out", str(tmp_path / out),
                        "--device", "cpu"])
        return code, tmp_path / out
    return go


def loss_lines(out: Path) -> list:
    return [line.split(" - ", 1)[1] for line in (out / "train.log").read_text(encoding="utf-8").splitlines()
            if "] rec_loss:" in line]


def test_run_end_to_end(run):
    code, out = run()
    assert code == 0
    assert sorted(p.name for p in out.iterdir()) == ["best.pth", "tensorboard", "train.log"]
    log = (out / "train.log").read_text(encoding="utf-8")
    assert len(loss_lines(out)) == 3                                    # 3 epochs, evaluated after each
    assert sum(" Epoch " in l and " select recall [recall@2:" in l for l in log.splitlines()) == 3
    assert "Best Epoch" in log
    assert "test recall [recall@2:" in log and "done: best epoch" in log
    state = torch.load(out / "best.pth")
    assert state["all_embed"].shape == (20, 8)                          # users + items + entities


def test_same_seed_same_losses(run):
    """The random draws (negatives, edge sampling, dropout, anchors) all come from the seeded generators."""
    (code_a, out_a), (code_b, out_b) = run("a"), run("b")
    assert code_a == code_b == 0
    assert loss_lines(out_a) == loss_lines(out_b)


def test_config_error_exit_2(tmp_path, capsys):
    bad = write_config(tmp_path / "bad.json", {"seed": 1})
    assert tr.main(["--author-data", str(tmp_path), "--config", str(bad), "--out", str(tmp_path / "o")]) == 2
    assert "설정 오류" in capsys.readouterr().out


def test_missing_data_folder_exit_2(tmp_path, capsys):
    config = write_config(tmp_path / "c.json", TOY)
    assert tr.main(["--author-data", str(tmp_path / "nope"), "--config", str(config), "--out", str(tmp_path / "o"),
                    "--device", "cpu"]) == 2
    assert "데이터 폴더가 없습니다" in capsys.readouterr().out


def test_cuda_missing_exit_2(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    config = write_config(tmp_path / "c.json", TOY)
    assert tr.main(["--author-data", str(tmp_path), "--config", str(config), "--out", str(tmp_path / "o")]) == 2
    assert "CUDA를 쓸 수 없습니다" in capsys.readouterr().out
