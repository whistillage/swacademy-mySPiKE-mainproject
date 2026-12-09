"""train.py and spike_model.py on toy data in our layout, on the CPU (no GPU or real data needed). Skipped
without the training packages (requirements-gpu.txt)."""

import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

import make_profiles as mp  # noqa: E402
import train as tr  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
AUTHOR_BOOK = {"seed": 2020, "lr": 0.0001, "weight_decay": 0.0, "epochs": 500, "batch_size": 1024, "eval_step": 10,
               "patience": 10, "topk": [10, 20, 40], "eval_batch_size": 1024, "layer_num": 2, "embedding_size": 64,
               "decay_weight": 1e-05, "node_dropout_rate": 0.5, "mess_dropout": True, "mess_dropout_rate": 0.1,
               "text_rho": 0.25, "align_coef": 5.0, "anchor_ratio": 0.1, "num_repeat": 8, "mae_msize": 256,
               "valid": "split", "kg": True, "history_days": 0}
TOY = {**AUTHOR_BOOK, "epochs": 3, "batch_size": 4, "eval_step": 1, "topk": [2, 4], "eval_batch_size": 4,
       "embedding_size": 8, "anchor_ratio": 0.5, "num_repeat": 2, "mae_msize": 2}
NO_TEXT = {"text_rho": 0.0, "align_coef": 0.0}       # the text-free experiment (Step 7)


def write_config(path: Path, data) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    return path


# ---------------------------------------------------------------- config file

def test_repo_config_is_the_authors_book_setting():
    assert tr.load_config(ROOT / "configs" / "train" / "spike.json") == AUTHOR_BOOK


def test_repo_notext_config_differs_only_in_the_text_weights():
    assert tr.load_config(ROOT / "configs" / "train" / "spike-notext.json") == {**AUTHOR_BOOK, **NO_TEXT}


def test_repo_layer3_config_differs_only_in_the_layer_count():
    """Step 7 (room v4a / v4b): one more propagation layer, everything else the authors' setting."""
    assert tr.load_config(ROOT / "configs" / "train" / "spike-layer3.json") == {**AUTHOR_BOOK, "layer_num": 3}


def test_repo_e230_config_keeps_the_model_after_epoch_230():
    """Step 7 (dining holdout200 at the epoch of the full v3 run 20261202-161604_spike, best epoch 230): 231
    epochs and a valid evaluation only at epochs 0 and 230, so the kept model is the one after epoch 230 and
    test is still scored (the export tools check the vectors against it)."""
    cfg = tr.load_config(ROOT / "configs" / "train" / "spike-e230.json")
    assert cfg == {**AUTHOR_BOOK, "epochs": 231, "eval_step": 230}
    assert [e for e in range(cfg["epochs"]) if e % cfg["eval_step"] == 0] == [0, 230]


def test_repo_ar007_config_differs_only_in_the_anchor_ratio():
    """Step 7 (room v4b_mu3, 75,114 nodes): the alignment loss samples 7% of the nodes as anchors instead of 10%,
    about as many as dining v3's 10% of 52,303 (5,257 vs 5,230), because 10% needs 10 GB of GPU memory. The loss is
    a mean over the anchor pairs, so only its sampling noise changes."""
    assert tr.load_config(ROOT / "configs" / "train" / "spike-ar007.json") == {**AUTHOR_BOOK, "anchor_ratio": 0.07}


def test_repo_seed2021_config_differs_only_in_the_seed():
    """Step 7 (supplement v2): the same run with another training seed, to see how much one setting moves between
    runs (data split, profiles and text vectors stay the same)."""
    assert tr.load_config(ROOT / "configs" / "train" / "spike-seed2021.json") == {**AUTHOR_BOOK, "seed": 2021}


def test_repo_small_config_differs_only_in_batch_and_mask_size():
    """Step 7-5 (supply, about 200 train pairs): batches of 32 instead of one batch per epoch, and the KG edges
    masked per step cut to the share the authors' 256 is of book's sampled edges."""
    assert tr.load_config(ROOT / "configs" / "train" / "spike-small.json") == {**AUTHOR_BOOK, "batch_size": 32,
                                                                                 "mae_msize": 4}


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
    ({**AUTHOR_BOOK, "valid": "test"}, "valid는 split, candidates, none 중 하나"),
    ({**AUTHOR_BOOK, "kg": "false"}, "kg의 값은 bool"),
    ({**AUTHOR_BOOK, "history_days": -1}, "history_days의 값은 0 이상"),
    ({**AUTHOR_BOOK, "history_days": 700.0}, "history_days의 값은 int"),
    ([1], "JSON 객체"),
    ("{", "올바른 JSON"),
])
def test_bad_config(tmp_path, data, message):
    with pytest.raises(ValueError, match=message):
        tr.load_config(write_config(tmp_path / "bad.json", data))


def test_float_keys_take_integers(tmp_path):
    cfg = tr.load_config(write_config(tmp_path / "c.json", {**AUTHOR_BOOK, "align_coef": 5, "weight_decay": 0}))
    assert cfg["align_coef"] == 5.0 and isinstance(cfg["align_coef"], float)


# ---------------------------------------------------------------- reading (the authors' processing)

def test_read_cf_counts_an_item_once(tmp_path):
    (tmp_path / "t.txt").write_text("0 3 1 3\n1 2\n")
    assert sorted(tr.read_cf(tmp_path / "t.txt").tolist()) == [[0, 1], [0, 3], [1, 2]]


def test_full_kg_adds_inverse_relations_and_keeps_0_for_interact():
    kg = tr.full_kg(np.array([[0, 0, 5], [1, 1, 6], [0, 0, 5]], dtype=np.int32))
    assert sorted(map(tuple, kg.tolist())) == [(0, 1, 5), (1, 2, 6), (5, 3, 0), (6, 4, 1)]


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


# ---------------------------------------------------------------- our data layout

N_USERS, N_ITEMS, N_ENTITIES, DIM = 6, 8, 6, 8
AUX_IDS = [f"{('style', 'brand')[a % 2]}:A{a}" for a in range(N_ENTITIES)]
RELATIONS = ["in_category", "by_brand", "has_style"]


class Ours:
    """A domain folder in our layout: prep/v1, profile/v1_toy and its embeddings emb/enc, with the records
    chained as the pipeline writes them. 6 users with 3 train, 1 valid and 1 test item each, 8 items, 6 aux
    nodes (aux_list.csv), 3 relations (relation_list.csv), 8-d text vectors."""

    def __init__(self, root: Path):
        self.domain = root / "toy"
        self.prep = self.domain / "prep" / "v1"
        self.profile = self.domain / "profile" / "v1_toy"
        self.emb = self.profile / "emb" / "enc"
        self.prep.mkdir(parents=True)
        self.emb.mkdir(parents=True)
        split = {"train": [[u] + [(u + k) % N_ITEMS for k in range(3)] for u in range(N_USERS)],
                 "valid": [[u, (u + 3) % N_ITEMS] for u in range(N_USERS)],
                 "test": [[u, (u + 4) % N_ITEMS] for u in range(N_USERS)]}
        for name, rows in split.items():
            (self.prep / f"{name}.txt").write_text("".join(" ".join(map(str, r)) + "\n" for r in rows))
        kg = [(i, i % 3, N_ITEMS + i % N_ENTITIES) for i in range(N_ITEMS)]
        kg += [(i, (i + 1) % 3, N_ITEMS + (i + 2) % N_ENTITIES) for i in range(N_ITEMS)]
        self.write_kg(kg)
        (self.prep / "aux_list.csv").write_text(                        # rows not in index order, a name with a comma
            "aux_id,aux_idx,node_idx,name,aux_type\n" + "".join(
                f'{AUX_IDS[a]},{a},{N_ITEMS + a},"Aux {a}, toy",{AUX_IDS[a].split(":")[0]}\n'
                for a in reversed(range(N_ENTITIES))))
        (self.prep / "relation_list.csv").write_text(
            "relation,rel_idx,head_type,tail_type,sentence,reverse_sentence\n" + "".join(
                f"{rel},{r},item,aux,{{head}} {rel} {{tails}},{{tail}} {rel} of {{head}}\n"
                for r, rel in reversed(list(enumerate(RELATIONS)))))
        self.write_prep_meta(n_relations=3)
        for name, first, count in (("user", 0, N_USERS), ("item", 0, N_ITEMS), ("aux", N_ITEMS, N_ENTITIES)):
            self.write_npz(name, range(first, first + count))
        self.chain()

    def write_kg(self, rows):
        (self.prep / "kg.csv").write_text("head,relation,tail\n" + "".join(f"{h},{r},{t}\n" for h, r, t in rows))

    def write_prep_meta(self, **changes):
        meta = {"domain": "toy", "version": "v1", "n_users": N_USERS, "n_items": N_ITEMS, "n_aux": N_ENTITIES,
                "n_relations": 3, **changes}
        (self.prep / "meta.json").write_text(json.dumps(meta))

    def write_npz(self, name, ids, dim=DIM):
        ids = [str(i) for i in reversed(list(ids))]                    # rows not in id order
        vectors = np.array([[float(i)] * dim for i in map(int, ids)], dtype=np.float32)
        np.savez(self.emb / f"{name}_embeddings.npz", ids=np.array(ids), embeddings=vectors)

    def chain(self):
        """Record the hashes as the pipeline does: profile -> prep meta.json, embeddings -> profile meta.json."""
        (self.profile / "meta.json").write_text(json.dumps(
            {"domain": "toy", "prep_version": "v1", "prep_meta_sha256": mp.file_hash(self.prep / "meta.json")}))
        self.write_emb_meta()

    def write_emb_meta(self, **changes):
        outputs = {f"{n}_embeddings.npz": mp.file_hash(self.emb / f"{n}_embeddings.npz") for n in ("item", "aux", "user")}
        meta = {"status": "done", "inputs": {"meta.json": mp.file_hash(self.profile / "meta.json")},
                "outputs": outputs, **changes}
        (self.emb / "meta.json").write_text(json.dumps(meta))

    def inputs(self):
        return tr.find_inputs(self.domain, "v1_toy", "enc")

    def args(self, config: Path, *extra) -> list:
        return [str(self.domain), "--profile", "v1_toy", "--embedding", "enc", "--config", str(config),
                "--device", "cpu", *extra]


@pytest.fixture
def ours(tmp_path) -> Ours:
    return Ours(tmp_path)


def test_load_data(ours):
    hashes = tr.check_records(ours.inputs())
    assert set(hashes) == {"prep/meta.json", "profile/meta.json", "emb/meta.json", "emb/item_embeddings.npz",
                           "emb/aux_embeddings.npz", "emb/user_embeddings.npz"}
    data = tr.load_data(ours.inputs(), "cpu")
    assert data.counts == {"user_num": 6, "item_num": 8, "entity_num": 14, "node_num": 20, "relation_num": 7}
    assert data.text_entity_emb[:, 0].tolist() == [float(i) for i in range(14)]   # items, then aux, in id order
    assert data.ui_mat.shape == (6, 8) and data.kg_edges.shape == (32, 3)
    (valid, valid_seen), (test, test_seen) = data.valid_set, data.test_set
    assert (valid[0], valid_seen[0]) == ([3], [0, 1, 2])                # valid leaves out train items
    assert (test[0], test_seen[0]) == ([4], [0, 1, 2, 3])               # test leaves out train and valid items


@pytest.mark.parametrize("change, message", [
    (lambda o: o.write_emb_meta(status="incomplete"), "임베딩이 완료되지 않았습니다"),
    (lambda o: o.write_npz("aux", range(8, 14), dim=4), "aux_embeddings.npz이 임베딩 기록 이후 바뀌었습니다"),
    (lambda o: (o.profile / "meta.json").write_text(json.dumps({"prep_version": "v1", "prep_meta_sha256": "x"})),
     "임베딩이 지금의 프로필 meta.json으로 만든 것이 아닙니다"),
    (lambda o: o.write_prep_meta(note="remade"), "프로필이 지금의 prep meta.json으로 만든 것이 아닙니다"),
    (lambda o: (o.emb / "user_embeddings.npz").unlink(), "임베딩 파일이 없습니다"),
])
def test_record_mismatch(ours, change, message):
    change(ours)
    with pytest.raises(tr.TrackingError, match=message):
        tr.check_records(ours.inputs())


@pytest.mark.parametrize("change, message", [
    (lambda o: o.write_npz("aux", range(0, 6)), "aux_embeddings.npz의 번호가 prep과 맞지 않습니다: 8부터 6개"),
    (lambda o: o.write_npz("user", range(0, 5)), "user_embeddings.npz의 번호가 prep과 맞지 않습니다"),
    (lambda o: o.write_npz("aux", range(8, 14), dim=4), "임베딩 차원이 서로 다릅니다"),
    (lambda o: (o.prep / "test.txt").write_text("0 99\n"), "test.txt에 prep 개수"),
    (lambda o: o.write_kg([(0, 0, 99)]), "kg.csv에 prep 개수"),
    (lambda o: o.write_prep_meta(n_relations=4), "관계 번호가 prep의 관계 4개와 맞지 않습니다"),
    (lambda o: o.write_prep_meta(n_aux=None), "n_users, n_items, n_aux, n_relations가 없습니다"),
])
def test_data_mismatch(ours, change, message):
    change(ours)
    ours.chain()                                                        # records consistent, data not
    with pytest.raises(tr.TrackingError, match=message):
        tr.load_data(ours.inputs(), "cpu")


def test_mismatch_exit_3_before_anything_is_written(ours, tmp_path, capsys):
    ours.write_emb_meta(status="incomplete")
    assert tr.main(ours.args(write_config(tmp_path / "toy.json", TOY))) == 3
    assert "추적 오류: 입력 기록이 서로 맞지 않습니다" in capsys.readouterr().out
    assert not (ours.domain / "train").exists()


@pytest.mark.parametrize("args, message", [
    (lambda o, c: [str(o.domain), "--profile", "nope", "--embedding", "enc", "--config", c], "프로필 폴더가 없거나"),
    (lambda o, c: [str(o.domain), "--profile", "v1_toy", "--embedding", "nope", "--config", c], "임베딩 폴더가 없거나"),
])
def test_missing_folder_exit_2(ours, tmp_path, capsys, args, message):
    config = str(write_config(tmp_path / "toy.json", TOY))
    assert tr.main(args(ours, config) + ["--device", "cpu"]) == 2
    assert message in capsys.readouterr().out


@pytest.mark.parametrize("drop", ["--profile", "--embedding", "--config"])
def test_missing_argument_exit_2(ours, tmp_path, drop):
    args = ours.args(write_config(tmp_path / "toy.json", TOY))
    i = args.index(drop)
    with pytest.raises(SystemExit) as e:                                # argparse: usage message, code 2
        tr.main(args[:i] + args[i + 2:])
    assert e.value.code == 2


def test_config_error_exit_2(ours, tmp_path, capsys):
    assert tr.main(ours.args(write_config(tmp_path / "bad.json", {"seed": 1}))) == 2
    assert "설정 오류: 설정 파일에 빠진 키" in capsys.readouterr().out
    assert not (ours.domain / "train").exists()


def test_prep_version_folder_missing_exit_2(ours, tmp_path, capsys):
    (ours.profile / "meta.json").write_text(json.dumps({"prep_version": "v9"}))
    assert tr.main(ours.args(write_config(tmp_path / "toy.json", TOY))) == 2
    assert "prep 폴더가 없거나" in capsys.readouterr().out


def test_config_name_must_be_a_method_name(ours, tmp_path, capsys):
    assert tr.main(ours.args(write_config(tmp_path / "Toy_1.json", TOY))) == 2
    assert "설정 파일 이름" in capsys.readouterr().out


# ---------------------------------------------------------------- whole runs on the CPU

@pytest.fixture
def gpu_packages():
    for name in ("torch_scatter", "torch_geometric", "tensorboard"):
        pytest.importorskip(name)


def loss_lines(out: Path) -> list:
    return [line.split(" - ", 1)[1] for line in (out / "train.log").read_text(encoding="utf-8").splitlines()
            if "] rec_loss:" in line]


def eval_lines(out: Path, name: str) -> int:
    return sum(" Epoch " in l and f" {name} recall [recall@2:" in l
               for l in (out / "train.log").read_text(encoding="utf-8").splitlines())


def test_our_run_end_to_end(gpu_packages, ours, tmp_path):
    assert tr.main(ours.args(write_config(tmp_path / "toy.json", TOY))) == 0
    [out] = list((ours.domain / "train").iterdir())                     # data/<domain>/train/<time>_<config>
    assert out.name.endswith("_toy") and len(out.name) == len("20261130-120000_toy")
    assert sorted(p.name for p in out.iterdir()) == ["best.pth", "meta.json", "tensorboard", "train.log"]
    log = (out / "train.log").read_text(encoding="utf-8")
    assert len(loss_lines(out)) == 3 and eval_lines(out, "valid") == 3 and eval_lines(out, "test") == 0
    assert "best epoch picked on valid" in log and "best valid recall [" in log and "best test recall [" in log
    assert torch.load(out / "best.pth")["all_embed"].shape == (20, 8)   # users + items + aux


def test_fewer_train_pairs_than_one_batch(gpu_packages, ours, tmp_path):
    """18 train pairs, batches of 1024 (supply had 212): one batch per epoch. The authors' divisor of the mean
    loss in tensorboard, pairs // batch, was 0 here and stopped the run."""
    assert tr.main(ours.args(write_config(tmp_path / "big.json", {**TOY, "batch_size": 1024}))) == 0
    [out] = list((ours.domain / "train").iterdir())
    assert len(loss_lines(out)) == 3 and json.loads((out / "meta.json").read_text(encoding="utf-8"))["status"] == "done"


def test_run_record(gpu_packages, ours, tmp_path):
    """meta.json (design 6.2): what the run read, with which settings, on what, and its results."""
    assert tr.main(ours.args(write_config(tmp_path / "toy.json", TOY))) == 0
    [out] = list((ours.domain / "train").iterdir())
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert list(meta) == ["domain", "prep_version", "profile_version", "embedding", "config_file", "config", "counts",
                          "inputs", "env", "status", "started", "finished", "best_epoch", "epochs_run", "valid", "test"]
    assert (meta["domain"], meta["prep_version"], meta["profile_version"], meta["embedding"]) == ("toy", "v1", "v1_toy", "enc")
    assert (meta["config_file"], meta["config"]) == ("toy.json", tr.recorded_config(tr.load_config(tmp_path / "toy.json")))
    assert not {"valid", "kg", "history_days"} & set(meta["config"])    # at their defaults: recorded as before
    assert meta["counts"]["entity_num"] == 14 and meta["inputs"] == tr.check_records(ours.inputs())
    assert set(meta["env"]) == {"git_commit", "git_dirty", "python", "torch", "torch_geometric", "torch_scatter", "device"}
    assert meta["env"]["device"] == "cpu" and meta["env"]["torch"] == torch.__version__
    assert meta["status"] == "done" and meta["finished"] >= meta["started"]
    assert meta["epochs_run"] == 3 and 0 <= meta["best_epoch"] < 3
    assert list(meta["valid"]) == ["recall@2", "recall@4", "ndcg@2", "ndcg@4"] and list(meta["test"]) == list(meta["valid"])
    assert all(0 <= v <= 1 for v in [*meta["valid"].values(), *meta["test"].values()])


def test_done_line_takes_the_time_from_the_record(gpu_packages, ours, tmp_path, monkeypatch):
    """The elapsed minutes in train.log come from meta.json's started and finished (not a second clock)."""
    times = iter(["2026-11-30T17:55:14+09:00", "2026-11-30T21:54:50+09:00"])
    monkeypatch.setattr(tr, "now", lambda: next(times))
    assert tr.main(ours.args(write_config(tmp_path / "toy.json", TOY))) == 0
    [out] = list((ours.domain / "train").iterdir())
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert (meta["started"], meta["finished"]) == ("2026-11-30T17:55:14+09:00", "2026-11-30T21:54:50+09:00")
    assert (out / "train.log").read_text(encoding="utf-8").rstrip().endswith("3 epochs, 239.6 min")


def test_run_that_fails_while_training_stays_incomplete(gpu_packages, ours, tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("out of memory")
    monkeypatch.setattr(tr, "fit", fail)
    with pytest.raises(RuntimeError, match="out of memory"):
        tr.main(ours.args(write_config(tmp_path / "toy.json", TOY)))
    [out] = list((ours.domain / "train").iterdir())
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert (meta["status"], meta["finished"]) == ("incomplete", None) and "best_epoch" not in meta


def test_same_seed_same_losses(gpu_packages, tmp_path):
    """The random draws (negatives, edge sampling, dropout, anchors) all come from the seeded generators."""
    config = write_config(tmp_path / "toy.json", TOY)
    outs = []
    for name in ("a", "b"):
        o = Ours(tmp_path / name)
        assert tr.main(o.args(config)) == 0
        outs.append(next((o.domain / "train").iterdir()))
    assert loss_lines(outs[0]) == loss_lines(outs[1])


def text_swap_run(ours, cfg: dict, text_seed: int) -> dict:
    """A toy model whose text vectors are replaced by random ones drawn with text_seed: its generate() output,
    then one training step's losses and gradients. The weights and the step's random draws do not depend on
    text_seed."""
    from spike_model import SPiKE
    data = tr.load_data(ours.inputs(), "cpu")
    tr.init_seed(0)
    model = SPiKE({**cfg, **data.counts, "device": "cpu"}, data)
    g = torch.Generator().manual_seed(text_seed)
    model.text_user_emb = torch.rand(model.text_user_emb.shape, generator=g)
    model.text_entity_emb = torch.rand(model.text_entity_emb.shape, generator=g)
    model.eval()
    with torch.no_grad():
        users, items = model.generate()
    model.train()
    tr.init_seed(1)
    loss, parts = model.cal_loss([torch.tensor([0, 1, 2]), torch.tensor([0, 1, 2]), torch.tensor([5, 6, 7])])
    loss.backward()
    return {"users": users, "items": items, "loss": loss.item(), "parts": parts,
            "grads": {n: p.grad for n, p in model.named_parameters()}}


def test_without_text_the_text_vectors_change_nothing(gpu_packages, ours):
    """text_rho 0 and align_coef 0: recommendations, losses and the gradients of the graph weights are the
    same for any text vectors, so training never sees the text. The text adapters get zero gradients, and
    Adam (weight_decay 0) leaves them as they are."""
    a, b = (text_swap_run(ours, {**TOY, **NO_TEXT}, s) for s in (1, 2))
    assert torch.equal(a["users"], b["users"]) and torch.equal(a["items"], b["items"])
    assert a["loss"] == b["loss"] and a["parts"] == b["parts"] and a["parts"]["align_loss"] == 0
    graph = [n for n in a["grads"] if not n.startswith("gcn.text_")]
    assert graph == ["all_embed", "gcn.relation_emb", "gcn.W_Q"]
    assert all(torch.equal(a["grads"][n], b["grads"][n]) for n in graph)
    assert all(not g.any() for n, g in a["grads"].items() if n.startswith("gcn.text_"))


def test_with_text_the_text_vectors_matter(gpu_packages, ours):
    """The control for the test above: with the authors' weights other text vectors give other results."""
    a, b = (text_swap_run(ours, TOY, s) for s in (1, 2))
    assert not torch.equal(a["users"], b["users"]) and a["loss"] != b["loss"]
    assert any(g.any() for n, g in a["grads"].items() if n.startswith("gcn.text_"))


def test_cuda_missing_exit_2(ours, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    args = ours.args(write_config(tmp_path / "toy.json", TOY))
    assert tr.main(args[:-2]) == 2                                      # without --device cpu
    assert "CUDA를 쓸 수 없습니다" in capsys.readouterr().out


# ---------------------------------------------------------------- vehicle_market rolling options (design 5.2 - 5.6)

DAY = 86400
T0 = 1_700_000_000


def write_lists(o: Ours):
    (o.prep / "user_list.csv").write_text("user_id,user_idx\n" + "".join(f"U{u},{u}\n" for u in range(N_USERS)))
    (o.prep / "item_list.csv").write_text("item_id,item_idx,node_idx,name\n"
                                          + "".join(f"I{i},{i},{i},Item {i}\n" for i in range(N_ITEMS)))


def write_interactions(o: Ours, time_of=lambda u, k: T0 + k * 100 * DAY):
    """prep interactions.jsonl for the toy pairs: user u's k-th train item (k = 0, 1, 2) reviewed at
    time_of(u, k); valid and test pairs at k = 3, 4."""
    rows = [{"user_idx": u, "item_idx": (u + k) % N_ITEMS, "count": 1,
             "reviews": [{"text": "r", "timestamp": time_of(u, k)}]} for u in range(N_USERS) for k in range(5)]
    (o.prep / "interactions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def write_candidates(path: Path, rows: list) -> Path:
    path.write_text("user_id,target_id,item_id,answer\n" + "".join(",".join(map(str, r)) + "\n" for r in rows))
    return path


# user 0 ranks I0 > I1 > I2 > I3, user 1 ranks I1 > I3 > I2 > I0 (ScoreModel); X9 is not in the prep
CANDIDATES = [("U0", "T_A", "I0", 0), ("U0", "T_A", "I1", 1), ("U0", "T_A", "I2", 0), ("U0", "T_A", "X9", 1),
              ("U1", "T_B", "I0", 0), ("U1", "T_B", "I3", 1),
              ("U1", "T_C", "I2", 0),                                     # no answer: left out of the average
              ("", "T_COLD", "I1", 1)]                                    # no model user: the cold-start route


def test_recorded_config_and_options():
    cfg = {**TOY, "valid": "none", "kg": True, "history_days": 700}
    assert tr.recorded_config(cfg) == {k: v for k, v in cfg.items() if k != "kg"}
    assert (tr.option({}, "valid"), tr.option(None, "kg"), tr.option({"history_days": 9}, "history_days")) == ("split", True, 9)


def test_load_data_without_kg(ours):
    """kg false (design 5.4): neither the KG nor the aux vectors are read."""
    (ours.prep / "kg.csv").unlink()
    ours.write_npz("aux", range(N_ITEMS, N_ITEMS + N_ENTITIES), dim=4)   # would stop a run with the KG
    data = tr.load_data(ours.inputs(), "cpu", {"kg": False})
    assert data.counts == {"user_num": 6, "item_num": 8, "entity_num": 8, "node_num": 14, "relation_num": 1}
    assert data.text_entity_emb[:, 0].tolist() == [float(i) for i in range(8)] and data.kg_edges.shape == (0, 3)


def test_history_days_keeps_the_recent_train_pairs(ours):
    write_interactions(ours)                                            # train items at T0, T0 + 100 d, T0 + 200 d
    data = tr.load_data(ours.inputs(), "cpu", {"history_days": 150})
    assert sorted(map(tuple, data.train_cf.tolist())) == sorted((u, (u + k) % N_ITEMS) for u in range(N_USERS)
                                                                for k in (1, 2))
    assert data.train_user_dict[0] == [1, 2] and data.ui_mat.nnz == 12
    (valid, valid_seen), (_, test_seen) = data.valid_set, data.test_set
    assert valid_seen[0] == [0, 1, 2] and test_seen[0] == [0, 1, 2, 3]   # still every train item left out
    assert data.notes["history"] == {"days": 150, "latest_review": tr.utc(T0 + 200 * DAY),   # of the train pairs
                                     "after": tr.utc(T0 + 50 * DAY), "pairs_kept": 12, "pairs_dropped": 6,
                                     "oldest_kept_review": tr.utc(T0 + 100 * DAY)}
    assert len(tr.load_data(ours.inputs(), "cpu").train_cf) == 18      # history_days 0: all


def test_history_days_needs_review_times(ours):
    write_interactions(ours, time_of=lambda u, k: None if (u, k) == (3, 1) else T0)
    with pytest.raises(tr.TrackingError, match=r"학습 쌍 \(사용자 3, 아이템 4\)의 리뷰 시각"):
        tr.load_data(ours.inputs(), "cpu", {"history_days": 10})


def test_split_validation_needs_valid_pairs(ours):
    (ours.prep / "valid.txt").write_text("".join(f"{u}\n" for u in range(N_USERS)))   # a prep made without a split
    with pytest.raises(ValueError, match="valid.txt.*비어 있습니다"):
        tr.load_data(ours.inputs(), "cpu")
    assert len(tr.load_data(ours.inputs(), "cpu", {"valid": "none"}).train_cf) == 18


def test_read_candidates(ours, tmp_path):
    write_lists(ours)
    c = tr.read_candidates(write_candidates(tmp_path / "c.csv", CANDIDATES), ours.prep)
    assert [(t.target_id, t.user_id, t.user, t.items.tolist(), t.answers) for t in c.targets] == [
        ("T_A", "U0", 0, [0, 1, 2, -1], [0, 1, 0, 1]), ("T_B", "U1", 1, [0, 3], [0, 1]), ("T_C", "U1", 1, [2], [0])]
    assert c.stats == {"rows": 8, "targets": 3, "targets_without_model_user": 1, "candidates": 7, "unknown_items": 1,
                       "answers_known": True}
    ops = tr.read_candidates(write_candidates(tmp_path / "o.csv", [("U0", "T_A", "I0", "")]), ours.prep)
    assert ops.stats["answers_known"] is False and ops.targets[0].answers == [None]


@pytest.mark.parametrize("rows, message", [
    ([("U9", "T_A", "I0", 1)], "후보 파일의 사용자가 prep에 없습니다: U9"),
    ([("U0", "T_A", "I0", "yes")], "answer는 1, 0 또는 빈칸"),
    ([("U0", "T_A", "I0", 1), ("U1", "T_A", "I1", 0)], "T_A의 user_id가 줄마다 다릅니다"),
    ([("U0", "T_A", "I0", 1), ("U1", "T_B", "I1", "")], "정답이 있는 줄과 없는 줄이 섞여"),
])
def test_bad_candidates(ours, tmp_path, rows, message):
    write_lists(ours)
    with pytest.raises(tr.TrackingError, match=message):
        tr.read_candidates(write_candidates(tmp_path / "c.csv", rows), ours.prep)


def test_evaluate_candidates_and_scores(ours, tmp_path):
    """T_A: ranking I0, I1, I2, X9 (no score: last), answers I1 and X9. T_B: I3 before I0, answer I3. T_C has
    no answer and is left out. Nothing is left out of a ranking as seen."""
    write_lists(ours)
    c = tr.read_candidates(write_candidates(tmp_path / "c.csv", CANDIDATES), ours.prep)
    result = tr.evaluate_candidates(ScoreModel(), c, [1, 2, 4])
    ndcg2_a = (1 / np.log2(3)) / (1 + 1 / np.log2(3))
    ndcg4_a = (1 / np.log2(3) + 1 / np.log2(5)) / (1 + 1 / np.log2(3))
    assert result["recall"].tolist() == pytest.approx([0.5, 0.75, 1.0])
    assert result["ndcg"].tolist() == pytest.approx([0.5, (ndcg2_a + 1) / 2, (ndcg4_a + 1) / 2])

    tr.write_scores(ScoreModel(), c, tmp_path / "scores.csv")
    assert (tmp_path / "scores.csv").read_text().splitlines() == [
        "target_id,user_id,item_id,score", "T_A,U0,I0,5.0", "T_A,U0,I1,4.0", "T_A,U0,I2,3.0", "T_A,U0,X9,",
        "T_B,U1,I0,1.0", "T_B,U1,I3,3.0", "T_C,U1,I2,2.0"]


def run_dir(o: Ours) -> Path:
    [out] = list((o.domain / "train").iterdir())
    return out


def test_valid_candidates_run(gpu_packages, ours, tmp_path):
    write_lists(ours)
    cands = write_candidates(tmp_path / "c2025Q3.csv", CANDIDATES)
    config = write_config(tmp_path / "toy-cand.json", {**TOY, "valid": "candidates"})
    assert tr.main(ours.args(config, "--candidates", str(cands))) == 0
    out = run_dir(ours)
    assert sorted(p.name for p in out.iterdir()) == ["best.pth", "meta.json", "scores.csv", "tensorboard", "train.log"]
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["config"]["valid"] == "candidates" and meta["test"] is None
    assert list(meta["valid"]) == ["recall@2", "recall@4", "ndcg@2", "ndcg@4"]
    assert meta["candidates"] == {"file": str(cands), "sha256": mp.file_hash(cands), **tr.read_candidates(cands, ours.prep).stats}
    assert meta["scores"] == {"file": "scores.csv", "sha256": mp.file_hash(out / "scores.csv")}
    assert len((out / "scores.csv").read_text().splitlines()) == 1 + 7
    log = (out / "train.log").read_text(encoding="utf-8")
    assert eval_lines(out, "valid") == 3 and "best epoch picked on the candidates of" in log
    assert "best test" not in log and "scores of 7 candidates of 3 targets (c2025Q3.csv) -> scores.csv" in log


def test_valid_none_run(gpu_packages, ours, tmp_path):
    """Run 2 of a quarter (design 5.3): a fixed number of epochs, no validation, the last model; a candidates
    file without answers (the operational quarter) is scored."""
    write_lists(ours)
    (ours.prep / "valid.txt").write_text("".join(f"{u}\n" for u in range(N_USERS)))
    cands = write_candidates(tmp_path / "c.csv", [(u, t, i, "") for u, t, i, _ in CANDIDATES])
    config = write_config(tmp_path / "toy-fixed.json", {**TOY, "valid": "none", "epochs": 2})
    assert tr.main(ours.args(config, "--candidates", str(cands))) == 0
    out = run_dir(ours)
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert (meta["best_epoch"], meta["epochs_run"], meta["valid"], meta["test"]) == (1, 2, None, None)
    assert len(loss_lines(out)) == 2 and eval_lines(out, "valid") == 0
    assert "Last Epoch 1" in (out / "train.log").read_text(encoding="utf-8") and (out / "scores.csv").is_file()


def test_kg_false_run(gpu_packages, ours, tmp_path):
    config = write_config(tmp_path / "toy-nokg.json", {**TOY, "kg": False})
    assert tr.main(ours.args(config)) == 0
    out = run_dir(ours)
    state = torch.load(out / "best.pth")
    assert state["all_embed"].shape == (14, 8) and state["gcn.relation_emb"].shape == (0, 8)   # no aux, no relations
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["config"]["kg"] is False and meta["counts"]["entity_num"] == 8


def test_history_days_run(gpu_packages, ours, tmp_path):
    write_interactions(ours)
    config = write_config(tmp_path / "toy-hist.json", {**TOY, "history_days": 150})
    assert tr.main(ours.args(config)) == 0
    meta = json.loads((run_dir(ours) / "meta.json").read_text(encoding="utf-8"))
    assert meta["config"]["history_days"] == 150 and meta["history"]["pairs_kept"] == 12
    assert "history_days 150: train pairs with a review after" in (run_dir(ours) / "train.log").read_text(encoding="utf-8")


@pytest.mark.parametrize("config, extra, setup, code, message", [
    ({"valid": "candidates"}, [], None, 2, "--candidates로 후보 파일을 주어야"),
    ({}, ["--candidates", "nope.csv"], None, 2, "후보 파일이 없습니다"),
    ({"valid": "candidates"}, ["--candidates", "{c}"], lambda p: write_candidates(p, [("U0", "T", "I0", "")]), 2,
     "정답이 없는 후보 파일로는 검증할 수 없습니다"),
    ({}, ["--candidates", "{c}"], lambda p: write_candidates(p, [("U9", "T", "I0", 1)]), 3, "prep에 없습니다: U9"),
])
def test_candidate_errors_exit_before_anything_is_written(ours, tmp_path, capsys, config, extra, setup, code, message):
    write_lists(ours)
    c = tmp_path / "c.csv"
    if setup:
        setup(c)
    args = ours.args(write_config(tmp_path / "toy.json", {**TOY, **config}), *[x.format(c=c) for x in extra])
    assert tr.main(args) == code
    assert message in capsys.readouterr().out
    assert not (ours.domain / "train").exists()
