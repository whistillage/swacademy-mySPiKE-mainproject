"""tools/fit_photo_projector.py: the ridge regression and its cross-validation on synthetic numbers, the photo folder
checks, and the whole export on a toy run trained on the CPU with a fake encoder (nothing is downloaded)."""

import json
import shutil
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import fit_photo_projector as fp  # noqa: E402
import make_profiles as mp  # noqa: E402

RUNS = ("photo_run1", "photo_run2", "photo_run3")


# ---------------------------------------------------------------- ridge and cross-validation

def test_ridge_is_the_closed_form():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(40, 6)), rng.normal(size=(40, 3))
    w, b = fp.Ridge(x, y).weights(2.5)
    xc, yc = x - x.mean(axis=0), y - y.mean(axis=0)
    wt = np.linalg.solve(xc.T @ xc + 2.5 * np.eye(6), xc.T @ yc)
    assert np.allclose(w, wt.T) and np.allclose(b, y.mean(axis=0) - x.mean(axis=0) @ wt)
    assert np.allclose(fp.project(x, w, b), x @ wt + b)


def test_ridge_recovers_a_linear_map():
    rng = np.random.default_rng(1)
    x, w0, b0 = rng.normal(size=(200, 10)), rng.normal(size=(4, 10)), rng.normal(size=4)
    w, b = fp.Ridge(x, x @ w0.T + b0).weights(1e-9)
    assert np.allclose(w, w0, atol=1e-6) and np.allclose(b, b0, atol=1e-6)


def test_alpha_scale_is_the_mean_eigenvalue():
    x = np.random.default_rng(2).normal(size=(30, 5))
    xc = x - x.mean(axis=0)
    assert np.isclose(fp.alpha_scale(x), np.linalg.eigvalsh(xc.T @ xc).mean())


def test_folds_split_items_evenly_and_the_same_every_time():
    fold = fp.folds_of(23)
    assert fold == fp.folds_of(23)
    assert sorted(np.bincount(fold)) == [4, 4, 5, 5, 5]


def synthetic(n_items=60, runs=3, noise=0.3, seed=3):
    """Item vectors (one extra item never used as a pair), and texts x = item vector A + noise per run."""
    rng = np.random.default_rng(seed)
    items = rng.normal(size=(n_items + 1, 4)).astype(np.float32)
    a = rng.normal(size=(4, 12))
    item_of_pair = np.tile(np.arange(n_items), runs)
    rows = item_of_pair.copy()
    x = items[rows] @ a + noise * rng.normal(size=(len(rows), 12))
    return x, rows, item_of_pair, items


def test_cross_validation_beats_the_mean_and_records_its_choice():
    x, rows, item_of_pair, items = synthetic()
    cv = fp.cross_validate(x, rows, item_of_pair, items, log=lambda m: None)
    mse = [r["mse"] for r in cv["grid"]]
    assert cv["best"] == cv["grid"][int(np.argmin(mse))] and 0 < int(np.argmin(mse)) < len(mse) - 1
    assert cv["best"]["alpha"] == pytest.approx(cv["best"]["relative"] * fp.alpha_scale(x))
    held, mean = cv["heldOut"], cv["meanOnly"]
    assert held["mse"] == pytest.approx(cv["best"]["mse"])
    assert held["cosinePair"] > 0.9 and held["cosineItemMean"] >= held["cosinePair"] - 1e-9
    assert mean["mse"] > held["mse"] and mean["cosineItemMean"] < 0.5
    assert held["retrievalItemMean"]["items"] == len(items) and held["retrievalItemMean"]["top10"] > 0.9
    assert 0 < held["normRatio"] <= 1.0 + 1e-9


def test_held_out_pairs_are_scored_by_a_ridge_fitted_without_their_item():
    """Every text of an item is in one fold: an item with very different texts per run would otherwise leak."""
    _, rows, item_of_pair, _ = synthetic(n_items=12)
    fold = np.array(fp.folds_of(12))[item_of_pair]
    for i in range(12):
        assert len(set(fold[item_of_pair == i])) == 1


def test_the_best_alpha_at_the_edge_of_the_grid_is_an_error():
    assert fp.pick([3.0, 1.0, 2.0]) == 1
    for mse in ([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]):
        with pytest.raises(mp.TrackingError, match="격자의 끝"):
            fp.pick(mse)


def test_retrieval_ranks():
    items = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    pred = np.array([[1.0, 0.1], [1.0, 0.0]])
    r = fp.retrieval(pred, np.array([0, 1]), items, chunk=1)
    assert (r["medianRank"], r["top10"], r["items"]) == (2.0, 1.0, 3)     # ranks 1 and 3


# ---------------------------------------------------------------- the photo folder

def photo_folder(root: Path, train: list, eval_: list, excluded=(), runs=RUNS, text=lambda i, r: f"photo {i} {r}") -> Path:
    """excluded=None: no excluded_from_training_ids.txt."""
    for name, ids in (("train_ids.txt", train), ("eval_ids.txt", eval_), ("excluded_from_training_ids.txt", excluded)):
        if ids is None:
            continue
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("".join(i + "\n" for i in ids), encoding="utf-8")
    for part, ids in (("train", train), ("eval", eval_)):
        (root / part).mkdir(exist_ok=True)
        for r in runs:
            (root / part / f"{r}.jsonl").write_text(
                "".join(json.dumps({"item_id": i, "text": text(i, r)}) + "\n" for i in ids), encoding="utf-8")
    return root


TRAIN = ["A", "B", "C", "D", "E", "F"]


def test_read_photo(tmp_path):
    folder = photo_folder(tmp_path / "p", TRAIN, ["G", "Z"], ["Y"], runs=("photo_run10", "photo_run2", "photo_run1"))
    photo = fp.read_photo(folder, set(TRAIN) | {"G"})
    assert photo.runs == ["photo_run1", "photo_run2", "photo_run10"]              # by number
    assert photo.train_texts["photo_run2"] == [f"photo {i} photo_run2" for i in TRAIN]
    assert photo.eval_ids == ["G", "Z"] and photo.excluded == ["Y"]               # eval items need no vector
    assert sorted(photo.hashes) == sorted(["train_ids.txt", "eval_ids.txt", "excluded_from_training_ids.txt",
                                           *(f"{p}/photo_run{k}.jsonl" for p in ("train", "eval") for k in (1, 2, 10))])


def test_the_excluded_list_is_optional(tmp_path):
    folder = photo_folder(tmp_path / "p", TRAIN, ["G"], None)
    photo = fp.read_photo(folder, set(TRAIN))
    assert photo.excluded == [] and "excluded_from_training_ids.txt" not in photo.hashes
    assert len(photo.hashes) == 2 + 2 * len(RUNS)


def test_average_name():
    assert fp.average_name(["photo_run1", "photo_run2", "photo_run3"]) == "photo_avg3"
    assert fp.average_name(["photo_run1", "photo_run2"]) == "photo_avg2"
    assert fp.average_name(["photo_run1"]) is None                                  # one run: nothing to average


@pytest.mark.parametrize("change, message", [
    (dict(eval_=["G", "A"]), "eval_ids.txt에 함께"),
    (dict(excluded=["B"]), "excluded_from_training_ids.txt에 함께"),
    (dict(train=TRAIN + ["Q"]), "학습 모델에 없는 train 상품"),
    (dict(train=TRAIN[:4]), "교차 검증"),
    (dict(text=lambda i, r: "" if i == "C" else "t"), "비었거나"),
])
def test_bad_photo_folders(tmp_path, change, message):
    args = {"train": TRAIN, "eval_": ["G"], "excluded": [], **change}
    folder = photo_folder(tmp_path / "p", **args)
    with pytest.raises(fp.ee.UsageError, match=message):
        fp.read_photo(folder, set(TRAIN) | {"G"})


def test_photo_files_must_follow_the_id_lists(tmp_path):
    folder = photo_folder(tmp_path / "p", TRAIN, ["G"])
    (folder / "train_ids.txt").write_text("".join(i + "\n" for i in reversed(TRAIN)), encoding="utf-8")
    with pytest.raises(fp.ee.UsageError, match="순서까지"):
        fp.read_photo(folder, set(TRAIN))
    folder = photo_folder(tmp_path / "q", TRAIN, ["G"])
    (folder / "eval" / "photo_run3.jsonl").unlink()
    with pytest.raises(fp.ee.UsageError, match="같지 않거나"):
        fp.read_photo(folder, set(TRAIN))
    (folder / "train_ids.txt").unlink()
    with pytest.raises(fp.ee.UsageError, match="train_ids.txt이 없습니다"):
        fp.read_photo(folder, set(TRAIN))


# ---------------------------------------------------------------- the whole export on a toy run

@pytest.fixture
def toy(tmp_path, monkeypatch):
    """A toy run with export/, a photo folder (train items 0-5, eval items 6, 7 and one unknown), and a fake encoder:
    "photo <item row> <run>" -> the item's model vector times a fixed matrix, plus a run-dependent offset."""
    for name in ("scipy", "torch", "torch_scatter", "torch_geometric", "tensorboard", "transformers"):
        pytest.importorskip(name)
    from test_export_text_vectors import ITEM_IDS, trained
    _, run = trained(tmp_path)
    assert fp.ee.main([str(run), "--device", "cpu"]) == 0
    items = fp.ee.read_vectors(run / "export" / "item_emb.f32", len(ITEM_IDS))
    a = np.random.default_rng(5).normal(size=(items.shape[1], 12))
    calls = []

    def fake(settings, texts, device, log):
        calls.append(list(texts))
        out = []
        for t in texts:
            _, row, r = t.split()
            base = items[int(row)] if int(row) >= 0 else np.ones(items.shape[1])
            out.append(base @ a + 0.01 * int(r[-1]))
        return np.array(out, dtype=np.float32)
    monkeypatch.setattr(fp, "encode_texts", fake)
    monkeypatch.setattr(fp, "pick", lambda mse: int(np.argmin(mse)))        # six items: the edge check is tested above
    row = {i: n for n, i in enumerate(ITEM_IDS)}

    def text(i, r):
        return f"photo {row.get(i, -1)} {r}"
    folder = photo_folder(tmp_path / "photo", ITEM_IDS[:6], [ITEM_IDS[6], ITEM_IDS[7], "UNKNOWN"], ["X1", "X2"],
                          text=text)
    return run, folder, fake, calls


def test_export(toy):
    run, folder, fake, calls = toy
    assert fp.main([str(run), "--photo", str(folder), "--device", "cpu"]) == 0
    out = run / fp.OUT
    names = [f"eval_{r}.f32" for r in RUNS] + ["eval_photo_avg3.f32", fp.IDS, fp.WEIGHTS, "eval_photo_avg3_ids.txt"]
    assert sorted(p.name for p in out.iterdir()) == sorted([*names, "manifest.json"])

    # the train texts were encoded first, in one call; then each eval run
    assert len(calls) == 4 and len(calls[0]) == 6 * 3 and all(len(c) == 3 for c in calls[1:])
    assert not any(t.split()[1] in ("6", "7", "-1") for t in calls[0])

    with np.load(out / fp.WEIGHTS) as z:
        w, b, alpha, encoder = z["w"], z["b"], float(z["alpha"]), json.loads(str(z["encoder"]))
    runs = []
    for r, texts in zip(RUNS, calls[1:4]):
        written = np.fromfile(out / f"eval_{r}.f32", dtype="<f4").reshape(3, -1)
        x = fake(None, texts, "cpu", None).astype(np.float64)
        assert np.allclose(written, x @ w.T.astype(np.float64) + b, atol=1e-5)
        runs.append(written.astype(np.float64))
    avg = np.fromfile(out / "eval_photo_avg3.f32", dtype="<f4").reshape(3, -1)
    assert np.allclose(avg, np.mean(runs, axis=0), atol=1e-6)                       # the runs' mean, row by row
    assert not np.allclose(avg, runs[0], atol=1e-4)                                 # the runs differ (fake offsets)
    assert (out / fp.IDS).read_text(encoding="utf-8").splitlines() == (folder / "eval_ids.txt").read_text().splitlines()
    assert (out / "eval_photo_avg3_ids.txt").read_bytes() == (out / fp.IDS).read_bytes()
    assert encoder["model"] == "toy/encoder" and "batch_size" not in encoder

    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert (m["modelVersion"], m["dim"], m["normalized"], m["score"]) == (run.name, w.shape[0], False, "dot")
    assert m["eval"]["rows"] == 3 and m["eval"]["inModel"] == 2 and m["eval"]["runs"] == {r: f"eval_{r}.f32" for r in RUNS}
    average = m["eval"]["average"]
    assert (average["file"], average["ids"], average["of"]) == ("eval_photo_avg3.f32", "eval_photo_avg3_ids.txt", list(RUNS))
    assert (m["fit"]["trainItems"], m["fit"]["trainPairs"], m["fit"]["excludedItems"]) == (6, 18, 2)
    assert m["fit"]["targetSha256"] == mp.file_hash(run / "export" / "item_emb.f32")
    assert m["projection"]["alpha"] == pytest.approx(alpha) == pytest.approx(m["crossValidation"]["best"]["alpha"])
    assert len(m["crossValidation"]["grid"]) == len(fp.ALPHAS)
    assert m["check"]["fromWeights"]["maxAbsDiff"] <= fp.TOLERANCE
    assert m["sha256"] == {n: mp.file_hash(out / n) for n in names}
    assert len(m["photo"]["sha256"]) == 3 + 2 * len(RUNS)
    assert m["photo"]["sha256"]["eval/photo_run2.jsonl"] == mp.file_hash(folder / "eval" / "photo_run2.jsonl")

    assert fp.main([str(run), "--photo", str(folder), "--device", "cpu"]) == 2          # only once


def test_export_with_one_run_and_no_excluded_list(toy):
    """The smallest photo folder: no average file (one run), and no excluded items."""
    run, folder, _, _ = toy
    (folder / "excluded_from_training_ids.txt").unlink()
    for part in ("train", "eval"):
        for r in RUNS[1:]:
            (folder / part / f"{r}.jsonl").unlink()
    assert fp.main([str(run), "--photo", str(folder), "--device", "cpu"]) == 0
    out = run / fp.OUT
    names = ["eval_photo_run1.f32", fp.IDS, fp.WEIGHTS]
    assert sorted(p.name for p in out.iterdir()) == sorted([*names, "manifest.json"])
    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert m["eval"]["average"] is None and m["eval"]["runs"] == {"photo_run1": "eval_photo_run1.f32"}
    assert (m["fit"]["trainItems"], m["fit"]["trainPairs"], m["fit"]["excludedItems"]) == (6, 6, 0)
    assert sorted(m["photo"]["sha256"]) == ["eval/photo_run1.jsonl", "eval_ids.txt", "train/photo_run1.jsonl",
                                            "train_ids.txt"]
    assert m["sha256"] == {n: mp.file_hash(out / n) for n in names}


def test_eval_texts_do_not_change_the_projector(toy):
    run, folder, _, _ = toy
    assert fp.main([str(run), "--photo", str(folder), "--device", "cpu"]) == 0
    with np.load(run / fp.OUT / fp.WEIGHTS) as z:
        first = (z["w"].copy(), z["b"].copy(), float(z["alpha"]))
    shutil.rmtree(run / fp.OUT)
    for r in RUNS:                                     # other eval texts: the same items, other vectors
        f = folder / "eval" / f"{r}.jsonl"
        rows = [json.loads(line) for line in f.read_text().splitlines()]
        f.write_text("".join(json.dumps({**x, "text": f"photo 0 {r}"}) + "\n" for x in rows), encoding="utf-8")
    assert fp.main([str(run), "--photo", str(folder), "--device", "cpu"]) == 0
    with np.load(run / fp.OUT / fp.WEIGHTS) as z:
        assert np.array_equal(z["w"], first[0]) and np.array_equal(z["b"], first[1]) and float(z["alpha"]) == first[2]


def test_export_needs_an_unchanged_export_folder(toy, capsys):
    run, folder, _, _ = toy
    vectors = run / "export" / "item_emb.f32"
    data = bytearray(vectors.read_bytes())
    data[0] ^= 1
    vectors.write_bytes(bytes(data))
    assert fp.main([str(run), "--photo", str(folder), "--device", "cpu"]) == 3
    assert "내보낸 뒤 바뀌었습니다" in capsys.readouterr().out
    shutil.rmtree(run / "export")
    assert fp.main([str(run), "--photo", str(folder), "--device", "cpu"]) == 2
    assert not (run / fp.OUT).exists() and not (run / f".{fp.OUT}.tmp").exists()
