"""tools/vm_rolling_run.py (vehicle_market rolling design 2.2, 2.3, ch. 6). Training, the pick of history and epochs,
the cold-start scores and the collected files run for real on two toy folders (cut 2025Q3 for run 1, 2025Q4 for
run 2) on the CPU; the folder steps (data tool, prep, LLM profiles, encoder) are checked for their arguments only.
Skipped without the training packages (requirements-gpu.txt)."""

import dataclasses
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
from test_train import DAY, T0, TOY, write_candidates, write_config, write_interactions  # noqa: E402
from test_vm_scores import CANDIDATES, Cold  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import vm_rolling_run as rr  # noqa: E402
import vm_scores as vs  # noqa: E402

BASE = {**TOY, "topk": [10, 20], "epochs": 4, "patience": 2}


def spread(u, k):                     # train items 400 days apart: the last 8 quarters (700 days) keep two of three
    return T0 + k * 400 * DAY


@pytest.fixture
def toy(tmp_path, monkeypatch):
    """Two toy folders as prepare leaves them, a context that maps (main, 2025Q3) and (main, 2025Q4) to them, and
    prepare replaced by a recorder."""
    first, second = Cold(tmp_path / "c2025q3"), Cold(tmp_path / "c2025q4")
    write_candidates(first.domain / "eval" / "c2025Q3.csv",
                     [(u, t.replace("2025Q4", "2025Q3"), i, a) for u, t, i, a in CANDIDATES])
    for c in (first, second):
        write_interactions(c.ours, spread)
    folders = {("main", "2025Q3"): first.domain, ("main", "2025Q4"): second.domain}
    ctx = rr.Context(src=tmp_path / "src", results=tmp_path / "results", encoder=Path("enc.json"), device="cpu",
                     log=lambda message: None)
    ctx.folder = lambda variant, cut: folders[(variant, cut)]
    prepared = []

    def prepare(ctx, variant, cut, profile, future_check=False):
        prepared.append((variant, cut, profile, future_check))
        return ctx.folder(variant, cut)
    monkeypatch.setattr(rr, "prepare", prepare)
    base = write_config(tmp_path / "base.json", BASE)
    return ctx, base, first, second, prepared


EXP = rr.Experiment("t", "toy", {}, "text", "main", "main", quarters=("2025Q4",), similar=True, score=False)


def train_dirs(*colds) -> set:
    return {p for c in colds for p in (c.domain / "train").iterdir()}


def test_one_quarter(toy):
    ctx, base, first, second, prepared = toy
    record = rr.run_experiment(ctx, EXP, base)
    assert prepared == [("main", "2025Q3", "toy", False), ("main", "2025Q4", "toy", False)]

    [q] = record["quarters"]
    assert (q["quarter"], q["validated_on"], q["run1_folder"]) == ("2025Q4", "2025Q3", str(first.domain))
    for history, days in rr.HISTORY.items():
        run = Path(q["run1"][history]["run"])
        meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
        assert run.parent.parent == first.domain and meta["config_file"] == f"t-r1-{history}.json"
        assert (meta["config"]["valid"], meta["config"].get("history_days", 0)) == ("candidates", days)
        assert meta["candidates"]["file"] == str(first.domain / "eval" / "c2025Q3.csv")
        assert q["run1"][history]["valid"] == meta["valid"]["recall@10"]
        assert q["run1"][history]["best_epoch"] == meta["best_epoch"]
    assert q["run1"]["last8"]["history"]["pairs_kept"] == 12               # 18 train pairs, the oldest 6 out
    valid = {h: q["run1"][h]["valid"] for h in rr.HISTORY}
    assert q["picked"] == ("last8" if valid["last8"] > valid["all"] else "all")
    assert q["epochs"] == q["run1"][q["picked"]]["best_epoch"] + 1

    run2 = Path(q["run2"]["run"])
    meta = json.loads((run2 / "meta.json").read_text(encoding="utf-8"))
    assert run2.parent.parent == second.domain and meta["config_file"] == f"t-r2-{q['picked']}-e{q['epochs']}.json"
    assert (meta["config"]["valid"], meta["config"]["epochs"], meta["epochs_run"], meta["valid"]) == \
        ("none", q["epochs"], q["epochs"], None)
    assert meta["config"].get("history_days", 0) == rr.HISTORY[q["picked"]]
    assert meta["candidates"]["file"] == str(second.domain / "eval" / "c2025Q4.csv")
    assert (run2 / vs.COLD_SCORES).is_file() and q["cold"]["text"]["status"] == "done"

    folder = ctx.results / "t"
    assert sorted(p.name for p in (folder / "configs").iterdir()) == sorted(
        ["t-r1-all.json", "t-r1-last8.json", f"t-r2-{q['picked']}-e{q['epochs']}.json"])
    for name, cold in (("recommendations_eval.csv", "text"), ("recommendations_eval_similar.csv", "similar")):
        collected = json.loads((folder / name).with_suffix(".json").read_text(encoding="utf-8"))
        assert (collected["cold"], [r["run"] for r in collected["runs"]]) == (cold, [str(run2)])
        assert record["files"][cold] == {"file": str(folder / name), "sha256": mp.file_hash(folder / name)}
    saved = json.loads((folder / rr.RECORD).read_text(encoding="utf-8"))
    assert saved["quarters"] == record["quarters"] and saved["base_config"]["sha256"] == mp.file_hash(base)

    before = train_dirs(first, second)                                     # the same command again: nothing new
    again = rr.run_experiment(ctx, EXP, base)
    assert train_dirs(first, second) == before and again["quarters"] == record["quarters"]


@pytest.mark.parametrize("all_, last8, picked", [(0.2, 0.3, "last8"), (0.3, 0.2, "all"), (0.25, 0.25, "all")])
def test_pick_history(all_, last8, picked):
    assert rr.pick_history({"all": {"valid": all_}, "last8": {"valid": last8}}) == picked


def test_a_changed_base_config_does_not_mix(toy):
    ctx, base, *_ = toy
    rr.run_experiment(ctx, EXP, base)
    write_config(base, {**BASE, "lr": 0.001})
    with pytest.raises(mp.TrackingError, match="이미 있는데 지금 만든 것과 다릅니다"):
        rr.run_experiment(ctx, EXP, base)


def test_some_quarters_only(toy):
    ctx, base, *_ = toy
    two = rr.Experiment("u", "toy", {"kg": False}, "text", "main", "main", quarters=("2025Q4", "2026Q1"), score=False)
    record = rr.run_experiment(ctx, two, base, quarters=("2025Q4",))
    assert len(record["quarters"]) == 1 and "files" not in record and not (ctx.results / "u" / two.out_file).exists()
    run2 = Path(record["quarters"][0]["run2"]["run"])
    assert json.loads((run2 / "meta.json").read_text(encoding="utf-8"))["config"]["kg"] is False   # the experiment's keys


@pytest.mark.parametrize("cfg, quarters, message", [
    ({**BASE, "topk": [20, 10]}, None, "topk 첫 값이 10"),
    (BASE, ("2026Q1",), "t의 분기는 2025Q4"),
])
def test_bad_runs(toy, cfg, quarters, message):
    ctx, base, *_ = toy
    write_config(base, cfg)
    with pytest.raises(ValueError, match=message):
        rr.run_experiment(ctx, EXP, base, quarters)


def test_collected_and_scored_files_are_not_overwritten(toy, tmp_path):
    ctx, base, *_ = toy
    record = rr.run_experiment(ctx, EXP, base)
    out = Path(record["files"]["text"]["file"])
    with pytest.raises(mp.TrackingError, match="다른 학습으로 만든 파일"):
        rr.collect_once(ctx, [Path(record["quarters"][0]["run1"]["all"]["run"])], "text", out)
    score = tmp_path / "score"
    score.mkdir()
    with pytest.raises(mp.TrackingError, match="채점한 것이 아닙니다"):
        rr.score_once(ctx, out, score)
    (score / "score_eval.json").write_text(json.dumps({"input": {"sha256": mp.file_hash(out)}}), encoding="utf-8")
    rr.score_once(ctx, out, score)                                         # done: skipped, nothing run


def test_trial(toy, tmp_path, monkeypatch):
    """Design 5.1 on the toy: run 1 of cut 2025Q3 with each setting, the winner by valid Recall@10."""
    ctx, base, first, second, prepared = toy
    monkeypatch.setattr(rr, "TRIAL", dataclasses.replace(rr.TRIAL, profile="toy"))
    monkeypatch.setattr(rr, "TRIAL_GRID", [(4, 1e-4), (2, 1e-3)])
    small = write_config(tmp_path / "small.json", {**BASE, "batch_size": 8, "mae_msize": 1})
    record = rr.run_trial(ctx, base, small)
    assert prepared == [("main", "2025Q3", "toy", True)]

    expected = [("trial-b4-lr1e-4.json", base, 4, 1e-4, 2), ("trial-b2-lr1e-3.json", base, 2, 1e-3, 2),
                ("trial-small.json", small, 8, 1e-4, 1)]
    assert [(s["config"], s["from"]["file"], s["batch_size"], s["lr"], s["mae_msize"]) for s in record["settings"]] \
        == [(c, str(p), b, lr, m) for c, p, b, lr, m in expected]
    for s in record["settings"]:
        meta = json.loads((Path(s["run"]) / "meta.json").read_text(encoding="utf-8"))
        assert Path(s["run"]).parent.parent == first.domain and meta["config_file"] == s["config"]
        assert (meta["config"]["valid"], meta["config"].get("history_days", 0)) == ("candidates", 0)
        assert meta["candidates"]["file"] == str(first.domain / "eval" / "c2025Q3.csv")
        assert (s["valid"], s["best_epoch"]) == (meta["valid"], meta["best_epoch"])
    scores = [s["valid"]["recall@10"] for s in record["settings"]]
    assert record["best"] == record["settings"][scores.index(max(scores))]["config"]     # equal: the earlier
    saved = json.loads((ctx.results / "trial" / rr.RECORD).read_text(encoding="utf-8"))
    assert saved["settings"] == record["settings"] and saved["best"] == record["best"]

    before = train_dirs(first)                                             # the same command again: nothing new
    assert rr.run_trial(ctx, base, small)["settings"] == record["settings"] and train_dirs(first) == before


def test_trial_command(monkeypatch):
    called = []
    monkeypatch.setattr(rr, "run_trial", lambda ctx, base, small: called.append((ctx.device, base, small)))
    assert rr.main(["trial", "--device", "cpu"]) == 0
    assert called == [("cpu", rr.TRAIN_CONFIGS / "spike.json", rr.TRAIN_CONFIGS / "spike-small.json")]
    for name in ("spike.json", "spike-small.json"):                       # the repo configs pass the topk check
        rr.load_base(rr.TRAIN_CONFIGS / name)


@pytest.mark.parametrize("lr, name", [(1e-4, "1e-4"), (1e-3, "1e-3"), (0.0005, "5e-4")])
def test_lr_name(lr, name):
    assert rr.lr_name(lr) == name


def test_experiments():
    """Design 3.5 and 5.8."""
    e = rr.EXPERIMENTS
    assert sorted(e) == ["main", "nofta", "nokg", "nomkt", "norev", "ops", "qtr", "textoff"]
    assert all(x.quarters == ("2025Q4", "2026Q1", "2026Q2", "2026Q3") for n, x in e.items() if n != "ops")
    assert (e["ops"].quarters, e["ops"].run1_variant, e["ops"].run2_variant, e["ops"].score) == (("2026Q4",), "main", "ops", False)
    assert e["nokg"].train == {"kg": False} and e["nokg"].profile == "vm-nokg" and e["norev"].profile == "vm-norev"
    assert e["textoff"].train == {"text_rho": 0.0, "align_coef": 0.0} and e["textoff"].cold == "similar"
    assert [n for n, x in e.items() if x.similar] == [n for n, x in e.items() if x.future_check] == ["main"]
    assert {n: x.run1_variant for n, x in e.items()} == {"main": "main", "norev": "main", "nokg": "main", "nomkt": "nomkt",
                                                         "nofta": "nofta", "textoff": "main", "qtr": "qtr", "ops": "main"}
    for x in e.values():
        assert rr.PROFILE_CONFIGS.joinpath(f"{x.profile}.json").is_file()


# ---------------------------------------------------------------- step 1: the folder steps' arguments

def test_prepare_calls_each_step(tmp_path, monkeypatch):
    calls = []
    for module, name in ((rr.rd, "rd"), (rr.pp, "pp"), (rr.mp, "mp"), (rr.me, "me"), (rr.cp, "cp"), (rr.fc, "fc")):
        monkeypatch.setattr(module, "main", lambda argv, name=name: calls.append((name, argv)) or 0)
    monkeypatch.setattr(rr, "check_prep", lambda folder: False)
    ctx = rr.Context(src=tmp_path / "src", log=lambda message: None)
    folder = rr.prepare(ctx, "main", "2025Q3", "vm-recent", future_check=True)
    assert folder == tmp_path / "vehicle_market_v2_main_c2025q3"
    config, enc = str(rr.PROFILE_CONFIGS / "vm-recent.json"), str(rr.ENCODER)
    assert calls == [
        ("rd", [str(tmp_path / "src"), "--variant", "main", "--cut", "2025Q3", "--out", str(folder)]),
        ("pp", [str(folder), "--version", "v1", "--no-split"]),
        ("mp", [str(folder), "--prep", "v1", "--config", config, "--stage", "all", "--domain-file", "vehicle_market_v2"]),
        ("me", [str(folder), "--profile", "v1_vm-recent", "--config", enc]),
        ("cp", [str(folder), "--prep", "v1", "--config", config, "--encoder", enc, "--domain-file", "vehicle_market_v2"]),
        ("fc", [str(folder), "--profile", "v1_vm-recent"])]

    calls.clear()                                       # nomkt: an empty market context gets the fixed profile
    nomkt = rr.prepare(ctx, "nomkt", "2025Q3", "vm-recent")
    assert [argv for name, argv in calls if name == "cp"] == [
        [str(nomkt), "--prep", "v1", "--config", config, "--encoder", enc, "--domain-file", "vehicle_market_v2",
         "--empty-context", rr.EMPTY_CONTEXT]]

    calls.clear()
    (folder / "profile" / "v1_vm-recent" / "future_check").mkdir(parents=True)   # the folder and the check are there
    monkeypatch.setattr(rr.mp, "main", lambda argv: 4)                   # an LLM stage left some entities
    with pytest.raises(rr.StepFailed) as e:
        rr.prepare(ctx, "main", "2025Q3", "vm-recent", future_check=True)
    assert (e.value.step, e.value.code) == ("프로필", 4) and [c[0] for c in calls] == ["pp"]


def test_check_prep(tmp_path):
    folder = tmp_path / "f"
    (folder / "raw").mkdir(parents=True)
    for name in rr.vd.FILES:
        (folder / "raw" / name).write_text(name, encoding="utf-8")
    assert rr.check_prep(folder) is False
    meta = folder / "prep" / "v1" / "meta.json"
    meta.parent.mkdir(parents=True)
    hashes = {n: rr.pp.file_hash(folder / "raw" / n) for n in rr.vd.FILES}
    meta.write_text(json.dumps({"input_hash": hashes, "config": {"split": None}}), encoding="utf-8")
    assert rr.check_prep(folder) is True
    meta.write_text(json.dumps({"input_hash": hashes, "config": {"split": [0.7, 0.1, 0.2]}}), encoding="utf-8")
    with pytest.raises(mp.TrackingError, match="나누지 않고 만든 prep이 아닙니다"):
        rr.check_prep(folder)
