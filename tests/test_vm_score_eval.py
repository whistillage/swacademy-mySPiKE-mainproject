"""tools/vm_score_eval.py (vehicle_market rolling design 5.7) on a copy of the data team's delivery
(data/vehicle_market_v2/spike_delivery), with their persist baseline written as a recommendations file. Needs their
packages: run in their environment,

    ~/venvs/vm_eval/bin/python -m pytest tests/test_vm_score_eval.py

and skipped elsewhere (the training environment has no python-dotenv, pycountry), or without the delivery."""

import csv
import shutil
import sys
from pathlib import Path

import pytest

for _name in ("pandas", "numpy", "yaml", "dotenv", "pycountry", "requests"):
    pytest.importorskip(_name)

ROOT = Path(__file__).resolve().parent.parent
DELIVERY = ROOT / "data" / "vehicle_market_v2" / "spike_delivery"
if not (DELIVERY / "eval" / "score_recommendations.py").is_file():
    pytest.skip(f"no delivery at {DELIVERY}", allow_module_level=True)

sys.path.insert(0, str(ROOT / "tools"))
import vm_score_eval as se  # noqa: E402

PERIODS = ["2025Q4", "2026Q1", "2026Q2", "2026Q3"]
COPY = ("eval", "src", "config.yaml", "data/spike/meta", "data/spike/results")


@pytest.fixture(scope="module")
def theirs(tmp_path_factory):
    """A copy of the delivery (their code, config, meta, results) and its Theirs."""
    root = tmp_path_factory.mktemp("delivery")
    for name in COPY:
        src = DELIVERY / name
        (shutil.copytree if src.is_dir() else shutil.copyfile)(src, root / name)
    (root / "data" / "interim").mkdir()
    shutil.rmtree(root / "eval" / "__pycache__", ignore_errors=True)
    shutil.rmtree(root / "src" / "__pycache__", ignore_errors=True)
    return se.Theirs(root)


@pytest.fixture(scope="module")
def persist(theirs, tmp_path_factory) -> Path:
    """Their persist baseline (score = s1) for the 4 rolling quarters, in our file format."""
    df = theirs.panel
    t = df[df.period.isin(PERIODS) & df.y_grew.notna()]
    path = tmp_path_factory.mktemp("rec") / "persist.csv"
    t.assign(user_id="MKT_" + t.market + "_" + t.period)[["user_id", "item_id", "s1"]].rename(
        columns={"s1": "score"}).to_csv(path, index=False)
    return path


def delivery_of(theirs) -> Path:
    return Path(theirs.fl.__file__).resolve().parent.parent


def results(theirs) -> list:
    return sorted(p.name for p in theirs.results.iterdir())


def read(path: Path) -> list:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def run(theirs, rec: Path, out: Path, name: str = "persist_file") -> int:
    return se.main([str(rec), "--out", str(out), "--name", name, "--delivery", str(delivery_of(theirs))])


def test_the_persist_baseline_gives_their_reported_numbers(theirs, persist, tmp_path):
    """Design 7.1: their persist baseline through our format and their script gives their rolling report:
    all answers Recall@5 0.130 (baseline_report.txt), 219 users."""
    before = results(theirs)
    out = tmp_path / "persist"
    assert run(theirs, persist, out) == 0
    assert results(theirs) == before                                    # their results/ as it was
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()) == sorted(
        [f"official/k{k}_{m}.{x}" for k in se.KS for m in se.MARKETS for x in ("txt", "csv")]
        + ["hk_tables.txt", "summary.csv", "score_eval.json"])
    [row] = [r for r in read(out / "official" / "k5_all.csv") if r["subset"] == "all"]
    assert (round(float(row["recall@5"]), 3), round(float(row["recall@10"]), 3), int(row["n_users"])) == (0.13, 0.268, 219)
    assert "persist_file   Recall@5 0.130" in (out / "official" / "k5_all.txt").read_text(encoding="utf-8")

    summary = read(out / "summary.csv")
    metrics = ("recall_k", "recall_10", "ndcg_10", "hit_k", "n_users")
    for r in summary:                     # a file of persist's scores ranks as persist does (ties by s1 too)
        if r["method"] == "persist_file":
            [twin] = [x for x in summary if x["method"] == "persist" and
                      all(x[c] == r[c] for c in ("candidates", "k", "markets", "subset"))]
            assert [r[c] for c in metrics] == [twin[c] for c in metrics]
    hk = [r for r in summary if r["candidates"] == "hyundai_kia" and r["k"] == "5" and r["markets"] == "all"
          and r["subset"] == "all" and r["method"] == "persist_file"]
    [everything] = [r for r in summary if r["candidates"] == "all" and r["k"] == "5" and r["markets"] == "all"
                    and r["subset"] == "all" and r["method"] == "persist_file"]
    assert len(hk) == 1 and int(hk[0]["n_users"]) <= 219 and hk[0]["recall_k"] != everything["recall_k"]
    assert "현대·기아 후보만 · k 5" in (out / "hk_tables.txt").read_text(encoding="utf-8")


def test_the_cut_keeps_only_hyundai_kia_candidates(theirs, persist):
    """Cut to every item: the official numbers. Cut to the Hyundai/Kia items: fewer candidates per user, the
    same as dropping the other items from the file and their panel."""
    _, none, users = theirs.score(persist, "p", 5, "all", None)
    _, every, users_every = theirs.score(persist, "p", 5, "all", set(theirs.panel.item_id))
    assert every == none and users_every == users
    _, hk, _ = theirs.score(persist, "p", 5, "all", theirs.items["hyundai_kia"])
    panel = theirs.panel
    kept = panel.item_id.isin(theirs.items["hyundai_kia"])
    theirs.panel = panel[kept]                                          # their steps on a panel of those items only
    try:
        _, by_hand, _ = theirs.score(persist, "p", 5, "all", None)
    finally:
        theirs.panel = panel
    assert hk == by_hand and 0 < kept.sum() < len(panel)


def test_a_file_without_the_cold_start_markets(theirs, persist, tmp_path):
    rows = read(persist)
    warm = tmp_path / "warm.csv"
    with open(warm, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["user_id", "item_id", "score"], lineterminator="\n")
        w.writeheader()
        w.writerows(r for r in rows if r["user_id"][4:6] not in theirs.cold)
    out = tmp_path / "out"
    assert run(theirs, warm, out) == 0
    record = se.json.loads((out / "score_eval.json").read_text(encoding="utf-8"))
    assert [(r["k"], r["markets"]) for r in record["runs"] if "skipped" in r] == [(5, "cold"), (10, "cold")]
    assert not (out / "official" / "k5_cold.csv").exists()


def test_their_results_file_is_never_overwritten(theirs, persist, tmp_path, capsys):
    mine = theirs.results / "spike_scores.csv"
    mine.write_text("theirs\n", encoding="utf-8")
    try:
        assert run(theirs, persist, tmp_path / "out") == 2
        assert "덮어쓰지 않습니다" in capsys.readouterr().out
        assert mine.read_text(encoding="utf-8") == "theirs\n" and not (tmp_path / "out").exists()
    finally:
        mine.unlink()


def test_their_script_failing(theirs, persist, tmp_path, capsys):
    script = delivery_of(theirs) / "eval" / "score_recommendations.py"
    text = script.read_text(encoding="utf-8")
    script.write_text("raise SystemExit('broken')\n", encoding="utf-8")
    try:
        assert run(theirs, persist, tmp_path / "out") == 3
        assert "구축팀 채점 스크립트가 실패했습니다" in capsys.readouterr().out
    finally:
        script.write_text(text, encoding="utf-8")
    assert not (tmp_path / "out").exists() and "spike_scores.csv" not in results(theirs)


def test_usage_errors(theirs, persist, tmp_path, capsys):
    assert run(theirs, tmp_path / "nope.csv", tmp_path / "out") == 2
    (tmp_path / "out").mkdir()
    assert run(theirs, persist, tmp_path / "out") == 2
    assert "이미 있습니다" in capsys.readouterr().out
