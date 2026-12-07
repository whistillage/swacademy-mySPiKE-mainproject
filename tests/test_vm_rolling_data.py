"""tools/vm_rolling_data.py (vehicle_market rolling design chapter 3) on a tiny fake delivery.

Markets AA, BB (warm), CC (cold start), DD (market_mix only, no data from 2024Q1 on). Quarters 2023Q1 - 2024Q2.
BB has only 3 items in 2024Q1, below the user filter, so its quarter user of 2023Q4 stands in (design 3.2).
"""

import csv
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import vm_rolling_data as vm  # noqa: E402
from dataset_fixtures import write_raw  # noqa: E402

QUARTERS = ["2023Q1", "2023Q2", "2023Q3", "2023Q4", "2024Q1", "2024Q2"]
ITEMS = [f"I{k}" for k in range(1, 9)]
GREW = {("AA", "2024Q2", "I1"), ("AA", "2024Q2", "I6"), ("BB", "2024Q2", "I3"), ("CC", "2024Q2", "I2"),
        ("DD", "2023Q4", "I1")}
EMPTY_SIGNAL = {("AA", "2023Q3")}


def quarter_end(q: str) -> int:
    """The delivery's timestamp: the quarter's last day, 00:00 UTC."""
    y, n = int(q[:4]), int(q[-1])
    first_next = datetime(y + (n == 4), n % 4 * 3 + 1, 1, tzinfo=timezone.utc)
    return int((first_next - timedelta(days=1)).timestamp())


def profile_text(m: str, q: str) -> str:
    return f"Market profile: {m} is a test market ({q[:4]})."


def user_items(m: str, q: str) -> list:
    if m == "DD":
        return []
    if m == "BB" and q == "2024Q1":
        return ["I1", "I2", "I3"]
    k = QUARTERS.index(q)
    return [ITEMS[(k + j) % 5] for j in range(5)]                       # 5 of I1 - I5


def interactions() -> list:
    rows = []
    for m in ("AA", "BB", "CC"):
        for q in QUARTERS:
            for j, i in enumerate(user_items(m, q)):
                text = f"In {m} during {q}, {i} grew."
                rows.append({"user_id": f"MKT_{m}_{q}", "item_id": i,
                             "review": f"{profile_text(m, q)} {text}" if j == 0 else text,
                             "timestamp": quarter_end(q)})
    return rows


def market_mix() -> str:
    lines = ["market,period,item_id,share,rank,grew"]
    for m in ("AA", "BB", "CC", "DD"):
        for q in QUARTERS:
            if m == "DD" and q >= "2024Q1":
                continue
            shares = {i: 0.05 for i in ITEMS[:5]}
            if m == "AA":
                shares["I6"] = 0.001 if q == "2023Q2" else 0.0     # exactly the threshold, once: a candidate
                shares["I7"] = 0.0009                               # always just below: never a candidate
            for r, (i, s) in enumerate(shares.items(), 1):
                lines.append(f"{m},{q},{i},{s},{r},{(m, q, i) in GREW}")
    return "\n".join(lines) + "\n"


def market_context() -> str:
    out = []
    for m in ("AA", "BB", "CC", "DD"):
        for q in QUARTERS:
            signal = "" if (m, q) in EMPTY_SIGNAL else f"Market signals this quarter: signal {m} {q}."
            out.append({"user_id": f"MKT_{m}_{q}", "market": m, "period": q, "profile_text": profile_text(m, q),
                        "context_text": signal, "n_signals": int(bool(signal))})
    buf = [",".join(out[0])]
    for r in out:
        buf.append(",".join(f'"{v}"' for v in r.values()))
    return "\n".join(buf) + "\n"


RAW = {
    "items.csv": "item_id,name\n" + "".join(f"{i},Item {i}\n" for i in ITEMS),
    "auxs.csv": "aux_id,name,aux_type\nA1,Type One,type\nA2,Type Two,type\nF1,Pact One,fta\n",
    "relations.csv": ("relation,head_type,tail_type,sentence,reverse_sentence\n"
                      "mk:isType,item,aux,{head} is of type {tails},{tail} is the type of {head}\n"
                      "mk:eligibleForFta,item,aux,{head} can use {tails},{tail} covers {head}\n"
                      "mk:ftaCovers,aux,aux,{head} covers {tails},{tail} is covered by {head}\n"),
    "kg.csv": ("head_type,head,relation,tail_type,tail\n"
               + "".join(f"item,{i},mk:isType,aux,{'A1' if k % 2 else 'A2'}\n" for k, i in enumerate(ITEMS, 1))
               + "item,I1,mk:eligibleForFta,aux,F1\nitem,I2,mk:eligibleForFta,aux,F1\naux,F1,mk:ftaCovers,aux,A1\n"),
}


def make_src(tmp_path: Path, rows=None, raw_changes=None) -> Path:
    src = tmp_path / "data" / "vehicle_market_v2"
    write_raw(src / "raw", {**RAW, "interactions.jsonl": rows if rows is not None else interactions(),
                            **(raw_changes or {})})
    meta = src / vm.META_DIR
    meta.mkdir(parents=True)
    (meta / "market_mix.csv").write_text(market_mix(), encoding="utf-8")
    (meta / "market_context.csv").write_text(market_context(), encoding="utf-8")
    (meta / "cold_start_markets.csv").write_text("market,n_periods,n_grew_eval,region\nCC,6,1,EU\n", encoding="utf-8")
    return src


def run(src: Path, variant: str, cut: str) -> Path:
    assert vm.main([str(src), "--variant", variant, "--cut", cut]) == 0
    return vm.default_out(src, variant, cut)


def jsonl(path: Path) -> list:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def read_csv(path: Path) -> list:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def eval_rows(out: Path, cut: str) -> dict:
    """target_id -> (user_id, [(item, answer)])"""
    by = {}
    for r in read_csv(out / "eval" / f"c{cut}.csv"):
        by.setdefault(r["target_id"], (r["user_id"], []))[1].append((r["item_id"], r["answer"]))
    return by


@pytest.fixture
def src(tmp_path):
    return make_src(tmp_path)


# ---------------------------------------------------------------- main

def test_main_folder(src):
    out = run(src, "main", "2024Q2")
    assert out.name == "vehicle_market_v2_main_c2024q2"
    assert sorted(p.name for p in out.iterdir()) == ["cold_context.csv", "eval", "raw", "rolling.json",
                                                     "user_context.csv"]
    assert not list(out.parent.glob(".*.tmp"))

    rows = jsonl(out / "raw" / "interactions.jsonl")
    assert {r["user_id"] for r in rows} == {"MKT_AA", "MKT_BB"}               # market users, CC left out
    assert all(r["timestamp"] < vm.quarter_start("2024Q2") for r in rows)
    source = [r for r in interactions() if r["user_id"][4:6] != "CC" and r["user_id"][-6:] < "2024Q2"]
    assert rows == [{**r, "user_id": r["user_id"][:6]} for r in source]       # same order, reviews untouched
    for name in ("items.csv", "auxs.csv", "kg.csv", "relations.csv"):
        assert (out / "raw" / name).read_bytes() == (src / "raw" / name).read_bytes()

    assert eval_rows(out, "2024Q2") == {
        "MKT_AA_2024Q2": ("MKT_AA", [("I1", "1"), ("I2", "0"), ("I3", "0"), ("I4", "0"), ("I5", "0"), ("I6", "1")]),
        "MKT_BB_2024Q2": ("MKT_BB", [("I1", "0"), ("I2", "0"), ("I3", "1"), ("I4", "0"), ("I5", "0")]),
        "MKT_CC_2024Q2": ("", [("I1", "0"), ("I2", "1"), ("I3", "0"), ("I4", "0"), ("I5", "0")]),
    }                                                    # DD: no data in 2024Q1; I7 below 0.1%; cold CC: no user

    rec = json.loads((out / "rolling.json").read_text(encoding="utf-8"))
    assert (rec["variant"], rec["cut"], rec["excluded_markets"], rec["cold_start_markets"]) == ("main", "2024Q2", ["CC"], ["CC"])
    assert rec["interactions"] == {"kept": len(source), "dropped": {"after_cut": 15, "cold_start_markets": 25}}
    assert rec["users"] == {"in_raw": 2, "after_user_filter": 2, "user_min": 5}
    e = rec["eval"]
    assert (e["targets"], e["targets_scored_by_model_user"], e["targets_without_model_user"], e["answers"],
            e["candidates"], e["markets_without_previous_quarter"], e["answers_known"]) == (3, 2, 1, 4, 16, 1, True)
    assert e["lags"] == ["2023Q2", "2023Q3", "2023Q4", "2024Q1"]
    assert rec["latest_timestamp"] == "2024-03-31 00:00:00 UTC" and rec["cut_start"] == "2024-04-01 00:00:00 UTC"
    assert set(rec["source"]["files"]) == {f"raw/{n}" for n in vm.vd.FILES} | {
        f"{vm.META_DIR.as_posix()}/{n}" for n in vm.META_FILES}


def test_user_context(src):
    out = run(src, "main", "2024Q2")
    ctx = {r["user_id"]: r["text"] for r in read_csv(out / "user_context.csv")}
    assert ctx["MKT_AA"] == ("Market profile: AA is a test market (2024).\n"       # the latest profile up to 2024Q1
                             "Market signals by quarter:\n"
                             "- 2023Q2: Market signals this quarter: signal AA 2023Q2.\n"   # 2023Q3 has none
                             "- 2023Q4: Market signals this quarter: signal AA 2023Q4.\n"
                             "- 2024Q1: Market signals this quarter: signal AA 2024Q1.")
    assert list(ctx) == ["MKT_AA", "MKT_BB"]


def test_cold_context(src):
    """Design 4.6: the targets without a model user get the market context as of the quarter before the cut."""
    out = run(src, "main", "2024Q2")
    assert read_csv(out / "cold_context.csv") == [{"target_id": "MKT_CC_2024Q2", "text": (
        "Market profile: CC is a test market (2024).\n"
        "Market signals by quarter:\n"
        + "".join(f"- {q}: Market signals this quarter: signal CC {q}.\n" for q in QUARTERS[1:5]))[:-1]}]
    rec = json.loads((out / "rolling.json").read_text(encoding="utf-8"))
    assert (rec["context"]["cold_targets"], rec["context"]["cold_empty"]) == (1, 0)

    ops = run(src, "ops", "2024Q3")                      # CC has a user here; DD has none (no 2024Q2 data)
    [dd] = read_csv(ops / "cold_context.csv")
    assert dd["target_id"] == "MKT_DD_2024Q3" and dd["text"].startswith("Market profile: DD is a test market (2024).\n")
    assert dd["text"].endswith("- 2024Q2: Market signals this quarter: signal DD 2024Q2.")    # context still there

    nomkt = run(src, "nomkt", "2024Q2")
    assert read_csv(nomkt / "cold_context.csv")[0]["text"].startswith("Market signals by quarter:\n")


def test_context_profile_outside_the_window():
    """The profile describes the market, so an older one holds; the signals stay in the 4-quarter window."""
    c = vm.Contexts([{"market": "XX", "period": "2022Q1", "profile_text": "Market profile: old.", "context_text": "s1"},
                     {"market": "XX", "period": "2023Q4", "profile_text": "", "context_text": "s2"}])
    assert c.text("XX", "2024Q1") == "Market profile: old.\nMarket signals by quarter:\n- 2023Q4: s2"
    assert c.text("XX", "2024Q1", with_profile=False) == "Market signals by quarter:\n- 2023Q4: s2"
    assert c.text("XX", "2021Q4") == "" and c.text("YY", "2024Q1") == ""


# ---------------------------------------------------------------- qtr (design 3.2)

def test_quarter_users_and_stand_in(src):
    out = run(src, "qtr", "2024Q2")
    users = {r["user_id"] for r in jsonl(out / "raw" / "interactions.jsonl")}
    assert users == {f"MKT_{m}_{q}" for m in ("AA", "BB") for q in QUARTERS[:5]}   # BB_2024Q1 kept for prep
    e = eval_rows(out, "2024Q2")
    assert (e["MKT_AA_2024Q2"][0], e["MKT_BB_2024Q2"][0], e["MKT_CC_2024Q2"][0]) == ("MKT_AA_2024Q1", "MKT_BB_2023Q4", "")
    rec = json.loads((out / "rolling.json").read_text(encoding="utf-8"))
    assert rec["eval"]["stand_in_users"] == 1 and rec["users"] == {"in_raw": 10, "after_user_filter": 9, "user_min": 5}
    ctx = {r["user_id"]: r["text"] for r in read_csv(out / "user_context.csv")}
    assert ctx["MKT_AA_2023Q2"].startswith("Market profile: AA is a test market (2023).\nMarket signals by quarter:\n"
                                           "- 2023Q1: Market signals this quarter: signal AA 2023Q1.\n")


# ---------------------------------------------------------------- nomkt, nofta (design 3.5)

def test_nomkt_cuts_the_market_profile(src):
    out = run(src, "nomkt", "2024Q2")
    rows = jsonl(out / "raw" / "interactions.jsonl")
    assert not any(vm.MARKET_PROFILE in r["review"] for r in rows)
    assert rows[0]["review"] == "In AA during 2023Q1, I1 grew."
    assert json.loads((out / "rolling.json").read_text(encoding="utf-8"))["nomkt"] == {"reviews_stripped": 10}
    ctx = {r["user_id"]: r["text"] for r in read_csv(out / "user_context.csv")}
    assert ctx["MKT_AA"].startswith("Market signals by quarter:\n")


def test_nomkt_stops_on_a_profile_text_elsewhere(tmp_path, capsys):
    rows = interactions()
    rows[1]["review"] += " Market profile: somewhere else."
    src = make_src(tmp_path, rows)
    assert vm.main([str(src), "--variant", "nomkt", "--cut", "2024Q2"]) == 3
    assert "다르게 들어 있습니다" in capsys.readouterr().out
    assert not vm.default_out(src, "nomkt", "2024Q2").exists() and not list(src.parent.glob(".*.tmp"))


def test_nofta_takes_the_fta_triples_out(src):
    out = run(src, "nofta", "2024Q2")
    kg = (out / "raw" / "kg.csv").read_text(encoding="utf-8")
    assert "eligibleForFta" not in kg and "ftaCovers" not in kg                 # F1's aux -> aux triple too
    assert set(kg.splitlines()) < set(RAW["kg.csv"].splitlines())               # kept lines keep their bytes
    assert "F1" not in (out / "raw" / "auxs.csv").read_text(encoding="utf-8")
    assert (out / "raw" / "relations.csv").read_text(encoding="utf-8").splitlines() == RAW["relations.csv"].splitlines()[:2]
    assert (out / "raw" / "items.csv").read_bytes() == (src / "raw" / "items.csv").read_bytes()
    rec = json.loads((out / "rolling.json").read_text(encoding="utf-8"))
    assert rec["nofta"] == {"kg_triples_removed": 3, "aux_removed": ["F1"],
                            "relations_removed": ["mk:eligibleForFta", "mk:ftaCovers"]}


# ---------------------------------------------------------------- ops (design 5.8)

def test_ops_keeps_cold_start_markets_and_has_no_answers(src):
    out = run(src, "ops", "2024Q3")
    assert {r["user_id"] for r in jsonl(out / "raw" / "interactions.jsonl")} == {"MKT_AA", "MKT_BB", "MKT_CC"}
    e = eval_rows(out, "2024Q3")
    assert sorted(e) == ["MKT_AA_2024Q3", "MKT_BB_2024Q3", "MKT_CC_2024Q3", "MKT_DD_2024Q3"]
    assert (e["MKT_CC_2024Q3"][0], e["MKT_DD_2024Q3"][0]) == ("MKT_CC", "")    # DD: no user, no 2024Q2 data
    assert all(a == "" for _, items in e.values() for _, a in items)
    rec = json.loads((out / "rolling.json").read_text(encoding="utf-8"))
    assert rec["excluded_markets"] == [] and rec["eval"]["answers_known"] is False
    assert rec["eval"]["markets_without_previous_quarter"] == 1


# ---------------------------------------------------------------- errors

def test_existing_output_and_bad_cut(src, capsys):
    run(src, "main", "2024Q2")
    assert vm.main([str(src), "--variant", "main", "--cut", "2024Q2"]) == 2
    assert vm.main([str(src), "--variant", "main", "--cut", "2024-2"]) == 2
    assert vm.main([str(src), "--variant", "main", "--cut", "2023Q4"]) == 2      # fewer than 4 quarters before it
    assert "4개보다 적습니다" in capsys.readouterr().out


def test_timestamp_at_the_cut_stops(tmp_path, capsys):
    rows = interactions()
    rows[0]["timestamp"] = vm.quarter_start("2024Q2")                         # a 2023Q1 row dated in 2024Q2
    src = make_src(tmp_path, rows)
    assert vm.main([str(src), "--variant", "main", "--cut", "2024Q2"]) == 3
    assert "이후 시각" in capsys.readouterr().out
    assert not vm.default_out(src, "main", "2024Q2").exists()


def test_validation_error_leaves_nothing(tmp_path, capsys):
    src = make_src(tmp_path, raw_changes={"kg.csv": RAW["kg.csv"].replace("item,I8,mk:isType,aux,A2\n", "")})
    assert vm.main([str(src), "--variant", "main", "--cut", "2024Q2"]) == 3
    assert "E_ITEM_NO_TRIPLE" in capsys.readouterr().out
    assert not vm.default_out(src, "main", "2024Q2").exists() and not list(src.parent.glob(".*.tmp"))
