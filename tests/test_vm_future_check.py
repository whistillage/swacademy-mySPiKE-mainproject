"""tools/vm_future_check.py (vehicle_market rolling design 4.5): the date and number patterns, and a run on a fake
folder whose profiles are finished."""

import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import make_profiles as mp  # noqa: E402
import vm_future_check as fc  # noqa: E402

CUT = fc.vm.quarter_index("2025Q3")


def dates(text: str) -> list:
    return [(text[s:e], fc.period_name(p)) for s, e, p, _ in fc.find_dates(text)]


def texts(flags: dict, flag: str) -> list:
    return [f["text"] for f in flags[flag]]


# ---------------------------------------------------------------- patterns

def test_find_dates():
    text = ("In 2025Q4 and Q1 2026, the fourth quarter of 2025, h2 2025, the second half of 2024, 2026-H1, "
            "September 2025, Jan. 5, 2026, 2025-08, Q3-2024 and 2024.")
    assert dates(text) == [("2025Q4", "2025Q4"), ("Q1 2026", "2026Q1"), ("fourth quarter of 2025", "2025Q4"),
                           ("h2 2025", "2025Q3~2025Q4"), ("second half of 2024", "2024Q3~2024Q4"),
                           ("2026-H1", "2026Q1~2026Q2"), ("September 2025", "2025Q3"), ("Jan. 5, 2026", "2026Q1"),
                           ("2025-08", "2025Q3"), ("Q3-2024", "2024Q3"), ("2024", "2024Q1~2024Q4")]
    assert dates("Market profile: 12025 units, model 2025X, may grow") == []


def test_find_numbers():
    text = "Up 12.5% to 1,200 units in 2024; 2nd place, Q3 and H1 left out; v8 too; 3 brands, 0.4."
    values = [v for _, _, v in fc.find_numbers(text, fc.find_dates(text))]
    assert values == [12.5, 1200.0, 3.0, 0.4]


def test_check_flags():
    given = "Signals: 2025Q1 tariff 12.5% on 1,200 units. Planned for 2026Q1."
    out = ("In 2025 the share was 12.5% and 1200 units; 2026Q1 is planned; by 2025Q4 it grows 3 times; 2nd place; "
           "H2 2025 strong; 2024 base; more in 2027.")
    f = fc.check(out, given, CUT)
    assert texts(f, "after") == ["2025Q4", "H2 2025", "2027"]      # H2 2025 starts with the cut's quarter
    assert texts(f, "in_input") == ["2025", "2026Q1"]                # 2025: the input has 2025Q1
    assert texts(f, "spans") == [] and texts(f, "numbers") == ["3"]
    assert f["after"][0] == {"text": "2025Q4", "period": "2025Q4",          # 40 characters on each side
                             "snippet": "…% and 1200 units; 2026Q1 is planned; by 2025Q4 it grows 3 times; 2nd place; "
                                        "H2 2025 st…"}

    f = fc.check("Growth through 2025 and the first half of 2025.", "Signals of 2024Q4.", CUT)
    assert texts(f, "spans") == ["2025"] and texts(f, "after") == [] and texts(f, "numbers") == []
    # the first half of 2025 ends before the cut: not counted


# ---------------------------------------------------------------- the tool

ITEMS = ["Item zero made in 2024.", "Item one, launched 2026.", "Item two.", "Item three.", "Item four."]
USERS = ["Market profile: AA.\nMarket signals by quarter:\n- 2025Q2: quiet.\nUser's interacted items are:\nItem zero",
         "Market profile: BB.\nUser's interacted items are:\nItem one", "User's interacted items are:\nItem two"]
COLD = ["Market profile: XX.", "Market signals by quarter:\n- 2025Q1: loud."]


def write_jsonl(path: Path, rows: list):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def make_folder(tmp_path: Path, cold=True) -> Path:
    """A folder with rolling.json (cut 2025Q3) and profile/v1_vm-recent: item and user stages done; with cold/."""
    folder = tmp_path / "vehicle_market_v2_main_c2025q3"
    folder.mkdir()
    (folder / "rolling.json").write_text(json.dumps({"cut": "2025Q3"}), encoding="utf-8")
    prof = folder / "profile" / "v1_vm-recent"
    meta = {"stages": {}}
    outputs = {"item": ["A 2024 item.", "Launched in 2026 with 7 trims.", "Item two.", "Item three.", "Item four."],
               "user": ["AA likes quiet 2025Q2 markets.", "BB, 2025 growth.", "Item two buyers."]}
    for kind, inputs in (("item", ITEMS), ("user", USERS)):
        for stage, texts_ in (("raw", inputs), ("llm", outputs[kind])):
            path = prof / stage / f"{kind}_{stage}_profiles.jsonl"
            write_jsonl(path, [{f"{kind}_idx": i, f"{kind}_id": f"{kind[0].upper()}{i}", "text": t}
                               for i, t in enumerate(texts_)])
            meta["stages"][f"{kind}_{stage}"] = {"status": "done", "output": mp.file_hash(path)}
    (prof / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    if cold:
        ids = ["MKT_XX_2025Q3", "MKT_YY_2025Q3"]
        write_jsonl(prof / "cold" / "raw_profiles.jsonl",
                    [{"cold_idx": k, "target_id": t, "text": x} for k, (t, x) in enumerate(zip(ids, COLD))])
        write_jsonl(prof / "cold" / "llm_profiles.jsonl",
                    [{"cold_idx": 0, "target_id": ids[0], "text": "XX imports 42 models."},
                     {"cold_idx": 1, "target_id": ids[1], "text": "YY was loud in 2025Q1."}])
        (prof / "cold" / "meta.json").write_text(json.dumps(
            {"llm": {"status": "done", "output": mp.file_hash(prof / "cold" / "llm_profiles.jsonl")}}), encoding="utf-8")
    return folder


def check_cli(folder: Path, *extra) -> int:
    return fc.main([str(folder), "--profile", "v1_vm-recent", *extra])


def only_out(folder: Path) -> Path:
    [out] = list((folder / "profile" / "v1_vm-recent" / "future_check").iterdir())
    return out


def test_every_profile_checked(tmp_path, capsys):
    folder = make_folder(tmp_path)
    assert check_cli(folder, "--n", "5") == 0                     # n at or above the counts: every profile
    out = only_out(folder)
    assert sorted(p.name for p in out.iterdir()) == ["check.json", "check.md"]
    rec = json.loads((out / "check.json").read_text(encoding="utf-8"))
    assert (rec["cut"], rec["n"], rec["seed"]) == ("2025Q3", 5, 0)
    assert rec["picked"] == {"item": ["I0", "I1", "I2", "I3", "I4"], "user": ["U0", "U1", "U2"],
                             "cold": ["MKT_XX_2025Q3", "MKT_YY_2025Q3"]}
    flags = {kind: {p["id"]: p["flags"] for p in ps} for kind, ps in rec["profiles"].items()}
    assert texts(flags["item"]["I1"], "after") == [] and texts(flags["item"]["I1"], "in_input") == ["2026"]
    assert texts(flags["item"]["I1"], "numbers") == ["7"]
    assert texts(flags["user"]["U1"], "spans") == ["2025"]          # BB's input names no 2025
    assert texts(flags["user"]["U0"], "in_input") == [] and texts(flags["cold"]["MKT_YY_2025Q3"], "in_input") == []
    assert texts(flags["cold"]["MKT_XX_2025Q3"], "numbers") == ["42"]
    assert rec["counts"]["item"] == {"profiles": 5, "with_after": 0, "with_spans": 0, "with_numbers": 1,
                                     "after": 0, "spans": 0, "in_input": 1, "numbers": 1}
    assert rec["counts"]["user"]["with_spans"] == 1 and rec["counts"]["cold"]["with_numbers"] == 1

    md = (out / "check.md").read_text(encoding="utf-8")
    assert "## 아이템 (5개)" in md and "## 사용자 (3개)" in md and "## 콜드 스타트 (2개)" in md
    assert "- 자르기에 걸친 기간: `2025` (2025Q1~2025Q4) — BB, 2025 growth." in md
    assert "- 입력에 없는 숫자: `42` — XX imports 42 models." in md
    assert "Market profile: AA.\nMarket signals by quarter:\n- 2025Q2: quiet.\n````" in md   # the user's context only
    assert "User's interacted items are:" not in md
    printed = capsys.readouterr().out
    assert "사용자 3개: 자르기 이후 날짜 0개, 걸친 기간 1개, 입력에 없는 숫자 0개" in printed
    assert f"결과: {out / 'check.md'}" in printed


def test_picks_n_of_each_by_the_seed(tmp_path):
    folder = make_folder(tmp_path, cold=False)
    assert check_cli(folder, "--n", "2", "--seed", "7") == 0
    rec = json.loads((only_out(folder) / "check.json").read_text(encoding="utf-8"))
    rng = random.Random(7)
    assert rec["picked"] == {"item": [f"I{i}" for i in sorted(rng.sample(range(5), 2))],
                             "user": [f"U{i}" for i in sorted(rng.sample(range(3), 2))]}   # no cold/: no cold kind


def test_unfinished_profiles_and_bad_use(tmp_path, capsys):
    folder = make_folder(tmp_path)
    prof = folder / "profile" / "v1_vm-recent"
    meta = json.loads((prof / "meta.json").read_text(encoding="utf-8"))
    del meta["stages"]["user_llm"]
    (prof / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    assert check_cli(folder) == 3
    assert "user_llm 단계가 끝나지 않았습니다" in capsys.readouterr().out

    assert check_cli(folder, "--n", "0") == 2
    (folder / "rolling.json").unlink()
    assert check_cli(folder) == 2
    assert "rolling.json 없음" in capsys.readouterr().out
    assert not (prof / "future_check").exists()
