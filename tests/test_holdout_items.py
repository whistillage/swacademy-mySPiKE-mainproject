"""tools/holdout_items.py: a copy of a domain with some items taken out completely."""

import json
import sys
from pathlib import Path

import pytest

import preprocess as pp
from dataset_fixtures import write_raw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import holdout_items as hi  # noqa: E402

ITEMS = ["I1", "I2", "I3", "I4", "I5", "I6", "I7", "I8", "I9"]
NAMES = {i: f"Item {i[1]}" for i in ITEMS} | {"I2": '"Plate, ""big"" set"'}     # quoted, as the source has it
# U1-U4 buy I1-I6, U5 buys all, U6 buys 5 with I1: without I1 it has 4 (< 5), so prep removes it
BOUGHT = {f"U{u}": ITEMS[:6] for u in range(1, 5)} | {"U5": ITEMS, "U6": ["I1", "I5", "I6", "I7", "I8"]}
KG_ROWS = ([f"item,{i},in_category,aux,A1" for i in ITEMS[:8]]
           + ["item,I1,made_of,aux,A2",                     # A2 and made_of: only I1 uses them
              "aux,A2,similar_to,aux,A1",                   # goes with A2 (validation: E_KG_REF otherwise)
              "item,I1,pairs_with,item,I2", "item,I3,pairs_with,item,I1", "item,I3,pairs_with,item,I4",
              "item,I9,pairs_with,item,I1"])                # I9's only triple: I9 goes too (E_ITEM_NO_TRIPLE)
SOURCE = {
    "items.csv": "item_id,name\r\n" + "".join(f"{i},{NAMES[i]}\r\n" for i in ITEMS),
    "interactions.jsonl": [{"user_id": u, "item_id": i, "review": f"{u} on {i}."} for u, its in BOUGHT.items() for i in its],
    "auxs.csv": "aux_id,name,aux_type\nA1,Dinnerware,category\nA2,Oak,material\n",
    "relations.csv": ("relation,head_type,tail_type,sentence,reverse_sentence\n"
                      "in_category,item,aux,{head} is in {tails},{tail} includes {head}\n"
                      "made_of,item,aux,{head} is made of {tails},{tail} is used in {head}\n"
                      "similar_to,aux,aux,{head} is similar to {tails},{tail} is similar to {head}\n"
                      "pairs_with,item,item,{head} pairs with {tails},{tail} pairs with {head}\n"),
    "kg.csv": "head_type,head,relation,tail_type,tail\r\n" + "".join(r + "\r\n" for r in KG_ROWS),
}


def source(tmp_path: Path, ids=("I1",)):
    domain = tmp_path / "src"
    write_raw(domain / "raw", SOURCE)
    ids_file = tmp_path / "ids.txt"
    ids_file.write_text("".join(i + "\n" for i in ids), encoding="utf-8")
    return domain, ids_file


def text(path: Path) -> str:
    return path.read_bytes().decode("utf-8")


def test_takes_the_items_out_everywhere_and_keeps_the_other_bytes(tmp_path):
    domain, ids_file = source(tmp_path)
    out = tmp_path / "held"
    assert hi.main([str(domain), str(ids_file), str(out)]) == 0
    raw = out / "raw"
    assert sorted(p.name for p in out.iterdir()) == ["holdout_item_ids.txt", "holdout_manifest.json", "raw"]

    def without(name, lines):
        src = text(domain / "raw" / name)
        for line in lines:
            assert src.count(line) == 1
            src = src.replace(line, "")
        return src

    assert text(raw / "items.csv") == without("items.csv", ["I1,Item 1\r\n", "I9,Item 9\r\n"])
    assert text(raw / "kg.csv") == without("kg.csv", [
        "item,I1,in_category,aux,A1\r\n", "item,I1,made_of,aux,A2\r\n", "aux,A2,similar_to,aux,A1\r\n",
        "item,I1,pairs_with,item,I2\r\n", "item,I3,pairs_with,item,I1\r\n", "item,I9,pairs_with,item,I1\r\n"])
    gone_rows = [line for line in text(domain / "raw" / "interactions.jsonl").splitlines(keepends=True)
                 if json.loads(line)["item_id"] in ("I1", "I9")]
    assert len(gone_rows) == 7
    assert text(raw / "interactions.jsonl") == without("interactions.jsonl", gone_rows)
    assert text(raw / "auxs.csv") == without("auxs.csv", ["A2,Oak,material\n"])
    assert text(raw / "relations.csv") == without("relations.csv", [
        "made_of,item,aux,{head} is made of {tails},{tail} is used in {head}\n",
        "similar_to,aux,aux,{head} is similar to {tails},{tail} is similar to {head}\n"])

    m = json.loads(text(out / "holdout_manifest.json"))
    assert m["rows_taken_out"] == {"interactions.jsonl": 7, "items.csv": 2, "auxs.csv": 1, "kg.csv": 6, "relations.csv": 2}
    assert {k: v for k, v in m["also_taken_out"].items() if k != "note"} == {
        "items_left_in_no_triple": ["I9"], "aux_left_unlinked": ["A2"], "relations_left_unused": ["made_of", "similar_to"]}
    assert {k: v for k, v in m["left_for_prep"].items() if k != "note"} == {
        "users_losing_rows": 6, "users_under_min": 1, "user_min": 5}
    assert m["users"] == {"before": 6, "after": 6}
    assert m["ids"]["count"] == 1 and m["ids"]["hash"] == hi.sha256(ids_file)
    assert m["source_hash"] == {n: hi.sha256(domain / "raw" / n) for n in hi.SPEC_FILES}
    assert m["output_hash"] == {n: hi.sha256(raw / n) for n in hi.SPEC_FILES}
    assert text(out / "holdout_item_ids.txt") == "I1\n"


def test_the_new_domain_goes_through_prep(tmp_path):
    """Validation passes; preprocess.py removes only U6 (4 items left), nothing of the KG."""
    domain, ids_file = source(tmp_path)
    out = tmp_path / "held"
    assert hi.main([str(domain), str(ids_file), str(out)]) == 0
    assert pp.main([str(out), "--version", "v1"]) == 0
    meta = json.loads(text(out / "prep" / "v1" / "meta.json"))
    assert (meta["n_users"], meta["n_items"], meta["n_aux"], meta["n_relations"]) == (5, 7, 1, 2)
    assert {k: v for k, v in meta["stats"].items() if v and k != "split_pairs"} == \
        {"users_removed": 1, "pairs_removed": 4, "filter_rounds": 1}
    manifest = json.loads(text(out / "holdout_manifest.json"))
    assert meta["input_hash"] == manifest["output_hash"]
    item_ids = (out / "prep" / "v1" / "item_list.csv").read_text(encoding="utf-8")
    assert "I1," not in item_ids and "I2," in item_ids


def test_rows_keep_their_source_text():
    """A quoted line break stays in its row; characters str.splitlines would split on do not split a row."""
    src = 'item_id,name\r\nX1,"two\r\nlines"\r\nX2,a b\r\nX3,last'
    assert hi.split_lines(src) == ["item_id,name\r\n", "X1,\"two\r\n", "lines\"\r\n", "X2,a b\r\n", "X3,last"]


def test_csv_records(tmp_path):
    f = tmp_path / "items.csv"
    f.write_bytes('item_id,name\r\nX1,"two\r\nlines"\r\nX2,a b\r\nX3,last'.encode("utf-8"))
    head, rows = hi.read_csv_records(f)
    assert head == "item_id,name\r\n"
    assert [r for r, _ in rows] == [{"item_id": "X1", "name": "two\r\nlines"}, {"item_id": "X2", "name": "a b"},
                                    {"item_id": "X3", "name": "last"}]
    assert "".join(t for _, t in rows) == 'X1,"two\r\nlines"\r\nX2,a b\r\nX3,last'


@pytest.mark.parametrize("ids, message", [
    (("I99",), "items.csv에 없는 ID"),
    (("I1", "I2", "I1"), "두 번 이상"),
    ((), "비어 있습니다"),
])
def test_bad_id_lists_stop_before_writing(tmp_path, capsys, ids, message):
    domain, ids_file = source(tmp_path, ids)
    out = tmp_path / "held"
    assert hi.main([str(domain), str(ids_file), str(out)]) == 2
    assert message in capsys.readouterr().out
    assert not out.exists()


def test_never_writes_over_the_source_or_an_existing_copy(tmp_path, capsys):
    domain, ids_file = source(tmp_path)
    before = {n: (domain / "raw" / n).read_bytes() for n in hi.SPEC_FILES}
    assert hi.main([str(domain), str(ids_file), str(domain), "--force"]) == 2
    assert "원본과 같습니다" in capsys.readouterr().out
    assert {n: (domain / "raw" / n).read_bytes() for n in hi.SPEC_FILES} == before

    out = tmp_path / "held"
    assert hi.main([str(domain), str(ids_file), str(out)]) == 0
    ids_file.write_text("I2\n", encoding="utf-8")
    assert hi.main([str(domain), str(ids_file), str(out)]) == 2
    assert "이미 있습니다" in capsys.readouterr().out
    assert "I2," in text(out / "raw" / "items.csv")
    assert hi.main([str(domain), str(ids_file), str(out), "--force"]) == 0
    assert "I2," not in text(out / "raw" / "items.csv") and "I1," in text(out / "raw" / "items.csv")
    assert not (out / "raw.tmp").exists()


def test_the_read_back_check_catches_a_wrong_output(tmp_path):
    domain, ids_file = source(tmp_path)
    out = tmp_path / "held"
    assert hi.main([str(domain), str(ids_file), str(out)]) == 0
    raw = out / "raw"
    removal = hi.plan(["I1"], [r for r, _ in hi.read_csv_records(domain / "raw" / "kg.csv")[1]])
    assert (removal.items, removal.aux, removal.relations) == ({"I1", "I9"}, {"A2"}, {"made_of", "similar_to"})
    hi.check_output(domain / "raw", raw, removal)                    # unchanged output: passes
    (raw / "kg.csv").write_bytes(text(raw / "kg.csv").replace("item,I3,pairs_with,item,I4\r\n", "").encode("utf-8"))
    with pytest.raises(hi.CheckError, match="kg.csv"):
        hi.check_output(domain / "raw", raw, removal)
    (raw / "kg.csv").write_bytes(text(domain / "raw" / "kg.csv").encode("utf-8"))
    with pytest.raises(hi.CheckError, match="kg.csv"):
        hi.check_output(domain / "raw", raw, removal)
