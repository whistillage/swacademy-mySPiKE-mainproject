"""Copy a domain's raw data with some items taken out completely, to test on items the training never saw (Step 7).

    python tools/holdout_items.py data/<domain> <ids.txt> data/<new domain> [--force]

Example, the data team's 200 evaluation items out of interior dining v3:
    python tools/holdout_items.py data/interior_dining_v3 dining_fit_item_ids.txt data/interior_dining_v3_holdout200

Taken out: the items' rows in items.csv, every interactions.jsonl row with one of them, and every kg.csv row with one
of them as head or tail. The new domain then has no purchase, no KG link and no profile of these items, and no
other profile is made from them, so a model (and its text projection) trained on it has never seen their text.

What the removal leaves unconnected goes too, so the copy reads as data in which these items never existed:
an item left in no triple (its only links were to taken-out items) with its interactions, an aux no longer the
tail of any item -> aux triple with its aux -> aux triples (validation stops on both), and a relation no triple
uses any more (validation warns; preprocess.py would keep it in relation_list). The manifest lists them. Only users
under the minimum of distinct items are left to preprocess.py's filter, as in any domain. So the new domain goes
through the usual prep, profiles and training; it needs its own prompts/<new domain>.json.

Kept rows keep their bytes (line endings, quoting).

Writes:
    <new domain>/raw/                    the 5 spec files
    <new domain>/holdout_item_ids.txt    the IDs given, in the given order
    <new domain>/holdout_manifest.json   source file hashes, ID list hash, what was taken out (rows per file, the
                                         extra items, aux and relations), users prep will still remove (first
                                         filter round only), output file hashes

The output is written to a temporary folder, read back and compared with the source rows minus the ones taken
out; only then does it become raw/.

Exit codes: 0 done, 2 usage error (an ID not in items.csv or given twice, no ID, the output is the source,
raw/ already there without --force), 3 the output does not read back as expected.

Standard library only.
"""

import argparse
import csv
import dataclasses
import hashlib
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import preprocess as pp  # noqa: E402

SPEC_FILES = ("interactions.jsonl", "items.csv", "auxs.csv", "kg.csv", "relations.csv")
IDS_FILE = "holdout_item_ids.txt"
MANIFEST = "holdout_manifest.json"
USER_MIN = next(f.default for f in dataclasses.fields(pp.Config) if f.name == "user_min_interactions")


class UsageError(Exception):
    pass


class CheckError(Exception):
    pass


@dataclasses.dataclass
class Removal:
    items: set                                          # the given items + items left in no triple
    aux: set = dataclasses.field(default_factory=set)   # aux left without an item -> aux triple
    relations: set = dataclasses.field(default_factory=set)     # relations no kept triple uses

    def keeps(self, name: str, row: dict) -> bool:
        if name in ("items.csv", "interactions.jsonl"):
            return row.get("item_id") not in self.items
        if name == "auxs.csv":
            return row.get("aux_id") not in self.aux
        if name == "relations.csv":
            return row.get("relation") not in self.relations
        return not any(row.get(f"{end}_type") == kind and row.get(end) in ids          # kg.csv
                       for end in ("head", "tail") for kind, ids in (("item", self.items), ("aux", self.aux)))


def sha256(path: Path) -> str:
    """Same form as prep meta.json input_hash."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return "sha256:" + h.hexdigest()


def split_lines(text: str) -> list:
    """Lines with their own '\\n' (a '\\r' before it stays). str.splitlines would also split on other characters."""
    parts = text.split("\n")
    return [p + "\n" for p in parts[:-1]] + ([parts[-1]] if parts[-1] else [])


def read_csv_records(path: Path):
    """(header text, [(row dict, the row's source text)]); a quoted line break stays inside its row."""
    lines = split_lines(path.read_bytes().decode("utf-8"))
    reader = csv.reader(lines)
    header, head_text, rows, start = None, "", [], 0
    for row in reader:
        text = "".join(lines[start:reader.line_num])
        start = reader.line_num
        if header is None:
            header, head_text = row, text
        else:
            rows.append((dict(zip(header, row)), text))
    return head_text, rows


def read_jsonl_records(path: Path):
    """("", [(row dict, the row's source text)]); a blank line gives {}."""
    return "", [(json.loads(line) if line.strip() else {}, line)
                for line in split_lines(path.read_bytes().decode("utf-8"))]


def read_ids(file: Path) -> list:
    ids = [line.strip() for line in file.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not ids:
        raise UsageError(f"ID 목록이 비어 있습니다: {file}")
    twice = sorted(i for i, n in Counter(ids).items() if n > 1)
    if twice:
        raise UsageError(f"두 번 이상 나온 ID {len(twice)}개: {twice[:5]}")
    return ids


def items_in_triples(kg) -> set:
    return {r[end] for r in kg for end in ("head", "tail") if r.get(f"{end}_type") == "item"}


def linked_aux(kg) -> set:
    """Aux that are the tail of an item -> aux triple (validation: E_AUX_NOT_LINKED otherwise)."""
    return {r["tail"] for r in kg if r.get("head_type") == "item" and r.get("tail_type") == "aux"}


def plan(ids: list, kg: list) -> Removal:
    """The given items, then what they leave unconnected. One round is enough: an item left in no triple takes no
    triple with it, an aux -> aux triple links no item, and relations only follow the triples."""
    removal = Removal(items=set(ids))
    kept = [r for r in kg if removal.keeps("kg.csv", r)]
    removal.items |= items_in_triples(kg) - items_in_triples(kept) - removal.items
    removal.aux = linked_aux(kg) - linked_aux(kept)
    kept = [r for r in kept if removal.keeps("kg.csv", r)]
    removal.relations = {r.get("relation") for r in kg} - {r.get("relation") for r in kept}
    return removal


def distinct_items(rows) -> dict:
    per_user = defaultdict(set)
    for r in rows:
        if r:
            per_user[r["user_id"]].add(r["item_id"])
    return per_user


def check_output(raw: Path, tmp: Path, removal: Removal):
    """Read the output back with the csv / json modules and compare with the source rows minus the ones taken out."""
    def rows(path):
        if path.suffix == ".jsonl":
            return [json.loads(line) for line in split_lines(path.read_bytes().decode("utf-8")) if line.strip()]
        with open(path, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    for name in SPEC_FILES:
        if rows(tmp / name) != [r for r in rows(raw / name) if removal.keeps(name, r)]:
            raise CheckError(f"{name}: 다시 읽은 행이 원본에서 뺀 것과 다릅니다")


def holdout(domain: Path, ids_file: Path, out: Path, force: bool = False) -> dict:
    raw, out_raw = domain / "raw", out / "raw"
    if out.resolve() == domain.resolve():
        raise UsageError(f"출력 폴더가 원본과 같습니다: {out}")
    missing_files = [n for n in SPEC_FILES if not (raw / n).is_file()]
    if missing_files:
        raise UsageError(f"{raw}에 없는 파일: {missing_files}")
    if out_raw.exists() and not force:
        raise UsageError(f"{out_raw}가 이미 있습니다 (--force로 덮어씀)")

    ids = read_ids(ids_file)
    source = {n: (read_jsonl_records if n.endswith(".jsonl") else read_csv_records)(raw / n) for n in SPEC_FILES}
    unknown = [i for i in ids if i not in {r.get("item_id") for r, _ in source["items.csv"][1]}]
    if unknown:
        raise UsageError(f"items.csv에 없는 ID {len(unknown)}개: {unknown[:5]}")
    all_kg = [r for r, _ in source["kg.csv"][1]]
    removal = plan(ids, all_kg)
    kept = {n: [(r, t) for r, t in rows if removal.keeps(n, r)] for n, (_, rows) in source.items()}

    tmp = out / "raw.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    for name, (head, _) in source.items():
        (tmp / name).write_bytes((head + "".join(t for _, t in kept[name])).encode("utf-8"))
    check_output(raw, tmp, removal)
    if out_raw.exists():
        shutil.rmtree(out_raw)
    tmp.rename(out_raw)

    inter = [r for r, _ in source["interactions.jsonl"][1]]
    after = distinct_items(r for r, _ in kept["interactions.jsonl"])
    touched = {r["user_id"] for r in inter if r and r["item_id"] in removal.items}
    manifest = {
        "tool": "tools/holdout_items.py",
        "source": str(domain),
        "source_hash": {n: sha256(raw / n) for n in SPEC_FILES},
        "ids": {"file": IDS_FILE, "from": str(ids_file), "count": len(ids), "hash": sha256(ids_file)},
        "also_taken_out": {"note": "left unconnected by the removal",
                           "items_left_in_no_triple": sorted(removal.items - set(ids)),
                           "aux_left_unlinked": sorted(removal.aux),
                           "relations_left_unused": sorted(removal.relations)},
        "rows_taken_out": {n: len(source[n][1]) - len(kept[n]) for n in SPEC_FILES},
        "left_for_prep": {
            "note": "preprocess.py removes these users and repeats its filters, so its counts can be larger",
            "users_losing_rows": len(touched),
            "users_under_min": sum(1 for u in touched if len(after.get(u, ())) < USER_MIN),
            "user_min": USER_MIN,
        },
        "users": {"before": len(distinct_items(inter)), "after": len(after)},
        "output_hash": {n: sha256(out_raw / n) for n in SPEC_FILES},
    }
    (out / IDS_FILE).write_text("".join(i + "\n" for i in ids), encoding="utf-8", newline="\n")
    with open(out / MANIFEST, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return manifest


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("domain", type=Path, help="source domain folder (data/<domain>, with raw/)")
    p.add_argument("ids", type=Path, help="item IDs to take out, one per line")
    p.add_argument("out", type=Path, help="new domain folder (data/<new domain>)")
    p.add_argument("--force", action="store_true", help="overwrite an existing raw/")
    args = p.parse_args(argv)
    try:
        m = holdout(args.domain, args.ids, args.out, args.force)
    except UsageError as e:
        print(f"사용 오류: {e}")
        return 2
    except CheckError as e:
        print(f"확인 실패: {e}")
        return 3
    also, left = m["also_taken_out"], m["left_for_prep"]
    print(f"뺀 상품 {m['ids']['count']:,}개, 함께 뺀 것: 트리플이 없어진 상품 {len(also['items_left_in_no_triple']):,}개, "
          f"연결이 없어진 aux {len(also['aux_left_unlinked']):,}개, 쓰이지 않게 된 관계 {len(also['relations_left_unused']):,}개")
    print("뺀 행: " + ", ".join(f"{n} {k:,}" for n, k in m["rows_taken_out"].items()))
    print(f"전처리가 더 뺄 사용자 (첫 단계 기준): {left['users_under_min']:,}명 (구매가 줄어든 {left['users_losing_rows']:,}명 중 "
          f"서로 다른 상품이 {left['user_min']}개 미만)")
    print(f"완료: {args.out / 'raw'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
