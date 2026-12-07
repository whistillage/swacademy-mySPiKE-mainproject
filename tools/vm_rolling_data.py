"""Make one derived domain folder of the vehicle_market rolling evaluation (vehicle_market rolling design ch. 3).

    python tools/vm_rolling_data.py data/vehicle_market_v2 --variant main --cut 2025Q3 [--out data/<name>]

A cut c means "only the quarters before c" (design 2.1). The folder holds the data before the cut and the
candidates and answers of quarter c itself: run 1 of the next quarter validates on them, run 2 of quarter c
scores them (design 2.2).

Reads the delivery <src>: raw/ (the 5 spec files, users are market x quarter, e.g. MKT_AM_2022Q2) and
<src>/spike_delivery/data/spike/meta/ (market_mix.csv, market_context.csv, cold_start_markets.csv).

Variants (design 3.1 - 3.5, 5.8):
    main    market users MKT_<market>: every quarter of a market merged into one user (preprocess.py merges the
            pairs and keeps every review in time order)
    nomkt   main without the market profile: the delivery puts the market_context profile text of the market
            and quarter ("Market profile: ...") in front of one review per market x quarter user; it is cut
            there (anywhere else stops the tool) and left out of the context
    nofta   main without the eligibleForFta triples; an aux no longer linked to an item goes with its aux -> aux
            triples, a relation no triple uses goes too. The reviews keep their FTA sentence (design 1.4 no. 16)
    qtr     the delivered market x quarter users, design 3.2 "(ga)"
    ops     main with the cold-start markets, for the operational recommendations (design 5.8)
The cold-start markets are left out of every variant but ops (design 3.3). The ablations without reviews and
without the knowledge graph are profile and training options on the main folders: the spec allows neither an
empty review nor an item outside the knowledge graph.

Writes <out> (default <src's parent>/vehicle_market_v2_<variant>_c<cut>, e.g. vehicle_market_v2_main_c2025q3):
    raw/                the 5 spec files. Interactions of the quarters before the cut, users renamed as above;
                        items.csv, auxs.csv, relations.csv, kg.csv unchanged (nofta: rows taken out, kept rows keep
                        their bytes)
    user_context.csv    user_id,text: each user's market context (design 4.2): the market profile text, then the
                        market signals of the 4 quarters up to the user's quarter (market users: the quarter before
                        the cut), one line each
    cold_context.csv    target_id,text: the same market context, as of the quarter before the cut, for each
                        target of eval/c<cut>.csv without a model user: tools/vm_cold_profiles.py makes their
                        profiles from it (design 4.6)
    eval/c<cut>.csv     user_id,target_id,item_id,answer: the candidates of quarter c (design 2.5, the data team's
                        rule: items with a share >= 0.1% in one of the 4 quarters before c, markets that have data
                        in the quarter before c) and whether each grew in c. user_id is the model user that scores
                        the target (empty: the market has no user in this folder, scored by the cold-start route,
                        design 5.6). Only targets with an answer among their candidates; when c has no data yet
                        (ops) every market with candidates and an empty answer
    rolling.json        source file hashes, variant, cut, what was taken out, counts, checks

The raw files are written to a temporary folder and validated (validate_dataset.py) before it becomes <out>.

Exit codes: 0 done, 2 usage error (unknown cut, output exists), 3 the data does not check out (a timestamp at or
after the cut, a review without its market profile text, a validation error).

Standard library only.
"""

import argparse
import csv
import hashlib
import io
import json
import re
import shutil
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import make_profiles as mp  # noqa: E402  (git_info)
import validate_dataset as vd  # noqa: E402

VARIANTS = ("main", "nomkt", "nofta", "qtr", "ops")
META_DIR = Path("spike_delivery") / "data" / "spike" / "meta"
META_FILES = ("market_mix.csv", "market_context.csv", "cold_start_markets.csv")
USER = re.compile(r"MKT_([A-Z]{2})_(\d{4}Q[1-4])")
QUARTER = re.compile(r"(\d{4})Q([1-4])")
FTA_RELATION = "mk:eligibleForFta"
MARKET_PROFILE = "Market profile:"   # how the delivery's market profile text starts
MIN_SHARE = 0.001          # candidates: share >= 0.1% (the data team's forecast_lgbm.build_panel)
LAGS = 4                   # ... in one of the 4 quarters before the target
CONTEXT_QUARTERS = 4       # design 4.2: market signals of the last 4 quarters
USER_MIN = 5               # preprocess.py's default user filter: decides which quarter user stands in (design 3.2)


class UsageError(Exception):
    pass


class CheckError(Exception):
    pass


# ---------------------------------------------------------------- quarters

def quarter_index(q: str) -> int:
    m = QUARTER.fullmatch(q)
    if not m:
        raise UsageError(f"분기는 2025Q3 형식이어야 합니다: {q!r}")
    return int(m.group(1)) * 4 + int(m.group(2)) - 1


def quarter_name(k: int) -> str:
    return f"{k // 4}Q{k % 4 + 1}"


def quarter_start(q: str) -> int:
    """Unix time of the quarter's first moment (UTC)."""
    k = quarter_index(q)
    return int(datetime(k // 4, 3 * (k % 4) + 1, 1, tzinfo=timezone.utc).timestamp())


def utc(ts: int) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


# ---------------------------------------------------------------- source

def file_hash(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_interactions(path: Path) -> list:
    rows = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                r = json.loads(line)
                m = USER.fullmatch(r["user_id"])
                if not m:
                    raise CheckError(f"interactions.jsonl:{n} user_id가 MKT_<시장>_<분기> 형식이 아닙니다: {r['user_id']!r}")
                rows.append((m.group(1), m.group(2), r))
    return rows


class Source:
    def __init__(self, src: Path):
        self.src = src
        self.raw = src / "raw"
        self.meta = src / META_DIR
        missing = [str(p) for p in [self.raw / n for n in vd.FILES] + [self.meta / n for n in META_FILES]
                   if not p.is_file()]
        if missing:
            raise UsageError("입력 파일이 없습니다: " + ", ".join(missing))
        self.interactions = read_interactions(self.raw / "interactions.jsonl")
        self.mix = read_csv(self.meta / "market_mix.csv")
        self.context = read_csv(self.meta / "market_context.csv")
        self.cold = sorted({r["market"] for r in read_csv(self.meta / "cold_start_markets.csv")})
        self.hashes = {f"raw/{n}": file_hash(self.raw / n) for n in vd.FILES}
        self.hashes.update({f"{META_DIR.as_posix()}/{n}": file_hash(self.meta / n) for n in META_FILES})


# ---------------------------------------------------------------- context (design 4.2)

class Contexts:
    """market_context.csv by (market, quarter)."""

    def __init__(self, rows: list):
        self.by = {(r["market"], r["period"]): r for r in rows}
        self.profiles = defaultdict(list)      # market -> [(quarter index, profile text)], oldest first
        for r in sorted(rows, key=lambda r: quarter_index(r["period"])):
            if r["profile_text"].strip():
                self.profiles[r["market"]].append((quarter_index(r["period"]), r["profile_text"].strip()))

    def profile(self, market: str, quarter: str) -> str:
        r = self.by.get((market, quarter))
        return r["profile_text"].strip() if r else ""

    def text(self, market: str, quarter: str, with_profile: bool = True) -> str:
        """The market's latest profile text up to `quarter` (it describes the market, so an older one still
        holds), then one line per quarter with signals among the last CONTEXT_QUARTERS quarters up to `quarter`,
        oldest first. Empty when the market has neither."""
        k = quarter_index(quarter)
        window = [quarter_name(j) for j in range(k - CONTEXT_QUARTERS + 1, k + 1)]
        rows = [self.by[(market, q)] for q in window if (market, q) in self.by]
        lines = []
        if with_profile:
            profiles = [text for j, text in self.profiles.get(market, []) if j <= k]
            if profiles:
                lines.append(profiles[-1])
        signals = [f"- {r['period']}: {r['context_text'].strip()}" for r in rows if r["context_text"].strip()]
        if signals:
            lines.append("Market signals by quarter:")
            lines += signals
        return "\n".join(lines)


# ---------------------------------------------------------------- candidates and answers (design 2.5)

def eval_rows(mix: list, target: str, markets: set, scorer_of) -> tuple:
    """The data team's rule (forecast_lgbm.build_panel): the target's 4 lags are the 4 quarters before it in
    the sorted list of quarters that have data; a market counts when it has data in the quarter right before
    the target; candidates are its items with share >= MIN_SHARE in a lag. answer: grew in the target (None
    when the target has no data yet). Returns (rows, stats); rows: (user_id, target_id, item_id, answer)."""
    periods = sorted({r["period"] for r in mix})
    known = target in periods
    allp = periods if known else periods + [target]
    k = allp.index(target)
    if k < LAGS:
        raise UsageError(f"{target} 앞에 자료가 있는 분기가 {LAGS}개보다 적습니다")
    lags, p1 = allp[k - LAGS:k], allp[k - 1]
    have = {(r["market"], r["period"]) for r in mix}
    share = defaultdict(dict)
    grew = set()
    for r in mix:
        share[(r["market"], r["period"])][r["item_id"]] = float(r["share"])
        if str(r["grew"]).lower() == "true":
            grew.add((r["market"], r["period"], r["item_id"]))
    rows, stats = [], {"targets": 0, "targets_scored_by_model_user": 0, "targets_without_model_user": 0,
                       "candidates": 0, "answers": 0, "markets_without_previous_quarter": 0}
    for m in sorted(markets):
        if (m, p1) not in have:
            stats["markets_without_previous_quarter"] += 1
            if known:
                continue          # the data team's rule; ops (target unknown) keeps the market (design 5.8)
        cands = sorted({i for q in lags for i, s in share.get((m, q), {}).items() if s >= MIN_SHARE})
        if not cands:
            continue
        if known:
            if (m, target) not in have:
                continue
            answers = [1 if (m, target, i) in grew else 0 for i in cands]
            if not any(answers):
                continue
        else:
            answers = [None] * len(cands)
        user = scorer_of(m, target)
        stats["targets"] += 1
        stats["targets_scored_by_model_user" if user else "targets_without_model_user"] += 1
        stats["candidates"] += len(cands)
        stats["answers"] += sum(a or 0 for a in answers)
        rows += [(user or "", f"MKT_{m}_{target}", i, a) for i, a in zip(cands, answers)]
    stats["answers_known"] = known
    stats["lags"] = lags
    return rows, stats


# ---------------------------------------------------------------- KG without FTA

def csv_lines(path: Path) -> tuple:
    """(header line, [(line, parsed row dict)]) keeping every line's bytes (one record per line)."""
    text = path.read_bytes().decode("utf-8")
    lines = text.splitlines(keepends=True)
    header = next(csv.reader([lines[0].lstrip("﻿")]))
    out = []
    for n, line in enumerate(lines[1:], 2):
        if not line.strip():
            continue
        values = next(csv.reader(io.StringIO(line)))
        if len(values) != len(header):
            raise CheckError(f"{path.name}:{n} 컬럼 수가 헤더와 다릅니다 (한 줄에 한 행이어야 함)")
        out.append((line, dict(zip(header, values))))
    return lines[0], out


def drop_fta(raw: Path, out: Path) -> dict:
    """design 3.5 nofta: kg.csv without FTA_RELATION; then aux no longer the tail of an item -> aux triple with
    their aux -> aux triples (E_AUX_NOT_LINKED otherwise), then relations no triple uses."""
    kg_head, kg = csv_lines(raw / "kg.csv")
    if not any(r["relation"].strip() == FTA_RELATION for _, r in kg):
        raise CheckError(f"kg.csv에 {FTA_RELATION} 트리플이 없습니다")
    kept = [(line, r) for line, r in kg if r["relation"].strip() != FTA_RELATION]
    linked = {r["tail"].strip() for _, r in kept if r["head_type"].strip() == "item" and r["tail_type"].strip() == "aux"}
    aux_head, auxs = csv_lines(raw / "auxs.csv")
    dead_aux = {r["aux_id"].strip() for _, r in auxs} - linked
    kept = [(line, r) for line, r in kept
            if not ((r["head_type"].strip() == "aux" and r["head"].strip() in dead_aux)
                    or (r["tail_type"].strip() == "aux" and r["tail"].strip() in dead_aux))]
    used = {r["relation"].strip() for _, r in kept}
    rel_head, rels = csv_lines(raw / "relations.csv")
    dead_rel = sorted({r["relation"].strip() for _, r in rels} - used)
    (out / "kg.csv").write_bytes((kg_head + "".join(line for line, _ in kept)).encode("utf-8"))
    (out / "auxs.csv").write_bytes(
        (aux_head + "".join(line for line, r in auxs if r["aux_id"].strip() not in dead_aux)).encode("utf-8"))
    (out / "relations.csv").write_bytes(
        (rel_head + "".join(line for line, r in rels if r["relation"].strip() not in dead_rel)).encode("utf-8"))
    return {"kg_triples_removed": len(kg) - len(kept), "aux_removed": sorted(dead_aux), "relations_removed": dead_rel}


# ---------------------------------------------------------------- make

def default_out(src: Path, variant: str, cut: str) -> Path:
    return src.parent / f"vehicle_market_v2_{variant}_c{cut.lower()}"


def make(src_dir: Path, variant: str, cut: str, out: Path) -> dict:
    if variant not in VARIANTS:
        raise UsageError(f"variant는 {', '.join(VARIANTS)} 중 하나여야 합니다: {variant}")
    cut_k = quarter_index(cut)
    if out.exists():
        raise UsageError(f"출력 폴더가 이미 있습니다: {out}")
    if out.resolve() == src_dir.resolve():
        raise UsageError("출력 폴더가 입력 폴더와 같습니다")
    s = Source(src_dir)
    contexts = Contexts(s.context)
    excluded = set() if variant == "ops" else set(s.cold)
    cut_ts = quarter_start(cut)

    # interactions before the cut, users renamed (design 3.1, 3.2)
    kept, latest, stripped = [], None, 0
    dropped = {"after_cut": 0, "cold_start_markets": 0}
    for market, quarter, r in s.interactions:
        if quarter_index(quarter) >= cut_k:
            dropped["after_cut"] += 1
            continue
        if market in excluded:
            dropped["cold_start_markets"] += 1
            continue
        r = dict(r)
        if r.get("timestamp") is not None:
            latest = r["timestamp"] if latest is None else max(latest, r["timestamp"])
        if variant != "qtr":
            r["user_id"] = f"MKT_{market}"
        if variant == "nomkt":
            # the delivery puts the profile text in front of one review per market x quarter user
            profile = contexts.profile(market, quarter)
            if profile and r["review"].startswith(profile):
                r["review"] = r["review"][len(profile):].lstrip()
                stripped += 1
            if MARKET_PROFILE in r["review"]:
                raise CheckError(f"리뷰에 시장 프로필 글이 그 시장·분기의 글과 다르게 들어 있습니다: "
                                 f"MKT_{market}_{quarter} {r['item_id']}")
            if not r["review"]:
                raise CheckError(f"시장 프로필을 빼면 리뷰가 비습니다: MKT_{market}_{quarter} {r['item_id']}")
        kept.append((market, quarter, r))
    if latest is not None and latest >= cut_ts:
        raise CheckError(f"자르기({cut}, {utc(cut_ts)} UTC) 이후 시각이 있습니다: {utc(latest)} UTC")

    # users of this folder after preprocess.py's user filter (distinct items), which decides who scores a target
    items_of = defaultdict(set)
    for _, _, r in kept:
        items_of[r["user_id"]].add(r["item_id"])
    users = {u for u, items in items_of.items() if len(items) >= USER_MIN}
    by_market = defaultdict(list)          # qtr: market -> its quarters that have a user, oldest first
    for u in sorted(users):
        m = USER.fullmatch(u)
        if m:
            by_market[m.group(1)].append(m.group(2))

    def scorer_of(market: str, target: str):
        if variant != "qtr":
            return f"MKT_{market}" if f"MKT_{market}" in users else None
        earlier = [q for q in by_market.get(market, []) if quarter_index(q) < quarter_index(target)]
        return f"MKT_{market}_{earlier[-1]}" if earlier else None     # the quarter before, else the latest earlier

    # every market is a target, the cold-start ones too: they have no user here and get the cold-start route
    rows, eval_stats = eval_rows(s.mix, cut, {r["market"] for r in s.mix}, scorer_of)
    previous = "_" + quarter_name(cut_k - 1)
    stand_ins = sum(1 for u, _ in {(u, t) for u, t, _, _ in rows} if u and not u.endswith(previous))
    # targets without a model user are scored from their market context alone (design 4.6, 5.6)
    cold_context = {t: contexts.text(USER.fullmatch(t).group(1), quarter_name(cut_k - 1),
                                     with_profile=variant != "nomkt")
                    for t in sorted({t for u, t, _, _ in rows if not u})}

    # write into a temporary folder, validate, then rename
    tmp = out.parent / f".{out.name}.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    (tmp / "raw").mkdir(parents=True)
    (tmp / "eval").mkdir()
    try:
        with open(tmp / "raw" / "interactions.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for _, _, r in kept:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        fta = None
        if variant == "nofta":
            shutil.copyfile(s.raw / "items.csv", tmp / "raw" / "items.csv")
            fta = drop_fta(s.raw, tmp / "raw")
        else:
            for name in ("items.csv", "auxs.csv", "kg.csv", "relations.csv"):
                shutil.copyfile(s.raw / name, tmp / "raw" / name)

        context_of = {}
        for u in sorted(items_of):
            m = USER.fullmatch(u)
            market, as_of = (m.group(1), m.group(2)) if m else (u[len("MKT_"):], quarter_name(cut_k - 1))
            context_of[u] = contexts.text(market, as_of, with_profile=variant != "nomkt")
        with open(tmp / "user_context.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(("user_id", "text"))
            w.writerows(sorted(context_of.items()))
        with open(tmp / "cold_context.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(("target_id", "text"))
            w.writerows(cold_context.items())
        with open(tmp / "eval" / f"c{cut}.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(("user_id", "target_id", "item_id", "answer"))
            w.writerows((u, t, i, "" if a is None else a) for u, t, i, a in rows)

        report, _ = vd.validate(tmp / "raw")
        if report.has_errors:
            raise CheckError("검증 에러가 있습니다:\n" + report.render())

        record = {
            "tool": "tools/vm_rolling_data.py", "variant": variant, "cut": cut,
            "source": {"dir": str(src_dir), "files": s.hashes},
            "cold_start_markets": s.cold, "excluded_markets": sorted(excluded),
            "interactions": {"kept": len(kept), "dropped": dropped},
            "users": {"in_raw": len(items_of), "after_user_filter": len(users), "user_min": USER_MIN},
            "latest_timestamp": None if latest is None else utc(latest) + " UTC", "cut_start": utc(cut_ts) + " UTC",
            "context": {"users": len(context_of), "empty": sum(1 for t in context_of.values() if not t),
                        "quarters": CONTEXT_QUARTERS, "with_profile": variant != "nomkt",
                        "cold_targets": len(cold_context), "cold_empty": sum(1 for t in cold_context.values() if not t)},
            "eval": {"file": f"eval/c{cut}.csv", "target_quarter": cut, **eval_stats,
                     **({"stand_in_users": stand_ins} if variant == "qtr" else {})},
            "warnings": sum(w.count for w in report.by_level(vd.WARNING)),
            "env": mp.git_info(), "made": mp.now(),
        }
        if fta:
            record["nofta"] = fta
        if variant == "nomkt":
            record["nomkt"] = {"reviews_stripped": stripped}
        (tmp / "rolling.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    tmp.rename(out)
    return record


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="vehicle_market rolling evaluation: one derived domain folder per cut")
    p.add_argument("src", type=Path, help="the delivery, e.g. data/vehicle_market_v2")
    p.add_argument("--variant", required=True, choices=VARIANTS)
    p.add_argument("--cut", required=True, help="keep quarters before this one, e.g. 2025Q3")
    p.add_argument("--out", type=Path, help="output folder (default <src parent>/vehicle_market_v2_<variant>_c<cut>)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    out = a.out or default_out(a.src, a.variant, a.cut)
    try:
        r = make(a.src, a.variant, a.cut, out)
    except UsageError as e:
        print(f"사용 오류: {e}")
        return 2
    except CheckError as e:
        print(f"확인 실패: {e}")
        return 3
    e = r["eval"]
    print(f"완료: {out}")
    print(f"  상호작용 {r['interactions']['kept']:,}건 (자르기 이후 {r['interactions']['dropped']['after_cut']:,}, "
          f"콜드 스타트 시장 {r['interactions']['dropped']['cold_start_markets']:,} 뺌), "
          f"사용자 {r['users']['in_raw']:,}명 (필터 뒤 {r['users']['after_user_filter']:,}), 가장 늦은 시각 {r['latest_timestamp']}")
    print(f"  평가 {e['target_quarter']}: 대상 {e['targets']}명 (모델 사용자 {e['targets_scored_by_model_user']}, "
          f"없음 {e['targets_without_model_user']}), 후보 {e['candidates']:,}, 정답 {e['answers']:,}"
          + ("" if e["answers_known"] else " (정답 모름)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
