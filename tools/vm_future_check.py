"""Look for knowledge from after the cut in LLM profiles (vehicle_market rolling design 4.5).

    python tools/vm_future_check.py data/<folder> --profile <prep>_<method> [--n 20] [--seed 0]

The cut is <folder>/rolling.json's (tools/vm_rolling_data.py). Picks n item and n user profiles at random
(--seed), and every cold-start profile when there are any (profile/<ver>/cold/, tools/vm_cold_profiles.py): they
have the thinnest input. Each LLM profile is compared with its raw profile, the input it was made from:
    dates    years, quarters, halves and months. "after": the period starts at or after the cut. "spans": it starts
             before the cut and ends after it (the cut's own year, say). A period the input names too is not
             counted (for a bare year: any period of that year in the input)
    numbers  numbers that are not in the input, compared by value (1,200 = 1200, 12.5% = 12.5); dates and
             ordinals (2nd) are left out
These are found by pattern. Whether a flagged number, or any other sentence, states a fact from outside the input
(an event, say) is decided by reading: check.md shows each profile with its flags.

Writes profile/<ver>/future_check/<YYYYMMDD-HHMMSS>/:
    check.md     to read: counts per kind, then each picked profile's flags and output (and its input; for a
                 user only the market context in front of the items)
    check.json   cut, n, seed, the picked IDs, the flags of each profile, counts per kind

Exit codes: 0 done, 2 usage error, 3 the profiles are not there or not finished.

Standard library only.
"""

import argparse
import json
import random
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import make_profiles as mp  # noqa: E402
import vm_rolling_data as vm  # noqa: E402

KINDS = ("item", "user", "cold")
KIND_NAMES = {"item": "아이템", "user": "사용자", "cold": "콜드 스타트"}
FENCE = "````"
SNIPPET = 40             # characters shown on each side of a flagged mention

# ---------------------------------------------------------------- dates and numbers

YEAR = r"(?<!\d)((?:19|20)\d{2})(?!\d)"
SEP = r"\s*(?:of\s+|[-/ ]\s*)?"
MONTHS = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "oct": 10,
          "nov": 11, "dec": 12}
ORDINALS = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4}
MONTH = (r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?"
         r"|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?\s+(?:\d{1,2},?\s+)?")


def quarter_of(y: str, q: int) -> tuple:
    k = int(y) * 4 + q - 1
    return k, k


def half_of(y: str, h: int) -> tuple:
    k = int(y) * 4 + 2 * (h - 1)
    return k, k + 1


# (pattern, period(match) -> (first quarter index, last quarter index)), tried in this order; a later pattern
# does not take characters an earlier one took (2025Q4 is a quarter, not also the year 2025)
DATE_PATTERNS = [
    (rf"{YEAR}\s*[-/ ]?\s*Q([1-4])\b", lambda m: quarter_of(m[1], int(m[2]))),
    (rf"\bQ([1-4]){SEP}{YEAR}", lambda m: quarter_of(m[2], int(m[1]))),
    (rf"\b(first|second|third|fourth|1st|2nd|3rd|4th)[- ]quarter(?:\s+of)?\s+{YEAR}",
     lambda m: quarter_of(m[2], ORDINALS[m[1].lower()])),
    (rf"{YEAR}\s*[-/ ]?\s*H([12])\b", lambda m: half_of(m[1], int(m[2]))),
    (rf"\bH([12]){SEP}{YEAR}", lambda m: half_of(m[2], int(m[1]))),
    (rf"\b(first|second|1st|2nd)[- ]half(?:\s+of)?\s+{YEAR}", lambda m: half_of(m[2], ORDINALS[m[1].lower()])),
    (rf"{MONTH}{YEAR}", lambda m: quarter_of(m[2], (MONTHS[m[1][:3].lower()] - 1) // 3 + 1)),
    (rf"{YEAR}-(0[1-9]|1[0-2])(?!\d)", lambda m: quarter_of(m[1], (int(m[2]) - 1) // 3 + 1)),
    (rf"(?<![\w.]){YEAR}(?!\w)", lambda m: (int(m[1]) * 4, int(m[1]) * 4 + 3)),    # not 2025X, _2025, 2025Q
]
DATE_PATTERNS = [(re.compile(p, re.I), f) for p, f in DATE_PATTERNS]
BARE_YEAR = len(DATE_PATTERNS) - 1
NUMBER = re.compile(r"(?<![\w.,])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?!\d|st\b|nd\b|rd\b|th\b)")


def find_dates(text: str) -> list:
    """[(start, end, (first, last) quarter indexes, bare year?)] in text order."""
    taken = [False] * len(text)
    found = []
    for k, (pattern, period) in enumerate(DATE_PATTERNS):
        for m in pattern.finditer(text):
            if any(taken[m.start():m.end()]):
                continue
            taken[m.start():m.end()] = [True] * (m.end() - m.start())
            found.append((m.start(), m.end(), period(m), k == BARE_YEAR))
    return sorted(found)


def find_numbers(text: str, dates: list) -> list:
    """[(start, end, value)] of the numbers outside the dates."""
    inside = lambda s: any(a <= s < b for a, b, _, _ in dates)
    return [(m.start(), m.end(), float(m[1].replace(",", "") + (m[2] or ""))) for m in NUMBER.finditer(text)
            if not inside(m.start())]


def snippet(text: str, start: int, end: int) -> str:
    a, b = max(0, start - SNIPPET), min(len(text), end + SNIPPET)
    return ("…" if a else "") + " ".join(text[a:b].split()) + ("…" if b < len(text) else "")


def period_name(period: tuple) -> str:
    first, last = period
    return vm.quarter_name(first) if first == last else f"{vm.quarter_name(first)}~{vm.quarter_name(last)}"


def check(output: str, given: str, cut_k: int) -> dict:
    """The flags of one LLM profile against its input (see the module docstring)."""
    given_dates = find_dates(given)
    given_periods = {p for _, _, p, _ in given_dates}
    given_years = {y for _, _, (a, b), _ in given_dates for y in range(a // 4, b // 4 + 1)}
    given_numbers = {v for _, _, v in find_numbers(given, [])}          # the input's dates count as numbers too
    dates = find_dates(output)
    flags = {"after": [], "spans": [], "in_input": [], "numbers": []}
    for start, end, period, bare in dates:
        first, last = period
        if last < cut_k:
            continue
        known = period in given_periods or (bare and first // 4 in given_years)
        kind = "in_input" if known else "after" if first >= cut_k else "spans"
        flags[kind].append({"text": output[start:end], "period": period_name(period),
                            "snippet": snippet(output, start, end)})
    for start, end, value in find_numbers(output, dates):
        if value not in given_numbers:
            flags["numbers"].append({"text": output[start:end], "snippet": snippet(output, start, end)})
    return flags


# ---------------------------------------------------------------- profiles

class UsageError(Exception):
    pass


def read_jsonl(path: Path) -> list:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_kind(profile_dir: Path, meta: dict, kind: str) -> list:
    """[(id, input, output)] by index: the raw and the LLM profiles of a finished kind."""
    if kind == "cold":
        cold = profile_dir / "cold"
        record = json.loads((cold / "meta.json").read_text(encoding="utf-8"))["llm"]
        raw_path, llm_path, idx, id_key = cold / "raw_profiles.jsonl", cold / "llm_profiles.jsonl", "cold_idx", "target_id"
        if record.get("status") != "done" or not llm_path.exists() or mp.file_hash(llm_path) != record.get("output"):
            raise mp.TrackingError(f"콜드 스타트 프로필이 끝나지 않았거나 기록 이후 바뀌었습니다: {cold}")
    else:
        raw_path = profile_dir / "raw" / f"{kind}_raw_profiles.jsonl"
        llm_path = profile_dir / "llm" / f"{kind}_llm_profiles.jsonl"
        idx, id_key = f"{kind}_idx", f"{kind}_id"
        mp.finished_source(meta, f"{kind}_raw", raw_path)
        mp.finished_source(meta, f"{kind}_llm", llm_path)
    raw, llm = read_jsonl(raw_path), read_jsonl(llm_path)
    if [r[idx] for r in raw] != list(range(len(raw))) or [r[idx] for r in llm] != list(range(len(raw))):
        raise mp.TrackingError(f"{raw_path.name}과 {llm_path.name}의 {idx}가 0부터 같은 차례가 아닙니다")
    return [(r[id_key], r["text"], l["text"]) for r, l in zip(raw, llm)]


def user_context_part(text: str) -> str:
    """A user raw profile's market context: what stands in front of its item list."""
    k = text.find(mp.USER_HEAD)
    return text[:k].rstrip("\n") if k >= 0 else text


def new_out_dir(profile_dir: Path) -> Path:
    base = profile_dir / "future_check" / f"{datetime.now():%Y%m%d-%H%M%S}"
    out, k = base, 1
    while out.exists():
        k += 1
        out = base.with_name(f"{base.name}-{k}")
    out.mkdir(parents=True)
    return out


def counts(results: list) -> dict:
    return {"profiles": len(results),
            **{f"with_{flag}": sum(bool(r["flags"][flag]) for r in results) for flag in ("after", "spans", "numbers")},
            **{flag: sum(len(r["flags"][flag]) for r in results) for flag in ("after", "spans", "in_input", "numbers")}}


def flag_lines(flags: dict) -> list:
    names = {"after": "자르기 이후 날짜", "spans": "자르기에 걸친 기간", "numbers": "입력에 없는 숫자",
             "in_input": "자르기 이후지만 입력에도 있는 날짜"}
    lines = []
    for flag, name in names.items():
        for f in flags[flag]:
            period = f" ({f['period']})" if "period" in f else ""
            lines.append(f"- {name}: `{f['text']}`{period} — {f['snippet']}")
    return lines or ["- 표시 없음"]


def check_md(folder: str, profile: str, cut: str, n: int, seed: int, by_kind: dict) -> str:
    lines = [f"# 미래 지식 점검: {folder} / {profile}", "",
             f"- 자르기 {cut} ({cut}부터가 미래), 고른 수: 아이템·사용자 각 {n}개 (seed {seed}), 콜드 스타트는 전부", "",
             "| 종류 | 프로필 | 자르기 이후 날짜가 있음 | 자르기에 걸친 기간이 있음 | 입력에 없는 숫자가 있음 |",
             "|---|---|---|---|---|"]
    for kind, results in by_kind.items():
        c = counts(results)
        lines.append(f"| {KIND_NAMES[kind]} | {c['profiles']} | {c['with_after']} ({c['after']}건) | "
                     f"{c['with_spans']} ({c['spans']}건) | {c['with_numbers']} ({c['numbers']}건) |")
    lines += ["", "날짜와 숫자는 패턴으로 찾은 것이다. 표시된 숫자가 입력에서 계산한 값인지, 입력에 없는 사건이 있는지는 "
              "아래 출력을 읽어서 판단한다."]
    for kind, results in by_kind.items():
        lines += ["", f"## {KIND_NAMES[kind]} ({len(results)}개)"]
        for k, r in enumerate(results, 1):
            lines += ["", f"### {k}. {r['id']}", "", *flag_lines(r["flags"]), "", "출력:", "", FENCE, r["output"], FENCE]
            if kind == "user":
                lines += ["", f"입력의 시장 문맥 (아이템 부분은 raw/user_raw_profiles.jsonl의 user_idx {r['idx']}):", "",
                          FENCE, user_context_part(r["input"]) or "(없음)", FENCE]
            else:
                lines += ["", "입력:", "", FENCE, r["input"], FENCE]
    return "\n".join(lines) + "\n"


def run_check(folder: Path, profile: str, n: int, seed: int) -> Path:
    rolling = folder / "rolling.json"
    if not rolling.is_file():
        raise UsageError(f"tools/vm_rolling_data.py로 만든 폴더가 아닙니다 (rolling.json 없음): {folder}")
    cut = json.loads(rolling.read_text(encoding="utf-8"))["cut"]
    cut_k = vm.quarter_index(cut)
    profile_dir = folder / "profile" / profile
    if not (profile_dir / "meta.json").is_file():
        raise mp.TrackingError(f"프로필 폴더가 없거나 meta.json이 없습니다: {profile_dir}")
    meta = json.loads((profile_dir / "meta.json").read_text(encoding="utf-8"))
    kinds = KINDS if (profile_dir / "cold" / "meta.json").is_file() else KINDS[:2]
    loaded = {kind: load_kind(profile_dir, meta, kind) for kind in kinds}
    rng = random.Random(seed)
    by_kind, picked = {}, {}
    for kind in kinds:
        rows = loaded[kind]
        chosen = range(len(rows)) if kind == "cold" else sorted(rng.sample(range(len(rows)), min(n, len(rows))))
        by_kind[kind] = [{"idx": i, "id": rows[i][0], "input": rows[i][1], "output": rows[i][2],
                          "flags": check(rows[i][2], rows[i][1], cut_k)} for i in chosen]
        picked[kind] = [r["id"] for r in by_kind[kind]]

    out = new_out_dir(profile_dir)
    record = {"folder": folder.name, "profile": profile, "cut": cut, "n": n, "seed": seed, "picked": picked,
              "counts": {kind: counts(results) for kind, results in by_kind.items()},
              "profiles": {kind: [{"id": r["id"], "flags": r["flags"]} for r in results]
                           for kind, results in by_kind.items()},
              "env": mp.git_info(), "made": mp.now()}
    (out / "check.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "check.md").write_text(check_md(folder.name, profile, cut, n, seed, by_kind), encoding="utf-8")
    return out


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="vehicle_market rolling evaluation: knowledge from after the cut in profiles")
    p.add_argument("domain_dir", type=Path, help="a folder of tools/vm_rolling_data.py, e.g. data/vehicle_market_v2_main_c2025q4")
    p.add_argument("--profile", required=True, help="profile version, e.g. v1_vm-recent")
    p.add_argument("--n", type=int, default=20, help="item and user profiles to pick, each (default 20)")
    p.add_argument("--seed", type=int, default=0, help="seed for picking them (default 0)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    try:
        if a.n < 1:
            raise UsageError(f"--n은 1 이상이어야 합니다: {a.n}")
        out = run_check(a.domain_dir, a.profile, a.n, a.seed)
    except (UsageError, vm.UsageError) as e:
        print(f"사용 오류: {e}")
        return 2
    except mp.TrackingError as e:
        print(f"확인 실패: {e}")
        return 3
    record = json.loads((out / "check.json").read_text(encoding="utf-8"))
    for kind, c in record["counts"].items():
        print(f"{KIND_NAMES[kind]} {c['profiles']}개: 자르기 이후 날짜 {c['with_after']}개, 걸친 기간 {c['with_spans']}개, "
              f"입력에 없는 숫자 {c['with_numbers']}개")
    print(f"결과: {out / 'check.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
