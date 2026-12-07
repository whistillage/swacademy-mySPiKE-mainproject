"""Score a recommendations file of the vehicle_market rolling evaluation with the data team's code (design 5.7).

    ~/venvs/vm_eval/bin/python tools/vm_score_eval.py <recommendations_eval.csv> --out <folder> [--name SPiKE]
                                                     [--delivery data/vehicle_market_v2/spike_delivery]

The file is tools/vm_scores.py collect's (user_id,item_id,score; user_id e.g. MKT_MX_2026Q1). For k 5 and 10 and the
markets all, warm and cold (meta/cold_start_markets.csv), two scorings:
    official   the data team's eval/score_recommendations.py, unchanged, run in the delivery folder. Its table goes
               to official/k<k>_<markets>.txt; the CSV it writes into its data/spike/results/ (spike_scores*.csv) is
               moved to official/k<k>_<markets>.csv, so the delivery folder stays as it was.
    Hyundai/Kia that script's steps with their functions (load_inputs, build_panel, score_users, unchanged), the
               candidates then cut to the items with hyundai_kia_candidate True (meta/items_meta.csv). The baselines
               are cut the same way; a market without an answer among them drops out, as in their scorer.
The same steps without the cut must give the official numbers: checked on every run (exit 3 otherwise). A market
set the file has no row of (cold for a file without the cold-start markets) is skipped.

Writes <folder>/ (it must not exist):
    official/k<k>_<markets>.txt, .csv   the data team's script's output
    hk_tables.txt                       the Hyundai/Kia tables, in the script's layout
    summary.csv                         every method of both scorings: candidates (all | hyundai_kia), k, markets,
                                        subset (all | trend | rebound), method, recall_k, recall_10, ndcg_10,
                                        hit_k, n_users
    score_eval.json                     the input file, the delivery files, the runs, the check, the environment

Needs the data team's packages in their own environment (design 5.7: pandas, numpy, pyyaml, python-dotenv, pycountry,
requests), not the training environment. Their code is imported from the delivery folder; no bytecode is written
there.

Exit codes: 0 done, 2 usage error (no such file, <folder> exists, the delivery's results/ already has the file their
script writes), 3 their script failed, or the check differs.
"""

import argparse
import hashlib
import json
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DELIVERY = ROOT / "data" / "vehicle_market_v2" / "spike_delivery"
KS = (5, 10)
MARKETS = ("all", "warm", "cold")
CANDIDATES = ("all", "hyundai_kia")  # every candidate (the official numbers), hyundai_kia_candidate True only
TOLERANCE = 1e-9                     # the same arithmetic on the same rows: only the printing differs
DELIVERY_FILES = ("eval/score_recommendations.py", "eval/forecast_lgbm.py", "eval/baselines.py", "src/common.py",
                  "config.yaml", "data/spike/meta/market_mix.csv", "data/spike/meta/items_meta.csv",
                  "data/spike/meta/cold_start_markets.csv")
TARGET = re.compile(r"MKT_([A-Z]{2})_(\d{4}Q\d)")    # their script's pattern


class UsageError(Exception):
    pass


class CheckError(Exception):
    pass


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_info() -> dict:
    run = lambda *args: subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True).stdout.strip()
    return {"git_commit": run("rev-parse", "HEAD") or None, "git_dirty": bool(run("status", "--porcelain"))}


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


# ---------------------------------------------------------------- the data team's code

class Theirs:
    """The delivery's modules, imported once; build_panel's frame built once (as their script builds it)."""

    def __init__(self, delivery: Path):
        sys.dont_write_bytecode = True
        for sub in ("src", "eval"):                  # their script's order: eval first in sys.path
            sys.path.insert(0, str(delivery / sub))
        import common
        import forecast_lgbm
        import pandas
        if Path(forecast_lgbm.__file__).resolve().parent.parent != delivery.resolve():
            raise UsageError(f"구축팀 코드가 이미 다른 폴더에서 읽혀 있습니다: {forecast_lgbm.__file__}")
        self.common, self.fl, self.pd = common, forecast_lgbm, pandas
        mm, vts, price, band, sig, ember, wb, iea = forecast_lgbm.load_inputs()
        self.panel = forecast_lgbm.build_panel(mm, vts, price, band, sig.iloc[0:0], ember, wb, iea)
        meta = common.get_path("spike_meta")
        self.cold = set(pandas.read_csv(meta / "cold_start_markets.csv").market)
        items = pandas.read_csv(meta / "items_meta.csv")
        self.items = {"all": None,
                      "hyundai_kia": set(items.item_id[items.hyundai_kia_candidate.astype(str).str.lower() == "true"])}
        self.results = forecast_lgbm.RESULTS

    def score(self, rec_path: Path, name: str, k: int, markets: str, items=None) -> tuple:
        """score_recommendations.py's main() step by step (v2 delivery), the candidates then cut to `items` (None:
        no cut). Returns (the eval label, {subset: {method: [R@k, R@10, NDCG@10, Hit@k] averaged}}, users)."""
        import numpy as np
        pd = self.pd
        rec = pd.read_csv(rec_path)
        rec[["market", "period"]] = rec.user_id.str.extract(TARGET.pattern)
        if markets != "all":
            rec = rec[rec.market.isin(self.cold) if markets == "cold" else ~rec.market.isin(self.cold)]
        periods = sorted(rec.period.dropna().unique())
        df = self.panel
        test = df[df.period.isin(periods) & df.y_grew.notna()].copy()
        test = test.merge(rec[["market", "period", "item_id", "score"]], on=["market", "period", "item_id"], how="left")
        covered = test.groupby(["market", "period"]).score.apply(lambda s: s.notna().mean())
        test = test[test.set_index(["market", "period"]).index.isin(covered[covered > 0].index)]
        test["model_score"] = test.score.fillna(-np.inf)
        if items is not None:                        # the one step that is ours
            test = test[test.item_id.isin(items)]
        res = self.fl.score_users(test, {name: "model_score", **self.fl.BASELINE_COLS, "random": "random"}, k)
        label = f"rolling({len(periods)}분기: {periods[0]}~{periods[-1]})" if len(periods) > 1 else periods[0]
        means = {sub: {m: (np.mean(v, axis=0).tolist(), len(v)) for m, v in res[sub].items() if v}
                 for sub in self.fl.SUBSETS}
        return label + ("" if markets == "all" else f" [{markets}]"), means, test.groupby(["market", "period"]).ngroups


def table(theirs: Theirs, means: dict, k: int) -> list:
    """Their script's table lines."""
    lines = []
    for sub, title in theirs.fl.SUBSETS.items():
        lines.append(f"\n[{title}]")
        for m, (mv, _) in means[sub].items():
            lines.append(f"  {m:<14} Recall@{k} {mv[0]:.3f}  Recall@10 {mv[1]:.3f}  NDCG@10 {mv[2]:.3f}  Hit@{k} {mv[3]:.3f}")
    return lines


def run_official(delivery: Path, results: Path, rec: Path, name: str, k: int, markets: str, out: Path) -> dict:
    """eval/score_recommendations.py as it is, in the delivery folder; its CSV moved out of their results/."""
    produced = results / ("spike_scores.csv" if markets == "all" else f"spike_scores_{markets}.csv")
    if produced.exists():
        raise UsageError(f"구축팀 결과 폴더에 이미 {produced.name}이 있어 덮어쓰지 않습니다: {produced}")
    cmd = [sys.executable, "-I", "-B", "-X", "utf8", "eval/score_recommendations.py", "--file", str(rec.resolve()),
           "--name", name, "--k", str(k), "--markets", markets]
    p = subprocess.run(cmd, cwd=delivery, capture_output=True, text=True, encoding="utf-8")
    if p.returncode != 0 or not produced.is_file():
        produced.unlink(missing_ok=True)
        raise CheckError(f"구축팀 채점 스크립트가 실패했습니다 (k {k}, {markets}, 종료 코드 {p.returncode}):\n"
                         + (p.stderr or p.stdout)[-2000:])
    stem = out / "official" / f"k{k}_{markets}"
    stem.with_suffix(".txt").write_text(p.stdout, encoding="utf-8")
    shutil.move(str(produced), stem.with_suffix(".csv"))
    return {"command": " ".join(["python", *cmd[5:]]), "txt": file_hash(stem.with_suffix(".txt")),
            "csv": file_hash(stem.with_suffix(".csv"))}


def check_official(theirs: Theirs, csv_path: Path, means: dict, name: str, k: int) -> float:
    """Their CSV (the model's rows) against the same steps run here without the cut: the largest difference."""
    rows = theirs.pd.read_csv(csv_path).to_dict("records")     # with k 10 their recall@k and recall@10 are one column
    if sorted(r["subset"] for r in rows) != sorted(s for s in means if name in means[s]):
        raise CheckError(f"{csv_path.name}의 부분집합이 다시 계산한 것과 다릅니다")
    diff = 0.0
    for r in rows:
        mv, n = means[r["subset"]][name]
        theirs_v = [r[c] for c in (f"recall@{k}", "recall@10", "ndcg@10", f"hit@{k}")]
        diff = max(diff, *(abs(a - b) for a, b in zip(mv, theirs_v)))
        if r["n_users"] != n:
            raise CheckError(f"{csv_path.name}의 {r['subset']} 사용자 수가 다릅니다: {r['n_users']} / {n}")
    if diff > TOLERANCE:
        raise CheckError(f"{csv_path.name}이 같은 단계를 다시 계산한 것과 다릅니다 (최대 차이 {diff:.2e})")
    return diff


def score_file(rec: Path, out: Path, name: str, delivery: Path, log=print) -> dict:
    if not rec.is_file():
        raise UsageError(f"추천 파일이 없습니다: {rec}")
    if out.exists():
        raise UsageError(f"이미 있습니다: {out}")
    theirs = Theirs(delivery)
    pd = theirs.pd
    markets_in_file = set(pd.read_csv(rec).user_id.str.extract(TARGET.pattern)[0].dropna())
    has = {"all": bool(markets_in_file), "warm": bool(markets_in_file - theirs.cold),
           "cold": bool(markets_in_file & theirs.cold)}
    tmp = out.with_name(f".{out.name}.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "official").mkdir(parents=True)
    runs, summary, hk_lines, largest = [], [], [], 0.0
    try:
        for k in KS:
            for markets in MARKETS:
                if not has[markets]:
                    runs.append({"k": k, "markets": markets, "skipped": "파일에 이 시장의 줄이 없습니다"})
                    continue
                official = run_official(delivery, theirs.results, rec, name, k, markets, tmp)
                result = {}
                for cand in CANDIDATES:
                    label, means, users = theirs.score(rec, name, k, markets, theirs.items[cand])
                    result[cand] = {"users": users}
                    for sub, methods in means.items():
                        summary += [(cand, k, markets, label, sub, m, *mv, n) for m, (mv, n) in methods.items()]
                    if cand == "all":
                        diff = check_official(theirs, tmp / "official" / f"k{k}_{markets}.csv", means, name, k)
                        largest = max(largest, diff)
                    else:
                        scored = means["all"][name][1] if name in means.get("all", {}) else 0
                        hk_lines += [f"\n=== {label} · 현대·기아 후보만 · k {k} ===",
                                     f"  현대·기아 후보가 있는 사용자 {users}명, 그 후보에 정답이 있어 채점한 사용자 "
                                     f"{scored}명 (전체 증가)",
                                     *table(theirs, means, k)]
                runs.append({"k": k, "markets": markets, "official": official, "users": result})
                log(f"k {k}, {markets}: 구축팀 스크립트 완료, 현대·기아 후보 채점 완료")
        (tmp / "hk_tables.txt").write_text("\n".join(hk_lines).lstrip("\n") + "\n", encoding="utf-8")
        pd.DataFrame(summary, columns=["candidates", "k", "markets", "eval", "subset", "method", "recall_k",
                                       "recall_10", "ndcg_10", "hit_k", "n_users"]).to_csv(
            tmp / "summary.csv", index=False, encoding="utf-8")
        import numpy
        record = {
            "tool": "tools/vm_score_eval.py", "name": name,
            "input": {"file": str(rec), "sha256": file_hash(rec), "markets": len(markets_in_file)},
            "delivery": {"dir": str(delivery), "files": {f: file_hash(delivery / f) for f in DELIVERY_FILES}},
            "hyundai_kia_items": len(theirs.items["hyundai_kia"]), "runs": runs,
            "check": {"max_abs_diff": largest, "tolerance": TOLERANCE,
                      "note": "같은 단계를 컷 없이 다시 계산한 값과 구축팀 스크립트의 CSV"},
            "outputs": {p.relative_to(tmp).as_posix(): file_hash(p) for p in sorted(tmp.rglob("*")) if p.is_file()},
            "env": {**git_info(), "python": platform.python_version(), "pandas": pd.__version__,
                    "numpy": numpy.__version__},
            "made": now(),
        }
        (tmp / "score_eval.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.rename(out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return record


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="vehicle_market rolling evaluation: the data team's scoring, and Hyundai/Kia only")
    p.add_argument("file", type=Path, help="recommendations file (user_id,item_id,score), tools/vm_scores.py collect")
    p.add_argument("--out", type=Path, required=True, help="the folder to write (must not exist)")
    p.add_argument("--name", default="SPiKE", help="the method name in the tables (default SPiKE)")
    p.add_argument("--delivery", type=Path, default=DELIVERY, help="the data team's delivery folder")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    try:
        record = score_file(a.file, a.out, a.name, a.delivery.resolve())
    except UsageError as e:
        print(f"오류: {e}")
        return 2
    except CheckError as e:
        print(f"확인 실패: {e}")
        return 3
    done = sum("official" in r for r in record["runs"])
    print(f"완료: 채점 {done}번 (건너뜀 {len(record['runs']) - done}번), 확인 최대 차이 {record['check']['max_abs_diff']:.1e} "
          f"-> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
