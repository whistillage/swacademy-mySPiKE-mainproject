"""Run one experiment of the vehicle_market rolling evaluation end to end (design 2.1 - 2.3, 3.5, 4.4 - 4.6, 5.2 - 5.8).

    python tools/vm_rolling_run.py run <experiment> --train-config configs/train/vm-rolling.json [--device cuda]
                                   [--quarters 2025Q4,2026Q1] [--no-score]
    python tools/vm_rolling_run.py prepare <variant> <cut> [--profile-config configs/profile/vm-recent.json]
    python tools/vm_rolling_run.py trial [--train-config configs/train/spike.json]
                                         [--small-config configs/train/spike-small.json] [--device cuda]

Experiments (design 3.5, 5.8, ch. 6): the folders of runs 1 and 2, the profile config, the train keys on top of
the base config, the cold-start method of the collected file:
    main      main folders, vm-recent; text (and a second file with the similar-market comparison)
    norev     main folders, vm-norev (profiles without reviews); text
    nokg      main folders, vm-nokg (profiles without KG sentences), kg false; text
    nomkt     nomkt folders, vm-recent; text (a cold-start market with an empty context: the profile "No
              information is available about this market.")
    nofta     nofta folders, vm-recent; text
    textoff   main folders, vm-recent, text_rho 0 and align_coef 0; similar (the text route needs trained
              projections)
    qtr       qtr folders (market x quarter users, "(ga)"), vm-recent; text
    ops       2026Q4 only: run 1 on the main folder of cut 2026Q3, run 2 on the ops folder of cut 2026Q4
              (every market); text; recommendations.csv, not scored (no answers yet)
The evaluation experiments score 2025Q4, 2026Q1, 2026Q2 and 2026Q3.

Steps of run, each skipped when it is done, so the same command continues after a stop:
    1 folders   each folder the experiment reads (prepare): tools/vm_rolling_data.py, preprocess.py --no-split
                (prep v1), make_profiles.py --stage all with prompts/vehicle_market_v2.json, make_embeddings.py,
                tools/vm_cold_profiles.py; in the main experiment's folders also tools/vm_future_check.py (once)
    2 training  per quarter P: run 1 on the folder of cut P-1, validated on its candidates (quarter P-1), with
                all quarters and with the last 8 (history_days 700: the reviews sit on the quarters' last days,
                700 days keep 8 of them). The higher valid Recall@10 picks the history (equal: all), and
                E = that run's best epoch + 1. Run 2 on the folder of cut P: exactly E epochs (valid none) with
                that history, scoring P's candidates (scores.csv). Then tools/vm_scores.py cold on it
    3 results   when every quarter of the experiment is done: tools/vm_scores.py collect ->
                <results>/<experiment>/recommendations_eval.csv (ops: recommendations.csv; main also
                recommendations_eval_similar.csv), then tools/vm_score_eval.py in the data team's environment
                (--eval-python) -> score/ (score_similar/), unless --no-score
The train configs of the runs are the base config with the experiment's keys and the run's (valid, history_days,
epochs), written to <results>/<experiment>/configs/<experiment>-r1-<history>.json and
<experiment>-r2-<history>-e<E>.json. A finished run with the same config, inputs and candidates file is reused.
<results>/<experiment>/rolling_run.json records each quarter's runs, valid scores, the history picked and E.

prepare: step 1 for one folder.

trial: the train settings trial (design 5.1). Run 1 of the first cut (the main folder of cut 2025Q3, all quarters,
validated on its 2025Q3 candidates) with 7 settings: the train config with batch size 1024 / 256 / 128 x learning
rate 1e-4 / 1e-3, and the small-data config. Configs in <results>/trial/configs/trial-b<batch>-lr<lr>.json and
trial-small.json, the valid scores in <results>/trial/rolling_run.json; the highest valid Recall@10 wins (equal:
the earlier). The winner becomes the base config of every experiment: configs/train/vm-rolling.json, the train
config with batch size 128 and learning rate 1e-3 (valid Recall@10 0.2550 of 7 settings, 2026-12-08).

The LLM stages call the Claude API: ANTHROPIC_API_KEY (~/.config/anthropic/env) must be set.
Exit codes: 0 done, 2 config error, 3 tracking error; otherwise the exit code of the step that stopped, which the
output names.
"""

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TOOLS))
import make_embeddings as me  # noqa: E402
import make_profiles as mp  # noqa: E402
import preprocess as pp  # noqa: E402
import run_pipeline as rp  # noqa: E402  (free_gpu)
import validate_dataset as vd  # noqa: E402
import vm_cold_profiles as cp  # noqa: E402
import vm_future_check as fc  # noqa: E402
import vm_rolling_data as rd  # noqa: E402
import vm_scores as vs  # noqa: E402

SRC = ROOT / "data" / "vehicle_market_v2"
RESULTS = ROOT / "data" / "vehicle_market_v2_rolling"
PROFILE_CONFIGS = ROOT / "configs" / "profile"
TRAIN_CONFIGS = ROOT / "configs" / "train"
ENCODER = ROOT / "configs" / "embedding" / "simcse-roberta-large.json"
EVAL_PYTHON = Path.home() / "venvs" / "vm_eval" / "bin" / "python"
DOMAIN_FILE = "vehicle_market_v2"
PREP = "v1"
EVAL_QUARTERS = ("2025Q4", "2026Q1", "2026Q2", "2026Q3")
OPS_QUARTER = "2026Q4"
HISTORY = {"all": 0, "last8": 700}             # design 2.3; equal valid scores keep "all" (the first)
VALID_K = 10                                   # design 2.4: valid Recall@10, the base config's first topk
RECORD = "rolling_run.json"
# nomkt folders: a cold-start market whose whole context was its market profile text (MKT_MK) gets this profile,
# without the LLM (decided 2026-12-08)
EMPTY_CONTEXT = "No information is available about this market."


@dataclass(frozen=True)
class Experiment:
    name: str
    profile: str                 # configs/profile/<profile>.json
    train: dict                  # keys on top of the base train config
    cold: str                    # vm_scores.py collect --cold
    run1_variant: str
    run2_variant: str
    quarters: tuple = EVAL_QUARTERS
    similar: bool = False        # also the file with the similar-market comparison (design 5.6)
    future_check: bool = False   # vm_future_check.py on its folders (design 4.5: the main experiment's)
    score: bool = True           # vm_score_eval.py (not ops: no answers)
    out_file: str = "recommendations_eval.csv"


EXPERIMENTS = {e.name: e for e in (
    Experiment("main", "vm-recent", {}, "text", "main", "main", similar=True, future_check=True),
    Experiment("norev", "vm-norev", {}, "text", "main", "main"),
    Experiment("nokg", "vm-nokg", {"kg": False}, "text", "main", "main"),
    Experiment("nomkt", "vm-recent", {}, "text", "nomkt", "nomkt"),
    Experiment("nofta", "vm-recent", {}, "text", "nofta", "nofta"),
    Experiment("textoff", "vm-recent", {"text_rho": 0.0, "align_coef": 0.0}, "similar", "main", "main"),
    Experiment("qtr", "vm-recent", {}, "text", "qtr", "qtr"),
    Experiment("ops", "vm-recent", {}, "text", "main", "ops", quarters=(OPS_QUARTER,), score=False,
               out_file="recommendations.csv"),
)}
# the train settings trial (design 5.1): run 1 of the first cut, all quarters, on the main folder
TRIAL = Experiment("trial", "vm-recent", {}, "text", "main", "main", quarters=(), future_check=True, score=False)
TRIAL_CUT = "2025Q3"
TRIAL_GRID = [(b, lr) for b in (1024, 256, 128) for lr in (1e-4, 1e-3)]   # batch size x learning rate


class StepFailed(Exception):
    def __init__(self, step: str, code: int, message: str = ""):
        super().__init__(message)
        self.step, self.code = step, code


def say(message: str):
    print(f"[rolling] {message}", flush=True)


@dataclass
class Context:
    src: Path = SRC
    results: Path = RESULTS
    profile_configs: Path = PROFILE_CONFIGS
    encoder: Path = ENCODER
    eval_python: Path = EVAL_PYTHON
    device: str = "cuda"
    log: object = field(default=say)

    def folder(self, variant: str, cut: str) -> Path:
        return rd.default_out(self.src, variant, cut)

    def profile_config(self, profile: str) -> Path:
        return self.profile_configs / f"{profile}.json"

    @property
    def embedding(self) -> str:
        return self.encoder.stem


def step(name: str, code: int):
    if code:
        raise StepFailed(name, code)


def previous(quarter: str) -> str:
    return rd.quarter_name(rd.quarter_index(quarter) - 1)


def candidates_file(folder: Path, quarter: str) -> Path:
    return folder / "eval" / f"c{quarter}.csv"


# ---------------------------------------------------------------- 1 folders

def check_prep(folder: Path) -> bool:
    """True if prep v1 is there, made without a split from the current raw/ files; False if it is not there."""
    meta = folder / "prep" / PREP / "meta.json"
    if not meta.is_file():
        return False
    record = json.loads(meta.read_text(encoding="utf-8"))
    changed = [n for n in vd.FILES if record.get("input_hash", {}).get(n) != pp.file_hash(folder / "raw" / n)]
    if changed or record.get("config", {}).get("split") is not None:
        raise mp.TrackingError(f"{meta.parent}가 지금 raw/ 파일로 나누지 않고 만든 prep이 아닙니다 "
                               f"(바뀐 파일 {changed}, split {record.get('config', {}).get('split')})")
    return True


def prepare(ctx: Context, variant: str, cut: str, profile: str, future_check: bool = False) -> Path:
    """Step 1 for one folder; every part skips what is done."""
    folder, config = ctx.folder(variant, cut), ctx.profile_config(profile)
    version = f"{PREP}_{profile}"
    ctx.log(f"폴더 준비: {folder} ({profile})")
    if not folder.exists():
        step("자료 도구", rd.main([str(ctx.src), "--variant", variant, "--cut", cut, "--out", str(folder)]))
    if not check_prep(folder):
        step("전처리", pp.main([str(folder), "--version", PREP, "--no-split"]))
    step("프로필", mp.main([str(folder), "--prep", PREP, "--config", str(config), "--stage", "all",
                          "--domain-file", DOMAIN_FILE]))
    step("임베딩", me.main([str(folder), "--profile", version, "--config", str(ctx.encoder)]))
    rp.free_gpu()
    step("콜드 스타트 프로필", cp.main([str(folder), "--prep", PREP, "--config", str(config), "--encoder",
                                    str(ctx.encoder), "--domain-file", DOMAIN_FILE]
                                   + (["--empty-context", EMPTY_CONTEXT] if variant == "nomkt" else [])))
    rp.free_gpu()
    if future_check and not (folder / "profile" / version / "future_check").exists():
        step("미래 지식 점검", fc.main([str(folder), "--profile", version]))
    return folder


# ---------------------------------------------------------------- 2 training

def derived_config(ctx: Context, exp: Experiment, base: dict, name: str, keys: dict) -> Path:
    """The base config with the experiment's and the run's keys. An existing file must say the same (a changed
    base config must not mix with runs of the old one)."""
    import train as tr
    path = ctx.results / exp.name / "configs" / f"{name}.json"
    text = json.dumps({**base, **exp.train, **keys}, ensure_ascii=False, indent=2) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise mp.TrackingError(f"학습 설정 {path}이 이미 있는데 지금 만든 것과 다릅니다 (기본 설정이 바뀌었으면 "
                               f"{path.parent}를 지우고 결과도 새로 만드세요)")
    path.parent.mkdir(parents=True, exist_ok=True)
    mp.write_atomic(path, text)
    tr.load_config(path)
    return path


def finished_run(folder: Path, version: str, embedding: str, config: Path, candidates: Path):
    """The newest done run of the folder with this profile, embedding, config (file and values), the current
    input hashes and this candidates file, or None."""
    import train as tr
    inputs = tr.find_inputs(folder, version, embedding)
    hashes = tr.check_records(inputs)
    values, cand = tr.recorded_config(tr.load_config(config)), mp.file_hash(candidates)
    for meta in sorted((folder / "train").glob("*/meta.json"), reverse=True):
        record = json.loads(meta.read_text(encoding="utf-8"))
        if (record.get("status") == "done" and record.get("profile_version") == version
                and record.get("embedding") == embedding and record.get("config_file") == config.name
                and record.get("config") == values and record.get("inputs") == hashes
                and record.get("candidates", {}).get("sha256") == cand):
            return meta.parent
    return None


def train_once(ctx: Context, folder: Path, profile: str, config: Path, candidates: Path) -> Path:
    import train as tr
    version = f"{PREP}_{profile}"
    run = finished_run(folder, version, ctx.embedding, config, candidates)
    if run:
        ctx.log(f"이미 끝난 학습을 씁니다: {run}")
        return run
    before = set((folder / "train").iterdir()) if (folder / "train").exists() else set()
    step("학습", tr.main([str(folder), "--profile", version, "--embedding", ctx.embedding, "--config", str(config),
                        "--device", ctx.device, "--candidates", str(candidates)]))
    rp.free_gpu()
    [run] = set((folder / "train").iterdir()) - before
    return run


def run_record(run: Path) -> dict:
    return json.loads((run / "meta.json").read_text(encoding="utf-8"))


def pick_history(first: dict) -> str:
    """Design 2.3: the history with the higher valid score; equal scores keep "all"."""
    return max(HISTORY, key=lambda h: (first[h]["valid"], h == "all"))


def run_quarter(ctx: Context, exp: Experiment, base: dict, quarter: str) -> dict:
    """Design 2.2, 2.3 for one scored quarter: run 1 with both histories, the pick, run 2, the cold-start scores."""
    prev = previous(quarter)
    folder1, folder2 = ctx.folder(exp.run1_variant, prev), ctx.folder(exp.run2_variant, quarter)
    metric = f"recall@{VALID_K}"
    first = {}
    for history, days in HISTORY.items():
        config = derived_config(ctx, exp, base, f"{exp.name}-r1-{history}", {"valid": "candidates", "history_days": days})
        run = train_once(ctx, folder1, exp.profile, config, candidates_file(folder1, prev))
        m = run_record(run)
        first[history] = {"run": str(run), "config": config.name, "valid": m["valid"][metric],
                          "best_epoch": m["best_epoch"], "epochs_run": m["epochs_run"],
                          "history": m.get("history")}
    picked = pick_history(first)
    epochs = first[picked]["best_epoch"] + 1
    config = derived_config(ctx, exp, base, f"{exp.name}-r2-{picked}-e{epochs}",
                            {"valid": "none", "epochs": epochs, "history_days": HISTORY[picked]})
    run2 = train_once(ctx, folder2, exp.profile, config, candidates_file(folder2, quarter))
    if not (run2 / vs.COLD_RECORD).exists():
        step("콜드 스타트 점수", vs.main(["cold", str(run2), "--device", ctx.device]))
        rp.free_gpu()
    ctx.log(f"{quarter}: 이력 {picked} (검증 {metric} 전체 {first['all']['valid']:.4f}, 최근 8개 분기 "
            f"{first['last8']['valid']:.4f}), {epochs} epoch -> {run2}")
    return {"quarter": quarter, "run1_folder": str(folder1), "validated_on": prev, "run1": first,
            "picked": picked, "epochs": epochs, "run2": {"run": str(run2), "config": config.name},
            "cold": json.loads((run2 / vs.COLD_RECORD).read_text(encoding="utf-8"))["methods"]}


# ---------------------------------------------------------------- 3 results

def collect_once(ctx: Context, runs: list, cold: str, out: Path):
    record = out.with_suffix(".json")
    if out.exists() and record.exists():
        r = json.loads(record.read_text(encoding="utf-8"))
        if [p["run"] for p in r["runs"]] == [str(run) for run in runs] and r["cold"] == cold \
                and r["output"].get(out.name) == mp.file_hash(out):
            ctx.log(f"이미 모았습니다: {out}")
            return
        raise mp.TrackingError(f"{out}이 지금의 학습과 다른 학습으로 만든 파일입니다 (다시 만들려면 {out.name}, "
                               f"{record.name}를 지우세요)")
    step("모으기", vs.main(["collect", *map(str, runs), "--cold", cold, "--out", str(out)]))


def score_once(ctx: Context, file: Path, out: Path):
    record = out / "score_eval.json"
    if out.exists():
        if record.exists() and json.loads(record.read_text(encoding="utf-8"))["input"]["sha256"] == mp.file_hash(file):
            ctx.log(f"이미 채점했습니다: {out}")
            return
        raise mp.TrackingError(f"{out}이 지금의 {file.name}로 채점한 것이 아닙니다 (다시 하려면 {out}를 지우세요)")
    cmd = [str(ctx.eval_python), "-B", str(TOOLS / "vm_score_eval.py"), str(file), "--out", str(out),
           "--delivery", str(ctx.src / "spike_delivery")]
    step("채점", subprocess.run(cmd, cwd=ROOT).returncode)


def write_record(ctx: Context, exp: Experiment, record: dict):
    folder = ctx.results / exp.name
    folder.mkdir(parents=True, exist_ok=True)
    record.update(updated=mp.now(), env=mp.git_info())
    mp.write_atomic(folder / RECORD, json.dumps(record, ensure_ascii=False, indent=2) + "\n")


def load_base(path: Path) -> dict:
    import train as tr
    base = tr.load_config(path)
    if base["topk"][0] != VALID_K:
        raise ValueError(f"기본 학습 설정의 topk 첫 값이 {VALID_K}이어야 합니다 (검증 Recall@{VALID_K}, 설계 2.4절): "
                         f"{path} {base['topk']}")
    return base


def run_experiment(ctx: Context, exp: Experiment, base_path: Path, quarters: tuple = None, score: bool = True) -> dict:
    base = load_base(base_path)
    quarters = quarters or exp.quarters
    if not set(quarters) <= set(exp.quarters):
        raise ValueError(f"{exp.name}의 분기는 {', '.join(exp.quarters)}입니다: {', '.join(quarters)}")
    record = {"experiment": exp.name, "base_config": {"file": str(base_path), "sha256": mp.file_hash(base_path)},
              "profile_config": exp.profile, "train_keys": exp.train, "encoder": ctx.embedding, "device": ctx.device,
              "history": HISTORY, "valid_metric": f"recall@{VALID_K}", "quarters": []}

    ctx.log(f"1 폴더: {exp.name}")
    folders = sorted({(exp.run1_variant, previous(q)) for q in quarters} | {(exp.run2_variant, q) for q in quarters})
    for variant, cut in folders:
        prepare(ctx, variant, cut, exp.profile, exp.future_check)

    ctx.log(f"2 학습: {', '.join(quarters)}")
    for quarter in quarters:
        record["quarters"].append(run_quarter(ctx, exp, base, quarter))
        write_record(ctx, exp, record)

    if tuple(quarters) != exp.quarters:
        ctx.log(f"3 결과: 분기 일부만 돌려 건너뜁니다 ({', '.join(quarters)} / {', '.join(exp.quarters)})")
        return record
    ctx.log("3 결과")
    runs = [Path(q["run2"]["run"]) for q in record["quarters"]]
    folder = ctx.results / exp.name
    files = {exp.cold: (folder / exp.out_file, folder / "score")}
    if exp.similar:
        files["similar"] = (folder / exp.out_file.replace(".csv", "_similar.csv"), folder / "score_similar")
    record["files"] = {}
    for cold, (out, score_dir) in files.items():
        collect_once(ctx, runs, cold, out)
        record["files"][cold] = {"file": str(out), "sha256": mp.file_hash(out)}
        if exp.score and score:
            score_once(ctx, out, score_dir)
            record["files"][cold]["score"] = str(score_dir)
    write_record(ctx, exp, record)
    return record


# ---------------------------------------------------------------- the train settings trial (design 5.1)

def lr_name(lr: float) -> str:
    return f"{lr:.0e}".replace("e-0", "e-")                   # 0.0001 -> 1e-4


def run_trial(ctx: Context, base_path: Path, small_path: Path) -> dict:
    """Run 1 of the first cut (the main folder of cut 2025Q3, all quarters, validated on 2025Q3) with each setting
    of design 5.1: the base config with each batch size x learning rate of TRIAL_GRID, and the small-data config.
    The highest valid Recall@10 wins (equal: the earlier in this order)."""
    base, small = load_base(base_path), load_base(small_path)
    folder = prepare(ctx, TRIAL.run1_variant, TRIAL_CUT, TRIAL.profile, TRIAL.future_check)
    candidates = candidates_file(folder, TRIAL_CUT)
    settings = [(f"trial-b{b}-lr{lr_name(lr)}", base_path, base, {"batch_size": b, "lr": lr}) for b, lr in TRIAL_GRID]
    settings.append(("trial-small", small_path, small, {}))
    record = {"experiment": TRIAL.name, "folder": str(folder), "candidates": str(candidates),
              "profile_config": TRIAL.profile, "encoder": ctx.embedding, "device": ctx.device,
              "valid_metric": f"recall@{VALID_K}", "settings": []}
    for name, path, cfg, keys in settings:
        config = derived_config(ctx, TRIAL, cfg, name, {**keys, "valid": "candidates", "history_days": 0})
        run = train_once(ctx, folder, TRIAL.profile, config, candidates)
        m = run_record(run)
        record["settings"].append({
            "config": config.name, "from": {"file": str(path), "sha256": mp.file_hash(path)}, "keys": keys,
            "batch_size": m["config"]["batch_size"], "lr": m["config"]["lr"], "mae_msize": m["config"]["mae_msize"],
            "valid": m["valid"], "best_epoch": m["best_epoch"], "epochs_run": m["epochs_run"],
            "started": m["started"], "finished": m["finished"], "run": str(run)})
        write_record(ctx, TRIAL, record)
    metric = f"recall@{VALID_K}"
    best = max(record["settings"], key=lambda s: s["valid"][metric])
    record["best"] = best["config"]
    write_record(ctx, TRIAL, record)
    for s in record["settings"]:
        ctx.log(f"{'*' if s is best else ' '} {s['config']:<22} 배치 {s['batch_size']:>4}, 학습률 {lr_name(s['lr'])}, "
                f"mae_msize {s['mae_msize']:>3}: 검증 {metric} {s['valid'][metric]:.4f}, 최고 epoch {s['best_epoch']} "
                f"/ {s['epochs_run']}")
    return record


# ---------------------------------------------------------------- driver

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="vehicle_market rolling evaluation: one experiment end to end")
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="folders, training (run 1 twice, run 2) per quarter, collected file, scores")
    r.add_argument("experiment", choices=sorted(EXPERIMENTS))
    r.add_argument("--train-config", required=True, type=Path, help="the base train config (design 5.1)")
    r.add_argument("--device", default="cuda", help="cuda or cpu (default cuda)")
    r.add_argument("--quarters", help="only these of the experiment's quarters, e.g. 2025Q4 (no results step)")
    r.add_argument("--no-score", action="store_true", help="collect, but do not score")
    r.add_argument("--eval-python", type=Path, default=EVAL_PYTHON, help=f"the data team's environment ({EVAL_PYTHON})")
    q = sub.add_parser("prepare", help="step 1 for one folder")
    q.add_argument("variant", choices=rd.VARIANTS)
    q.add_argument("cut", help="e.g. 2025Q3")
    q.add_argument("--profile-config", type=Path, default=PROFILE_CONFIGS / "vm-recent.json")
    t = sub.add_parser("trial", help="the train settings trial (design 5.1)")
    t.add_argument("--train-config", type=Path, default=TRAIN_CONFIGS / "spike.json",
                   help="the config the grid changes (default configs/train/spike.json)")
    t.add_argument("--small-config", type=Path, default=TRAIN_CONFIGS / "spike-small.json",
                   help="the small-data config (default configs/train/spike-small.json)")
    t.add_argument("--device", default="cuda", help="cuda or cpu (default cuda)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    ctx = Context(device=getattr(a, "device", "cuda"), eval_python=getattr(a, "eval_python", EVAL_PYTHON))
    try:
        if a.command == "prepare":
            profile = a.profile_config.stem
            if a.profile_config.resolve() != ctx.profile_config(profile).resolve():
                raise ValueError(f"프로필 설정은 {PROFILE_CONFIGS}에 있어야 합니다: {a.profile_config}")
            out = prepare(ctx, a.variant, a.cut, profile, future_check=a.variant == "main" and profile == "vm-recent")
        else:
            import torch
            if a.device.startswith("cuda") and not torch.cuda.is_available():
                raise ValueError("CUDA를 쓸 수 없습니다 (--device cpu로 실행하거나 GPU를 확인하세요)")
        if a.command == "trial":
            run_trial(ctx, a.train_config, a.small_config)
            out = ctx.results / TRIAL.name
        elif a.command == "run":
            quarters = tuple(a.quarters.split(",")) if a.quarters else None
            record = run_experiment(ctx, EXPERIMENTS[a.experiment], a.train_config, quarters, score=not a.no_score)
            out = ctx.results / record["experiment"]
    except StepFailed as e:
        say(f"{e.step}에서 멈췄습니다 (종료 코드 {e.code}). 위 메시지를 보고 고친 뒤 같은 명령을 다시 실행하면 "
            f"끝난 것은 건너뛰고 이어서 합니다")
        return e.code
    except (ValueError, rd.UsageError) as e:
        say(f"설정 오류: {e}")
        return 2
    except mp.TrackingError as e:
        say(f"추적 오류: {e}")
        return 3
    say(f"완료: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
