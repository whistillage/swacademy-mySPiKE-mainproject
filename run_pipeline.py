"""One command from a domain's raw/ to a trained model (generalization design chapter 5).

    python run_pipeline.py data/<domain> [--prep v1]
        [--profile-config configs/profile/qwen3-4b.json]
        [--embedding-config configs/embedding/simcse-roberta-large.json]
        [--train-config configs/train/spike.json] [--device cuda] [--domain-file NAME]

A new domain needs only data/<domain>/raw/ (the 5 spec files) and prompts/<domain>.json; every argument
has a default. Steps (design 5.2), each skipped when it is already done:

    0 check       everything the steps need, before anything is made (design 5.3)
    1 prep        preprocess.py --version <prep>. An existing prep must come from the current raw/ files
    2 profiles    make_profiles.py --stage all (the LLM stages need a running llama-server, or the Claude API
                  with a profile config of "backend": "claude", LLM profile design 6.7)
    3 server      stops while the LLM server still answers: the GPU cannot hold it together with the
                  encoder or the model. Turn it off and run the same command again. Skipped with the Claude API
    4 embeddings  make_embeddings.py
    5 training    train.py, unless a finished run with the same inputs and config already exists
    6 summary     the training folder and its valid / test results

Each script's main() runs in this process with the arguments its own command line would get, so it checks,
records and skips exactly as when run alone (design 5.4). Preprocessing options (split, filters) are not
taken: run preprocess.py by hand into a new version and pass it with --prep.

Exit codes (design 5.5): 0 done, 2 check failed, 6 LLM server still on; otherwise the exit code of the step
that stopped, which the output names (a prep made from other raw/ files: 3).
"""

import argparse
import asyncio
import csv
import gc
import importlib.util
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import make_embeddings as me
import make_profiles as mp
import preprocess as pp
import validate_dataset as vd

ROOT = Path(__file__).resolve().parent
DEFAULT_PROFILE_CONFIG = ROOT / "configs" / "profile" / "qwen3-4b.json"
DEFAULT_EMBEDDING_CONFIG = ROOT / "configs" / "embedding" / "simcse-roberta-large.json"
DEFAULT_TRAIN_CONFIG = ROOT / "configs" / "train" / "spike.json"

# Every package some step needs (requirements.txt, requirements-gpu.txt), checked before the first step so
# that a missing one does not show only after the LLM stages.
PACKAGES = ("openai", "numpy", "torch", "transformers", "torch_geometric", "torch_scatter", "scipy", "tensorboard")
# Directory rules chapter 2: lowercase letters, digits and '_'. A leading '_' would pick prompts/_sample.json.
DOMAIN_NAME = re.compile(r"[a-z0-9][a-z0-9_]*")
HANGUL = re.compile(r"[ᄀ-ᇿ㄰-㆏가-힣]")
KOREAN_SHARE = 0.10            # design 7.2: from this share on, data counts as Korean (input_language "ko" needed)
SERVER_CHECK_TIMEOUT = 5.0     # seconds

EXIT_CHECK = 2
EXIT_TRACKING = 3              # as the steps' tracking errors: a prep from other raw/ files
EXIT_SERVER_ON = 6


@dataclass(frozen=True)
class Pipeline:
    """One invocation: the domain folder and the versions and config files of its steps."""
    domain_dir: Path
    prep: str
    profile_config: Path
    embedding_config: Path
    train_config: Path
    device: str
    domain_file: str | None = None    # make_profiles.py --domain-file: prompts/<domain_file>.json

    @property
    def domain(self) -> str:
        return self.domain_dir.name

    @property
    def prompts_name(self) -> str:
        return self.domain_file or self.domain

    @property
    def raw_dir(self) -> Path:
        return self.domain_dir / "raw"

    @property
    def prep_dir(self) -> Path:
        return self.domain_dir / "prep" / self.prep

    @property
    def profile_version(self) -> str:
        return f"{self.prep}_{self.profile_config.stem}"     # make_profiles.py's folder name

    @property
    def embedding(self) -> str:
        return self.embedding_config.stem                    # make_embeddings.py's folder name


def say(message: str):
    print(f"[pipeline] {message}", flush=True)


# ---------------------------------------------------------------- 0 check (design 5.3)

def korean_shares(raw_dir: Path) -> tuple:
    """Shares of the reviews and of the item names that hold Hangul. Lines or rows that do not parse are
    left to the validation in preprocess.py."""
    reviews = korean_reviews = 0
    with open(raw_dir / "interactions.jsonl", encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                review = json.loads(line).get("review")
            except (json.JSONDecodeError, AttributeError):
                continue
            if isinstance(review, str) and review:
                reviews += 1
                korean_reviews += bool(HANGUL.search(review))
    names = korean_names = 0
    with open(raw_dir / "items.csv", encoding="utf-8-sig", errors="replace", newline="") as f:
        for row in csv.DictReader(f):
            name = row.get("name")
            if isinstance(name, str) and name:
                names += 1
                korean_names += bool(HANGUL.search(name))
    return korean_reviews / reviews if reviews else 0.0, korean_names / names if names else 0.0


def checked_config(path: Path, load):
    """A config file of one step: the name rule of every step, then that step's own loader."""
    if path.suffix != ".json" or not mp.METHOD_NAME.fullmatch(path.stem):
        raise ValueError(f"설정 파일 이름은 영어 소문자, 숫자, '-'만 쓴 .json이어야 합니다: {path}")
    try:
        return load(path)
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from None


def check(p: Pipeline) -> mp.Settings:
    """Design 5.3. Raises ValueError naming the first problem. Returns the profile settings."""
    if not p.domain_dir.is_dir():
        raise ValueError(f"도메인 폴더가 없습니다: {p.domain_dir}")
    if not DOMAIN_NAME.fullmatch(p.domain) or p.domain == "aux":
        raise ValueError(f"도메인 폴더 이름은 영어 소문자, 숫자, '_'만 쓰고 '_'로 시작하지 않아야 합니다 "
                         f"(aux는 쓸 수 없음): {p.domain}")
    missing = [name for name in vd.FILES if not (p.raw_dir / name).is_file()]
    if missing:
        raise ValueError(f"제출 파일이 없습니다: {', '.join(missing)} ({p.raw_dir})")
    missing = [name for name in PACKAGES if importlib.util.find_spec(name) is None]
    if missing:
        raise ValueError(f"패키지가 없습니다: {', '.join(missing)} (pip install -r requirements.txt -r requirements-gpu.txt)")
    if p.domain_file is not None and not mp.DOMAIN_FILE_NAME.fullmatch(p.domain_file):
        raise ValueError(f"도메인 파일 이름은 영어 소문자, 숫자, '_'만 쓰고 '_'로 시작하지 않아야 합니다: {p.domain_file}")
    prompts = mp.load_prompts(p.prompts_name)
    settings = checked_config(p.profile_config, mp.load_settings)
    try:
        mp.require_llm_package(settings)    # the Claude API: anthropic and the key (LLM profile design 6.7)
    except ValueError as e:
        raise ValueError(f"{p.profile_config}: {e}") from None
    checked_config(p.embedding_config, me.load_settings)
    import train                      # imports torch, so only after the package check
    checked_config(p.train_config, train.load_config)
    if p.device.startswith("cuda"):
        import torch
        if not torch.cuda.is_available():
            raise ValueError("CUDA를 쓸 수 없습니다 (--device cpu로 실행하거나 GPU를 확인하세요)")
    reviews, names = korean_shares(p.raw_dir)
    if reviews >= KOREAN_SHARE or names >= KOREAN_SHARE:
        # Korean data: the domain file must say so, and only Claude reads it (design 7.2)
        shares = f"한글이 든 리뷰 {reviews:.0%}, 아이템 이름 {names:.0%}"
        if mp.input_language(prompts) != "ko":
            raise ValueError(f"한국어 데이터입니다 ({shares}). 도메인 파일에 \"input_language\": \"ko\"를 적고 "
                             f"Claude 프로필 설정으로 실행하세요 (도메인 일반화 설계서 7.2절)")
        if not settings.claude:
            raise ValueError(f"한국어 데이터는 Claude 프로필 설정으로만 돌립니다 ({shares}, {p.profile_config}) "
                             f"(도메인 일반화 설계서 7.2절)")
    return settings


# ---------------------------------------------------------------- steps (design 5.2)

def run_prep(p: Pipeline) -> int:
    """Step 1. An existing prep is kept only if it was made from the current raw/ files."""
    meta = p.prep_dir / "meta.json"
    if not meta.is_file():
        return pp.main([str(p.domain_dir), "--version", p.prep])
    recorded = json.loads(meta.read_text(encoding="utf-8")).get("input_hash", {})
    changed = [name for name in vd.FILES if recorded.get(name) != pp.file_hash(p.raw_dir / name)]
    if changed:
        say(f"추적 오류: {', '.join(changed)}이 {p.prep_dir}를 만든 뒤 바뀌었습니다. "
            f"새 제출본이면 새 prep 버전으로 실행하세요 (예: --prep v2)")
        return EXIT_TRACKING
    say(f"이미 완료되어 건너뜁니다: {p.prep_dir} (raw 파일 5개가 기록과 같음)")
    return 0


def llm_server_answers(settings: mp.Settings) -> bool:
    """Step 3: does anything answer at the profile config's base_url? Any HTTP answer counts."""
    import openai

    async def ask() -> bool:
        async with mp.make_client(settings) as client:
            try:
                await client.with_options(timeout=SERVER_CHECK_TIMEOUT).get("/models", cast_to=object)
            except openai.APIConnectionError:          # refused or timed out: nothing there
                return False
            except openai.APIStatusError:
                return True
            return True
    return asyncio.run(ask())


def finished_run(p: Pipeline):
    """Step 5: the newest done run with the same profile, embedding, config file and values, and input
    hashes, or None. Inputs that do not check out are left to train.py, which reports them."""
    import train
    try:
        inputs = train.find_inputs(p.domain_dir, p.profile_version, p.embedding)
        hashes = train.check_records(inputs)
    except (ValueError, mp.TrackingError):
        return None
    config = train.recorded_config(train.load_config(p.train_config))   # as a run records it
    for meta in sorted((p.domain_dir / "train").glob("*/meta.json"), reverse=True):
        try:
            record = json.loads(meta.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if (record.get("status") == "done" and record.get("profile_version") == p.profile_version
                and record.get("embedding") == p.embedding and record.get("config_file") == p.train_config.name
                and record.get("config") == config and record.get("inputs") == hashes):
            return meta.parent
    return None


def free_gpu():
    """Design 5.4: give back the memory a step cached (the encoder's) before the next one."""
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()


def summary(run_dir: Path):
    record = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    say(f"학습 결과: {run_dir} (best epoch {record['best_epoch']}, {record['epochs_run']} epoch)")
    for split in ("valid", "test"):
        say(f"  {split}: " + ", ".join(f"{name} {value:.4f}" for name, value in record[split].items()))


def stopped(step: str, code: int) -> int:
    say(f"{step}에서 멈췄습니다 (종료 코드 {code}). 위 메시지를 보고 고친 뒤 같은 명령을 다시 실행하면 "
        f"끝난 단계는 건너뛰고 이어서 합니다")
    return code


# ---------------------------------------------------------------- driver

def parse_args(argv=None) -> Pipeline:
    a = argparse.ArgumentParser(description="SPiKE pipeline: data/<domain>/raw -> prep -> profiles -> embeddings -> training")
    a.add_argument("domain_dir", type=Path, help="domain folder, e.g. data/book")
    a.add_argument("--prep", default="v1", help="prep version (default v1)")
    a.add_argument("--profile-config", type=Path, default=DEFAULT_PROFILE_CONFIG)
    a.add_argument("--embedding-config", type=Path, default=DEFAULT_EMBEDDING_CONFIG)
    a.add_argument("--train-config", type=Path, default=DEFAULT_TRAIN_CONFIG)
    a.add_argument("--device", default="cuda", help="training device, cuda or cpu (default cuda)")
    a.add_argument("--domain-file", help="read prompts/<NAME>.json instead of the domain folder's own name")
    n = a.parse_args(argv)
    return Pipeline(n.domain_dir, n.prep, n.profile_config, n.embedding_config, n.train_config, n.device,
                    n.domain_file)


def main(argv=None) -> int:
    p = parse_args(argv)
    say(f"(0) 준비 확인: {p.domain_dir}")
    try:
        settings = check(p)
    except ValueError as e:
        say(f"준비 확인 실패: {e}")
        return EXIT_CHECK

    say(f"(1) 전처리: {p.raw_dir} -> {p.prep_dir}")
    code = run_prep(p)
    if code:
        return stopped("전처리", code)

    say(f"(2) 프로필: {p.domain_dir / 'profile' / p.profile_version}")
    code = mp.main([str(p.domain_dir), "--prep", p.prep, "--config", str(p.profile_config), "--stage", "all"]
                   + (["--domain-file", p.domain_file] if p.domain_file else []))
    if code:
        return stopped("프로필", code)

    if settings.claude:
        say("(3) LLM 서버 확인: Claude API를 써서 건너뜁니다")
    else:
        say(f"(3) LLM 서버 확인: {settings.base_url}")
        if llm_server_answers(settings):
            say("LLM 서버가 아직 켜져 있습니다. GPU 메모리가 모자라 임베딩·학습과 함께 돌릴 수 없으니, 서버를 끄고 "
                "같은 명령을 다시 실행하세요 (끝난 단계는 건너뜁니다)")
            return EXIT_SERVER_ON

    say(f"(4) 임베딩: {p.embedding}")
    code = me.main([str(p.domain_dir), "--profile", p.profile_version, "--config", str(p.embedding_config)])
    free_gpu()
    if code:
        return stopped("임베딩", code)

    say(f"(5) 학습: {p.train_config.name}, {p.device}")
    run_dir = finished_run(p)
    if run_dir:
        say(f"이미 완료되어 건너뜁니다: {run_dir} (입력과 설정이 같은 끝난 실행)")
    else:
        import train
        code = train.main([str(p.domain_dir), "--profile", p.profile_version, "--embedding", p.embedding,
                           "--config", str(p.train_config), "--device", p.device])
        free_gpu()
        if code:
            return stopped("학습", code)
        run_dir = finished_run(p)
        if run_dir is None:
            say("추적 오류: 방금 끝난 학습 폴더를 찾지 못했습니다")
            return EXIT_TRACKING

    say("(6) 요약")
    summary(run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
