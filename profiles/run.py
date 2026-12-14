"""한 번의 실행, 명령줄, 진행 (설계서 9장) (make_profiles.py를 나눈 것, 10-4 D)."""

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

from profiles.settings import (
    ALL_STAGES,
    DOMAIN_FILE_NAME,
    LLM_STAGES,
    METHOD_NAME,
    STAGES,
    STAGE_RUNNERS,
    Settings,
    load_settings,
)
from profiles.prep import PrepError
from profiles.llm_server import ServerError, require_llm_package
from profiles.llm_stages import StageIncomplete
from profiles.tracking import TrackingError
from profiles.prompts import load_prompts

# ---------------------------------------------------------------- run

@dataclass(frozen=True)
class Run:
    """One invocation: where to read, where to write, which stage, with which settings."""
    domain_dir: Path
    prep_version: str
    config_path: Path
    stage: str
    settings: Settings
    domain_file: str | None = None    # --domain-file: prompts/<domain_file>.json instead of the folder name

    @property
    def prompts_name(self) -> str:
        return self.domain_file or self.domain_dir.name

    @property
    def method(self) -> str:
        return self.config_path.stem

    @property
    def prep_dir(self) -> Path:
        return self.domain_dir / "prep" / self.prep_version

    @property
    def out_dir(self) -> Path:
        return self.domain_dir / "profile" / f"{self.prep_version}_{self.method}"


def check_run(run: Run):
    """Checks that need no prep data. Raises ValueError."""
    if run.config_path.suffix != ".json":
        raise ValueError(f"설정 파일은 .json이어야 합니다: {run.config_path}")
    if not METHOD_NAME.fullmatch(run.method):
        raise ValueError(f"설정 파일 이름은 영어 소문자, 숫자, '-'만 쓸 수 있습니다: {run.config_path.name}")
    if not (run.prep_dir / "meta.json").is_file():
        raise ValueError(f"prep 폴더가 없거나 meta.json이 없습니다: {run.prep_dir}")
    if run.domain_file is not None and not DOMAIN_FILE_NAME.fullmatch(run.domain_file):
        raise ValueError(f"도메인 파일 이름은 영어 소문자, 숫자, '_'만 쓰고 '_'로 시작하지 않아야 합니다: {run.domain_file}")
    stages = ALL_STAGES if run.stage == "all" else (run.stage,)   # all: everything checked before the first stage
    missing = [stage for stage in stages if stage not in STAGE_RUNNERS]
    if missing:
        raise ValueError(f"아직 구현되지 않은 단계입니다: {', '.join(missing)}")
    if any(stage in LLM_STAGES for stage in stages):
        require_llm_package(run.settings)
    if any(stage in LLM_STAGES or stage == "aux_raw" for stage in stages):   # aux_raw: aux_items_word (generalization 4.1)
        load_prompts(run.prompts_name)


# ---------------------------------------------------------------- driver

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="SPiKE profiles: data/<domain>/prep/<ver> -> data/<domain>/profile/<ver>_<method>")
    p.add_argument("domain_dir", type=Path, help="domain folder, e.g. data/book")
    p.add_argument("--prep", required=True, help="prep version to read, e.g. v1")
    p.add_argument("--config", required=True, type=Path, help="configs/profile/<method>.json")
    p.add_argument("--stage", required=True, choices=STAGES)
    p.add_argument("--domain-file", help="read prompts/<NAME>.json instead of the domain folder's own name")
    return p.parse_args(argv)


def main(argv=None) -> int:
    """Exit codes: 0 success, 2 config error, 3 prep / output / tracking error, 4 stage incomplete (some
    entities failed; rerun to retry them), 5 server error (wrong server or model, refused request, prompt
    token mismatch). --stage all (generalization design 4.2): the six stages in order, each checked and
    skipped when done as on its own; the first stage that does not succeed stops it with its exit code."""
    a = parse_args(argv)
    try:
        run = Run(domain_dir=a.domain_dir, prep_version=a.prep, config_path=a.config, stage=a.stage,
                  settings=load_settings(a.config), domain_file=a.domain_file)
        check_run(run)
    except ValueError as e:
        print(f"설정 오류: {e}")
        return 2
    if run.stage != "all":
        return run_stage(run)
    for stage in ALL_STAGES:
        code = run_stage(replace(run, stage=stage))
        if code:
            print(f"[all] {stage}에서 멈췄습니다 (종료 코드 {code}). "
                  f"고친 뒤 같은 명령을 다시 실행하면 끝난 단계는 건너뛰고 이어서 합니다")
            return code
    print(f"[all] 6단계가 모두 끝났습니다: {run.out_dir}")
    return 0


def run_stage(run: Run) -> int:
    """One stage; its errors become exit codes (see main)."""
    try:
        STAGE_RUNNERS[run.stage](run)
    except PrepError as e:
        print(f"prep 오류: {e}")
        return 3
    except TrackingError as e:
        print(f"추적 오류: {e}")
        return 3
    except StageIncomplete as e:
        print(f"미완료: {e}")
        return 4
    except ServerError as e:
        print(f"서버 오류: {e}")
        return 5
    return 0
