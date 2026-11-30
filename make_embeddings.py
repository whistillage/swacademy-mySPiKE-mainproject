"""Embed LLM profiles: profile/<profile version>/llm/ -> profile/<profile version>/emb/<encoder>/
(embedding design v1.0).

    python make_embeddings.py data/<domain> --profile <profile version> --config configs/embedding/<encoder>.json

    e.g. python make_embeddings.py data/book --profile v1_qwen3-4b --config configs/embedding/simcse-roberta-large.json

The command line takes only paths; every other setting lives in the config file (design chapter 8).
The output folder name is the config file name (design chapter 3, 7.1).

Input: the final LLM profile files llm/<kind>_llm_profiles.jsonl (<kind> = item | aux | user), whose
stages must be done in the profile meta.json (completeness rule, LLM profile design chapter 3). The
texts are encoded as they are (design chapter 4, 5).

Finished embeddings (all three .npz files and a done record) are skipped after checking they still
match the config, the input files and their own files; the code never deletes anything (design 9).

Output (design chapter 7):
    profile/<ver>/emb/<encoder>/item_embeddings.npz   ids: item_idx strings, embeddings: float32 [items, d]
    profile/<ver>/emb/<encoder>/aux_embeddings.npz    ids: node_idx strings (item count + aux_idx)
    profile/<ver>/emb/<encoder>/user_embeddings.npz   ids: user_idx strings
    profile/<ver>/emb/<encoder>/meta.json             inputs, config, model, environment, stats
    profile/<ver>/emb/<encoder>/embed.log             progress lines

Needs torch, transformers and numpy (requirements-embed.txt). They are imported only when used, so the
checks and most tests run without them.
"""

import argparse
import importlib.metadata
import importlib.util
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from make_profiles import (METHOD_NAME, PROGRESS_EVERY, Log, TrackingError, file_hash, finished_source,
                           format_duration, git_info, now, percentiles, stage_differences, type_ok, write_atomic)


# ---------------------------------------------------------------- config file

# Design chapter 8. Every key is required; unknown keys are an error, as in the profile config.
CONFIG_KEYS = {
    "model": str,             # Hugging Face model name
    "revision": str,          # model repository commit to download, 40 hex digits (design 5.4)
    "weights_file": str,      # the weights file in the repository; only this one is downloaded and loaded
    "weights_sha256": str,    # SHA-256 of the weights file, checked before loading (design 5.4)
    "pooling": str,           # how the token vectors become one vector (design 5.3)
    "normalize": bool,        # L2-normalize the vectors; the authors' are not (design chapter 2)
    "max_length": int,        # input tokens; longer texts are cut and counted (design 5.2)
    "dtype": str,             # computation precision (design 5.5)
    "batch_size": int,        # texts per forward pass; changes speed and memory only (design 5.5)
    "source": str,            # which profiles to embed (design chapter 8)
}
POOLINGS = ("pooler", "cls", "mean")
# Only the values implemented so far. Others would be added here, so the keys never have to be added later.
DTYPES = ("float32",)        # fp16 changes the vectors slightly (cosine ~0.9999), design 5.5
SOURCES = ("llm",)           # raw profiles need a cut rule first (improvements 4.1)
HEX40 = re.compile(r"[0-9a-f]{40}")
HEX64 = re.compile(r"[0-9a-f]{64}")
WEIGHTS_FILE = re.compile(r"[^/\\]+\.(bin|safetensors)")
PACKAGES = ("torch", "transformers")


@dataclass(frozen=True)
class Settings:
    """Contents of configs/embedding/<encoder>.json."""
    model: str
    revision: str
    weights_file: str
    weights_sha256: str
    pooling: str
    normalize: bool
    max_length: int
    dtype: str
    batch_size: int
    source: str

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in CONFIG_KEYS}


def load_settings(path: Path) -> Settings:
    """Read and check a config file. Raises ValueError with a message for the user."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        raise ValueError(f"설정 파일이 없습니다: {path}") from None
    except json.JSONDecodeError as e:
        raise ValueError(f"설정 파일이 올바른 JSON이 아닙니다: {path} ({e})") from None
    if not isinstance(data, dict):
        raise ValueError(f"설정 파일은 JSON 객체여야 합니다: {path}")

    unknown = sorted(set(data) - set(CONFIG_KEYS))
    missing = [k for k in CONFIG_KEYS if k not in data]
    if unknown:
        raise ValueError(f"설정 파일에 알 수 없는 키가 있습니다: {', '.join(unknown)}")
    if missing:
        raise ValueError(f"설정 파일에 빠진 키가 있습니다: {', '.join(missing)}")
    for key, typ in CONFIG_KEYS.items():
        if not type_ok(data[key], typ):
            raise ValueError(f"설정 키 {key}의 값은 {typ.__name__}이어야 합니다: {data[key]!r}")

    if not data["model"].strip():
        raise ValueError("설정 키 model의 값이 비어 있습니다")
    if not HEX40.fullmatch(data["revision"]):
        raise ValueError(f"설정 키 revision은 커밋 해시 40자리(소문자 16진수)여야 합니다: {data['revision']!r}")
    if not WEIGHTS_FILE.fullmatch(data["weights_file"]):
        raise ValueError(f"설정 키 weights_file은 .bin 또는 .safetensors 파일 이름이어야 합니다 (폴더 없이): "
                         f"{data['weights_file']!r}")
    if not HEX64.fullmatch(data["weights_sha256"]):
        raise ValueError(f"설정 키 weights_sha256은 SHA-256 64자리(소문자 16진수)여야 합니다: "
                         f"{data['weights_sha256']!r}")
    for key, allowed in (("pooling", POOLINGS), ("dtype", DTYPES), ("source", SOURCES)):
        if data[key] not in allowed:
            raise ValueError(f"설정 키 {key}의 값은 {', '.join(allowed)} 중 하나여야 합니다: {data[key]!r}")
    for key in ("max_length", "batch_size"):
        if data[key] < 1:
            raise ValueError(f"설정 키 {key}의 값은 1 이상이어야 합니다: {data[key]}")
    return Settings(**data)


# ---------------------------------------------------------------- encoder (design chapter 5)

# Config and tokenizer files; of the weights, only the config's weights_file is downloaded.
MODEL_FILE_PATTERNS = ("*.json", "*.txt", "*.model")


class ModelError(ValueError):
    """The model cannot be had, or is not the one the config names (a config error, exit code 2)."""


@dataclass(frozen=True)
class Encoder:
    """A loaded text encoder: tokenizer and model, in eval mode on `device`."""
    tokenizer: object
    model: object
    device: str
    dim: int                  # vector size, the model's hidden size
    weights_path: Path


def model_files(settings: Settings) -> Path:
    """Design 5.4: the model repository at the config's revision, from the Hugging Face cache, downloaded
    first if missing. Returns the folder. Raises ModelError if it cannot be had."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import IncompleteSnapshotError, LocalEntryNotFoundError

    get = dict(repo_id=settings.model, revision=settings.revision,
               allow_patterns=[*MODEL_FILE_PATTERNS, settings.weights_file])
    try:
        folder = Path(snapshot_download(**get, local_files_only=True))
        if not (folder / settings.weights_file).is_file():
            raise LocalEntryNotFoundError(settings.weights_file)
    except (LocalEntryNotFoundError, IncompleteSnapshotError):
        try:
            folder = Path(snapshot_download(**get))
        except Exception as e:      # wrong name or revision, no network: reported as a config error
            raise ModelError(f"모델을 받을 수 없습니다: {settings.model} @ {settings.revision} ({e})") from None
    if not (folder / settings.weights_file).is_file():
        raise ModelError(f"모델 저장소에 가중치 파일 {settings.weights_file}이 없습니다: {settings.model}")
    return folder


def check_weights(path: Path, sha256: str):
    """Design 5.4: the weights file must be the one the config names, before anything loads it."""
    digest = file_hash(path)
    if digest != f"sha256:{sha256}":
        raise ModelError(f"가중치 파일의 해시가 설정과 다릅니다: {path} ({digest}, 설정 sha256:{sha256})")


def load_encoder(settings: Settings, device=None) -> Encoder:
    """Download (if needed), check and load the encoder. GPU when there is one (design 5.5). Raises
    ModelError when the model is not the one the config names or does not fit it."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    folder = model_files(settings)
    weights = folder / settings.weights_file
    check_weights(weights, settings.weights_sha256)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(folder)
    # use_safetensors follows weights_file, so a .safetensors file left in the cache by another download is
    # never loaded in place of the checked one. A .bin file is read in weights-only mode (torch 2.6+).
    model, info = AutoModel.from_pretrained(folder, dtype=getattr(torch, settings.dtype), output_loading_info=True,
                                            use_safetensors=settings.weights_file.endswith(".safetensors"))
    model = model.to(device).eval()
    limit = tokenizer.model_max_length
    if limit < 1e9 and settings.max_length > limit:     # some tokenizers report a huge number for "no limit"
        raise ModelError(f"max_length {settings.max_length}가 모델의 입력 상한 {limit}보다 큽니다")
    if settings.pooling == "pooler" and getattr(model, "pooler", None) is None:
        raise ModelError(f"pooling pooler를 쓸 수 없습니다: {settings.model}에는 pooler 층이 없습니다")
    # transformers fills layers missing from the weights file with random values and only warns. Such a
    # layer would make the vectors meaningless and unrepeatable. The pooler matters only for pooling pooler.
    missing = [k for k in [*info.get("missing_keys", []), *info.get("mismatched_keys", [])]
               if settings.pooling == "pooler" or not str(k).startswith("pooler.")]
    if missing:
        raise ModelError(f"가중치 파일에 없는 층이 있습니다 (무작위 값으로 채워짐): {', '.join(map(str, missing[:5]))}"
                         + (f" 외 {len(missing) - 5}개" if len(missing) > 5 else ""))
    return Encoder(tokenizer, model, device, model.config.hidden_size, weights)


def pool(output, attention_mask, pooling: str):
    """Design 5.3: one vector per text from the model output.
    pooler: the model's pooler_output (CLS hidden state -> linear -> tanh)
    cls:    the last layer's CLS (first token) hidden state
    mean:   the average of the last layer's hidden states over the real tokens (padding left out)"""
    if pooling == "pooler":
        return output.pooler_output
    hidden = output.last_hidden_state
    if pooling == "cls":
        return hidden[:, 0]
    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)


def encode(encoder: Encoder, texts: list, settings: Settings, progress=None) -> tuple:
    """Design 5.2-5.5: the texts as they are, in order, in batches of batch_size padded to the batch's
    longest text (the attention mask leaves the padding out). Returns (float32 array [len(texts), dim],
    each text's token count before cutting to max_length). progress(n) is called after each batch."""
    import numpy as np
    import torch

    vectors = np.empty((len(texts), encoder.dim), dtype=np.float32)
    if not texts:                                       # the tokenizer does not take an empty list
        return vectors, []
    counts = [len(ids) for ids in encoder.tokenizer(texts)["input_ids"]]
    with torch.inference_mode():
        for start in range(0, len(texts), settings.batch_size):
            batch = texts[start:start + settings.batch_size]
            inputs = encoder.tokenizer(batch, padding=True, truncation=True, max_length=settings.max_length,
                                       return_tensors="pt").to(encoder.device)
            vec = pool(encoder.model(**inputs), inputs["attention_mask"], settings.pooling)
            if settings.normalize:
                vec = torch.nn.functional.normalize(vec, dim=-1)
            vectors[start:start + len(batch)] = vec.float().cpu().numpy()
            if progress:
                progress(start + len(batch))
    return vectors, counts


# ---------------------------------------------------------------- run

@dataclass(frozen=True)
class Run:
    """One invocation: which profile version to read, where to write, with which settings."""
    domain_dir: Path
    profile_version: str
    config_path: Path
    settings: Settings

    @property
    def method(self) -> str:
        return self.config_path.stem

    @property
    def profile_dir(self) -> Path:
        return self.domain_dir / "profile" / self.profile_version

    @property
    def out_dir(self) -> Path:
        return self.profile_dir / "emb" / self.method


def check_run(run: Run):
    """Checks that need neither the profiles nor the model. Raises ValueError."""
    if run.config_path.suffix != ".json":
        raise ValueError(f"설정 파일은 .json이어야 합니다: {run.config_path}")
    if not METHOD_NAME.fullmatch(run.method):
        raise ValueError(f"설정 파일 이름은 영어 소문자, 숫자, '-'만 쓸 수 있습니다: {run.config_path.name}")
    if not (run.profile_dir / "meta.json").is_file():
        raise ValueError(f"프로필 폴더가 없거나 meta.json이 없습니다: {run.profile_dir}")
    missing = [name for name in PACKAGES if importlib.util.find_spec(name) is None]
    if missing:
        raise ValueError(f"패키지가 없습니다: {', '.join(missing)} (pip install -r requirements-embed.txt)")


# ---------------------------------------------------------------- the embedding run (design 4, 7, 9)

KINDS = ("item", "aux", "user")
KIND_NAMES = {"item": "아이템", "aux": "aux", "user": "사용자"}
NOT_COMPARED = ("batch_size",)       # changes speed and memory only (design chapter 8)


def npz_name(kind: str) -> str:
    return f"{kind}_embeddings.npz"


def profile_file(kind: str) -> Path:
    """A final LLM profile file, relative to the profile folder."""
    return Path("llm") / f"{kind}_llm_profiles.jsonl"


def read_texts(path: Path, kind: str) -> list:
    """The texts of a final LLM profile file, which must be in <kind>_idx order 0, 1, 2, ..."""
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    if [row.get(f"{kind}_idx") for row in rows] != list(range(len(rows))):
        raise TrackingError(f"{path}의 {kind}_idx가 0부터 차례대로가 아닙니다")
    return [row["text"] for row in rows]


def profile_inputs(run: Run) -> dict:
    """Design 9: the three profile stages must be done with their files unchanged (completeness rule).
    Returns the input hashes to record: the three files and the profile meta.json, relative to the
    profile folder."""
    with open(run.profile_dir / "meta.json", encoding="utf-8") as f:
        profile_meta = json.load(f)
    inputs = {profile_file(kind).as_posix(): finished_source(profile_meta, f"{kind}_llm", run.profile_dir / profile_file(kind))
              for kind in KINDS}
    inputs["meta.json"] = file_hash(run.profile_dir / "meta.json")
    return inputs


def differences(record: dict, config: dict, inputs: dict) -> list:
    """What differs between a finished embedding record and the current run, batch_size left out."""
    keep = lambda c: {k: v for k, v in c.items() if k not in NOT_COMPARED}
    return stage_differences({**record, "config": keep(record.get("config", {}))}, keep(config), inputs)


def check_finished(run: Run, config: dict, inputs: dict) -> bool:
    """Design 9: True if the embeddings are already there and still match (skip them). False if none of
    the .npz files exist (make them). Raises TrackingError otherwise."""
    out = run.out_dir
    present = [kind for kind in KINDS if (out / npz_name(kind)).exists()]
    if not present:
        return False
    record = None
    if (out / "meta.json").exists():
        with open(out / "meta.json", encoding="utf-8") as f:
            record = json.load(f)
    if len(present) < len(KINDS) or not record or record.get("status") != "done":
        raise TrackingError(f"{out}에 임베딩 파일이 일부만 있거나 완료 기록이 없습니다 (쓰는 중에 끊긴 것으로 "
                            f"보입니다). 폴더를 지우고 다시 실행하세요")
    problems = differences(record, config, inputs)
    for kind in KINDS:
        if record.get("outputs", {}).get(npz_name(kind)) != file_hash(out / npz_name(kind)):
            problems.append(f"출력 파일 {npz_name(kind)}이 기록 이후 바뀌었습니다")
    if problems:
        raise TrackingError(f"임베딩이 이미 있지만 지금과 맞지 않습니다:\n  - " + "\n  - ".join(problems) +
                            "\n설정을 바꾸려면 새 이름의 설정 파일을 만들고, 다시 만들려면 폴더를 직접 지우세요")
    return True


def package_version(name: str):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def device_name(device: str) -> str:
    if not device.startswith("cuda"):
        return "cpu"
    import torch
    return torch.cuda.get_device_name(device)


def kind_stats(vectors, counts: list, max_length: int) -> dict:
    """Design 7.3: count, token counts (before cutting), texts cut to max_length, vector norms."""
    import numpy as np
    norms = np.linalg.norm(vectors.astype(np.float64), axis=1).tolist()
    return {
        "count": len(counts),
        "tokens": percentiles(counts) if counts else None,
        "truncated": sum(c > max_length for c in counts),
        "norm": {"min": round(min(norms), 4), **{k: round(v, 4) for k, v in percentiles(norms).items()}}
        if norms else None,
    }


def run_embedding(run: Run):
    """Design chapter 4: check the profiles, skip finished embeddings, encode the three kinds, write the
    .npz files (temporary names, renamed together at the end) and the record."""
    import numpy as np

    s, out = run.settings, run.out_dir
    log = Log(out / "embed.log", "embed")
    inputs = profile_inputs(run)
    config = s.as_dict()
    if check_finished(run, config, inputs):
        log(f"이미 완료되어 건너뜁니다: {out}")
        return

    texts = {kind: read_texts(run.profile_dir / profile_file(kind), kind) for kind in KINDS}
    total = sum(map(len, texts.values()))
    out.mkdir(parents=True, exist_ok=True)
    log(f"시작: {run.profile_dir / 'llm'} -> {out}")
    encoder = load_encoder(s)
    device = device_name(encoder.device)
    record = {"domain": run.domain_dir.name, "profile_version": run.profile_version,
              "config_file": run.config_path.name, "config": config, "inputs": inputs,
              "model": {"name": s.model, "revision": s.revision, "weights_file": s.weights_file,
                        "weights_sha256": s.weights_sha256, "dim": encoder.dim},
              "env": {**git_info(), "torch": package_version("torch"),
                      "transformers": package_version("transformers"), "device": device},
              "status": "incomplete", "started": now(), "finished": None}
    save = lambda: write_atomic(out / "meta.json", json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    save()
    log(f"모델 {s.model} @ {s.revision[:7]}, pooling {s.pooling}, {s.dtype}, 장치 {device}, 텍스트 {total:,}개 ("
        + " / ".join(f"{KIND_NAMES[k]} {len(texts[k]):,}" for k in KINDS) + ")")

    started = last = time.monotonic()
    done, stats = 0, {}
    first_id = {"item": 0, "aux": len(texts["item"]), "user": 0}     # aux ids are KG node_idx (design 7.2)
    for kind in KINDS:
        def progress(n, kind=kind, before=done):
            nonlocal last
            if time.monotonic() - last >= PROGRESS_EVERY and before + n < total:
                last = time.monotonic()
                left = (last - started) / (before + n) * (total - before - n)
                log(f"진행: {KIND_NAMES[kind]} {n:,} / {len(texts[kind]):,}, 전체 {before + n:,} / {total:,} "
                    f"({(before + n) / total:.1%}), 남은 시간 약 {format_duration(left)}")
        vectors, counts = encode(encoder, texts[kind], s, progress)
        ids = np.array([str(first_id[kind] + i) for i in range(len(vectors))], dtype=str)
        with open(out / f".{npz_name(kind)}.tmp", "wb") as f:
            np.savez(f, ids=ids, embeddings=vectors)
        stats[kind] = kind_stats(vectors, counts, s.max_length)
        done += len(vectors)

    for kind in KINDS:
        (out / f".{npz_name(kind)}.tmp").replace(out / npz_name(kind))
    record.update(status="done", finished=now(), outputs={npz_name(k): file_hash(out / npz_name(k)) for k in KINDS},
                  stats=stats)
    save()
    log("완료: " + " / ".join(f"{KIND_NAMES[k]} {stats[k]['count']:,}" for k in KINDS)
        + f", 잘린 글 {sum(stats[k]['truncated'] for k in KINDS):,}, 걸린 시간 {format_duration(time.monotonic() - started)}")


# The run main() calls; tests replace it.
RUNNER = run_embedding


# ---------------------------------------------------------------- driver

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="SPiKE text embeddings: data/<domain>/profile/<ver>/llm -> data/<domain>/profile/<ver>/emb/<encoder>")
    p.add_argument("domain_dir", type=Path, help="domain folder, e.g. data/book")
    p.add_argument("--profile", required=True, help="profile version to read, e.g. v1_qwen3-4b")
    p.add_argument("--config", required=True, type=Path, help="configs/embedding/<encoder>.json")
    return p.parse_args(argv)


def main(argv=None) -> int:
    """Exit codes (design chapter 3): 0 success, 2 config error (config file or name, missing package, a
    model that cannot be had or is not the configured one), 3 tracking error (profile stages not done or
    changed, existing embeddings that no longer match)."""
    a = parse_args(argv)
    try:
        run = Run(domain_dir=a.domain_dir, profile_version=a.profile, config_path=a.config,
                  settings=load_settings(a.config))
        check_run(run)
    except ValueError as e:
        print(f"설정 오류: {e}")
        return 2
    try:
        RUNNER(run)
    except ModelError as e:
        print(f"설정 오류: {e}")
        return 2
    except TrackingError as e:
        print(f"추적 오류: {e}")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
