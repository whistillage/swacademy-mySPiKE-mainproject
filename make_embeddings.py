"""Embed LLM profiles: profile/<profile version>/llm/ -> profile/<profile version>/emb/<encoder>/
(embedding design v1.0).

    python make_embeddings.py data/<domain> --profile <profile version> --config configs/embedding/<encoder>.json

    e.g. python make_embeddings.py data/book --profile v1_qwen3-4b --config configs/embedding/simcse-roberta-large.json

The command line takes only paths; every other setting lives in the config file (design chapter 8).
The output folder name is the config file name (design chapter 3, 7.1).

Implementation steps 4-1 and 4-2: the command line, the config file and the folders are checked, and
load_encoder() / encode() turn texts into vectors. Reading the profiles, writing the files and tracking
come in step 4-3.

Output (design chapter 7):
    profile/<ver>/emb/<encoder>/item_embeddings.npz   ids: item_idx strings, embeddings: float32 [items, d]
    profile/<ver>/emb/<encoder>/aux_embeddings.npz    ids: node_idx strings (item count + aux_idx)
    profile/<ver>/emb/<encoder>/user_embeddings.npz   ids: user_idx strings
    profile/<ver>/emb/<encoder>/meta.json             inputs, config, model, environment, stats
    profile/<ver>/emb/<encoder>/embed.log             progress lines

Needs torch and transformers (requirements-embed.txt). They are imported only to encode, so the checks
and the tests run without them.
"""

import argparse
import importlib.util
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from make_profiles import METHOD_NAME, file_hash, type_ok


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
    first if missing. Returns the folder. Raises ValueError (config error) if it cannot be had."""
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
            raise ValueError(f"모델을 받을 수 없습니다: {settings.model} @ {settings.revision} ({e})") from None
    if not (folder / settings.weights_file).is_file():
        raise ValueError(f"모델 저장소에 가중치 파일 {settings.weights_file}이 없습니다: {settings.model}")
    return folder


def check_weights(path: Path, sha256: str):
    """Design 5.4: the weights file must be the one the config names, before anything loads it."""
    digest = file_hash(path)
    if digest != f"sha256:{sha256}":
        raise ValueError(f"가중치 파일의 해시가 설정과 다릅니다: {path} ({digest}, 설정 sha256:{sha256})")


def load_encoder(settings: Settings, device=None) -> Encoder:
    """Download (if needed), check and load the encoder. GPU when there is one (design 5.5). Raises
    ValueError for config problems."""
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
        raise ValueError(f"max_length {settings.max_length}가 모델의 입력 상한 {limit}보다 큽니다")
    if settings.pooling == "pooler" and getattr(model, "pooler", None) is None:
        raise ValueError(f"pooling pooler를 쓸 수 없습니다: {settings.model}에는 pooler 층이 없습니다")
    # transformers fills layers missing from the weights file with random values and only warns. Such a
    # layer would make the vectors meaningless and unrepeatable. The pooler matters only for pooling pooler.
    missing = [k for k in [*info.get("missing_keys", []), *info.get("mismatched_keys", [])]
               if settings.pooling == "pooler" or not str(k).startswith("pooler.")]
    if missing:
        raise ValueError(f"가중치 파일에 없는 층이 있습니다 (무작위 값으로 채워짐): {', '.join(map(str, missing[:5]))}"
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

class TrackingError(Exception):
    """The profile or the embedding folder does not match what was recorded (exit code 3)."""


# The embedding run, function(run). Filled in at implementation step 4-3.
RUNNER = None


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
    if RUNNER is None:
        raise ValueError("임베딩 실행은 아직 구현되지 않았습니다 (임베딩 설계서 11장, 구현 스텝 4-3)")


# ---------------------------------------------------------------- driver

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="SPiKE text embeddings: data/<domain>/profile/<ver>/llm -> data/<domain>/profile/<ver>/emb/<encoder>")
    p.add_argument("domain_dir", type=Path, help="domain folder, e.g. data/book")
    p.add_argument("--profile", required=True, help="profile version to read, e.g. v1_qwen3-4b")
    p.add_argument("--config", required=True, type=Path, help="configs/embedding/<encoder>.json")
    return p.parse_args(argv)


def main(argv=None) -> int:
    """Exit codes (design chapter 3): 0 success, 2 config error (config file or name, missing package,
    weights hash mismatch), 3 tracking error (profile stages not done or changed, existing embeddings
    that no longer match)."""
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
    except TrackingError as e:
        print(f"추적 오류: {e}")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
