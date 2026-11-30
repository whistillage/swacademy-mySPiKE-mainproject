"""make_embeddings.py: command line, config file, folders (step 4-1). No model is loaded and torch is not
needed; the encoder is tested in test_make_embeddings_encode.py."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

import make_embeddings as me

ROOT = Path(__file__).resolve().parent.parent
GOOD = {"model": "princeton-nlp/sup-simcse-roberta-large", "revision": "96d164d9950b72f4ce179cb1eb3414de0910953f",
        "weights_file": "pytorch_model.bin",
        "weights_sha256": "b97bbd5aa01a5ab66f6e2d8bb96bb78aa01f81238787cfa9dc28b3f950f3da78",
        "pooling": "cls", "normalize": False, "max_length": 512, "dtype": "float32", "batch_size": 64,
        "source": "llm"}


def write_config(path: Path, data) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    return path


def make_profile(tmp_path: Path, version="v1_qwen3-4b") -> Path:
    """A domain folder with an (empty) profile meta.json. Returns the domain folder."""
    domain = tmp_path / "data" / "toy"
    (domain / "profile" / version).mkdir(parents=True)
    (domain / "profile" / version / "meta.json").write_text("{}", encoding="utf-8")
    return domain


def make_run(domain: Path, config: Path, version="v1_qwen3-4b") -> me.Run:
    return me.Run(domain_dir=domain, profile_version=version, config_path=config, settings=me.Settings(**GOOD))


# ---------------------------------------------------------------- config file

def test_repo_config_loads():
    s = me.load_settings(ROOT / "configs" / "embedding" / "simcse-roberta-large.json")
    assert s == me.Settings(**GOOD)


def test_settings_as_dict_keeps_key_order():
    assert list(me.Settings(**GOOD).as_dict()) == list(me.CONFIG_KEYS)


@pytest.mark.parametrize("data, message", [
    ({**GOOD, "pooler": "cls"}, "알 수 없는 키"),
    ({"model": "x"}, "빠진 키"),
    ({**GOOD, "model": 1}, "str"),
    ({**GOOD, "model": " "}, "비어 있습니다"),
    ({**GOOD, "revision": "main"}, "커밋 해시 40자리"),
    ({**GOOD, "revision": GOOD["revision"].upper()}, "커밋 해시 40자리"),
    ({**GOOD, "weights_sha256": "b97bbd5a"}, "SHA-256 64자리"),
    ({**GOOD, "weights_file": "weights.pt"}, ".bin 또는 .safetensors"),
    ({**GOOD, "weights_file": "onnx/model.bin"}, "폴더 없이"),
    ({**GOOD, "pooling": "max"}, "pooler, cls, mean 중 하나"),
    ({**GOOD, "normalize": 0}, "bool"),
    ({**GOOD, "normalize": "false"}, "bool"),
    ({**GOOD, "max_length": 0}, "1 이상"),
    ({**GOOD, "max_length": True}, "int"),
    ({**GOOD, "max_length": 512.0}, "int"),
    ({**GOOD, "dtype": "float16"}, "float32 중 하나"),
    ({**GOOD, "batch_size": 0}, "1 이상"),
    ({**GOOD, "source": "raw"}, "llm 중 하나"),
    ([1, 2], "JSON 객체"),
    ("{not json", "올바른 JSON"),
])
def test_bad_config(tmp_path, data, message):
    path = write_config(tmp_path / "bad.json", data)
    with pytest.raises(ValueError, match=message):
        me.load_settings(path)


def test_missing_config_file(tmp_path):
    with pytest.raises(ValueError, match="설정 파일이 없습니다"):
        me.load_settings(tmp_path / "nope.json")


# ---------------------------------------------------------------- run checks

@pytest.fixture
def runner(monkeypatch):
    """Stands in for the embedding run (step 4-3); records the runs it is given."""
    calls = []
    monkeypatch.setattr(me, "RUNNER", calls.append)
    return calls


def test_out_dir_from_profile_version_and_config_name(tmp_path):
    run = make_run(tmp_path / "data" / "book", Path("configs/embedding/simcse-roberta-large.json"))
    assert run.method == "simcse-roberta-large"
    assert run.profile_dir == tmp_path / "data" / "book" / "profile" / "v1_qwen3-4b"
    assert run.out_dir == tmp_path / "data" / "book" / "profile" / "v1_qwen3-4b" / "emb" / "simcse-roberta-large"


@pytest.mark.parametrize("name", ["SimCSE.json", "simcse_large.json", "simcse large.json", "simcse.yaml"])
def test_bad_config_name(tmp_path, runner, name):
    with pytest.raises(ValueError, match="설정 파일"):
        me.check_run(make_run(make_profile(tmp_path), tmp_path / name))


def test_missing_profile(tmp_path, runner):
    with pytest.raises(ValueError, match="프로필 폴더가 없거나"):
        me.check_run(make_run(make_profile(tmp_path), tmp_path / "simcse.json", version="v2_qwen3-4b"))


def test_missing_packages(tmp_path, runner, monkeypatch):
    real = me.importlib.util.find_spec
    monkeypatch.setattr(me.importlib.util, "find_spec", lambda name: None if name == "transformers" else real(name))
    with pytest.raises(ValueError, match="패키지가 없습니다: transformers.*requirements-embed.txt"):
        me.check_run(make_run(make_profile(tmp_path), tmp_path / "simcse.json"))


def test_not_implemented_yet(tmp_path, monkeypatch):
    monkeypatch.setattr(me.importlib.util, "find_spec", lambda name: object())   # packages present
    with pytest.raises(ValueError, match="아직 구현되지 않았습니다"):
        me.check_run(make_run(make_profile(tmp_path), tmp_path / "simcse.json"))


def test_no_heavy_imports_at_module_level():
    """torch / transformers / numpy load only to encode, so the checks and tests run without them."""
    code = "import sys, make_embeddings; print(sorted({'torch', 'transformers', 'numpy'} & set(sys.modules)))"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"


# ---------------------------------------------------------------- command line

def cli(domain: Path, config: Path, version="v1_qwen3-4b") -> int:
    return me.main([str(domain), "--profile", version, "--config", str(config)])


def test_main_runs(tmp_path, runner, monkeypatch):
    monkeypatch.setattr(me.importlib.util, "find_spec", lambda name: object())
    domain = make_profile(tmp_path)
    assert cli(domain, write_config(tmp_path / "simcse-roberta-large.json", GOOD)) == 0
    assert [r.out_dir for r in runner] == [domain / "profile" / "v1_qwen3-4b" / "emb" / "simcse-roberta-large"]


def test_main_config_error_exit_2(tmp_path, runner, capsys):
    assert cli(make_profile(tmp_path), write_config(tmp_path / "simcse.json", {"model": "x"})) == 2
    assert "설정 오류" in capsys.readouterr().out


def test_main_not_implemented_exit_2(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(me.importlib.util, "find_spec", lambda name: object())
    assert cli(make_profile(tmp_path), write_config(tmp_path / "simcse.json", GOOD)) == 2
    assert "아직 구현되지 않았습니다" in capsys.readouterr().out


def test_main_tracking_error_exit_3(tmp_path, monkeypatch, capsys):
    def fail(run):
        raise me.TrackingError("item_llm 단계가 끝나지 않았습니다")
    monkeypatch.setattr(me, "RUNNER", fail)
    monkeypatch.setattr(me.importlib.util, "find_spec", lambda name: object())
    assert cli(make_profile(tmp_path), write_config(tmp_path / "simcse.json", GOOD)) == 3
    assert "추적 오류: item_llm" in capsys.readouterr().out


def test_profile_option_required():
    with pytest.raises(SystemExit):
        me.main(["data/x", "--config", "c.json"])
