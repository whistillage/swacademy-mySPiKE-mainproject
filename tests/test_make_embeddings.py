"""make_embeddings.py without a model: command line, config file, folders, and the run (profile check,
.npz files, meta.json, skipping and tracking) with a fake encoder. Needs numpy, not torch; the encoder
itself is tested in test_make_embeddings_encode.py."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import make_embeddings as me
import make_profiles as mp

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
    with pytest.raises(ValueError, match="패키지가 없습니다: transformers.*requirements-gpu.txt"):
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


def test_main_model_error_exit_2(tmp_path, monkeypatch, capsys):
    def fail(run):
        raise me.ModelError("가중치 파일의 해시가 설정과 다릅니다")
    monkeypatch.setattr(me, "RUNNER", fail)
    monkeypatch.setattr(me.importlib.util, "find_spec", lambda name: object())
    assert cli(make_profile(tmp_path), write_config(tmp_path / "simcse.json", GOOD)) == 2
    assert "설정 오류: 가중치 파일의 해시" in capsys.readouterr().out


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


# ---------------------------------------------------------------- the run (step 4-3), fake encoder

TEXTS = {"item": ["Book A is a novel.", "Book B is a guide.", "Book C"],
         "aux": ["X writes novels.", "Y is a genre."],
         "user": ["Likes novels.", "Likes guides about cooking.", "Reads anything.", "Rarely reads."]}
DIM = 4


def fake_vector(text: str) -> list:
    return [float(len(text)), float(text.count(" ")), float(sum(map(ord, text)) % 97), 1.0]


class FakeModel:
    """Stands in for load_encoder / encode; records what it was asked."""

    def __init__(self):
        self.loads, self.encoded = 0, []

    def load(self, settings, device=None):
        self.loads += 1
        return me.Encoder(None, None, "cpu", DIM, Path("weights"))

    def encode(self, encoder, texts, settings, progress=None):
        self.encoded.append(list(texts))
        if progress:
            for n in range(1, len(texts) + 1):
                progress(n)
        vectors = np.array([fake_vector(t) for t in texts], dtype=np.float32).reshape(len(texts), DIM)
        return vectors, [len(t.split()) + 2 for t in texts]


class Domain:
    """A domain folder whose profile has the three LLM stages done (only what the embedding run reads)."""

    def __init__(self, tmp_path: Path, monkeypatch):
        self.domain = tmp_path / "data" / "toy"
        self.profile = self.domain / "profile" / "v1_qwen3-4b"
        self.out = self.profile / "emb" / "simcse-roberta-large"
        self.config = write_config(tmp_path / "configs" / "simcse-roberta-large.json", GOOD)
        self.model = FakeModel()
        monkeypatch.setattr(me, "load_encoder", self.model.load)
        monkeypatch.setattr(me, "encode", self.model.encode)
        monkeypatch.setattr(me.importlib.util, "find_spec", lambda name: object())   # torch, transformers "present"
        meta = {"domain": "toy", "stages": {}}
        for kind, texts in TEXTS.items():
            self.write_profiles(kind, [{f"{kind}_idx": i, f"{kind}_id": f"{kind}{i}", "text": t}
                                       for i, t in enumerate(texts)])
            meta["stages"][f"{kind}_llm"] = {"status": "done", "output": mp.file_hash(self.profile_file(kind))}
        self.write_profile_meta(meta)

    def profile_file(self, kind: str) -> Path:
        return self.profile / "llm" / f"{kind}_llm_profiles.jsonl"

    def write_profiles(self, kind: str, rows: list):
        self.profile_file(kind).parent.mkdir(parents=True, exist_ok=True)
        self.profile_file(kind).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def profile_meta(self) -> dict:
        return json.loads((self.profile / "meta.json").read_text(encoding="utf-8"))

    def write_profile_meta(self, meta: dict):
        (self.profile / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    def set_config(self, **changes):
        write_config(self.config, {**GOOD, **changes})

    def cli(self) -> int:
        return me.main([str(self.domain), "--profile", "v1_qwen3-4b", "--config", str(self.config)])

    def meta(self) -> dict:
        return json.loads((self.out / "meta.json").read_text(encoding="utf-8"))

    def npz(self, kind: str):
        return np.load(self.out / f"{kind}_embeddings.npz")


@pytest.fixture
def d(tmp_path, monkeypatch) -> Domain:
    return Domain(tmp_path, monkeypatch)


# ---------------------------------------------------------------- a run

def test_run_writes_npz_files(d):
    assert d.cli() == 0
    for kind, first in (("item", 0), ("aux", 3), ("user", 0)):            # aux ids are node_idx: 3 items first
        z = d.npz(kind)
        assert list(z.keys()) == ["ids", "embeddings"]
        assert z["ids"].tolist() == [str(first + i) for i in range(len(TEXTS[kind]))]
        assert z["embeddings"].dtype == np.float32 and z["embeddings"].shape == (len(TEXTS[kind]), DIM)
        assert z["embeddings"].tolist() == [fake_vector(t) for t in TEXTS[kind]]
    assert d.model.encoded == [TEXTS["item"], TEXTS["aux"], TEXTS["user"]]   # as they are, in order
    assert sorted(p.name for p in d.out.iterdir()) == ["aux_embeddings.npz", "embed.log", "item_embeddings.npz",
                                                       "meta.json", "user_embeddings.npz"]   # no temporary files


def test_run_writes_meta(d):
    profile_meta_before = mp.file_hash(d.profile / "meta.json")
    assert d.cli() == 0
    meta = d.meta()
    assert (meta["domain"], meta["profile_version"], meta["config_file"]) == ("toy", "v1_qwen3-4b",
                                                                            "simcse-roberta-large.json")
    assert meta["config"] == GOOD and meta["status"] == "done" and meta["finished"]
    assert meta["inputs"] == {**{f"llm/{k}_llm_profiles.jsonl": mp.file_hash(d.profile_file(k)) for k in TEXTS},
                              "meta.json": profile_meta_before}
    assert meta["model"] == {"name": GOOD["model"], "revision": GOOD["revision"], "weights_file": GOOD["weights_file"],
                             "weights_sha256": GOOD["weights_sha256"], "dim": DIM}
    assert meta["env"]["device"] == "cpu" and "git_commit" in meta["env"] and "torch" in meta["env"]
    assert meta["outputs"] == {f"{k}_embeddings.npz": mp.file_hash(d.out / f"{k}_embeddings.npz") for k in TEXTS}
    item = meta["stats"]["item"]
    assert (item["count"], item["truncated"], item["tokens"]["max"]) == (3, 0, 7)
    norms = [float(np.linalg.norm(np.array(fake_vector(t), dtype=np.float64))) for t in TEXTS["item"]]
    assert item["norm"]["min"] == round(min(norms), 4) and item["norm"]["max"] == round(max(norms), 4)
    assert mp.file_hash(d.profile / "meta.json") == profile_meta_before   # the profile record is only read


def test_run_log(d, monkeypatch):
    monkeypatch.setattr(me, "PROGRESS_EVERY", 0.0)                      # a progress line after every text
    assert d.cli() == 0
    log = (d.out / "embed.log").read_text(encoding="utf-8")
    assert "[embed] 시작" in log and "장치 cpu" in log and "텍스트 9개 (아이템 3 / aux 2 / 사용자 4)" in log
    assert "[embed] 진행: aux 1 / 2, 전체 4 / 9" in log
    assert "[embed] 완료: 아이템 3 / aux 2 / 사용자 4, 잘린 글 0" in log


def test_truncated_texts_counted(d):
    d.set_config(max_length=4)                                          # fake token count = words + 2
    assert d.cli() == 0
    stats = d.meta()["stats"]
    assert (stats["item"]["truncated"], stats["aux"]["truncated"], stats["user"]["truncated"]) == (2, 2, 1)


def test_empty_kind(d):
    d.write_profiles("aux", [])
    meta = d.profile_meta()
    meta["stages"]["aux_llm"]["output"] = mp.file_hash(d.profile_file("aux"))
    d.write_profile_meta(meta)
    assert d.cli() == 0
    z = d.npz("aux")
    assert z["ids"].tolist() == [] and z["embeddings"].shape == (0, DIM)
    assert d.meta()["stats"]["aux"] == {"count": 0, "tokens": None, "truncated": 0, "norm": None}


# ---------------------------------------------------------------- skipping and tracking

def test_rerun_skips(d, capsys):
    assert d.cli() == 0
    assert d.cli() == 0
    assert "이미 완료되어 건너뜁니다" in capsys.readouterr().out and d.model.loads == 1


def test_batch_size_change_still_skips(d, capsys):
    assert d.cli() == 0
    d.set_config(batch_size=8)
    assert d.cli() == 0
    assert "이미 완료되어 건너뜁니다" in capsys.readouterr().out


def test_config_change_stops(d, capsys):
    assert d.cli() == 0
    d.set_config(pooling="mean")
    capsys.readouterr()
    assert d.cli() == 3
    assert "설정 pooling: 기록 'cls', 지금 'mean'" in capsys.readouterr().out and d.model.loads == 1


def test_profile_remade_stops(d, capsys):
    """item_llm made again (new file, new record): the embeddings no longer match their input."""
    assert d.cli() == 0
    d.write_profiles("item", [{"item_idx": i, "item_id": f"item{i}", "text": t.upper()}
                              for i, t in enumerate(TEXTS["item"])])
    meta = d.profile_meta()
    meta["stages"]["item_llm"]["output"] = mp.file_hash(d.profile_file("item"))
    d.write_profile_meta(meta)
    capsys.readouterr()
    assert d.cli() == 3
    out = capsys.readouterr().out
    assert "입력 파일 llm/item_llm_profiles.jsonl의 해시가 다릅니다" in out and "입력 파일 meta.json" in out


def test_output_changed_stops(d, capsys):
    assert d.cli() == 0
    np.savez(d.out / "aux_embeddings.npz", ids=np.array(["3", "4"]), embeddings=np.zeros((2, DIM), np.float32))
    capsys.readouterr()
    assert d.cli() == 3
    assert "출력 파일 aux_embeddings.npz이 기록 이후 바뀌었습니다" in capsys.readouterr().out


def test_some_npz_missing_stops(d, capsys):
    assert d.cli() == 0
    (d.out / "user_embeddings.npz").unlink()
    capsys.readouterr()
    assert d.cli() == 3
    assert "일부만 있거나 완료 기록이 없습니다" in capsys.readouterr().out


def test_npz_without_done_record_stops(d, capsys):
    assert d.cli() == 0
    meta = d.meta()
    meta["status"] = "incomplete"
    (d.out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    capsys.readouterr()
    assert d.cli() == 3
    assert "폴더를 지우고 다시 실행하세요" in capsys.readouterr().out


def test_incomplete_record_without_npz_runs_again(d):
    """Stopped while encoding: a record but no .npz yet. The run starts over."""
    d.out.mkdir(parents=True)
    (d.out / "meta.json").write_text(json.dumps({"status": "incomplete"}), encoding="utf-8")
    (d.out / ".item_embeddings.npz.tmp").write_bytes(b"left over")
    assert d.cli() == 0
    assert d.meta()["status"] == "done" and d.npz("item")["ids"].tolist() == ["0", "1", "2"]


# ---------------------------------------------------------------- the profile it reads

def test_profile_stage_not_done_stops(d, capsys):
    meta = d.profile_meta()
    meta["stages"]["aux_llm"]["status"] = "incomplete"
    d.write_profile_meta(meta)
    assert d.cli() == 3
    assert "aux_llm 단계가 끝나지 않았습니다" in capsys.readouterr().out
    assert not d.out.exists() and d.model.loads == 0


def test_profile_file_changed_after_its_stage_stops(d, capsys):
    d.profile_file("user").write_text("", encoding="utf-8")
    assert d.cli() == 3
    assert "user_llm 기록 이후 바뀌었습니다" in capsys.readouterr().out


def test_profile_rows_out_of_order_stop(d, capsys):
    d.write_profiles("user", [{"user_idx": i, "text": t} for i, t in zip((1, 0, 2, 3), TEXTS["user"])])
    meta = d.profile_meta()
    meta["stages"]["user_llm"]["output"] = mp.file_hash(d.profile_file("user"))
    d.write_profile_meta(meta)
    assert d.cli() == 3
    assert "user_idx가 0부터 차례대로가 아닙니다" in capsys.readouterr().out


def test_model_error_exit_2_writes_no_embeddings(d, monkeypatch, capsys):
    def fail(settings, device=None):
        raise me.ModelError("가중치 파일의 해시가 설정과 다릅니다")
    monkeypatch.setattr(me, "load_encoder", fail)
    assert d.cli() == 2
    assert "설정 오류: 가중치 파일의 해시" in capsys.readouterr().out
    assert not list(d.out.glob("*.npz")) and not (d.out / "meta.json").exists()
