"""The make_embeddings.py run (step 4-3): profile check, .npz files, meta.json, skipping and tracking. A
fake encoder stands in for the model, so only numpy is needed."""

import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

import make_embeddings as me  # noqa: E402
import make_profiles as mp  # noqa: E402
from test_make_embeddings import GOOD, write_config  # noqa: E402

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
