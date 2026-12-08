"""tools/vm_cold_profiles.py (vehicle_market rolling design 4.6) on the toy domain of the LLM stage tests: its user
profiles made through their fake llama-server with user_context on, its user vectors through a fake encoder."""

import csv
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("openai")
httpx2 = pytest.importorskip("httpx2")
np = pytest.importorskip("numpy")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import make_embeddings as me  # noqa: E402
import make_profiles as mp  # noqa: E402
import vm_cold_profiles as cp  # noqa: E402
from test_make_profiles_llm import TOY_PROMPTS, FakeServer, answer, make_stage  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ENCODER = ROOT / "configs" / "embedding" / "simcse-roberta-large.json"
DIM = 4
CONTEXT = {"U1": "Market profile: one.", "U2": "Market profile: two.", "U3": "Market profile: three."}
COLD = [("MKT_XX_2025Q3", "Market profile: XX.\nMarket signals by quarter:\n- 2025Q2: quiet."),
        ("MKT_YY_2025Q3", "Market signals by quarter:\n- 2025Q1: loud.")]


def vector(text: str) -> list:
    return [float(len(text)), float(text.count(" ")), float(sum(map(ord, text)) % 97), 1.0]


class FakeModel:
    """Stands in for make_embeddings.load_encoder / encode; counts the loads, records the texts."""

    def __init__(self):
        self.loads, self.encoded = 0, []

    def load(self, settings, device=None):
        self.loads += 1
        return me.Encoder(None, None, "cpu", DIM, Path("weights"))

    def encode(self, encoder, texts, settings, progress=None):
        self.encoded.append(list(texts))
        return np.array([vector(t) for t in texts], dtype=np.float32).reshape(len(texts), DIM), [9] * len(texts)


def write_csv(path: Path, header: tuple, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


async def no_sleep(seconds):
    pass


@pytest.fixture
def st(tmp_path, monkeypatch):
    """The toy domain with its profiles (user_context on) and their vectors done, and cold_context.csv."""
    st = make_stage(tmp_path, monkeypatch, run_item_raw=False)
    st.set_config(user_context=True)
    write_csv(st.domain / "user_context.csv", ("user_id", "text"), CONTEXT.items())
    assert st.cli("all") == 0
    st.model = FakeModel()
    monkeypatch.setattr(me, "load_encoder", st.model.load)
    monkeypatch.setattr(me, "encode", st.model.encode)
    monkeypatch.setattr(me.importlib.util, "find_spec", lambda name: object())   # torch, transformers "present"
    assert me.main([str(st.domain), "--profile", "v1_qwen3-4b", "--config", str(ENCODER)]) == 0
    write_csv(st.domain / "cold_context.csv", ("target_id", "text"), COLD)
    return st


def cold(st, encoder=ENCODER, extra=()) -> int:
    return cp.main([str(st.domain), "--prep", "v1", "--config", str(st.config), "--encoder", str(encoder), *extra],
                   sleep=no_sleep)


def jsonl(path: Path) -> list:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def out(st) -> Path:
    return st.out / "cold"


def test_cold_profiles_and_vectors(st, capsys):
    before = len(st.server.chat_bodies())
    assert cold(st) == 0
    assert sorted(p.name for p in out(st).iterdir()) == ["cold.log", "emb", "llm_log.jsonl", "llm_profiles.jsonl",
                                                          "meta.json", "raw_profiles.jsonl"]
    assert jsonl(out(st) / "raw_profiles.jsonl") == [{"cold_idx": k, "target_id": t, "text": text}
                                                     for k, (t, text) in enumerate(COLD)]
    sent = st.server.chat_bodies()[before:]          # the user prompt with the context alone, once per target
    assert sorted(b["messages"][1]["content"] for b in sent) == sorted(text for _, text in COLD)
    assert all(b["messages"] == mp.chat_messages(TOY_PROMPTS["user"], b["messages"][1]["content"]) for b in sent)

    profiles = jsonl(out(st) / "llm_profiles.jsonl")
    assert [(r["cold_idx"], r["target_id"]) for r in profiles] == [(0, "MKT_XX_2025Q3"), (1, "MKT_YY_2025Q3")]
    with np.load(out(st) / "emb" / "simcse-roberta-large" / "cold_embeddings.npz") as z:
        assert z["ids"].tolist() == ["MKT_XX_2025Q3", "MKT_YY_2025Q3"]
        assert np.array_equal(z["embeddings"], np.array([vector(r["text"]) for r in profiles], dtype=np.float32))

    meta = json.loads((out(st) / "meta.json").read_text(encoding="utf-8"))
    user_llm = st.meta()["stages"]["user_llm"]
    assert (meta["llm"]["config"], meta["llm"]["prompt"]) == (user_llm["config"], user_llm["prompt"])
    assert meta["llm"]["inputs"] == {"cold_context.csv": mp.file_hash(st.domain / "cold_context.csv")}
    assert (meta["llm"]["status"], meta["llm"]["count"], meta["llm"]["stats"]["ok"]) == ("done", 2, 2)
    emb = meta["emb"]["simcse-roberta-large"]
    user_emb = json.loads((st.out / "emb" / "simcse-roberta-large" / "meta.json").read_text(encoding="utf-8"))
    assert (emb["status"], emb["config"], emb["model"]) == ("done", user_emb["config"], user_emb["model"])
    assert emb["inputs"] == {"llm_profiles.jsonl": mp.file_hash(out(st) / "llm_profiles.jsonl")}
    assert "완료: 대상 2개" in capsys.readouterr().out

    folder = out(st) / "emb" / "simcse-roberta-large"               # the contexts themselves (design 5.6)
    for name, rows in (("cold_context_embeddings.npz", COLD), ("user_context_embeddings.npz", CONTEXT.items())):
        with np.load(folder / name) as z:
            assert z["ids"].tolist() == [i for i, _ in rows]
            assert np.array_equal(z["embeddings"], np.array([vector(t) for _, t in rows], dtype=np.float32))
    assert st.model.loads == 2                                          # the users' vectors, then once here
    context = meta["context_emb"]["simcse-roberta-large"]
    assert (context["status"], context["config"], context["model"]) == ("done", user_emb["config"], user_emb["model"])
    assert context["inputs"] == {"cold_context.csv": mp.file_hash(st.domain / "cold_context.csv"),
                                 "user_context.csv": mp.file_hash(st.domain / "user_context.csv")}
    assert context["outputs"] == {n: mp.file_hash(folder / n) for n in cp.CONTEXT_NPZ.values()}
    assert (context["stats"]["cold"]["count"], context["stats"]["user"]["count"],
            context["stats"]["users_without_context"]) == (2, 3, 0)

    loads, requests = st.model.loads, len(st.server.requests)
    assert cold(st) == 0                                 # finished: nothing asked, nothing encoded again
    assert (st.model.loads, len(st.server.requests)) == (loads, requests)
    assert "이미 완료되어 건너뜁니다" in (out(st) / "cold.log").read_text(encoding="utf-8")


def test_a_failed_target_is_retried_alone(st, capsys):
    server = FakeServer()

    def chat(body):              # every attempt for XX is cut off
        cut = "Market profile: XX." in body["messages"][1]["content"]
        return answer(finish="length" if cut else "stop")(body, server)
    server.routes["/v1/chat/completions"] = chat
    st.server = server
    assert cold(st) == 4
    assert "프로필이 없는 대상이 1개" in capsys.readouterr().out
    assert not (out(st) / "llm_profiles.jsonl").exists() and not (out(st) / "emb").exists()

    st.server = FakeServer()
    assert cold(st) == 0
    [body] = st.server.chat_bodies()                     # only XX again
    assert body["messages"][1]["content"] == COLD[0][1]


def test_no_cold_target(st):
    write_csv(st.domain / "cold_context.csv", ("target_id", "text"), [])
    loads, before = st.model.loads, len(st.server.chat_bodies())
    assert cold(st) == 0
    assert (st.model.loads, len(st.server.chat_bodies())) == (loads, before)
    assert (out(st) / "llm_profiles.jsonl").read_text(encoding="utf-8") == ""
    for name in ("cold_embeddings.npz", *cp.CONTEXT_NPZ.values()):
        with np.load(out(st) / "emb" / "simcse-roberta-large" / name) as z:
            assert z["ids"].shape == (0,) and z["embeddings"].shape == (0, DIM)


def test_a_user_without_context_is_left_out(st):
    write_csv(st.domain / "user_context.csv", ("user_id", "text"), {**CONTEXT, "U2": ""}.items())
    assert cold(st) == 0
    with np.load(out(st) / "emb" / "simcse-roberta-large" / "user_context_embeddings.npz") as z:
        assert z["ids"].tolist() == ["U1", "U3"]
    meta = json.loads((out(st) / "meta.json").read_text(encoding="utf-8"))
    assert meta["context_emb"]["simcse-roberta-large"]["stats"]["users_without_context"] == 1


def test_user_context_changed_after_a_run(st, capsys):
    assert cold(st) == 0
    write_csv(st.domain / "user_context.csv", ("user_id", "text"), {**CONTEXT, "U1": "Market profile: new."}.items())
    assert cold(st) == 3
    assert "시장 문맥 벡터가 이미 있지만 지금과 맞지 않습니다" in capsys.readouterr().out


def test_same_prompt_and_settings_as_the_user_profiles(st, capsys):
    (st.prompts / "toy.json").write_text(json.dumps({**TOY_PROMPTS, "user": "Describe the market."}), encoding="utf-8")
    assert cold(st) == 3
    assert "같은 설정·프롬프트로 만들어야 합니다" in capsys.readouterr().out
    assert not out(st).exists()


def test_user_context_must_be_on(st, capsys):
    st.set_config(user_context=False)
    assert cold(st) == 2
    assert "user_context가 true인 설정" in capsys.readouterr().out


def test_same_encoder_as_the_user_vectors(st, tmp_path, capsys):
    other = tmp_path / "enc" / "other-encoder.json"
    other.parent.mkdir()
    other.write_text(ENCODER.read_text(encoding="utf-8"), encoding="utf-8")
    assert cold(st, other) == 3                          # no user vectors under this encoder's name
    assert "임베딩이 없습니다" in capsys.readouterr().out

    changed = tmp_path / "enc" / "simcse-roberta-large.json"
    changed.write_text(json.dumps({**json.loads(ENCODER.read_text(encoding="utf-8")), "max_length": 256}),
                       encoding="utf-8")
    assert cold(st, changed) == 3
    assert "같은 인코더 설정이어야 합니다" in capsys.readouterr().out
    assert not out(st).exists()


def test_cold_context_changed_after_a_run(st, capsys):
    assert cold(st) == 0
    write_csv(st.domain / "cold_context.csv", ("target_id", "text"), COLD[:1])
    assert cold(st) == 3
    assert "입력 파일 cold_context.csv의 해시가 다릅니다" in capsys.readouterr().out


@pytest.mark.parametrize("rows, message", [
    (None, "cold_context.csv이 없습니다"),
    ([("MKT_XX_2025Q3", "a"), ("MKT_XX_2025Q3", "b")], "두 번 이상 나오는 대상: MKT_XX_2025Q3"),
    ([("MKT_XX_2025Q3", " ")], "시장 문맥이 빈 대상이 있습니다"),
])
def test_bad_cold_context(st, capsys, rows, message):
    path = st.domain / "cold_context.csv"
    if rows is None:
        path.unlink()
    else:
        write_csv(path, ("target_id", "text"), rows)
    assert cold(st) == 3
    assert message in capsys.readouterr().out
    assert not out(st).exists()


FIXED = "No information is available about this market."


def test_an_empty_context_gets_the_fixed_text(st, capsys):
    rows = COLD + [("MKT_ZZ_2025Q3", "")]
    write_csv(st.domain / "cold_context.csv", ("target_id", "text"), rows)
    before = len(st.server.chat_bodies())
    assert cold(st, extra=["--empty-context", FIXED]) == 0
    sent = st.server.chat_bodies()[before:]                  # the LLM is not asked for the empty one
    assert sorted(b["messages"][1]["content"] for b in sent) == sorted(text for _, text in COLD)
    profiles = jsonl(out(st) / "llm_profiles.jsonl")
    assert [r["target_id"] for r in profiles] == [t for t, _ in rows]
    assert profiles[2]["text"] == FIXED and FIXED not in (profiles[0]["text"], profiles[1]["text"])
    folder = out(st) / "emb" / "simcse-roberta-large"
    with np.load(folder / "cold_embeddings.npz") as z:      # its vector is the fixed text's
        assert z["ids"].tolist() == [t for t, _ in rows]
        assert np.array_equal(z["embeddings"][2], np.array(vector(FIXED), dtype=np.float32))
    with np.load(folder / "cold_context_embeddings.npz") as z:   # nothing to compare: left out
        assert z["ids"].tolist() == [t for t, _ in COLD]
    meta = json.loads((out(st) / "meta.json").read_text(encoding="utf-8"))
    assert (meta["llm"]["empty_context"], meta["llm"]["empty_context_targets"], meta["llm"]["stats"]["ok"]) == \
        (FIXED, 1, 2)
    assert meta["context_emb"]["simcse-roberta-large"]["stats"]["targets_without_context"] == 1
    assert "정해진 글을 쓴 대상 1개" in (out(st) / "cold.log").read_text(encoding="utf-8")

    requests = len(st.server.requests)
    assert cold(st, extra=["--empty-context", FIXED]) == 0   # finished: nothing asked again
    assert len(st.server.requests) == requests
    capsys.readouterr()
    assert cold(st, extra=["--empty-context", "Nothing known."]) == 3
    assert "문맥이 빈 대상의 글: 기록" in capsys.readouterr().out
    assert cold(st) == 3                                     # without the option an empty context stops
    assert "대신 쓸 글은 --empty-context" in capsys.readouterr().out
    assert cold(st, extra=["--empty-context", " "]) == 2
    assert "--empty-context의 글이 비었습니다" in capsys.readouterr().out


def test_the_fixed_text_is_not_recorded_when_no_context_is_empty(st):
    assert cold(st) == 0
    assert cold(st, extra=["--empty-context", FIXED]) == 0  # the same profiles: skipped, not "changed"
    meta = json.loads((out(st) / "meta.json").read_text(encoding="utf-8"))
    assert "empty_context" not in meta["llm"] and meta["llm"]["empty_context_targets"] == 0
