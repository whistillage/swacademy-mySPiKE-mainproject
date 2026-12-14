"""run_pipeline.py (generalization design chapter 5). The completion check of Step 6 (design 8.1): a domain
that is not book runs from its raw/ files and its domain file alone, with the default profile and encoder
configs, through a fake llama-server, a fake encoder and a short training on the CPU."""

import json
from datetime import timedelta
from pathlib import Path

import pytest

for _name in ("openai", "httpx2", "numpy", "torch", "transformers", "scipy", "torch_scatter", "torch_geometric",
              "tensorboard"):
    pytest.importorskip(_name)

import httpx2  # noqa: E402
import numpy as np  # noqa: E402

import make_embeddings as me  # noqa: E402
import make_profiles as mp  # noqa: E402
import profiles.prompts as profiles_prompts  # noqa: E402  (where PROMPTS_DIR is read)
import profiles.llm_server as profiles_server  # noqa: E402  (where make_client is looked up)
import run_pipeline as rp  # noqa: E402
from dataset_fixtures import write_raw  # noqa: E402
from test_make_profiles_llm import FakeServer, raise_  # noqa: E402
from test_train import TOY  # noqa: E402

# 6 users with 5 items each (the default filter keeps users with 5 or more), 8 items, 3 aux, 2 relations
SHOP_RAW = {
    "interactions.jsonl": [{"user_id": f"U{u}", "item_id": f"P{(u + k) % 8 + 1}",
                            "review": f"u{u} likes mug {(u + k) % 8 + 1}"} for u in range(1, 7) for k in range(5)],
    "items.csv": "item_id,name\n" + "".join(f"P{i},Mug {i}\n" for i in range(1, 9)),
    "auxs.csv": "aux_id,name,aux_type\nB1,Brand One,brand\nB2,Brand Two,brand\nC1,Blue,color\n",
    "relations.csv": (
        "relation,head_type,tail_type,sentence,reverse_sentence\n"
        "by_brand,item,aux,{head} is made by {tails},{tail} is the brand that makes {head}\n"
        "has_color,item,aux,{head} comes in {tails},{tail} is a color of {head}\n"
    ),
    "kg.csv": ("head_type,head,relation,tail_type,tail\n"
               + "".join(f"item,P{i},by_brand,aux,B{1 + i % 2}\n" for i in range(1, 9))
               + "".join(f"item,P{i},has_color,aux,C1\n" for i in range(1, 9, 2))),
}
SHOP_PROMPTS = {"item": "Summarize the mug.", "aux": "Summarize the entity.", "user": "Summarize the shopper.",
                "aux_items_word": "products"}
SERVER_PATHS = ("/v1/models", "/props", "/apply-template", "/tokenize", "/detokenize", "/v1/chat/completions")
DIM = 16


class FakeEncoder:
    """Stands in for make_embeddings.load_encoder / encode: DIM-d vectors from the text."""

    def load(self, settings, device=None):
        return me.Encoder(None, None, "cpu", DIM, Path("weights"))

    def encode(self, encoder, texts, settings, progress=None):
        vectors = np.array([[float(len(t) % (k + 2)) for k in range(DIM)] for t in texts], dtype=np.float32)
        return vectors.reshape(len(texts), DIM), [len(t.split()) for t in texts]


class Shop:
    """The new domain data/shop: raw/ and prompts/shop.json only. The LLM server is self.server (on at
    first); server_off() makes every request to it fail as a refused connection."""

    def __init__(self, tmp_path: Path, monkeypatch):
        self.domain = tmp_path / "data" / "shop"
        write_raw(self.domain / "raw", SHOP_RAW)
        self.prompts = tmp_path / "prompts"
        self.prompts.mkdir()
        self.write_prompts(SHOP_PROMPTS)
        monkeypatch.setattr(profiles_prompts, "PROMPTS_DIR", self.prompts)
        self.server = FakeServer()
        real_make_client = profiles_server.make_client
        monkeypatch.setattr(profiles_server, "make_client", lambda settings, http_client=None: real_make_client(
            settings, httpx2.AsyncClient(transport=httpx2.MockTransport(lambda request: self.server(request)))))
        encoder = FakeEncoder()
        monkeypatch.setattr(me, "load_encoder", encoder.load)
        monkeypatch.setattr(me, "encode", encoder.encode)
        self.train_config = self.write_train_config("toy", TOY)

    def write_prompts(self, data):
        (self.prompts / "shop.json").write_text(json.dumps(data), encoding="utf-8")

    def write_train_config(self, name: str, data: dict) -> Path:
        path = self.domain.parent.parent / "configs" / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def cli(self, *extra) -> int:
        return rp.main([str(self.domain), "--train-config", str(self.train_config), "--device", "cpu", *extra])

    def server_off(self):
        self.server = FakeServer(**{path: raise_(httpx2.ConnectError("refused")) for path in SERVER_PATHS})

    def runs(self) -> list:
        return sorted((self.domain / "train").iterdir()) if (self.domain / "train").exists() else []

    def made(self) -> list:
        """Folders the pipeline made in the domain folder."""
        return sorted(p.name for p in self.domain.iterdir() if p.name != "raw")


@pytest.fixture
def shop(tmp_path, monkeypatch) -> Shop:
    return Shop(tmp_path, monkeypatch)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def done_shop(shop: Shop):
    """Run the pipeline as a user would: stops at the server check, server off, same command again."""
    assert shop.cli() == rp.EXIT_SERVER_ON
    shop.server_off()
    assert shop.cli() == 0


# ---------------------------------------------------------------- a new domain, end to end (design 8.1)

def test_new_domain_runs_end_to_end_without_code_changes(shop, capsys):
    """The completion check of Step 6: raw/ + the domain file, default profile and encoder configs."""
    assert shop.cli() == rp.EXIT_SERVER_ON                       # profiles made, the LLM server still on
    out = capsys.readouterr().out
    assert "[all] 6단계가 모두 끝났습니다" in out and "LLM 서버가 아직 켜져 있습니다" in out
    assert shop.made() == ["prep", "profile"]
    profile = shop.domain / "profile" / "v1_qwen3-4b"
    assert not (profile / "emb").exists()
    aux_raw = [json.loads(l) for l in (profile / "raw" / "aux_raw_profiles.jsonl").read_text(encoding="utf-8").splitlines()]
    assert aux_raw[0]["text"].startswith("Entity name 'Brand One' is associated with the following products:")

    shop.server_off()
    assert shop.cli() == 0
    out = capsys.readouterr().out
    assert read_json(profile / "emb" / "simcse-roberta-large" / "meta.json")["status"] == "done"
    [run] = shop.runs()
    record = read_json(run / "meta.json")
    assert run.name.endswith("_toy") and record["status"] == "done" and record["config_file"] == "toy.json"
    assert (record["prep_version"], record["profile_version"], record["embedding"]) == \
           ("v1", "v1_qwen3-4b", "simcse-roberta-large")
    assert record["counts"]["user_num"] == 6 and record["counts"]["item_num"] == 8
    assert "(6) 요약" in out and f"학습 결과: {run}" in out and "  test: recall@2 " in out


def test_rerun_skips_every_step(shop, capsys):
    done_shop(shop)
    before = shop.runs(), read_json(shop.domain / "prep" / "v1" / "meta.json")
    capsys.readouterr()
    shop.server.requests.clear()
    assert shop.cli() == 0
    out = capsys.readouterr().out
    assert out.count("이미 완료되어 건너뜁니다") == 1 + 6 + 1 + 1        # prep, 6 profile stages, embeddings, training
    assert shop.runs() == before[0] and read_json(shop.domain / "prep" / "v1" / "meta.json") == before[1]
    assert [path for path, _, _ in shop.server.requests] == ["/v1/models"]   # only the server check


def test_other_train_config_trains_again(shop):
    done_shop(shop)
    shop.train_config = shop.write_train_config("toy2", {**TOY, "epochs": 2})
    assert shop.cli() == 0
    first, second = shop.runs()
    assert read_json(second / "meta.json")["config_file"] == "toy2.json" and read_json(second / "meta.json")["epochs_run"] == 2
    assert shop.cli() == 0 and len(shop.runs()) == 2               # and that one is then skipped too


def test_unfinished_training_run_is_not_reused(shop, monkeypatch):
    done_shop(shop)
    [run] = shop.runs()
    record = read_json(run / "meta.json")
    (run / "meta.json").write_text(json.dumps({**record, "status": "incomplete"}), encoding="utf-8")
    # A run folder is named by the second it starts (train.py refuses an existing one): started within the same
    # second as the first run, the new run would stop there. Its clock is an hour later, so the names never meet.
    import train
    later = train.datetime.now() + timedelta(hours=1)
    monkeypatch.setattr(train, "datetime", type("Later", (train.datetime,), {"now": classmethod(lambda cls, tz=None: later)}))
    assert shop.cli() == 0 and len(shop.runs()) == 2


def test_changed_raw_stops_at_prep(shop, capsys):
    assert shop.cli() == rp.EXIT_SERVER_ON
    path = shop.domain / "raw" / "interactions.jsonl"
    path.write_text(path.read_text(encoding="utf-8").replace("u1 likes", "u1 loves"), encoding="utf-8")
    capsys.readouterr()
    assert shop.cli() == rp.EXIT_TRACKING
    out = capsys.readouterr().out
    assert "interactions.jsonl이" in out and "--prep v2" in out and "전처리에서 멈췄습니다 (종료 코드 3)" in out


def test_a_failing_step_stops_with_its_exit_code(shop, capsys):
    shop.write_prompts({**SHOP_PROMPTS, "item": "Summarize the cup."})     # after item_llm: prompt changed
    assert shop.cli() == rp.EXIT_SERVER_ON
    shop.write_prompts({**SHOP_PROMPTS, "item": "Summarize the bowl."})
    capsys.readouterr()
    assert shop.cli() == 3
    out = capsys.readouterr().out
    assert "프롬프트가 기록과 다릅니다" in out and "프로필에서 멈췄습니다 (종료 코드 3)" in out


def claude_config(shop: Shop) -> Path:
    """A Claude API profile config (LLM profile design 6.7) beside the train config."""
    from test_make_profiles_claude import CLAUDE
    path = shop.domain.parent.parent / "configs" / "claude-haiku-5-5.json"
    path.write_text(json.dumps(CLAUDE.as_dict()), encoding="utf-8")
    return path


def test_claude_profiles_run_through_in_one_command(shop, capsys, monkeypatch):
    """With the Claude API no local server holds the GPU, so the server check is skipped and one command
    goes from raw/ to the trained model."""
    from test_make_profiles_claude import FakeClaude
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_WORKSPACE_ID", "")
    shop.server = FakeClaude()                       # the Shop's client hook sends every request here
    assert shop.cli("--profile-config", str(claude_config(shop))) == 0
    out = capsys.readouterr().out
    assert "(3) LLM 서버 확인: Claude API를 써서 건너뜁니다" in out and "(6) 요약" in out
    [run] = shop.runs()
    assert read_json(run / "meta.json")["profile_version"] == "v1_claude-haiku-5-5"
    assert len(shop.server.bodies()) == 8 + 3 + 6   # items, aux, users


def test_korean_data_runs_with_input_language_ko_and_claude(shop, capsys, monkeypatch):
    """Generalization design 7.2: Korean reviews pass the check when the domain file says "ko" and the
    profiles come from Claude; the reviews reach the LLM as they are."""
    from test_make_profiles_claude import FakeClaude
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_WORKSPACE_ID", "")
    write_raw(shop.domain / "raw", {"interactions.jsonl": korean_reviews(1.0)})
    shop.write_prompts({**SHOP_PROMPTS, "input_language": "ko"})
    shop.server = FakeClaude()
    assert shop.cli("--profile-config", str(claude_config(shop))) == 0
    assert "(6) 요약" in capsys.readouterr().out
    assert any("머그가 예뻐요" in body["messages"][0]["content"] for body in shop.server.bodies())


def test_input_language_ko_with_english_data_is_no_problem(shop, capsys):
    """The key only lifts the Korean check; English data with it runs as before (here up to the server check)."""
    shop.write_prompts({**SHOP_PROMPTS, "input_language": "ko"})
    assert shop.cli() == rp.EXIT_SERVER_ON


def test_claude_profiles_need_the_key(shop, capsys, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert shop.cli("--profile-config", str(claude_config(shop))) == rp.EXIT_CHECK
    out = capsys.readouterr().out
    assert "준비 확인 실패" in out and "ANTHROPIC_API_KEY에 Claude API 키가 없습니다" in out and shop.made() == []


def test_server_answer_with_an_error_still_counts_as_on(monkeypatch):
    """Any HTTP answer means something holds the port (and likely the GPU)."""
    settings = mp.load_settings(rp.DEFAULT_PROFILE_CONFIG)
    server = FakeServer(**{"/v1/models": lambda body: httpx2.Response(401, json={"error": {"message": "key"}})})
    real = profiles_server.make_client
    monkeypatch.setattr(profiles_server, "make_client", lambda s, http_client=None: real(
        s, httpx2.AsyncClient(transport=httpx2.MockTransport(server))))
    assert rp.llm_server_answers(settings)
    server.routes["/v1/models"] = raise_(httpx2.ConnectError("refused"))
    assert not rp.llm_server_answers(settings)


# ---------------------------------------------------------------- the check before anything is made (design 5.3)

def korean_reviews(share: float) -> list:
    rows = SHOP_RAW["interactions.jsonl"]
    n = round(len(rows) * share)
    return [{**r, "review": "머그가 예뻐요"} if k < n else r for k, r in enumerate(rows)]


@pytest.mark.parametrize("change, message", [
    (lambda s: (s.domain / "raw" / "kg.csv").unlink(), "제출 파일이 없습니다: kg.csv"),
    (lambda s: (s.prompts / "shop.json").unlink(), "프롬프트 파일이 없습니다"),
    (lambda s: s.write_prompts({**SHOP_PROMPTS, "aux_items_word": " products"}), "aux_items_word는"),
    (lambda s: setattr(s, "train_config", s.write_train_config("toy", {**TOY, "lr": 0})), "lr의 값은 0보다"),
    (lambda s: setattr(s, "train_config", s.write_train_config("Toy", TOY)), "설정 파일 이름은"),
    (lambda s: write_raw(s.domain / "raw", {"interactions.jsonl": korean_reviews(0.1)}),
     "한국어 데이터입니다 (한글이 든 리뷰 10%, 아이템 이름 0%). 도메인 파일에 \"input_language\": \"ko\""),
    (lambda s: (write_raw(s.domain / "raw", {"interactions.jsonl": korean_reviews(0.1)}),
                s.write_prompts({**SHOP_PROMPTS, "input_language": "ko"})), "한국어 데이터는 Claude 프로필 설정으로만"),
    (lambda s: s.write_prompts({**SHOP_PROMPTS, "input_language": "kr"}), "input_language는"),
    (lambda s: write_raw(s.domain / "raw", {"items.csv": "item_id,name\n" + "".join(
        f"P{i},머그 {i}\n" for i in range(1, 9))}), "아이템 이름 100%"),
])
def test_check_failures_make_nothing(shop, capsys, change, message):
    change(shop)
    assert shop.cli() == rp.EXIT_CHECK
    out = capsys.readouterr().out
    assert "준비 확인 실패" in out and message in out
    assert shop.made() == [] and shop.server.requests == []


def test_bad_profile_config_is_named(shop, capsys, tmp_path):
    bad = tmp_path / "configs" / "qwen3-4b-bad.json"
    bad.write_text(json.dumps({"seed": 1}), encoding="utf-8")
    assert shop.cli("--profile-config", str(bad)) == rp.EXIT_CHECK
    out = capsys.readouterr().out
    assert str(bad) in out and "빠진 키" in out and shop.made() == []


def test_missing_package(shop, capsys, monkeypatch):
    real = rp.importlib.util.find_spec
    monkeypatch.setattr(rp.importlib.util, "find_spec", lambda name: None if name == "torch_scatter" else real(name))
    assert shop.cli() == rp.EXIT_CHECK
    assert "패키지가 없습니다: torch_scatter" in capsys.readouterr().out and shop.made() == []


def test_cuda_missing(shop, capsys, monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert rp.main([str(shop.domain), "--train-config", str(shop.train_config)]) == rp.EXIT_CHECK   # --device cuda
    assert "CUDA를 쓸 수 없습니다" in capsys.readouterr().out and shop.made() == []


@pytest.mark.parametrize("name", ["Shop", "_sample", "aux", "shop-1"])
def test_bad_domain_name(tmp_path, capsys, name):
    domain = tmp_path / "data" / name
    write_raw(domain / "raw", SHOP_RAW)
    assert rp.main([str(domain), "--device", "cpu"]) == rp.EXIT_CHECK
    assert "도메인 폴더 이름은" in capsys.readouterr().out


def test_missing_domain_folder(tmp_path, capsys):
    assert rp.main([str(tmp_path / "data" / "none"), "--device", "cpu"]) == rp.EXIT_CHECK
    assert "도메인 폴더가 없습니다" in capsys.readouterr().out


def test_korean_shares(tmp_path):
    raw = tmp_path / "raw"
    write_raw(raw, {**SHOP_RAW, "interactions.jsonl": korean_reviews(0.1)[:-1] + ["{broken", '"a string"', ""]})
    reviews, names = rp.korean_shares(raw)
    assert reviews == pytest.approx(3 / 29) and names == 0.0      # broken lines are left to the validation
    write_raw(raw, {"interactions.jsonl": korean_reviews(1 / 30)})
    assert rp.korean_shares(raw)[0] < rp.KOREAN_SHARE             # a few Korean reviews do not stop it


# ---------------------------------------------------------------- --domain-file (vehicle_market rolling design 3.4)

def test_domain_file_option_runs_through(shop, capsys):
    (shop.prompts / "shop.json").rename(shop.prompts / "shared.json")
    assert shop.cli() == rp.EXIT_CHECK                                       # prompts/shop.json is gone
    assert shop.cli("--domain-file", "shared") == rp.EXIT_SERVER_ON
    shop.server_off()
    assert shop.cli("--domain-file", "shared") == 0
    [profile] = (shop.domain / "profile").iterdir()
    assert read_json(profile / "meta.json")["prompts_file"] == "shared.json"


def test_bad_domain_file_name_stops_the_check(shop, capsys):
    assert shop.cli("--domain-file", "Shared") == rp.EXIT_CHECK
    assert "도메인 파일 이름" in capsys.readouterr().out
    assert shop.made() == []
