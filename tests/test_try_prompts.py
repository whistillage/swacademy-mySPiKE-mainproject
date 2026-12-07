"""try_prompts.py (generalization design chapter 6) on the toy domain of the LLM stage tests, against
their fake llama-server."""

import json
from datetime import datetime
from pathlib import Path

import pytest

pytest.importorskip("openai")
httpx2 = pytest.importorskip("httpx2")

import try_prompts as tp  # noqa: E402
from test_make_profiles_llm import TOY_PROMPTS, FakeServer, answer, make_stage, raise_  # noqa: E402


@pytest.fixture
def st(tmp_path, monkeypatch):
    """The toy domain: prep v1 (4 items, 2 aux, 3 users) and its domain file, no profile folder yet."""
    return make_stage(tmp_path, monkeypatch, run_item_raw=False)


def trial(st, *extra) -> int:
    return tp.main([str(st.domain), "--prep", "v1", "--config", str(st.config), *extra])


def only_trial(st) -> Path:
    [out] = list((st.domain / "prompt_trial").iterdir())
    return out


def rows(out: Path) -> list:
    return [json.loads(line) for line in (out / "trial.jsonl").read_text(encoding="utf-8").splitlines()]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_trial_writes_its_folder_and_nothing_under_profile(st, capsys):
    assert trial(st, "--n", "2") == 0
    out = only_trial(st)
    assert sorted(p.name for p in out.iterdir()) == ["meta.json", "trial.jsonl", "trial.md"]
    assert not (st.domain / "profile").exists()                  # the full run's folder is not touched

    meta = read_json(out / "meta.json")
    assert [len(meta["picked"][k]) for k in tp.KINDS] == [2, 2, 2]
    assert (meta["n"], meta["seed"], meta["prompts"], meta["aux_items_word"]) == (2, 0, TOY_PROMPTS, "works")
    assert meta["config_file"] == "qwen3-4b.json" and meta["env"]["server"]["models"] == ["Qwen3-4B"]
    assert all(meta["stats"][k]["ok"] == 2 for k in tp.KINDS)

    r = rows(out)
    assert all(x["status"] == "ok" for x in r)
    assert sorted(x["id"] for x in r if x["kind"] == "item" and x["picked"]) == sorted(meta["picked"]["item"])
    assert sorted(x["id"] for x in r if x["kind"] == "item" and not x["picked"]) == sorted(meta["items_for_inputs"])
    assert [sum(x["kind"] == k for x in r) for k in ("aux", "user")] == [2, 2]
    sent = [(b["messages"][0]["content"], b["messages"][1]["content"]) for b in st.server.chat_bodies()]
    assert sorted(sent) == sorted((TOY_PROMPTS[x["kind"]], x["input"]) for x in r)   # one request per row

    md = (out / "trial.md").read_text(encoding="utf-8")
    assert "## 아이템 (2개)" in md and "## aux (2개)" in md and "## 사용자 (2개)" in md
    assert "Summarize the entity." in md and "'Book A' is a short novel." in md
    assert f"결과: {out / 'trial.md'}" in capsys.readouterr().out


def test_trial_inputs_and_outputs_are_the_full_runs(st):
    """Design 6.2: the raw profile code and the requests of make_profiles.py, so with every entity picked
    the trial's inputs are the full run's raw profiles (and with the same answers, its outputs)."""
    assert trial(st, "--n", "10") == 0                           # above the counts: every entity
    r = rows(only_trial(st))
    assert st.cli("all") == 0
    for kind in tp.KINDS:
        raw = {row[f"{kind}_idx"]: row["text"] for row in st.jsonl(f"raw/{kind}_raw_profiles.jsonl")}
        llm = {row[f"{kind}_idx"]: row["text"] for row in st.jsonl(f"llm/{kind}_llm_profiles.jsonl")}
        assert {x["idx"]: x["input"] for x in r if x["kind"] == kind} == raw
        assert {x["idx"]: x["text"] for x in r if x["kind"] == kind} == llm


def test_aux_items_word_reaches_the_trial(st):
    (st.prompts / "toy.json").write_text(json.dumps({**TOY_PROMPTS, "aux_items_word": "products"}), encoding="utf-8")
    assert trial(st, "--n", "10") == 0
    out = only_trial(st)
    a1 = next(x for x in rows(out) if x["id"] == "A1")
    assert a1["input"].startswith("Entity name 'Author One' is associated with the following products:\n")
    assert read_json(out / "meta.json")["aux_items_word"] == "products"


def test_aux_and_users_needing_a_failed_item_are_skipped(st):
    server = st.server

    def chat(body):   # Book One's answers are cut off (finish_reason length): content_failed
        cut = body["messages"][1]["content"].startswith("'Book One' lists")
        return answer(finish="length" if cut else "stop")(body, server)
    server.routes["/v1/chat/completions"] = chat
    assert trial(st, "--n", "10") == 0
    out = only_trial(st)
    r = {(x["kind"], x["id"]): x for x in rows(out)}
    assert r[("item", "I1")]["status"] == "content_failed"
    assert r[("aux", "A1")]["status"] == "skipped" and r[("aux", "A1")]["input"] is None   # A1 is Book One's author
    assert "I1" in r[("aux", "A1")]["error"] and r[("aux", "A2")]["status"] == "ok"
    stats = read_json(out / "meta.json")["stats"]
    assert stats["item"]["failed"]["content_failed"] == 1 and stats["aux"]["failed"]["skipped"] == 1
    md = (out / "trial.md").read_text(encoding="utf-8")
    assert "실패: content_failed" in md and "실패: skipped - 입력에 들어갈 아이템 프로필을 만들지 못함: I1" in md


def test_pick_entities():
    a = tp.pick_entities(100, 50, 80, 10, seed=0)
    assert [len(a[k]) for k in tp.KINDS] == [10, 10, 10] and all(v == sorted(v) for v in a.values())
    assert tp.pick_entities(100, 50, 80, 10, seed=0) == a and tp.pick_entities(100, 50, 80, 10, seed=1) != a
    assert tp.pick_entities(3, 0, 2, 10, seed=0) == {"item": [0, 1, 2], "aux": [], "user": [0, 1]}


def test_trials_started_in_the_same_second_get_their_own_folders(tmp_path, monkeypatch):
    class Clock:
        @staticmethod
        def now():
            return datetime(2026, 12, 1, 9, 0, 0)
    monkeypatch.setattr(tp, "datetime", Clock)
    assert [tp.new_out_dir(tmp_path).name for _ in range(3)] == ["20261201-090000", "20261201-090000-2",
                                                                 "20261201-090000-3"]


def server_down(st):
    st.server = FakeServer(**{"/v1/models": raise_(httpx2.ConnectError("refused"))})


@pytest.mark.parametrize("change, args, code, message", [
    (lambda st: (st.prompts / "toy.json").unlink(), (), 2, "프롬프트 파일이 없습니다"),
    (lambda st: None, ("--n", "0"), 2, "--n은 1 이상"),
    (lambda st: None, ("--prep", "v9"), 2, "prep 폴더가 없거나"),
    (lambda st: st.set_config(top_p=2), (), 2, "설정 오류"),
    (server_down, (), 5, "서버에 연결할 수 없습니다"),
    (lambda st: st.set_config(model="Other-8B"), (), 5, "--alias Other-8B"),
    (lambda st: setattr(st, "server", FakeServer(chat=[answer(token_offset=1)] * 30)), (), 5, "서버 오류"),
])
def test_errors_write_no_trial(st, capsys, change, args, code, message):
    change(st)
    assert trial(st, *args) == code
    assert message in capsys.readouterr().out
    assert not (st.domain / "prompt_trial").exists()


def test_domain_file_option(st):
    """vehicle_market rolling design 3.4: prompts/<name>.json instead of the folder's own name."""
    shared = {**TOY_PROMPTS, "item": "Shared item prompt."}
    (st.prompts / "shared.json").write_text(json.dumps(shared), encoding="utf-8")
    assert trial(st, "--n", "1", "--domain-file", "shared") == 0
    meta = read_json(only_trial(st) / "meta.json")
    assert meta["prompts"] == shared and meta["prompts_file"] == "shared.json"


def test_bad_domain_file_name_is_a_config_error(st, capsys):
    assert trial(st, "--n", "1", "--domain-file", "_sample") == 2
    assert "도메인 파일 이름" in capsys.readouterr().out
    assert not (st.domain / "prompt_trial").exists()


def test_profile_options_reach_the_trial(st):
    """vehicle_market rolling design 4.1, 4.2: the trial builds its inputs with the full run's options (newest
    first, the user window, the user context)."""
    path = st.domain / "prep" / "v1" / "interactions.jsonl"
    pairs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for k, pair in enumerate(pairs):
        for j, review in enumerate(pair["reviews"]):
            review["timestamp"] = 1_700_000_000 + (7 * k + j) * 86400
    path.write_text("".join(json.dumps(pair) + "\n" for pair in pairs), encoding="utf-8")
    (st.domain / "user_context.csv").write_text("user_id,text\nU1,ctx 1\nU2,\nU3,ctx 3\n", encoding="utf-8")
    st.set_config(selection="recent", user_window_days=30, user_context=True, item_review_cap=1)
    assert trial(st, "--n", "10") == 0                           # every entity
    r = rows(only_trial(st))
    assert st.cli("all") == 0
    for kind in tp.KINDS:
        raw = {row[f"{kind}_idx"]: row["text"] for row in st.jsonl(f"raw/{kind}_raw_profiles.jsonl")}
        assert {x["idx"]: x["input"] for x in r if x["kind"] == kind} == raw
    assert [x["input"].split("\n")[0] for x in r if x["kind"] == "user"] == \
        ["ctx 1", "User's interacted items are:", "ctx 3"]


def test_missing_user_context_is_a_prep_error(st, capsys):
    st.set_config(user_context=True)
    assert trial(st, "--n", "1") == 3
    assert "사용자 문맥 파일이 없습니다" in capsys.readouterr().out
    assert not (st.domain / "prompt_trial").exists()
