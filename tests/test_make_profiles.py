import ast
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

import make_profiles as mp
import profiles.prompts as profiles_prompts  # noqa: E402  (where PROMPTS_DIR is read)
import preprocess as pp
from dataset_fixtures import write_raw

ROOT = Path(__file__).resolve().parent.parent
GOOD = {"seed": 2020, "item_review_cap": 5, "aux_item_cap": 5, "user_item_cap": 5, "user_review_mode": "all",
        "selection": "random", "user_window_days": 0, "item_kg_sentences": True, "user_context": False,
        "model": "Qwen3-4B", "base_url": "http://localhost:8080/v1", "api_key_env": "LLAMA_API_KEY", "context_length": 8192,
        "enable_thinking": False, "temperature": 0.0, "top_p": 0.001, "max_tokens": 512, "concurrency": 4,
        "transient_retries": 5, "content_retries": 2, "retry_temperature": 0.7, "retry_top_p": 0.8}


def write_config(path: Path, data) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    return path


def make_domain(tmp_path: Path, prep="v1") -> Path:
    domain = tmp_path / "data" / "toy"
    (domain / "prep" / prep).mkdir(parents=True)
    (domain / "prep" / prep / "meta.json").write_text("{}", encoding="utf-8")
    return domain


# ---------------------------------------------------------------- config file

def test_repo_config_loads():
    s = mp.load_settings(ROOT / "configs" / "profile" / "qwen3-4b.json")
    assert s == mp.Settings(**GOOD)


def test_settings_as_dict_keeps_key_order():
    assert list(mp.Settings(**GOOD).as_dict()) == list(mp.CONFIG_KEYS)


@pytest.mark.parametrize("data, message", [
    ({**GOOD, "item_reveiw_cap": 5}, "알 수 없는 키"),
    ({"seed": 2020}, "빠진 키"),
    ({**GOOD, "seed": "2020"}, "int"),
    ({**GOOD, "seed": 2020.0}, "int"),
    ({**GOOD, "item_review_cap": True}, "int"),
    ({**GOOD, "item_review_cap": -1}, "0 이상"),
    ({**GOOD, "aux_item_cap": True}, "int"),
    ({**GOOD, "aux_item_cap": 0}, "1 이상"),
    ({**GOOD, "user_item_cap": 0}, "1 이상"),
    ({**GOOD, "user_item_cap": True}, "int"),
    ({**GOOD, "user_review_mode": "latest"}, "all, none 중 하나"),
    ({**GOOD, "user_review_mode": ""}, "all, none 중 하나"),
    ({**GOOD, "user_review_mode": 1}, "str"),
    ({**GOOD, "selection": "newest"}, "random, recent 중 하나"),
    ({**GOOD, "user_window_days": -1}, "0 이상"),
    ({**GOOD, "user_window_days": 365.0}, "int"),
    ({**GOOD, "item_kg_sentences": "false"}, "bool"),
    ({**GOOD, "user_context": 1}, "bool"),
    ({**GOOD, "item_kg_sentences": False, "item_review_cap": 0}, "아이템 원시 프로필이 비습니다"),
    ({**GOOD, "temperature": "0"}, "float"),
    ({**GOOD, "top_p": True}, "float"),
    ({**GOOD, "enable_thinking": 0}, "bool"),
    ({**GOOD, "enable_thinking": "false"}, "bool"),
    ({**GOOD, "model": 4}, "str"),
    ({**GOOD, "temperature": -0.1}, "0 이상"),
    ({**GOOD, "transient_retries": -1}, "0 이상"),
    ({**GOOD, "concurrency": 0}, "1 이상"),
    ({**GOOD, "max_tokens": 0}, "1 이상"),
    ({**GOOD, "top_p": 0}, "0보다 크고 1 이하"),
    ({**GOOD, "top_p": 1.5}, "0보다 크고 1 이하"),
    ({**GOOD, "retry_top_p": 0}, "retry_top_p의 값은 0보다 크고 1 이하"),
    ({**GOOD, "retry_top_p": 1.5}, "retry_top_p의 값은 0보다 크고 1 이하"),
    ({**GOOD, "retry_top_p": "0.8"}, "float"),
    ({**GOOD, "max_tokens": 8192}, "context_length"),
    ({**GOOD, "model": " "}, "비어 있습니다"),
    ({**GOOD, "base_url": "localhost:8080/v1"}, "http://"),
    ({**GOOD, "api_key_env": "my-key"}, "환경변수 이름"),
    ([1, 2], "JSON 객체"),
    ("{not json", "올바른 JSON"),
])
def test_bad_config(tmp_path, data, message):
    path = write_config(tmp_path / "bad.json", data)
    with pytest.raises(ValueError, match=message):
        mp.load_settings(path)


def test_missing_config_file(tmp_path):
    with pytest.raises(ValueError, match="설정 파일이 없습니다"):
        mp.load_settings(tmp_path / "nope.json")


def test_zero_review_cap_allowed(tmp_path):
    path = write_config(tmp_path / "c.json", {**GOOD, "item_review_cap": 0})
    assert mp.load_settings(path).item_review_cap == 0


def test_float_keys_take_integers(tmp_path):
    s = mp.load_settings(write_config(tmp_path / "c.json", {**GOOD, "temperature": 0, "top_p": 1}))
    assert (s.temperature, s.top_p) == (0.0, 1.0) and isinstance(s.temperature, float)


def test_stage_config_keys_are_config_keys():
    for stage, keys in mp.STAGE_CONFIG_KEYS.items():
        assert stage in mp.STAGES and set(keys) <= set(mp.CONFIG_KEYS)


# ---------------------------------------------------------------- prompts

AUTHOR_RUN_LLM = Path(__file__).resolve().parents[2] / "SPiKE/spike/run_llm.py"
GOOD_PROMPTS = {"item": "I", "aux": "A", "user": "U"}


def author_book_prompts(path: Path) -> dict:
    """The authors' book prompts from run_llm.py: `if data_type == <kind>: if data_name == "book":
    system_input = \"\"\"...\"\"\"`. The authors call the aux prompt "entity"."""
    def eq_const(test, name):
        if (isinstance(test, ast.Compare) and isinstance(test.left, ast.Name) and test.left.id == name
                and isinstance(test.ops[0], ast.Eq) and isinstance(test.comparators[0], ast.Constant)):
            return test.comparators[0].value
        return None

    found = {}
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.If) and (kind := eq_const(node.test, "data_type")):
            inner = node.body[0]
            if isinstance(inner, ast.If) and eq_const(inner.test, "data_name") == "book":
                found[{"entity": "aux"}.get(kind, kind)] = inner.body[0].value.value
    return found


def test_repo_book_prompts_load():
    p = mp.load_prompts("book")
    assert list(p) == ["item", "aux", "user"]
    assert "150 words" in p["item"] and "150 words" in p["aux"] and "100 words" in p["user"]
    assert mp.aux_items_word(p) == "works"   # no aux_items_word in book.json: the authors' word


def test_book_prompts_are_the_authors_text_as_is():
    """Design 7.2: the authors' book prompts as they are, including the curly apostrophes and the
    space at the end of aux line 2."""
    p = mp.load_prompts("book")
    assert p["aux"].split("\n")[1].endswith("associated with it. ")
    assert "book’s core theme" in p["item"]


@pytest.mark.skipif(not AUTHOR_RUN_LLM.exists(), reason="author SPiKE repository not available")
def test_book_prompts_match_author_run_llm():
    assert mp.load_prompts("book") == author_book_prompts(AUTHOR_RUN_LLM)


def test_sample_prompts_have_placeholders():
    s = mp.load_prompts("_sample")
    assert list(s) == ["item", "aux", "user", "aux_items_word"]
    assert all("<DOMAIN" in s[kind] for kind in mp.PROMPT_KINDS)
    assert s["aux_items_word"].startswith("<ITEMS") and "Optional" in s["aux_items_word"]


def test_aux_items_word_loaded(tmp_path):
    write_config(tmp_path / "toy.json", {**GOOD_PROMPTS, "aux_items_word": "dining products"})
    p = mp.load_prompts("toy", tmp_path)
    assert p == {**GOOD_PROMPTS, "aux_items_word": "dining products"}
    assert mp.aux_items_word(p) == "dining products"
    assert mp.aux_items_word(GOOD_PROMPTS) == "works"


def test_input_language_loaded(tmp_path):
    """Generalization design 7.2: optional, "en" when the domain file has none."""
    write_config(tmp_path / "toy.json", {**GOOD_PROMPTS, "input_language": "ko"})
    p = mp.load_prompts("toy", tmp_path)
    assert p == {**GOOD_PROMPTS, "input_language": "ko"} and mp.input_language(p) == "ko"
    assert mp.input_language(GOOD_PROMPTS) == "en"


def test_repo_domain_files_declare_their_language():
    """supply (company disclosures and news in Korean) is the only Korean domain so far."""
    assert all(mp.input_language(mp.load_prompts(d)) == "ko" for d in ("supply_v1", "supply_v2"))
    assert all(mp.input_language(mp.load_prompts(d)) == "en"
               for d in ("book", "interior_dining_v3", "interior_dining_v3_holdout200", "interior_dining_v4a",
                         "interior_dining_v4b", "interior_room_v1", "interior_room_v4a", "interior_room_v4b",
                         "interior_room_v4b_mu3", "supplement_v1", "supplement_v2", "poetry_v1", "poetry_v2",
                         "wine_v1", "comics_v1"))


@pytest.mark.parametrize("data, message", [
    ({**GOOD_PROMPTS, "input_language": "kr"}, "input_language는"),
    ({**GOOD_PROMPTS, "input_language": "KO"}, "input_language는"),
    ({**GOOD_PROMPTS, "input_language": ""}, "input_language는"),
    ({**GOOD_PROMPTS, "input_language": ["ko"]}, "input_language는"),
    ({**GOOD_PROMPTS, "entity": "E"}, "알 수 없는 키"),
    ({"item": "I", "aux": "A"}, "빠진 키"),
    ({"item": "I", "aux": "A", "aux_items_word": "products"}, "빠진 키"),
    ({**GOOD_PROMPTS, "user": 3}, "비어 있지 않은 문자열"),
    ({**GOOD_PROMPTS, "aux": "  \n"}, "비어 있지 않은 문자열"),
    ({**GOOD_PROMPTS, "aux_items_word": ""}, "aux_items_word는"),
    ({**GOOD_PROMPTS, "aux_items_word": " products"}, "aux_items_word는"),
    ({**GOOD_PROMPTS, "aux_items_word": "products\n"}, "aux_items_word는"),
    ({**GOOD_PROMPTS, "aux_items_word": "pro\nducts"}, "aux_items_word는"),
    ({**GOOD_PROMPTS, "aux_items_word": ["products"]}, "aux_items_word는"),
    (["I", "A", "U"], "JSON 객체"),
    ("{not json", "올바른 JSON"),
])
def test_bad_prompts(tmp_path, data, message):
    write_config(tmp_path / "toy.json", data)
    with pytest.raises(ValueError, match=message):
        mp.load_prompts("toy", tmp_path)


def test_missing_prompts_file(tmp_path):
    with pytest.raises(ValueError, match="프롬프트 파일이 없습니다"):
        mp.load_prompts("toy", tmp_path)


def test_prompts_used_verbatim_and_bom_allowed(tmp_path):
    texts = {"item": " item\n", "aux": "aux ", "user": "user"}
    (tmp_path / "toy.json").write_text(json.dumps(texts), encoding="utf-8-sig")
    assert mp.load_prompts("toy", tmp_path) == texts


# ---------------------------------------------------------------- run paths and checks

def make_run(domain: Path, config: Path, stage="item_raw", prep="v1") -> mp.Run:
    return mp.Run(domain_dir=domain, prep_version=prep, config_path=config, stage=stage,
                  settings=mp.Settings(**GOOD))


def test_out_dir_from_prep_version_and_config_name(tmp_path):
    run = make_run(tmp_path / "data" / "book", Path("configs/profile/qwen3-4b.json"))
    assert run.method == "qwen3-4b"
    assert run.prep_dir == tmp_path / "data" / "book" / "prep" / "v1"
    assert run.out_dir == tmp_path / "data" / "book" / "profile" / "v1_qwen3-4b"


@pytest.mark.parametrize("name", ["Qwen3-4b.json", "qwen3_4b.json", "qwen 3.json", "qwen3-4b.yaml"])
def test_bad_config_name(tmp_path, monkeypatch, name):
    monkeypatch.setitem(mp.STAGE_RUNNERS, "item_raw", lambda run: None)
    run = make_run(make_domain(tmp_path), tmp_path / name)
    with pytest.raises(ValueError, match="설정 파일"):
        mp.check_run(run)


def test_missing_prep(tmp_path, monkeypatch):
    monkeypatch.setitem(mp.STAGE_RUNNERS, "item_raw", lambda run: None)
    run = make_run(make_domain(tmp_path), tmp_path / "qwen3-4b.json", prep="v2")
    with pytest.raises(ValueError, match="prep 폴더"):
        mp.check_run(run)


@pytest.mark.parametrize("stage", ["user_llm", "all"])     # all checks every stage it would run
def test_unimplemented_stage(tmp_path, monkeypatch, stage):
    monkeypatch.delitem(mp.STAGE_RUNNERS, "user_llm")
    run = make_run(make_domain(tmp_path), tmp_path / "qwen3-4b.json", stage=stage)
    with pytest.raises(ValueError, match="아직 구현되지 않은 단계입니다: user_llm"):
        mp.check_run(run)


def test_all_checks_the_domain_file_first(tmp_path, monkeypatch):
    """--stage all holds LLM stages and aux_raw, so a missing domain file stops it before item_raw."""
    monkeypatch.setattr(profiles_prompts, "PROMPTS_DIR", tmp_path / "prompts")
    run = make_run(make_domain(tmp_path), tmp_path / "qwen3-4b.json", stage="all")
    with pytest.raises(ValueError, match="프롬프트 파일이 없습니다"):
        mp.check_run(run)


# ---------------------------------------------------------------- command line

def test_main_config_error_exit_code(tmp_path, capsys):
    domain = make_domain(tmp_path)
    config = write_config(tmp_path / "qwen3-4b.json", {"seed": 1})
    assert mp.main([str(domain), "--prep", "v1", "--config", str(config), "--stage", "item_raw"]) == 2
    assert "빠진 키" in capsys.readouterr().out


def test_main_unimplemented_stage_exit_code(tmp_path, monkeypatch, capsys):
    monkeypatch.delitem(mp.STAGE_RUNNERS, "user_llm")
    domain = make_domain(tmp_path)
    config = write_config(tmp_path / "qwen3-4b.json", GOOD)
    assert mp.main([str(domain), "--prep", "v1", "--config", str(config), "--stage", "user_llm"]) == 2
    assert "아직 구현되지 않은 단계" in capsys.readouterr().out


@pytest.fixture
def recorded_stages(tmp_path, monkeypatch):
    """A toy domain whose six stage runners only record their names; set fail[stage] = exception to make
    one raise. Returns (main arguments for --stage all, called stage names, fail)."""
    called, fail = [], {}
    for stage in mp.ALL_STAGES:
        def runner(run, stage=stage):
            called.append(run.stage)
            if stage in fail:
                raise fail[stage]
        monkeypatch.setitem(mp.STAGE_RUNNERS, stage, runner)
    write_config(tmp_path / "prompts" / "toy.json", GOOD_PROMPTS)
    monkeypatch.setattr(profiles_prompts, "PROMPTS_DIR", tmp_path / "prompts")
    domain = make_domain(tmp_path)
    config = write_config(tmp_path / "qwen3-4b.json", GOOD)
    return [str(domain), "--prep", "v1", "--config", str(config), "--stage", "all"], called, fail


def test_main_all_runs_the_six_stages_in_order(recorded_stages, capsys):
    argv, called, _ = recorded_stages
    assert mp.main(argv) == 0
    assert called == ["item_raw", "item_llm", "aux_raw", "aux_llm", "user_raw", "user_llm"]
    assert "[all] 6단계가 모두 끝났습니다" in capsys.readouterr().out


@pytest.mark.parametrize("error, code, message", [
    (mp.StageIncomplete("2개 실패"), 4, "미완료: 2개 실패"),
    (mp.TrackingError("기록이 다릅니다"), 3, "추적 오류: 기록이 다릅니다"),
    (mp.ServerError("연결할 수 없습니다"), 5, "서버 오류: 연결할 수 없습니다"),
    (mp.PrepError("파일이 없습니다"), 3, "prep 오류: 파일이 없습니다"),
])
def test_main_all_stops_at_the_first_stage_that_fails(recorded_stages, capsys, error, code, message):
    argv, called, fail = recorded_stages
    fail["aux_llm"] = error
    assert mp.main(argv) == code
    assert called == ["item_raw", "item_llm", "aux_raw", "aux_llm"]          # user_raw, user_llm not run
    out = capsys.readouterr().out
    assert message in out and f"[all] aux_llm에서 멈췄습니다 (종료 코드 {code})" in out
    assert "모두 끝났습니다" not in out


def test_main_runs_stage(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setitem(mp.STAGE_RUNNERS, "item_raw", calls.append)
    domain = make_domain(tmp_path)
    config = write_config(tmp_path / "qwen3-4b.json", GOOD)
    assert mp.main([str(domain), "--prep", "v1", "--config", str(config), "--stage", "item_raw"]) == 0
    assert [r.out_dir for r in calls] == [domain / "profile" / "v1_qwen3-4b"]


@pytest.mark.parametrize("stage", ["items", "embed"])     # embed moved to make_embeddings.py
def test_unknown_stage_rejected_by_argparse(stage):
    with pytest.raises(SystemExit):
        mp.main(["data/x", "--prep", "v1", "--config", "c.json", "--stage", stage])


# ---------------------------------------------------------------- prep input

# 3 users x 3-4 items, so user_min 3 keeps everyone and each user has 1 train / 1 valid / 1 test
# (U3 has 4: 2 train). U1 reviewed I3 twice (duplicate rows merge into one pair).
# With seed 2020 the split is: train U1-I3, U2-I2, U3-I3, U3-I4 (idx (0,2) (1,1) (2,2) (2,3)).
TOY_RAW = {
    "interactions.jsonl": [
        {"user_id": "U1", "item_id": "I1", "review": "u1 on i1"},
        {"user_id": "U1", "item_id": "I2", "review": "u1 on i2"},
        {"user_id": "U1", "item_id": "I3", "review": "u1 on i3 first"},
        {"user_id": "U1", "item_id": "I3", "review": "u1 on i3 second"},
        {"user_id": "U2", "item_id": "I1", "review": "u2 on i1"},
        {"user_id": "U2", "item_id": "I2", "review": "u2 on i2"},
        {"user_id": "U2", "item_id": "I4", "review": "u2 on i4"},
        {"user_id": "U3", "item_id": "I1", "review": "u3 on i1"},
        {"user_id": "U3", "item_id": "I2", "review": "u3 on i2"},
        {"user_id": "U3", "item_id": "I3", "review": "u3 on i3"},
        {"user_id": "U3", "item_id": "I4", "review": "u3 on i4"},
    ],
    "items.csv": "item_id,name\nI1,Book One\nI2,Book Two\nI3,Book Three\nI4,Book Four\n",
    "auxs.csv": "aux_id,name,aux_type\nA1,Author One,person\nA2,Genre Two,genre\n",
    "relations.csv": (
        "relation,head_type,tail_type,sentence,reverse_sentence\n"
        "author,item,aux,{head} lists {tails} as its author,{tail} is credited as the author of {head}\n"
        "sequel,item,item,{head} is followed by {tails},{tail} is the sequel to {head}\n"
    ),
    "kg.csv": (
        "head_type,head,relation,tail_type,tail\n"
        "item,I1,author,aux,A1\nitem,I2,author,aux,A1\nitem,I3,author,aux,A2\nitem,I4,author,aux,A2\n"
        "item,I1,sequel,item,I2\n"
    ),
}


@pytest.fixture
def toy_prep(tmp_path) -> Path:
    """prep/v1 made by the real preprocess.py, so both scripts agree on the file formats."""
    domain = tmp_path / "toy"
    write_raw(domain / "raw", TOY_RAW)
    pp.preprocess(pp.Config(domain_dir=domain, version="v1", user_min_interactions=3))
    return domain / "prep" / "v1"


def read_train(prep_dir: Path) -> set:
    pairs = set()
    for line in (prep_dir / "train.txt").read_text(encoding="utf-8").splitlines():
        u, *its = map(int, line.split())
        pairs.update((u, i) for i in its)
    return pairs


def test_load_prep(toy_prep):
    p = mp.load_prep(toy_prep)
    assert p.item_ids == ["I1", "I2", "I3", "I4"]
    assert p.item_names == ["Book One", "Book Two", "Book Three", "Book Four"]
    assert p.aux_ids == ["A1", "A2"]
    assert p.aux_names == ["Author One", "Genre Two"]
    assert p.user_ids == ["U1", "U2", "U3"]
    assert [r.name for r in p.relations] == ["author", "sequel"]
    assert p.relations[1] == mp.Relation("sequel", "item", "item", "{head} is followed by {tails}",
                                         "{tail} is the sequel to {head}")
    # node_idx: items 0-3, aux 4-5
    assert p.n_items == 4 and p.is_item(3) and not p.is_item(4)
    assert p.node_name(0) == "Book One" and p.node_name(5) == "Genre Two"
    assert sorted(p.kg) == [(0, 0, 4), (0, 1, 1), (1, 0, 4), (2, 0, 5), (3, 0, 5)]


def test_load_prep_keeps_train_reviews_only(toy_prep):
    assert read_train(toy_prep) == {(0, 2), (1, 1), (2, 2), (2, 3)}     # the split the test relies on
    p = mp.load_prep(toy_prep)
    assert p.item_reviews == {
        1: [(1, ["u2 on i2"])],
        2: [(0, ["u1 on i3 first", "u1 on i3 second"]), (2, ["u3 on i3"])],   # merged, in input order
        3: [(2, ["u3 on i4"])],
    }                                                                    # I1: no train review at all


@pytest.mark.parametrize("name", ["item_list.csv", "aux_list.csv", "user_list.csv", "relation_list.csv",
                                  "kg.csv", "train.txt", "interactions.jsonl", "meta.json"])
def test_load_prep_missing_file(toy_prep, name):
    (toy_prep / name).unlink()
    with pytest.raises(mp.PrepError, match="prep 파일이 없습니다"):
        mp.load_prep(toy_prep)


def edit(path: Path, fn):
    path.write_text(fn(path.read_text(encoding="utf-8")), encoding="utf-8", newline="")


def test_load_prep_count_mismatch(toy_prep):
    meta = json.loads((toy_prep / "meta.json").read_text(encoding="utf-8"))
    meta["n_items"] = 5
    (toy_prep / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(mp.PrepError, match="item_list.csv: 행 수"):
        mp.load_prep(toy_prep)


def test_load_prep_idx_gap(toy_prep):
    edit(toy_prep / "user_list.csv", lambda s: s.replace("U2,1", "U2,7"))
    with pytest.raises(mp.PrepError, match="user_list.csv: 3행의 user_idx"):
        mp.load_prep(toy_prep)


def test_load_prep_node_idx_rule(toy_prep):
    edit(toy_prep / "aux_list.csv", lambda s: s.replace("A1,0,4", "A1,0,9"))
    with pytest.raises(mp.PrepError, match="node_idx"):
        mp.load_prep(toy_prep)


def test_load_prep_kg_out_of_range(toy_prep):
    edit(toy_prep / "kg.csv", lambda s: s + "0,0,6\n")
    with pytest.raises(mp.PrepError, match="kg.csv: 범위"):
        mp.load_prep(toy_prep)


def test_load_prep_train_out_of_range(toy_prep):
    edit(toy_prep / "train.txt", lambda s: s + "0 4\n")
    with pytest.raises(mp.PrepError, match="train.txt: 범위"):
        mp.load_prep(toy_prep)


def test_load_prep_train_pair_missing_from_interactions(toy_prep):
    u, i = sorted(read_train(toy_prep))[0]
    edit(toy_prep / "interactions.jsonl",
         lambda s: "".join(l for l in s.splitlines(keepends=True)
                           if not l.startswith(f'{{"user_idx": {u}, "item_idx": {i},')))
    with pytest.raises(mp.PrepError, match="train 쌍 1개가 없습니다"):
        mp.load_prep(toy_prep)


def test_main_prep_error_exit_code(toy_prep, tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(mp.STAGE_RUNNERS, "item_raw", lambda run: mp.load_prep(run.prep_dir))
    (toy_prep / "kg.csv").unlink()
    config = write_config(tmp_path / "qwen3-4b.json", GOOD)
    assert mp.main([str(toy_prep.parent.parent), "--prep", "v1", "--config", str(config),
                    "--stage", "item_raw"]) == 3
    assert "prep 오류" in capsys.readouterr().out


# ---------------------------------------------------------------- sentences and sampling

def small_prep(relations, item_names, aux_names=()) -> mp.Prep:
    return mp.Prep(meta={}, item_ids=[f"I{i}" for i in range(len(item_names))], item_names=list(item_names),
                   aux_ids=[f"A{k}" for k in range(len(aux_names))], aux_names=list(aux_names), user_ids=[],
                   relations=relations, kg=[], item_reviews={})


REL_AUTHOR = mp.Relation("author", "item", "aux", "{head} lists {tails} as its author",
                         "{tail} is credited as the author of {head}")
REL_GENRE = mp.Relation("genre", "item", "aux", "{head} is about {tails}", "{tail} is the subject of {head}")
REL_SEQUEL = mp.Relation("sequel", "item", "item", "{head} is followed by {tails}", "{tail} is the sequel to {head}")


def test_quote_keeps_inner_quotes():
    assert mp.quote("Ender's Game") == "'Ender's Game'"


@pytest.mark.parametrize("names, expected", [
    (["'A'"], "'A'"),
    (["'A'", "'B'"], "'A', and 'B'"),
    (["'A'", "'B'", "'C'"], "'A', 'B', and 'C'"),
])
def test_join_names(names, expected):
    assert mp.join_names(names) == expected


@pytest.mark.parametrize("template, expected", [
    ("{head} lists {tails} as its author", "'W' lists 'M' as its author."),
    ("{head} lists {tails} as its author.", "'W' lists 'M' as its author."),       # no '..'
    ("{head} lists {tails} as its author . ", "'W' lists 'M' as its author."),
    ("{head} lists {tails} {x}", "'W' lists 'M' {x}."),                           # other braces untouched
])
def test_fill(template, expected):
    assert mp.fill(template, head="'W'", tails="'M'") == expected


def test_forward_sentences_group_by_relation():
    # items 0-1, aux 2-5. rel_idx: 0 author, 1 genre
    p = small_prep([REL_AUTHOR, REL_GENRE], ["Wicked", "Son"], ["Oz", "Witchcraft", "Maguire", "Oz"])
    edges = [(1, 3), (0, 4), (1, 5), (1, 2)]          # given in a scrambled order
    assert mp.forward_sentences(p, 0, edges) == [
        "'Wicked' lists 'Maguire' as its author.",      # rel 0 before rel 1
        "'Wicked' is about 'Oz', 'Oz', and 'Witchcraft'.",   # name order; equal names by node_idx
    ]


def test_forward_sentences_equal_names_tie_by_node():
    p = small_prep([REL_GENRE], ["W"], ["Same", "Same"])
    # nodes 1 and 2 share a name; the order must not depend on the input order
    assert mp.forward_sentences(p, 0, [(0, 2), (0, 1)]) == mp.forward_sentences(p, 0, [(0, 1), (0, 2)])


def test_forward_sentences_empty():
    assert mp.forward_sentences(small_prep([REL_AUTHOR], ["W"]), 0, []) == []


def test_reverse_sentences_one_per_triple():
    # items 0-2. rel_idx: 0 author (unused), 1 sequel. Item 0 is the sequel to items 2 and 1.
    p = small_prep([REL_AUTHOR, REL_SEQUEL], ["Circus", "Breakheart Pass", "Alpha"])
    assert mp.reverse_sentences(p, 0, [(1, 1), (2, 1)]) == [
        "'Circus' is the sequel to 'Alpha'.",
        "'Circus' is the sequel to 'Breakheart Pass'.",
    ]


def test_entity_rng_is_per_entity_and_kind():
    a = mp.entity_rng(2020, "item", "X").random()
    assert a == mp.entity_rng(2020, "item", "X").random()
    assert a != mp.entity_rng(2020, "user", "X").random()
    assert a != mp.entity_rng(2020, "item", "Y").random()
    assert a != mp.entity_rng(2021, "item", "X").random()


def test_pick_pinned_values():
    """Pins the exact selection: a change here changes every profile made so far."""
    assert mp.pick(list(range(10)), 3, mp.entity_rng(2020, "item", "000100039X")) == [3, 4, 9]
    assert mp.pick(list(range(10)), 3, mp.entity_rng(2020, "user", "000100039X")) == [7, 0, 3]


def test_pick_independent_of_hash_seed():
    code = ("import make_profiles as mp; "
            "print(mp.pick(list(range(100)), 5, mp.entity_rng(2020, 'item', 'abc')))")
    outs = {subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True,
                           env={**os.environ, "PYTHONHASHSEED": h}).stdout for h in ("0", "1", "12345")}
    assert len(outs) == 1


def test_pick_all_when_few():
    rng = mp.entity_rng(2020, "item", "X")
    assert mp.pick(["c", "a", "b"], 3, rng) == ["c", "a", "b"]   # input order kept
    assert mp.pick([], 5, rng) == []


def test_pick_sample_when_many():
    got = mp.pick(list("abcdefgh"), 5, mp.entity_rng(2020, "item", "X"))
    assert len(got) == 5 and len(set(got)) == 5 and set(got) <= set("abcdefgh")
    assert mp.pick(list("abc"), 0, mp.entity_rng(2020, "item", "X")) == []


# ---------------------------------------------------------------- item raw profiles

def test_build_item_raw_profiles(toy_prep):
    p = mp.load_prep(toy_prep)
    assert mp.build_item_raw_profiles(p, seed=2020, review_cap=5) == [
        # no train review: KG sentences only
        "'Book One' lists 'Author One' as its author. 'Book One' is followed by 'Book Two'.",
        # reverse item -> item sentence after the forward ones
        "'Book Two' lists 'Author One' as its author. 'Book Two' is the sequel to 'Book One'. "
        "Some users say: 'u2 on i2'",
        # every review is a unit (U1's two merged reviews too), sorted by user_id then list order
        "'Book Three' lists 'Genre Two' as its author. "
        "Some users say: 'u1 on i3 first', 'u1 on i3 second', 'u3 on i3'",
        "'Book Four' lists 'Genre Two' as its author. Some users say: 'u3 on i4'",
    ]


def test_item_raw_review_cap(toy_prep):
    p = mp.load_prep(toy_prep)
    capped = mp.build_item_raw_profiles(p, seed=2020, review_cap=2)
    got = capped[2].split("Some users say: ")[1]
    assert got.count("', '") == 1                     # two reviews
    assert capped == mp.build_item_raw_profiles(p, seed=2020, review_cap=2)   # same every time
    none = mp.build_item_raw_profiles(p, seed=2020, review_cap=0)
    assert all("Some users say" not in t for t in none)


def test_item_raw_review_order_follows_user_id_and_selection_is_per_item(toy_prep):
    p = mp.load_prep(toy_prep)
    units = mp.review_units(p, 2)
    assert units == ["u1 on i3 first", "u1 on i3 second", "u3 on i3"]
    # the selection uses the item's own generator, seeded by its original ID
    expected = mp.pick(units, 2, mp.entity_rng(2020, "item", "I3"))
    assert mp.build_item_raw_profiles(p, 2020, 2)[2].endswith(", ".join(f"'{r}'" for r in expected))


def test_item_raw_quotes_in_reviews_kept():
    p = small_prep([REL_AUTHOR], ["W"], ["M"])
    p.user_ids = ["U1"]
    p.item_reviews = {0: [(0, ["it's 'great'"])]}
    assert mp.item_raw_profile(p, 0, [(0, 1)], [], 2020, 5) == \
        "'W' lists 'M' as its author. Some users say: 'it's 'great''"


def test_item_raw_only_as_item_tail():
    """An item that is only the tail of item -> item triples gets reverse sentences only."""
    p = small_prep([REL_SEQUEL], ["Circus", "Breakheart Pass"])
    p.kg = [(1, 0, 0)]                               # Breakheart Pass is followed by Circus
    assert mp.build_item_raw_profiles(p, 2020, 5) == [
        "'Circus' is the sequel to 'Breakheart Pass'.",
        "'Breakheart Pass' is followed by 'Circus'.",
    ]


def test_item_raw_empty_profile_is_prep_error():
    p = small_prep([REL_AUTHOR], ["W"])
    with pytest.raises(mp.PrepError, match="I0"):
        mp.build_item_raw_profiles(p, 2020, 5)


def test_assemble_text_and_review_spans():
    reviews = ["Loved it, 'truly'.", "Meh"]
    text, spans = mp.assemble(["'A' is about 'X'.", "'A' lists 'Y' as its author."], reviews)
    assert text == "'A' is about 'X'. 'A' lists 'Y' as its author. Some users say: 'Loved it, 'truly'.', 'Meh'"
    assert [text[s:e] for s, e in spans] == reviews
    assert all(text[s - 1] == "'" and text[e] == "'" for s, e in spans)       # spans exclude the quotes


def test_assemble_without_reviews_or_without_sentences():
    assert mp.assemble(["'A' is about 'X'."], []) == ("'A' is about 'X'.", [])
    text, spans = mp.assemble([], ["Only a review"])
    assert text == "Some users say: 'Only a review'" and text[spans[0][0]:spans[0][1]] == "Only a review"


def test_item_raw_texts_with_spans_are_the_same_texts(toy_prep):
    p = mp.load_prep(toy_prep)
    with_spans = mp.build_item_raw_profiles(p, 2020, 5, with_spans=True)
    assert [t for t, _ in with_spans] == mp.build_item_raw_profiles(p, 2020, 5)
    for i, (text, spans) in enumerate(with_spans):
        assert [text[s:e] for s, e in spans] == mp.item_raw_parts(p, i, *_edges(p, i), 2020, 5)[1]


def _edges(p, item):
    forward = [(rel, tail) for head, rel, tail in p.kg if head == item]
    reverse = [(head, rel) for head, rel, tail in p.kg if tail == item and p.is_item(head)]
    return forward, reverse


# ---------------------------------------------------------------- aux raw profiles

REL_NATIONALITY = mp.Relation("nationality", "aux", "aux", "{head} has the nationality {tails}",
                              "{tail} is the nationality of {head}")
REL_INFLUENCED = mp.Relation("influenced", "aux", "aux", "{head} influenced {tails}", "{tail} was influenced by {head}")


def test_build_aux_raw_profiles(toy_prep):
    p = mp.load_prep(toy_prep)
    assert mp.build_aux_raw_profiles(p, ["P1", "P2", "P3", "P4"], seed=2020, item_cap=5) == [
        "Entity name 'Author One' is associated with the following works:\n"
        "- 'Author One' is credited as the author of 'Book One'. P1\n"
        "- 'Author One' is credited as the author of 'Book Two'. P2",
        "Entity name 'Genre Two' is associated with the following works:\n"
        "- 'Genre Two' is credited as the author of 'Book Three'. P3\n"
        "- 'Genre Two' is credited as the author of 'Book Four'. P4",
    ]


def test_aux_items_word_changes_only_the_head_word(toy_prep):
    p = mp.load_prep(toy_prep)
    works = mp.build_aux_raw_profiles(p, ["P1", "P2", "P3", "P4"], 2020, 5)
    products = mp.build_aux_raw_profiles(p, ["P1", "P2", "P3", "P4"], 2020, 5, items_word="products")
    assert products[0].splitlines()[0] == "Entity name 'Author One' is associated with the following products:"
    assert products == [t.replace("following works:", "following products:") for t in works]


def test_aux_edges(toy_prep):
    p = mp.load_prep(toy_prep)
    links, forward, reverse = mp.aux_edges(p)
    assert links == [{0: [0], 1: [0]}, {2: [0], 3: [0]}]      # the item -> item triple is not an aux link
    assert forward == [[], []] and reverse == [[], []]


def test_aux_raw_items_sorted_by_item_id_and_picked_per_aux():
    p = small_prep([REL_AUTHOR], [f"Book {k}" for k in range(7)], ["Maguire"])
    p.item_ids = ["I9", "I10", "I11", "I12", "I13", "I14", "I15"]   # item_id order: I10 ... I15, then I9
    p.aux_ids = ["res:Maguire"]
    links, profiles = {i: [0] for i in range(7)}, [f"P{i}" for i in range(7)]

    def picked(text):
        return [line.rsplit(" ", 1)[1] for line in text.splitlines()[1:]]

    candidates = sorted(range(7), key=lambda i: p.item_ids[i])
    assert candidates == [1, 2, 3, 4, 5, 6, 0]
    expected = mp.pick(candidates, 5, mp.entity_rng(2020, "aux", "res:Maguire"))
    assert picked(mp.aux_raw_profile(p, 0, links, [], [], profiles, 2020, 5)) == [f"P{i}" for i in expected]
    # within the cap: all of them, in item_id order
    assert picked(mp.aux_raw_profile(p, 0, links, [], [], profiles, 2020, 7)) == [f"P{i}" for i in candidates]


def test_aux_raw_several_relations_to_one_item():
    """Every sentence of the pair in rel_idx order, the item's profile once (book: 44 such pairs)."""
    p = small_prep([REL_AUTHOR, REL_GENRE], ["Wicked"], ["Maguire"])
    assert mp.aux_raw_profile(p, 0, {0: [1, 0]}, [], [], ["P0"], 2020, 5).splitlines()[1] == \
        "- 'Maguire' is credited as the author of 'Wicked'. 'Maguire' is the subject of 'Wicked'. P0"


def test_aux_raw_aux_to_aux_sentences():
    """Design 5.3: one last paragraph, forward sentences (this aux as head, tails joined) then reverse ones."""
    # item 0 Wicked; aux nodes 1 Maguire, 2 Irish, 3 American, 4 Baum
    p = small_prep([REL_AUTHOR, REL_GENRE, REL_NATIONALITY, REL_INFLUENCED], ["Wicked"],
                   ["Maguire", "Irish", "American", "Baum"])
    p.kg = [(0, 0, 1), (0, 1, 2), (0, 1, 3), (0, 1, 4),
            (1, 2, 2), (1, 2, 3), (4, 3, 1)]           # Maguire: nationality Irish, American; Baum influenced him
    maguire, irish, american, baum = mp.build_aux_raw_profiles(p, ["P0"], 2020, 5)
    assert maguire.splitlines() == [
        "Entity name 'Maguire' is associated with the following works:",
        "- 'Maguire' is credited as the author of 'Wicked'. P0",
        "'Maguire' has the nationality 'American', and 'Irish'. 'Maguire' was influenced by 'Baum'.",
    ]
    assert irish.splitlines()[1:] == ["- 'Irish' is the subject of 'Wicked'. P0",
                                      "'Irish' is the nationality of 'Maguire'."]
    assert baum.splitlines()[-1] == "'Baum' influenced 'Maguire'."


def test_aux_raw_item_profile_used_as_it_is():
    """Newlines and quotes inside an item LLM profile are not touched (book has one profile with a newline)."""
    p = small_prep([REL_AUTHOR], ["W"], ["M"])
    assert mp.aux_raw_profile(p, 0, {0: [0]}, [], [], ["First part.\n*Core theme*: 'x'"], 2020, 5) == (
        "Entity name 'M' is associated with the following works:\n"
        "- 'M' is credited as the author of 'W'. First part.\n*Core theme*: 'x'")


def test_aux_raw_without_linked_items_is_prep_error():
    p = small_prep([REL_AUTHOR], ["W"], ["M", "Lonely"])
    p.kg = [(0, 0, 1)]                                 # aux 1 (A1) is never the tail of an item -> aux triple
    with pytest.raises(mp.PrepError, match="aux A1"):
        mp.build_aux_raw_profiles(p, ["P0"], 2020, 5)


# ---------------------------------------------------------------- user raw profiles

def test_user_pairs_are_train_pairs(toy_prep):
    p = mp.load_prep(toy_prep)
    assert mp.user_pairs(p) == [
        {2: ["u1 on i3 first", "u1 on i3 second"]},    # U1-I3: two rows merged into one pair
        {1: ["u2 on i2"]},
        {2: ["u3 on i3"], 3: ["u3 on i4"]},
    ]


def test_build_user_raw_profiles(toy_prep):
    p = mp.load_prep(toy_prep)
    profiles = mp.build_user_raw_profiles(p, ["P1", "P2", "P3", "P4"], 2020, 5, "all")
    assert [text for text, _ in profiles] == [
        "User's interacted items are:\n- P3 User comments 'u1 on i3 first', 'u1 on i3 second'",
        "User's interacted items are:\n- P2 User comments 'u2 on i2'",
        "User's interacted items are:\n- P3 User comments 'u3 on i3'\n- P4 User comments 'u3 on i4'",
    ]
    assert [[text[s:e] for s, e in spans] for text, spans in profiles] == [
        ["u1 on i3 first", "u1 on i3 second"], ["u2 on i2"], ["u3 on i3", "u3 on i4"]]


def test_user_raw_items_sorted_by_item_id_and_picked_per_user():
    p = small_prep([REL_AUTHOR], [f"Book {k}" for k in range(7)])
    p.item_ids = ["I9", "I10", "I11", "I12", "I13", "I14", "I15"]   # item_id order: I10 ... I15, then I9
    p.user_ids = ["U7"]
    pairs, profiles = {i: [f"r{i}"] for i in range(7)}, [f"P{i}" for i in range(7)]

    def picked(text):
        return [line.split()[1] for line in text.splitlines()[1:]]

    candidates = [1, 2, 3, 4, 5, 6, 0]
    expected = mp.pick(candidates, 5, mp.entity_rng(2020, "user", "U7"))
    text, spans = mp.user_raw_profile(p, 0, pairs, profiles, 2020, 5, "all")
    assert picked(text) == [f"P{i}" for i in expected]
    assert [text[s:e] for s, e in spans] == [f"r{i}" for i in expected]           # reviews follow their items
    text, _ = mp.user_raw_profile(p, 0, pairs, profiles, 2020, 7, "all")
    assert picked(text) == [f"P{i}" for i in candidates]                         # within the cap: item_id order


def test_user_raw_pair_without_reviews_has_no_comments():
    p = small_prep([REL_AUTHOR], ["W", "X"])
    p.user_ids = ["U1"]
    text, spans = mp.user_raw_profile(p, 0, {0: [], 1: ["ok"]}, ["P0", "P1"], 2020, 5, "all")
    assert text == "User's interacted items are:\n- P0\n- P1 User comments 'ok'"
    assert spans == [[len(text) - 3, len(text) - 1]]


def test_user_raw_profile_and_reviews_used_as_they_are():
    """Newlines in an item LLM profile and quotes in reviews are kept; the spans still point at the reviews."""
    p = small_prep([REL_AUTHOR], ["W"])
    p.user_ids = ["U1"]
    reviews = ["it's 'great', really", "Meh"]
    text, spans = mp.user_raw_profile(p, 0, {0: reviews}, ["First.\n*Theme*: x"], 2020, 5, "all")
    assert text == "User's interacted items are:\n- First.\n*Theme*: x User comments 'it's 'great', really', 'Meh'"
    assert [text[s:e] for s, e in spans] == reviews
    assert all(text[s - 1] == "'" and text[e] == "'" for s, e in spans)


def test_user_raw_without_train_items_is_prep_error():
    p = small_prep([REL_AUTHOR], ["W"])
    p.user_ids = ["U1", "U2"]
    with pytest.raises(mp.PrepError, match="user U2"):
        mp.user_raw_profile(p, 1, {}, ["P0"], 2020, 5, "all")


def test_user_reviews_modes():
    assert mp.user_reviews(("a", "b"), "all") == ["a", "b"]
    with pytest.raises(ValueError, match="latest"):
        mp.user_reviews(["a"], "latest")


def test_drop_reviews_of_an_item():
    """LLM profile design 6.7: the reviews go with their quotes and the head; a quote-comma-quote inside a
    review is no separator, because the cut follows the spans."""
    text, spans = mp.assemble(["'A' is about 'X'.", "'A' lists 'Y' as its author."], ["Loved it, 'truly'.", "a', 'b"])
    assert mp.drop_reviews(text, spans) == "'A' is about 'X'. 'A' lists 'Y' as its author."
    assert mp.drop_reviews(*mp.assemble([], ["Only a review"])) == ""
    assert mp.drop_reviews("'A' is about 'X'.", []) == "'A' is about 'X'."


def test_drop_reviews_of_a_user():
    p = small_prep([REL_AUTHOR], ["W", "X", "Y"])
    p.user_ids = ["U1"]
    text, spans = mp.user_raw_profile(p, 0, {0: ["r0", "it's 'great', really"], 1: [], 2: ["r2"]},
                                      ["P0.\n*Theme*: x", "P1", "P2"], 2020, 5, "all")
    assert mp.drop_reviews(text, spans) == "User's interacted items are:\n- P0.\n*Theme*: x\n- P1\n- P2"


def test_drop_reviews_needs_spans_at_the_reviews():
    text, spans = mp.assemble(["'A' is about 'X'."], ["Meh"])
    with pytest.raises(ValueError, match="review_spans"):
        mp.drop_reviews(text, [[s - 2, e] for s, e in spans])


# ---------------------------------------------------------------- output and tracking

def run_cli(domain: Path, config: Path, stage="item_raw") -> int:
    return mp.main([str(domain), "--prep", "v1", "--config", str(config), "--stage", stage])


@pytest.fixture
def toy_run(toy_prep, tmp_path, monkeypatch):
    """(domain folder, config path, profile folder) for a CLI run on the toy prep. The toy domain's
    domain file (prompts/toy.json, read by aux_raw) lives in tmp_path / "prompts"."""
    config = write_config(tmp_path / "configs" / "qwen3-4b.json", GOOD)
    write_config(tmp_path / "prompts" / "toy.json", GOOD_PROMPTS)
    monkeypatch.setattr(profiles_prompts, "PROMPTS_DIR", tmp_path / "prompts")
    domain = toy_prep.parent.parent
    return domain, config, domain / "profile" / "v1_qwen3-4b"


def read_meta(out: Path) -> dict:
    return json.loads((out / "meta.json").read_text(encoding="utf-8"))


def test_item_raw_cli_writes_profiles_and_meta(toy_run, capsys):
    domain, config, out = toy_run
    assert run_cli(domain, config) == 0
    lines = (out / "raw" / "item_raw_profiles.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(l) for l in lines]
    expected = mp.build_item_raw_profiles(mp.load_prep(domain / "prep" / "v1"), 2020, 5, with_spans=True)
    assert rows == [{"item_idx": i, "item_id": f"I{i + 1}", "text": t, "review_spans": s}
                    for i, (t, s) in enumerate(expected)]
    expected = [t for t, _ in expected]

    meta = read_meta(out)
    assert meta["domain"] == "toy" and meta["prep_version"] == "v1" and meta["config_file"] == "qwen3-4b.json"
    assert meta["prep_meta_sha256"] == mp.file_hash(domain / "prep" / "v1" / "meta.json")
    rec = meta["stages"]["item_raw"]
    assert rec["status"] == "done" and rec["count"] == 4 and rec["started"] and rec["finished"]
    assert rec["config"] == {"seed": 2020, "item_review_cap": 5}
    assert sorted(rec["inputs"]) == sorted(f"prep/v1/{n}" for n in mp.ITEM_RAW_INPUTS)
    assert rec["output"] == mp.file_hash(out / "raw" / "item_raw_profiles.jsonl")
    assert set(rec["env"]) == {"git_commit", "git_dirty"}
    assert rec["stats"]["items_without_reviews"] == 1
    assert rec["stats"]["reviews_used"] == 5                     # 0 + 1 + 3 + 1
    assert rec["stats"]["reviews_per_item"] == {"median": 1, "p90": 3, "p99": 3, "max": 3}
    assert rec["stats"]["words"]["max"] == max(len(t.split()) for t in expected)

    log = (out / "profile.log").read_text(encoding="utf-8")
    assert "[item_raw] 시작" in log and "[item_raw] 완료: 4개" in log
    assert not list(out.rglob("*.tmp"))
    assert "완료: 4개" in capsys.readouterr().out


def test_item_raw_rerun_skips(toy_run, capsys):
    domain, config, out = toy_run
    assert run_cli(domain, config) == 0
    before = (out / "raw" / "item_raw_profiles.jsonl").read_bytes(), read_meta(out)
    assert run_cli(domain, config) == 0
    assert "이미 완료되어 건너뜁니다" in capsys.readouterr().out
    assert ((out / "raw" / "item_raw_profiles.jsonl").read_bytes(), read_meta(out)) == before


def test_item_raw_deleted_output_is_rebuilt_identically(toy_run):
    domain, config, out = toy_run
    assert run_cli(domain, config) == 0
    first = (out / "raw" / "item_raw_profiles.jsonl").read_bytes()
    (out / "raw" / "item_raw_profiles.jsonl").unlink()
    assert run_cli(domain, config) == 0
    assert (out / "raw" / "item_raw_profiles.jsonl").read_bytes() == first


def test_item_raw_config_change_stops(toy_run, capsys):
    domain, config, out = toy_run
    assert run_cli(domain, config) == 0
    write_config(config, {**GOOD, "item_review_cap": 3})
    assert run_cli(domain, config) == 3
    assert "설정 item_review_cap: 기록 5, 지금 3" in capsys.readouterr().out


def test_item_raw_ignores_keys_of_other_stages(toy_run, capsys):
    """Design 10: only the keys a stage uses are compared, so LLM settings do not touch item_raw."""
    domain, config, out = toy_run
    assert run_cli(domain, config) == 0
    write_config(config, {**GOOD, "model": "Other-8B", "temperature": 0.5, "base_url": "http://other:9/v1",
                          "aux_item_cap": 3, "user_item_cap": 3})
    capsys.readouterr()
    assert run_cli(domain, config) == 0
    assert "이미 완료되어 건너뜁니다" in capsys.readouterr().out
    assert read_meta(out)["stages"]["item_raw"]["config"] == {"seed": 2020, "item_review_cap": 5}


def test_item_raw_prep_change_stops(toy_run, capsys):
    domain, config, out = toy_run
    assert run_cli(domain, config) == 0
    edit(domain / "prep" / "v1" / "meta.json", lambda s: s + "\n")
    assert run_cli(domain, config) == 3
    assert "prep이 바뀌었습니다" in capsys.readouterr().out


def test_item_raw_input_change_stops(toy_run, capsys):
    domain, config, out = toy_run
    assert run_cli(domain, config) == 0
    edit(domain / "prep" / "v1" / "kg.csv", lambda s: s + "\n")
    assert run_cli(domain, config) == 3
    assert "입력 파일 prep/v1/kg.csv의 해시가 다릅니다" in capsys.readouterr().out


def test_item_raw_edited_output_stops(toy_run, capsys):
    domain, config, out = toy_run
    assert run_cli(domain, config) == 0
    edit(out / "raw" / "item_raw_profiles.jsonl", lambda s: s.replace("Book One", "Book 1"))
    assert run_cli(domain, config) == 3
    assert "기록 이후 바뀌었습니다" in capsys.readouterr().out


def test_item_raw_output_without_done_record_stops(toy_run, capsys):
    """Interrupted between the rename of the output and the final meta.json write."""
    domain, config, out = toy_run
    assert run_cli(domain, config) == 0
    meta = read_meta(out)
    meta["stages"]["item_raw"]["status"] = "incomplete"
    (out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    assert run_cli(domain, config) == 3
    assert "완료 기록이 없습니다" in capsys.readouterr().out


def test_other_config_name_gets_its_own_folder(toy_run):
    domain, config, out = toy_run
    other = write_config(config.parent / "qwen3-4b-cap3.json", {**GOOD, "item_review_cap": 3})
    assert run_cli(domain, config) == 0 and run_cli(domain, other) == 0
    assert read_meta(domain / "profile" / "v1_qwen3-4b-cap3")["stages"]["item_raw"]["config"]["item_review_cap"] == 3
    assert read_meta(out)["stages"]["item_raw"]["config"]["item_review_cap"] == 5


# ---------------------------------------------------------------- aux_raw stage

ITEM_LLM_TEXTS = ["Book one is a story.", "Book two follows it.", "Book three.", "Book four."]


def fake_item_llm(out: Path, texts=ITEM_LLM_TEXTS):
    """A finished item_llm without a server: its final file and its done record."""
    path = out / "llm" / "item_llm_profiles.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"item_idx": i, "item_id": f"I{i + 1}", "text": t}) + "\n"
                            for i, t in enumerate(texts)), encoding="utf-8")
    meta = read_meta(out)
    meta["stages"]["item_llm"] = {"status": "done", "output": mp.file_hash(path)}
    (out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


@pytest.fixture
def item_llm_done(toy_run):
    """toy_run with item_raw done and a finished item_llm."""
    domain, config, out = toy_run
    assert run_cli(domain, config) == 0
    fake_item_llm(out)
    return toy_run


def aux_rows(out: Path) -> list:
    return [json.loads(l) for l in (out / "raw" / "aux_raw_profiles.jsonl").read_text(encoding="utf-8").splitlines()]


def test_aux_raw_cli_writes_profiles_and_meta(item_llm_done, capsys):
    domain, config, out = item_llm_done
    assert run_cli(domain, config, "aux_raw") == 0
    expected = mp.build_aux_raw_profiles(mp.load_prep(domain / "prep" / "v1"), ITEM_LLM_TEXTS, 2020, 5)
    assert aux_rows(out) == [{"aux_idx": a, "aux_id": f"A{a + 1}", "text": t} for a, t in enumerate(expected)]

    rec = read_meta(out)["stages"]["aux_raw"]
    assert rec["status"] == "done" and rec["count"] == 2 and rec["started"] and rec["finished"]
    assert rec["config"] == {"seed": 2020, "aux_item_cap": 5}
    assert "domain_file" not in rec   # no aux_items_word: the default is not recorded
    assert sorted(rec["inputs"]) == sorted([f"prep/v1/{n}" for n in mp.AUX_RAW_INPUTS] + ["llm/item_llm_profiles.jsonl"])
    assert rec["inputs"]["llm/item_llm_profiles.jsonl"] == mp.file_hash(out / "llm" / "item_llm_profiles.jsonl")
    assert rec["output"] == mp.file_hash(out / "raw" / "aux_raw_profiles.jsonl")
    assert set(rec["env"]) == {"git_commit", "git_dirty"}
    assert rec["stats"] == {"items_per_aux": {"median": 2, "p90": 2, "p99": 2, "max": 2}, "aux_sampled": 0,
                            "items_used": 4, "aux_aux_sentences": 0,
                            "words": mp.percentiles([len(t.split()) for t in expected])}

    log = (out / "profile.log").read_text(encoding="utf-8")
    assert "[aux_raw] 시작" in log and "[aux_raw] 완료: 2개" in log
    assert not list(out.rglob("*.tmp"))
    assert "완료: 2개" in capsys.readouterr().out


def test_aux_raw_cap_samples_items(item_llm_done):
    domain, config, out = item_llm_done
    write_config(config, {**GOOD, "aux_item_cap": 1})
    assert run_cli(domain, config, "aux_raw") == 0
    stats = read_meta(out)["stages"]["aux_raw"]["stats"]
    assert stats["aux_sampled"] == 2 and stats["items_used"] == 2
    assert all(row["text"].count("\n- ") == 1 for row in aux_rows(out))


def test_aux_raw_needs_finished_item_llm(toy_run, capsys):
    domain, config, out = toy_run
    assert run_cli(domain, config) == 0
    assert run_cli(domain, config, "aux_raw") == 3
    assert "item_llm 단계가 끝나지 않았습니다" in capsys.readouterr().out
    assert not (out / "raw" / "aux_raw_profiles.jsonl").exists()


def test_aux_raw_changed_item_llm_output_stops(item_llm_done, capsys):
    domain, config, out = item_llm_done
    edit(out / "llm" / "item_llm_profiles.jsonl", lambda s: s.replace("Book one", "Book 1"))
    assert run_cli(domain, config, "aux_raw") == 3
    assert "item_llm 기록 이후 바뀌었습니다" in capsys.readouterr().out


def test_aux_raw_item_llm_not_matching_prep_stops(toy_run, capsys):
    domain, config, out = toy_run
    assert run_cli(domain, config) == 0
    fake_item_llm(out, ITEM_LLM_TEXTS[:3])
    assert run_cli(domain, config, "aux_raw") == 3
    assert "아이템 4개와 맞지 않습니다" in capsys.readouterr().out


def test_aux_raw_rerun_skips_and_checks_its_keys(item_llm_done, capsys):
    domain, config, out = item_llm_done
    assert run_cli(domain, config, "aux_raw") == 0
    before = (out / "raw" / "aux_raw_profiles.jsonl").read_bytes(), read_meta(out)
    write_config(config, {**GOOD, "item_review_cap": 3, "model": "Other-8B", "user_item_cap": 3})   # other stages
    capsys.readouterr()
    assert run_cli(domain, config, "aux_raw") == 0
    assert "이미 완료되어 건너뜁니다" in capsys.readouterr().out
    assert ((out / "raw" / "aux_raw_profiles.jsonl").read_bytes(), read_meta(out)) == before
    write_config(config, {**GOOD, "aux_item_cap": 3})
    assert run_cli(domain, config, "aux_raw") == 3
    assert "설정 aux_item_cap: 기록 5, 지금 3" in capsys.readouterr().out


def test_aux_raw_input_change_stops(item_llm_done, capsys):
    domain, config, out = item_llm_done
    assert run_cli(domain, config, "aux_raw") == 0
    edit(domain / "prep" / "v1" / "kg.csv", lambda s: s + "\n")
    assert run_cli(domain, config, "aux_raw") == 3
    assert "입력 파일 prep/v1/kg.csv의 해시가 다릅니다" in capsys.readouterr().out


def test_aux_raw_deleted_output_is_rebuilt_identically(item_llm_done):
    domain, config, out = item_llm_done
    assert run_cli(domain, config, "aux_raw") == 0
    first = (out / "raw" / "aux_raw_profiles.jsonl").read_bytes()
    (out / "raw" / "aux_raw_profiles.jsonl").unlink()
    assert run_cli(domain, config, "aux_raw") == 0
    assert (out / "raw" / "aux_raw_profiles.jsonl").read_bytes() == first


def write_domain_file(tmp_path: Path, **extra):
    """The toy domain file of toy_run, with extra keys."""
    write_config(tmp_path / "prompts" / "toy.json", {**GOOD_PROMPTS, **extra})


def test_aux_raw_uses_and_records_aux_items_word(item_llm_done, tmp_path):
    domain, config, out = item_llm_done
    write_domain_file(tmp_path, aux_items_word="products")
    assert run_cli(domain, config, "aux_raw") == 0
    expected = mp.build_aux_raw_profiles(mp.load_prep(domain / "prep" / "v1"), ITEM_LLM_TEXTS, 2020, 5, "products")
    assert [row["text"] for row in aux_rows(out)] == expected
    assert expected[0].startswith("Entity name 'Author One' is associated with the following products:\n")
    assert read_meta(out)["stages"]["aux_raw"]["domain_file"] == {"aux_items_word": "products"}


def test_aux_raw_default_word_written_out_is_the_same_as_none(item_llm_done, tmp_path):
    """Generalization design 4.1: "works" written out gives the same text and record as no key, so a
    stage finished before the key existed (book) stays valid either way."""
    domain, config, out = item_llm_done
    assert run_cli(domain, config, "aux_raw") == 0
    before = (out / "raw" / "aux_raw_profiles.jsonl").read_bytes(), read_meta(out)
    write_domain_file(tmp_path, aux_items_word="works")
    assert run_cli(domain, config, "aux_raw") == 0   # skipped: still matches the record
    assert ((out / "raw" / "aux_raw_profiles.jsonl").read_bytes(), read_meta(out)) == before
    (out / "raw" / "aux_raw_profiles.jsonl").unlink()
    assert run_cli(domain, config, "aux_raw") == 0   # rebuilt with "works" written out
    assert (out / "raw" / "aux_raw_profiles.jsonl").read_bytes() == before[0]
    assert "domain_file" not in read_meta(out)["stages"]["aux_raw"]


@pytest.mark.parametrize("recorded, now, message", [
    ("products", "goods", "도메인 파일 aux_items_word: 기록 'products', 지금 'goods'"),
    ("products", None, "도메인 파일 aux_items_word: 기록 'products', 지금 'works' (기본값)"),
    (None, "products", "도메인 파일 aux_items_word: 기록 'works' (기본값), 지금 'products'"),
])
def test_aux_raw_changed_word_stops(item_llm_done, tmp_path, capsys, recorded, now, message):
    domain, config, out = item_llm_done
    write_domain_file(tmp_path, **({"aux_items_word": recorded} if recorded else {}))
    assert run_cli(domain, config, "aux_raw") == 0
    write_domain_file(tmp_path, **({"aux_items_word": now} if now else {}))
    capsys.readouterr()
    assert run_cli(domain, config, "aux_raw") == 3
    assert message in capsys.readouterr().out


def test_only_aux_raw_needs_the_domain_file(item_llm_done, tmp_path, capsys):
    """item_raw and user_raw do not read the domain file. aux_raw stops like the LLM stages (exit 2)."""
    domain, config, out = item_llm_done
    (tmp_path / "prompts" / "toy.json").unlink()
    assert run_cli(domain, config) == 0               # item_raw (already done: checked and skipped)
    assert run_cli(domain, config, "user_raw") == 0
    capsys.readouterr()
    assert run_cli(domain, config, "aux_raw") == 2
    assert "프롬프트 파일이 없습니다" in capsys.readouterr().out
    assert not (out / "raw" / "aux_raw_profiles.jsonl").exists()


def test_bad_aux_items_word_stops_aux_raw(item_llm_done, tmp_path, capsys):
    domain, config, out = item_llm_done
    write_domain_file(tmp_path, aux_items_word=" products")
    assert run_cli(domain, config, "aux_raw") == 2
    assert "aux_items_word는" in capsys.readouterr().out
    assert not (out / "raw" / "aux_raw_profiles.jsonl").exists()


# ---------------------------------------------------------------- user_raw stage

def user_rows(out: Path) -> list:
    return [json.loads(l) for l in (out / "raw" / "user_raw_profiles.jsonl").read_text(encoding="utf-8").splitlines()]


def test_user_raw_cli_writes_profiles_and_meta(item_llm_done, capsys):
    domain, config, out = item_llm_done
    assert run_cli(domain, config, "user_raw") == 0
    expected = mp.build_user_raw_profiles(mp.load_prep(domain / "prep" / "v1"), ITEM_LLM_TEXTS, 2020, 5, "all")
    assert user_rows(out) == [{"user_idx": u, "user_id": f"U{u + 1}", "text": t, "review_spans": s}
                              for u, (t, s) in enumerate(expected)]

    rec = read_meta(out)["stages"]["user_raw"]
    assert rec["status"] == "done" and rec["count"] == 3 and rec["started"] and rec["finished"]
    assert rec["config"] == {"seed": 2020, "user_item_cap": 5, "user_review_mode": "all"}
    assert sorted(rec["inputs"]) == sorted([f"prep/v1/{n}" for n in mp.USER_RAW_INPUTS] + ["llm/item_llm_profiles.jsonl"])
    assert rec["output"] == mp.file_hash(out / "raw" / "user_raw_profiles.jsonl")
    assert set(rec["env"]) == {"git_commit", "git_dirty"}
    assert rec["stats"] == {"items_per_user": {"median": 1, "p90": 2, "p99": 2, "max": 2}, "users_sampled": 0,
                            "items_used": 4, "reviews_used": 5,          # U1-I3 has two merged reviews
                            "words": mp.percentiles([len(t.split()) for t, _ in expected])}

    log = (out / "profile.log").read_text(encoding="utf-8")
    assert "[user_raw] 시작" in log and "[user_raw] 완료: 3개" in log
    assert not list(out.rglob("*.tmp"))
    assert "완료: 3개" in capsys.readouterr().out


def test_user_raw_cap_samples_items(item_llm_done):
    domain, config, out = item_llm_done
    write_config(config, {**GOOD, "user_item_cap": 1})
    assert run_cli(domain, config, "user_raw") == 0
    stats = read_meta(out)["stages"]["user_raw"]["stats"]
    assert stats["users_sampled"] == 1 and stats["items_used"] == 3 and stats["reviews_used"] == 4
    assert all(row["text"].count("\n- ") == 1 for row in user_rows(out))


def test_user_raw_needs_finished_item_llm(toy_run, capsys):
    domain, config, out = toy_run
    assert run_cli(domain, config) == 0
    assert run_cli(domain, config, "user_raw") == 3
    assert "item_llm 단계가 끝나지 않았습니다" in capsys.readouterr().out


def test_user_raw_changed_item_llm_output_stops(item_llm_done, capsys):
    domain, config, out = item_llm_done
    edit(out / "llm" / "item_llm_profiles.jsonl", lambda s: s.replace("Book one", "Book 1"))
    assert run_cli(domain, config, "user_raw") == 3
    assert "item_llm 기록 이후 바뀌었습니다" in capsys.readouterr().out


def test_user_raw_rerun_skips_and_checks_its_keys(item_llm_done, capsys):
    domain, config, out = item_llm_done
    assert run_cli(domain, config, "user_raw") == 0
    before = (out / "raw" / "user_raw_profiles.jsonl").read_bytes(), read_meta(out)
    write_config(config, {**GOOD, "item_review_cap": 3, "aux_item_cap": 2, "model": "Other-8B"})   # other stages
    capsys.readouterr()
    assert run_cli(domain, config, "user_raw") == 0
    assert "이미 완료되어 건너뜁니다" in capsys.readouterr().out
    assert ((out / "raw" / "user_raw_profiles.jsonl").read_bytes(), read_meta(out)) == before
    write_config(config, {**GOOD, "user_item_cap": 3})
    assert run_cli(domain, config, "user_raw") == 3
    assert "설정 user_item_cap: 기록 5, 지금 3" in capsys.readouterr().out


def test_user_raw_input_change_stops(item_llm_done, capsys):
    domain, config, out = item_llm_done
    assert run_cli(domain, config, "user_raw") == 0
    edit(domain / "prep" / "v1" / "interactions.jsonl", lambda s: s + "\n")
    assert run_cli(domain, config, "user_raw") == 3
    assert "입력 파일 prep/v1/interactions.jsonl의 해시가 다릅니다" in capsys.readouterr().out


def test_user_raw_deleted_output_is_rebuilt_identically(item_llm_done):
    domain, config, out = item_llm_done
    assert run_cli(domain, config, "user_raw") == 0
    first = (out / "raw" / "user_raw_profiles.jsonl").read_bytes()
    (out / "raw" / "user_raw_profiles.jsonl").unlink()
    assert run_cli(domain, config, "user_raw") == 0
    assert (out / "raw" / "user_raw_profiles.jsonl").read_bytes() == first


def test_aux_raw_and_user_raw_keep_each_others_records(item_llm_done):
    """Run one after the other in the same folder, each stage adds its own record and keeps the others."""
    domain, config, out = item_llm_done
    assert run_cli(domain, config, "user_raw") == 0 and run_cli(domain, config, "aux_raw") == 0
    assert {s: r["status"] for s, r in read_meta(out)["stages"].items()} == {
        "item_raw": "done", "item_llm": "done", "user_raw": "done", "aux_raw": "done"}


def test_git_info_without_git(monkeypatch):
    def fail(*a, **k):
        raise OSError("no git")
    monkeypatch.setattr(mp.subprocess, "run", fail)
    assert mp.git_info() == {"git_commit": None, "git_dirty": None}


def test_git_info_in_repo():
    info = mp.git_info()
    assert len(info["git_commit"]) == 40 and isinstance(info["git_dirty"], bool)


def test_percentiles():
    assert mp.percentiles([5]) == {"median": 5, "p90": 5, "p99": 5, "max": 5}
    assert mp.percentiles(list(range(1, 101))) == {"median": 50, "p90": 90, "p99": 99, "max": 100}


# ---------------------------------------------------------------- --domain-file (vehicle_market rolling design 3.4)

def test_domain_file_reads_another_prompts_file(tmp_path, monkeypatch):
    monkeypatch.setattr(profiles_prompts, "PROMPTS_DIR", tmp_path / "prompts")
    write_config(tmp_path / "prompts" / "shared.json", GOOD_PROMPTS)          # no toy.json
    run = make_run(make_domain(tmp_path), tmp_path / "qwen3-4b.json", stage="all")
    with pytest.raises(ValueError, match="프롬프트 파일이 없습니다"):
        mp.check_run(run)
    run = replace(run, domain_file="shared")
    assert run.prompts_name == "shared"
    mp.check_run(run)


@pytest.mark.parametrize("name", ["_sample", "Shared", "shared.json", "a-b", ""])
def test_bad_domain_file_name(tmp_path, monkeypatch, name):
    monkeypatch.setitem(mp.STAGE_RUNNERS, "item_raw", lambda run: None)
    run = replace(make_run(make_domain(tmp_path), tmp_path / "qwen3-4b.json"), domain_file=name)
    with pytest.raises(ValueError, match="도메인 파일 이름"):
        mp.check_run(run)


def test_domain_file_is_recorded_and_must_stay_the_same(tmp_path):
    domain = make_domain(tmp_path)
    run = replace(make_run(domain, tmp_path / "qwen3-4b.json"), domain_file="shared")
    meta = mp.open_meta(run)
    assert meta["prompts_file"] == "shared.json"
    assert "prompts_file" not in mp.open_meta(replace(run, domain_file=None))   # recorded only with the option
    run.out_dir.mkdir(parents=True)
    (run.out_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    assert mp.open_meta(run) == meta
    for other in ("other", None):
        with pytest.raises(mp.TrackingError, match="도메인 파일이 기록과 다릅니다"):
            mp.open_meta(replace(run, domain_file=other))


def test_main_takes_the_domain_file_option(recorded_stages, tmp_path):
    argv, called, _ = recorded_stages
    (tmp_path / "prompts" / "toy.json").rename(tmp_path / "prompts" / "shared.json")
    assert mp.main(argv) == 2                                                  # toy.json is gone
    assert mp.main(argv + ["--domain-file", "shared"]) == 0
    assert called == list(mp.ALL_STAGES)


# ---------------------------------------------------------------- vehicle_market rolling options (design 3.5, 4.1, 4.2)

T0 = 1_700_000_000
TIMED = [("U1", "I1", "u1 i1 old", 10), ("U1", "I3", "u1 i3 a", 300), ("U1", "I3", "u1 i3 b", 390),
         ("U1", "I1", "u1 i1 new", 395), ("U1", "I2", "u1 i2", 400),
         ("U2", "I1", "u2 i1", 100), ("U2", "I2", "u2 i2", 100), ("U2", "I4", "u2 i4", 50),
         ("U3", "I2", "u3 i2", 20), ("U3", "I3", "u3 i3", 30), ("U3", "I4", "u3 i4", 40)]   # (user, item, review, day)
P = ["P1", "P2", "P3", "P4"]                                                       # item LLM profiles


def day(n: int) -> int:
    return T0 + n * mp.DAY


@pytest.fixture
def timed_prep(tmp_path) -> Path:
    """TOY_RAW's items and graph with timed reviews; no split, so every pair is a train pair."""
    domain = tmp_path / "timed"
    write_raw(domain / "raw", {**TOY_RAW, "interactions.jsonl": [
        {"user_id": u, "item_id": i, "review": r, "timestamp": day(d)} for u, i, r, d in TIMED]})
    pp.preprocess(pp.Config(domain_dir=domain, version="v1", split=None, user_min_interactions=1))
    return domain / "prep" / "v1"


def test_repo_vm_configs_load():
    base = mp.load_settings(ROOT / "configs" / "profile" / "claude-haiku-5-5.json")
    assert (base.selection, base.user_window_days, base.item_kg_sentences, base.user_context) == ("random", 0, True, False)
    recent = mp.load_settings(ROOT / "configs" / "profile" / "vm-recent.json")
    assert recent == replace(base, user_item_cap=500, selection="recent", user_window_days=365, user_context=True)
    assert mp.load_settings(ROOT / "configs" / "profile" / "vm-norev.json") == \
        replace(recent, item_review_cap=0, user_review_mode="none")
    assert mp.load_settings(ROOT / "configs" / "profile" / "vm-nokg.json") == replace(recent, item_kg_sentences=False)


def test_repo_recent_config_loads():
    """Step 7 wine: the Claude Haiku config with only the newest-first selection changed."""
    base = mp.load_settings(ROOT / "configs" / "profile" / "claude-haiku-5-5.json")
    assert mp.load_settings(ROOT / "configs" / "profile" / "claude-haiku-5-5-recent.json") == \
        replace(base, selection="recent")


def test_load_prep_keeps_review_times(timed_prep, toy_prep):
    p = mp.load_prep(timed_prep)
    assert p.pair_times[(0, 0)] == [day(10), day(395)]          # U1-I1: two rows merged, in input order
    assert p.pair_times[(2, 3)] == [day(40)]
    assert set(map(tuple, mp.load_prep(toy_prep).pair_times.values())) == {(None,), (None, None)}   # no timestamps


def test_newest_first_breaks_ties_with_the_entity_generator():
    times = [5, 9, 5, 7, 5]
    order = mp.newest_first(times, mp.entity_rng(2020, "item", "X"))
    assert order[:2] == [1, 3] and sorted(order[2:]) == [0, 2, 4]
    assert order == mp.newest_first(times, mp.entity_rng(2020, "item", "X"))          # the same every time
    ties = {tuple(mp.newest_first([1] * 6, mp.entity_rng(2020, "item", f"I{k}"))) for k in range(20)}
    assert len(ties) > 1                                                               # not always the input order


def test_item_raw_recent_takes_the_newest_reviews(timed_prep):
    p = mp.load_prep(timed_prep)
    recent = mp.build_item_raw_profiles(p, 2020, 2, selection="recent")
    assert [t.split("Some users say: ")[1] for t in recent] == [
        "'u1 i1 new', 'u2 i1'", "'u1 i2', 'u2 i2'", "'u1 i3 b', 'u1 i3 a'", "'u2 i4', 'u3 i4'"]
    random_ = mp.build_item_raw_profiles(p, 2020, 2)
    assert [t.split(" Some users say")[0] for t in recent] == [t.split(" Some users say")[0] for t in random_]
    assert mp.build_item_raw_profiles(p, 2020, 0, selection="recent") == mp.build_item_raw_profiles(p, 2020, 0)


def test_item_raw_without_kg_sentences(timed_prep, toy_prep):
    p = mp.load_prep(timed_prep)
    texts = mp.build_item_raw_profiles(p, 2020, 2, selection="recent", kg_sentences=False)
    assert texts[0] == "Some users say: 'u1 i1 new', 'u2 i1'" and all(t.startswith("Some users say: ") for t in texts)
    with pytest.raises(mp.PrepError, match="item_kg_sentences false"):     # toy I1 has no train review
        mp.build_item_raw_profiles(mp.load_prep(toy_prep), 2020, 5, kg_sentences=False)


def test_recent_and_window_need_timestamps(toy_prep):
    p = mp.load_prep(toy_prep)
    with pytest.raises(mp.PrepError, match="timestamp"):
        mp.build_item_raw_profiles(p, 2020, 5, selection="recent")
    pairs = mp.user_pairs(p)
    for options in ({"selection": "recent"}, {"window_days": 30}):
        with pytest.raises(mp.PrepError, match="timestamp"):
            mp.user_raw_profile(p, 0, pairs[0], P, 2020, 5, "all", **options)
    assert mp.user_raw_profile(p, 0, pairs[0], P, 2020, 5, "all")[0].startswith("User's interacted items are:")


def test_user_raw_recent_newest_items_first_reviews_as_a_timeline(timed_prep):
    p = mp.load_prep(timed_prep)
    pairs = mp.user_pairs(p)
    text, spans = mp.user_raw_profile(p, 0, pairs[0], P, 2020, 5, "all", selection="recent")
    assert text == ("User's interacted items are:\n- P2 User comments 'u1 i2'"
                    "\n- P1 User comments 'u1 i1 old', 'u1 i1 new'\n- P3 User comments 'u1 i3 a', 'u1 i3 b'")
    assert [text[s:e] for s, e in spans] == ["u1 i2", "u1 i1 old", "u1 i1 new", "u1 i3 a", "u1 i3 b"]
    text, _ = mp.user_raw_profile(p, 0, pairs[0], P, 2020, 2, "all", selection="recent")
    assert [line.split()[1] for line in text.splitlines()[1:]] == ["P2", "P1"]       # the cap keeps the newest


def test_user_window_ends_at_the_users_own_last_review(timed_prep):
    p = mp.load_prep(timed_prep)
    pairs = mp.user_pairs(p)

    def shown(user, window, selection="recent"):
        return mp.user_raw_profile(p, user, pairs[user], P, 2020, 5, "all", selection=selection, window_days=window)[0]

    # U1's last review is on day 400: 30 days keep the reviews after day 370 and the items that have one
    assert shown(0, 30) == ("User's interacted items are:\n- P2 User comments 'u1 i2'"
                            "\n- P1 User comments 'u1 i1 new'\n- P3 User comments 'u1 i3 b'")
    assert shown(0, 10).splitlines()[1:] == ["- P2 User comments 'u1 i2'", "- P1 User comments 'u1 i1 new'"]  # day 390 out
    # U3's last review is on day 40: its own window keeps it all, though U1 is active much later
    assert shown(2, 30) == ("User's interacted items are:\n- P4 User comments 'u3 i4'"
                            "\n- P3 User comments 'u3 i3'\n- P2 User comments 'u3 i2'")
    # random selection with a window: the items within it, item_id order under the cap
    assert shown(0, 30, "random") == ("User's interacted items are:\n- P1 User comments 'u1 i1 new'"
                                      "\n- P2 User comments 'u1 i2'\n- P3 User comments 'u1 i3 b'")
    assert mp.user_selection(p, 0, pairs[0], 2020, 5, "recent", 10)[1] == 2               # candidates in the window


def test_user_review_mode_none(timed_prep):
    p = mp.load_prep(timed_prep)
    text, spans = mp.user_raw_profile(p, 0, mp.user_pairs(p)[0], P, 2020, 5, "none", selection="recent")
    assert (text, spans) == ("User's interacted items are:\n- P2\n- P1\n- P3", [])


def test_user_context_goes_in_front(timed_prep):
    p = mp.load_prep(timed_prep)
    pairs = mp.user_pairs(p)
    ctx = "Market profile: X.\nMarket signals by quarter:\n- 2024Q1: up"
    text, spans = mp.user_raw_profile(p, 1, pairs[1], P, 2020, 5, "all", context=ctx)
    assert text == ctx + "\n" + mp.user_raw_profile(p, 1, pairs[1], P, 2020, 5, "all")[0]
    assert [text[s:e] for s, e in spans] == ["u2 i1", "u2 i2", "u2 i4"]             # the spans still hit the reviews
    assert mp.drop_reviews(text, spans) == ctx + "\nUser's interacted items are:\n- P1\n- P2\n- P4"


def write_context(domain: Path, text: str) -> Path:
    path = domain / "user_context.csv"
    path.write_text(text, encoding="utf-8", newline="")
    return path


def test_load_user_context(timed_prep):
    path = write_context(timed_prep.parent.parent, 'user_id,text\nU3,"line 1\nline 2"\nU9,unused\nU1,c1\nU2,\n')
    assert mp.load_user_context(path, mp.load_prep(timed_prep)) == ["c1", "", "line 1\nline 2"]


@pytest.mark.parametrize("content, message", [
    ("user_id,text\nU1,a\nU2,b\n", "없는 사용자 1명: U3"),
    ("user_id,text\nU1,a\nU2,b\nU3,c\nU1,d\n", "두 번"),
    ("user,text\nU1,a\n", "헤더"),
])
def test_bad_user_context(timed_prep, content, message):
    path = write_context(timed_prep.parent.parent, content)
    with pytest.raises(mp.PrepError, match=message):
        mp.load_user_context(path, mp.load_prep(timed_prep))
    with pytest.raises(mp.PrepError, match="사용자 문맥 파일이 없습니다"):
        mp.load_user_context(path.with_name("nope.csv"), mp.load_prep(timed_prep))


def test_option_keys_are_recorded_only_away_from_their_defaults():
    s = mp.Settings(**GOOD)
    assert mp.stage_config("item_raw", s) == {"seed": 2020, "item_review_cap": 5}
    assert mp.stage_config("user_raw", s) == {"seed": 2020, "user_item_cap": 5, "user_review_mode": "all"}
    r = replace(s, selection="recent", user_window_days=365, item_kg_sentences=False, user_context=True)
    assert mp.stage_config("item_raw", r) == {"seed": 2020, "item_review_cap": 5, "selection": "recent",
                                              "item_kg_sentences": False}
    assert mp.stage_config("user_raw", r) == {"seed": 2020, "user_item_cap": 5, "user_review_mode": "all",
                                              "selection": "recent", "user_window_days": 365, "user_context": True}


def test_stage_differences_read_a_missing_option_as_its_default():
    old = {"config": {"seed": 2020, "item_review_cap": 5}}                  # recorded before the keys existed
    assert mp.stage_differences(old, {"seed": 2020, "item_review_cap": 5}) == []
    assert mp.stage_differences(old, {"seed": 2020, "item_review_cap": 5, "selection": "recent"}) == \
        ["설정 selection: 기록 'random', 지금 'recent'"]
    new = {"config": {"seed": 2020, "item_review_cap": 5, "item_kg_sentences": False}}
    assert mp.stage_differences(new, {"seed": 2020, "item_review_cap": 5}) == \
        ["설정 item_kg_sentences: 기록 False, 지금 True"]


def test_recent_stages_record_the_options_and_the_context_file(timed_prep, tmp_path, capsys):
    domain = timed_prep.parent.parent
    config = write_config(tmp_path / "configs" / "vm-recent.json",
                          {**GOOD, "item_review_cap": 2, "selection": "recent", "user_window_days": 30,
                           "user_context": True})
    out = domain / "profile" / "v1_vm-recent"
    assert run_cli(domain, config) == 0
    expected = mp.build_item_raw_profiles(mp.load_prep(timed_prep), 2020, 2, selection="recent")
    lines = (out / "raw" / "item_raw_profiles.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["text"] for line in lines] == expected
    assert read_meta(out)["stages"]["item_raw"]["config"] == {"seed": 2020, "item_review_cap": 2, "selection": "recent"}

    fake_item_llm(out)
    capsys.readouterr()
    assert run_cli(domain, config, "user_raw") == 3                          # no user_context.csv yet
    assert "user_context.csv이 없습니다" in capsys.readouterr().out
    write_context(domain, "user_id,text\nU1,ctx one\nU2,\nU3,ctx three\n")
    assert run_cli(domain, config, "user_raw") == 0
    rec = read_meta(out)["stages"]["user_raw"]
    assert rec["config"] == {"seed": 2020, "user_item_cap": 5, "user_review_mode": "all", "selection": "recent",
                             "user_window_days": 30, "user_context": True}
    assert rec["inputs"]["user_context.csv"] == mp.file_hash(domain / "user_context.csv")
    assert rec["stats"]["users_with_context"] == 2
    assert rec["stats"]["items_per_user"] == mp.percentiles([3, 2, 3])        # U2's day-50 item is outside
    assert rec["stats"]["items_used"] == 8
    texts = [row["text"] for row in user_rows(out)]
    assert texts[0].startswith("ctx one\nUser's interacted items are:\n- ") and texts[1].startswith("User's interacted")

    write_context(domain, "user_id,text\nU1,ctx changed\nU2,\nU3,ctx three\n")
    capsys.readouterr()
    assert run_cli(domain, config, "user_raw") == 3                          # the finished stage no longer matches
    assert "입력 파일 user_context.csv의 해시가 다릅니다" in capsys.readouterr().out
