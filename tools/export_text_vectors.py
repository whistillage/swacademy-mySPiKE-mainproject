"""Export a trained run's projected item (or user, or aux) text vectors, the code that makes one from a new profile
text, and the profile prompt with examples, for a service (Step 7).

    python tools/export_text_vectors.py data/<domain>/train/<run> --examples <id>,<id>,... [--entity item|user|aux]
                                        [--device cuda]

An item's projected text vector = the run's item text projection (best.pth, gcn.text_entity_proj: Linear
1024 -> 1024, ReLU, Dropout, Linear 1024 -> 64; dropout off) on the item's profile text vector, L2-normalized.
It is what the results reports' "recommend with projected text only" used. A user's is the same with the user text
projection (gcn.text_user_proj, the same shape) on the user's profile text vector. An aux node's is the same with
the items' projection (gcn.text_entity_proj projects every KG entity: items and aux nodes) on the aux's profile text
vector; only for a run with the KG. --entity picks the side (default item); --examples are ids of that side. Writes
<run>/export_text/ (item), <run>/export_text_user/ (user) or <run>/export_text_aux/ (aux):

    <side>_text_emb.f32    float32, little-endian, row-major [rows, 64], no header; rows in <side>_idx order
    <side>_ids.txt         line n = the original id of row n (the same file as export/<side>_ids.txt)
    text_proj_<side>.npz   the projection weights w1, b1, w2, b2 and the encoder settings (encoder, a JSON string)
    project_text.py        a copy of tools/project_text.py: a profile text -> its vector, without this repository
    profile_prompt.md      the side's profile prompt, the request settings, how the user message is built, examples
    <side>_text_encoder.f32  float32, little-endian, row-major [rows, 1024], no header: the encoder vectors of the
                           profile texts, the input of the projection, as the run trained on them (its embeddings)
    manifest.json          the format, the run it came from, the checks below, file hashes

The alignment loss samples users and KG entities (items and aux nodes) together and fits the cosines between their
projected text vectors to the cosines between their model vectors, so the projected vectors of users, items and aux
nodes of the SAME run are comparable (cosine); vectors of different runs are not. The encoder vectors are there to
compare a new text (a search question, say) with the profiles in the encoder's own space: project_text.py
--encoder-only makes a new text's, by the same settings; they are compared by cosine, never with projected vectors.

After writing, three checks; only when all pass does the folder appear:
    0. The encoder vectors read back are the run's text vectors.
    1. project_text.py with the written weights gives the written vectors from the run's text vectors.
    2. project_text.py, encoder included, gives them again from the profile texts (llm/<side>_llm_profiles.jsonl,
       which must be the file the embeddings were made from).
A text-free run (text_rho and align_coef both 0) is refused: its projections were never trained.

Exit codes: 0 done, 2 usage error (not a finished run, the folder already there, bad --examples, text-free run,
aux of a run without the KG, encoder not available, no GPU), 3 tracking error (the inputs changed since training,
a check failed).

Needs requirements-gpu.txt (as train.py) and transformers (as make_embeddings.py).
"""

import argparse
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS.parent))
sys.path.insert(0, str(TOOLS))
import export_embeddings as ee  # noqa: E402
import make_profiles as mp  # noqa: E402
import project_text as pt  # noqa: E402
import train as tr  # noqa: E402

WEIGHTS_TOLERANCE = 1e-6        # check 1: same weights, same arithmetic
TEXTS_TOLERANCE = 1e-4          # check 2: the encoder run again (other batches, GPU sums in another order)
MAX_EXAMPLES = 10
ENCODER_KEYS = ("model", "revision", "weights_file", "weights_sha256", "pooling", "normalize", "max_length", "dtype")
POOLING_WORDS = {"cls": "CLS(첫 토큰 자리의 마지막 층 출력)", "mean": "마지막 층 평균", "pooler": "pooler 출력"}
ENCODER_NOTE = ("프로필 글을 인코더(projection.encoder 설정)에 넣은 벡터 = 투영 전의 입력 x. 학습이 쓴 그 벡터(임베딩 파일)다. "
                "새 글(예: 검색 질문)은 project_text.py --encoder-only로 같은 설정의 벡터를 만들어 이 벡터와 코사인으로 비교한다 "
                "(normalized가 false이면 각 벡터를 길이로 나눈 뒤 내적). 학습과 무관한 인코더 공간의 비교이므로 투영 벡터, "
                "export/의 학습 벡터와는 섞어 비교하지 않는다")


@dataclass(frozen=True)
class Side:
    name: str           # item / user / aux: file names, prep list columns, profile stages
    folder: str         # output folder in the run
    proj: str           # the projection in model.gcn
    word: str           # Korean word for messages and documents
    proj_word: str      # the projection's name in the method line

    @property
    def files(self) -> tuple:
        return (f"{self.name}_text_emb.f32", f"{self.name}_ids.txt", f"text_proj_{self.name}.npz", "project_text.py",
                "profile_prompt.md", self.encoder_file)

    @property
    def encoder_file(self) -> str:
        return f"{self.name}_text_encoder.f32"

    @property
    def list_file(self) -> str:
        return f"{self.name}_list.csv"

    @property
    def idx(self) -> str:
        return f"{self.name}_idx"

    @property
    def id(self) -> str:
        return f"{self.name}_id"

    @property
    def profile_texts(self) -> Path:
        return Path("llm") / f"{self.name}_llm_profiles.jsonl"

    @property
    def raw_texts(self) -> Path:
        return Path("raw") / f"{self.name}_raw_profiles.jsonl"


SIDES = {"item": Side("item", "export_text", "text_entity_proj", "상품", "상품"),
         "user": Side("user", "export_text_user", "text_user_proj", "사용자", "사용자"),
         "aux": Side("aux", "export_text_aux", "text_entity_proj", "aux", "KG 노드(상품·aux 공용)")}
ITEM, USER, AUX = SIDES["item"], SIDES["user"], SIDES["aux"]
FILES = ITEM.files
PROFILE_TEXTS, RAW_TEXTS = ITEM.profile_texts, ITEM.raw_texts


def parse_examples(text: str, rows: list, side: Side = ITEM) -> list:
    """--examples: ids of the side, comma-separated, each in the prep list once."""
    ids = [s.strip() for s in text.split(",") if s.strip()]
    known = {r[side.id] for r in rows}
    if not 1 <= len(ids) <= MAX_EXAMPLES or len(set(ids)) != len(ids):
        raise ee.UsageError(f"--examples에는 서로 다른 {side.id}를 1~{MAX_EXAMPLES}개 주세요: {text}")
    unknown = [i for i in ids if i not in known]
    if unknown:
        raise ee.UsageError(f"--examples에 prep {side.list_file[:-4]}에 없는 {side.id}가 있습니다: {unknown}")
    return ids


def read_texts(file: Path, rows: list, side: Side = ITEM) -> list:
    """A profile JSONL file's texts in <side>_idx order; its rows must match the prep list."""
    with open(file, encoding="utf-8") as f:
        lines = [json.loads(line) for line in f if line.strip()]
    if [(r.get(side.idx), r.get(side.id)) for r in lines] != [(i, r[side.id]) for i, r in enumerate(rows)]:
        raise mp.TrackingError(f"{file}의 {side.idx}, {side.id}가 prep {side.list_file[:-4]}와 맞지 않습니다")
    return [r["text"] for r in lines]


def profile_texts(inputs, rows: list, side: Side = ITEM) -> list:
    """The final profiles of the side, which must be the file the run's embeddings were made from."""
    file = inputs.profile_dir / side.profile_texts
    recorded = tr.read_json(inputs.emb_dir / "meta.json").get("inputs", {}).get(side.profile_texts.as_posix())
    if not file.is_file() or mp.file_hash(file) != recorded:
        raise mp.TrackingError(f"{file}이 없거나 임베딩을 만든 파일이 아닙니다 (임베딩 meta.json의 해시와 다름)")
    return read_texts(file, rows, side)


def encoder_settings(inputs) -> dict:
    config = tr.read_json(inputs.emb_dir / "meta.json")["config"]
    return {k: config[k] for k in ENCODER_KEYS}


def entity_rows(counts: dict, side: Side) -> slice:
    """The side's rows among the KG entities (text_entity_emb): the items first, then the aux nodes."""
    return slice(0, counts["item_num"]) if side is ITEM else slice(counts["item_num"], counts["entity_num"])


def side_count(counts: dict, side: Side) -> int:
    """How many rows the side has (data.counts). A run without the KG has no aux rows."""
    if side is USER:
        return counts["user_num"]
    rows = entity_rows(counts, side)
    return rows.stop - rows.start


def text_vectors(model_or_data, side: Side, counts: dict):
    """The side's text vectors (encoder output) as the model holds them: users, or the side's KG entity rows."""
    return model_or_data.text_user_emb if side is USER else model_or_data.text_entity_emb[entity_rows(counts, side)]


def projected_vectors(run: Path, meta: dict, data, device: str, side: Side = ITEM) -> tuple:
    """The run's text projection of the side on its text vectors, L2-normalized, and its weights (numpy)."""
    import torch
    import torch.nn.functional as F
    from spike_model import SPiKE

    model = SPiKE({**meta["config"], **data.counts, "device": device}, data).to(device)
    model.load_state_dict(torch.load(run / "best.pth", map_location=device))
    model.eval()
    proj = getattr(model.gcn, side.proj)
    with torch.no_grad():
        vectors = F.normalize(proj(text_vectors(model, side, data.counts)), dim=1)
    weights = {"w1": proj[0].weight, "b1": proj[0].bias, "w2": proj[3].weight, "b2": proj[3].bias}
    return vectors.cpu().numpy(), {k: v.detach().cpu().numpy() for k, v in weights.items()}


def fence(text: str) -> str:
    """A fenced block that the text cannot close."""
    ticks = "```"
    while ticks in text:
        ticks += "`"
    return f"{ticks}text\n{text}\n{ticks}"


def item_raw_rules(raw: dict) -> list:
    cap, seed = raw["config"]["item_review_cap"], raw["config"]["seed"]
    return [
        "1. KG 문장: 그 상품이 머리(head)인 트리플을 관계마다 한 문장으로 쓴다. 문장 틀은 relations 파일의 `sentence`다."
        " `{head}`에는 상품 이름, `{tails}`에는 꼬리 이름들이 들어간다. 이름은 작은따옴표로 감싸고, 꼬리가 여럿이면"
        " 이름순으로 `'A', 'B', and 'C'`처럼 잇는다 (둘이어도 `'A', and 'B'`). 문장은 관계 번호 순서이고 마침표 하나로 끝난다.",
        "2. 상품 → 상품 관계에서 그 상품이 꼬리(tail)이면, 트리플마다 `reverse_sentence`로 한 문장씩 더 쓴다.",
        f"3. 리뷰: 학습(train) 구간에서 그 상품에 달린 리뷰 중 최대 {cap}개. 더 많으면 (작성자 user_id, 리뷰 순서)로 정렬한 뒤"
        f" 무작위로 {cap}개 고른다 (Python `random.Random(\"{seed}:item:<item_id>\").sample`). 리뷰는 자르거나 고치지 않는다.",
        "4. 1~2의 문장들을 공백 하나로 잇는다. 리뷰가 있으면 그 뒤에 공백, `Some users say: `, 그리고 리뷰들을"
        " `'리뷰1', '리뷰2'`처럼 작은따옴표로 감싸 쉼표로 이어 붙인다.", "",
        f"- 이 프로필에서 train 리뷰가 없어 KG 문장만으로 만든 상품: {raw['stats']['items_without_reviews']:,}개."]


def user_raw_rules(raw: dict) -> list:
    cap, seed = raw["config"]["user_item_cap"], raw["config"]["seed"]
    return [
        f"1. 첫 줄은 `{mp.USER_HEAD}`이다.",
        f"2. 그 사용자가 학습(train) 구간에서 산 상품을 item_id 순으로 정렬한다. {cap}개보다 많으면 Python"
        f" `random.Random(\"{seed}:user:<user_id>\").sample(정렬한 목록, {cap})`으로 {cap}개를 고르고, sample이 돌려준 순서대로 쓴다.",
        "3. 상품마다 줄을 바꿔 `- `와 그 상품의 LLM 프로필(상품 프로필 프롬프트의 결과, 그대로)을 쓴다. 그 사용자가 그 상품에"
        f" 쓴 리뷰가 있으면 그 뒤에 공백, `{mp.USER_COMMENTS.strip()} `, 그리고 리뷰들을 `'리뷰1', '리뷰2'`처럼 작은따옴표로"
        " 감싸 쉼표로 이어 붙인다. 리뷰는 자르거나 고치지 않는다.",
        "4. 상품 이름 줄이나 사용자 ID는 넣지 않는다.", "",
        f"- 이 프로필에서 train 상품이 {cap}개를 넘어 무작위로 고른 사용자: {raw['stats']['users_sampled']:,}명.",
        "- 투영망이 학습에서 본 사용자 글은 모두 아래 「결과」 같은 글(이 프롬프트의 답)이다."]


def aux_raw_rules(raw: dict) -> list:
    cap, seed = raw["config"]["aux_item_cap"], raw["config"]["seed"]
    word = raw.get("domain_file", {}).get(mp.AUX_ITEMS_WORD, mp.DEFAULT_AUX_ITEMS_WORD)
    return [
        f"1. 첫 줄은 `Entity name '<aux 이름>' is associated with the following {word}:`이다.",
        "2. 그 aux가 꼬리(tail)인 상품 → aux 트리플의 상품들을 item_id 순으로 정렬한다 (한 상품은 한 번). 그 수가"
        f" {cap}개보다 많으면 Python `random.Random(\"{seed}:aux:<aux_id>\").sample(정렬한 목록, {cap})`으로 {cap}개를 고르고,"
        " sample이 돌려준 순서대로 쓴다.",
        "3. 상품마다 줄을 바꿔 `- `, 그 상품과 이 aux를 잇는 트리플마다 relations 파일의 `reverse_sentence` 한 문장 (관계 번호"
        " 순서. `{tail}`에는 aux 이름, `{head}`에는 상품 이름, 이름은 작은따옴표로 감싸고 문장은 마침표 하나로 끝난다), 공백, 그리고"
        " 그 상품의 LLM 프로필 (상품 프로필 프롬프트의 결과, 그대로)을 쓴다.",
        "4. aux → aux 트리플이 있으면 마지막 줄에 그 문장들을 공백 하나로 이어 쓴다: 이 aux가 머리(head)인 트리플은 관계마다"
        " `sentence` 한 문장 (꼬리는 이름순, `'A', 'B', and 'C'`처럼 잇는다), 그 뒤에 이 aux가 꼬리인 트리플마다"
        " `reverse_sentence` 한 문장 (관계 번호, 머리 이름 순서).", "",
        f"- 이 프로필에서 이어진 상품이 {cap}개를 넘어 무작위로 고른 aux: {raw['stats']['aux_sampled']:,}개.",
        "- 투영망이 학습에서 본 aux 글은 모두 아래 「결과」 같은 글(이 프롬프트의 답)이다."]


RAW_RULES = {"item": item_raw_rules, "user": user_raw_rules, "aux": aux_raw_rules}


def example_title(row: dict, side: Side) -> str:
    """An example's heading after its number: the name (items, aux), the aux type, the id."""
    if side is USER:
        return f"({side.id} {row[side.id]})"
    kind = f"{row.get('aux_type', '')}, " if side is AUX else ""
    return f"{row.get('name', '')} ({kind}{side.id} {row[side.id]})"


def profile_prompt(inputs, meta: dict, rows: list, examples: list, side: Side = ITEM) -> str:
    """profile_prompt.md: the side's LLM prompt and settings of the run's profile, the raw profile rules, examples."""
    stages = tr.read_json(inputs.profile_dir / "meta.json")["stages"]
    raw, llm = stages[f"{side.name}_raw"], stages[f"{side.name}_llm"]
    raw_texts = read_texts(inputs.profile_dir / side.raw_texts, rows, side)
    llm_texts = read_texts(inputs.profile_dir / side.profile_texts, rows, side)
    row = {r[side.id]: i for i, r in enumerate(rows)}
    lines = [
        f"# {side.word} 프로필 프롬프트 ({meta['domain']}, {meta['profile_version']})", "",
        f"{side.word}마다 LLM에 요청을 하나 보냈다. 시스템 프롬프트는 아래 「프롬프트」이고, 사용자 메시지는 그 {side.word}의"
        f" 원재료 글 (아래 「원재료 글」)이다. LLM의 답 전체가 그 {side.word}의 프로필이다.", "",
        "## 요청 설정", "", fence(json.dumps(llm["config"], ensure_ascii=False, indent=2)), "",
        "## 프롬프트 (시스템 프롬프트, 그대로)", "", fence(llm["prompt"]), "",
        "## 원재료 글 (사용자 메시지) 만드는 규칙", "",
        *RAW_RULES[side.name](raw),
        "- 같은 원재료 글을 다시 보내도 LLM의 답은 조금씩 다를 수 있다. 그래서 다시 만든 프로필의 벡터도 지금 벡터와 조금 다르다.",
        "- 새 프로필 글의 64차원 벡터는 `project_text.py`로 만든다 (`manifest.json` 참고).", "",
        f"## 예시 {len(examples)}개", ""]
    for k, entity_id in enumerate(examples, 1):
        i = row[entity_id]
        lines += [f"### 예시 {k}. {example_title(rows[i], side)}", "",
                  "입력 (원재료 글):", "", fence(raw_texts[i]), "", "결과 (프로필):", "", fence(llm_texts[i]), ""]
    return "\n".join(lines)


def write_files(folder: Path, vectors, encoded, rows: list, weights: dict, settings: dict, prompt_md: str,
                side: Side = ITEM):
    """The side's files; encoded: the run's text vectors of the side (the encoder vectors)."""
    import numpy as np
    folder.mkdir()
    emb, ids, npz = side.files[:3]
    np.ascontiguousarray(vectors, dtype="<f4").tofile(folder / emb)
    np.ascontiguousarray(encoded, dtype="<f4").tofile(folder / side.encoder_file)
    (folder / ids).write_text("".join(r[side.id] + "\n" for r in rows), encoding="utf-8", newline="\n")
    np.savez(folder / npz, **weights, encoder=np.array(json.dumps(settings, ensure_ascii=False)))
    shutil.copyfile(TOOLS / "project_text.py", folder / "project_text.py")
    (folder / "profile_prompt.md").write_text(prompt_md, encoding="utf-8", newline="\n")


def check(folder: Path, n: int, text_vectors, texts: list, device: str, log, side: Side = ITEM) -> dict:
    """The three checks of the module docstring, on the files as written. Raises TrackingError when one fails."""
    import numpy as np
    written = ee.read_vectors(folder / side.encoder_file, n)
    from_file = float(np.abs(written - text_vectors).max()) if written.shape == text_vectors.shape else float("inf")
    log(f"확인 0: 다시 읽은 인코더 벡터와 학습의 텍스트 벡터의 차이 최대 {from_file:.2e}")
    if from_file != 0:
        raise mp.TrackingError(f"{side.encoder_file}를 다시 읽은 벡터가 학습의 텍스트 벡터와 다릅니다 (최대 차이 {from_file:.2e})")
    vectors = ee.read_vectors(folder / side.files[0], n)
    projector = pt.TextProjector(folder / side.files[2], device=device)
    from_weights = float(np.abs(projector.project(text_vectors) - vectors).max())
    log(f"확인 1: 가중치 파일로 다시 계산한 벡터와의 차이 최대 {from_weights:.2e}")
    if from_weights > WEIGHTS_TOLERANCE:
        raise mp.TrackingError(f"가중치 파일로 계산한 벡터가 모델의 투영 벡터와 다릅니다 (최대 차이 {from_weights:.2e})")
    log(f"확인 2: 프로필 글 {n:,}개를 인코더부터 다시 계산합니다")
    encoded = projector.encode(texts)
    from_texts = float(np.abs(projector.project(encoded) - vectors).max())
    encoder = float(np.abs(encoded - text_vectors).max())
    log(f"확인 2: 프로필 글로 다시 계산한 벡터와의 차이 최대 {from_texts:.2e} (인코더 벡터 차이 최대 {encoder:.2e})")
    if from_texts > TEXTS_TOLERANCE:
        raise mp.TrackingError(f"프로필 글로 다시 계산한 벡터가 내보낸 벡터와 다릅니다 (최대 차이 {from_texts:.2e})")
    return {"encoderFromFile": {"maxAbsDiff": from_file},
            "fromWeights": {"maxAbsDiff": from_weights, "tolerance": WEIGHTS_TOLERANCE},
            "fromTexts": {"maxAbsDiff": from_texts, "encoderMaxAbsDiff": encoder, "tolerance": TEXTS_TOLERANCE}}


def method_line(meta: dict, weights: dict, settings: dict, side: Side = ITEM) -> str:
    hidden, dim_in = weights["w1"].shape
    return (f"학습 {meta['run']}의 best.pth(epoch {meta['best_epoch']})에서 {side.proj_word} 텍스트 투영망({dim_in}→{hidden}, ReLU,"
            f" →{weights['w2'].shape[0]})의 마지막 층 출력을 dropout을 끄고 계산한 뒤 L2 정규화함. 입력은 프로필 글의"
            f" {settings['model']} {POOLING_WORDS.get(settings['pooling'], settings['pooling'])} 벡터({dim_in}차원,"
            f" 정규화 {'함' if settings['normalize'] else '안 함'}, 최대 {settings['max_length']}토큰)")


def score_note(side: Side) -> str:
    others = ", ".join(f"{s.word} 투영 벡터({s.folder}/{s.files[2]})" for s in SIDES.values() if s is not side)
    shared = (f" 상품과 aux는 같은 투영망이다 ({ITEM.files[2]}와 {AUX.files[2]}는 같은 가중치)." if side is not USER else "")
    return (f"길이 1인 벡터라 내적 = 코사인. 같은 학습(modelVersion)의 투영 벡터끼리 비교한다: {side.word}끼리, 또는 같은 학습의"
            f" {others}와.{shared} 정렬 학습이 사용자와 KG 노드(상품, aux)를 섞어 뽑아, 투영 벡터끼리의 코사인을 학습 벡터끼리의"
            " 코사인에 맞추도록 학습했다. 다른 학습의 투영 벡터, export/의 학습 벡터(user_emb.f32, item_emb.f32, aux_emb.f32)와는"
            " 섞어 내적하지 않는다")


def manifest(run: Path, meta: dict, n: int, weights: dict, settings: dict, examples: list, checks: dict,
             hashes: dict, side: Side = ITEM) -> dict:
    git = mp.git_info()
    emb, ids, npz = side.files[:3]
    return {
        "modelVersion": run.name,
        "dataset": meta["domain"],
        "createdAt": mp.now(),
        "vector": f"{side.word} 프로필 텍스트의 투영 벡터 (export/{side.name}_emb.f32와 다른 벡터)",
        "method": method_line({**meta, "run": run.name}, weights, settings, side),
        "normalized": True,
        "score": "cosine",
        "scoreNote": score_note(side),
        "dtype": "float32", "byteOrder": "little", "layout": "row-major", "dim": int(weights["w2"].shape[0]),
        f"{side.name}s": {"vectors": emb, "ids": ids, "rows": n},
        "idsNote": f"ids 파일의 n번째 줄이 벡터 파일 n번째 행의 원래 ID다 (원본 데이터의 {side.id}). export/{ids}와 같은 순서",
        "projection": {"weights": npz, "script": "project_text.py",
                       "formula": "v = W2 · relu(W1 · x + b1) + b2, 그 뒤 v / |v|  (x = 인코더 벡터)",
                       "shapes": {k: list(v.shape) for k, v in weights.items()}, "encoder": settings},
        "encoderVectors": {"vectors": side.encoder_file, "rows": n, "dim": int(weights["w1"].shape[1]),
                           "normalized": bool(settings["normalize"]), "score": "cosine", "note": ENCODER_NOTE},
        "profilePrompt": {"file": "profile_prompt.md", "examples": examples},
        "source": {"run": f"data/{meta['domain']}/train/{run.name}", "prepVersion": meta["prep_version"],
                   "profileVersion": meta["profile_version"], "embedding": meta["embedding"],
                   "profileTexts": side.profile_texts.as_posix(), "config": meta["config_file"],
                   "bestEpoch": meta["best_epoch"], "trainGitCommit": meta["env"]["git_commit"]},
        "export": {"tool": "tools/export_text_vectors.py", "gitCommit": git["git_commit"], "gitDirty": git["git_dirty"]},
        "check": checks,
        "sha256": hashes,
    }


def export(run: Path, examples_arg: str, device: str, log=print, side: Side = ITEM) -> Path:
    """Write <run>/export_text/, export_text_user/ or export_text_aux/ (see the module docstring). Returns the
    folder."""
    meta = ee.read_run(run)
    out, tmp = run / side.folder, run / f".{side.folder}.tmp"
    if out.exists():
        raise ee.UsageError(f"이미 내보냈습니다: {out} (다시 만들려면 폴더를 직접 지우세요)")
    if meta["config"]["text_rho"] == 0 and meta["config"]["align_coef"] == 0:
        raise ee.UsageError("텍스트를 쓰지 않은 학습입니다 (text_rho, align_coef 0): 투영망이 학습되지 않았습니다")
    inputs = ee.load_inputs(run, meta)
    data = tr.load_data(inputs, device, meta["config"])     # the run's options (kg, history_days) build the same model
    n = side_count(data.counts, side)
    if not n:
        raise ee.UsageError(f"KG를 쓰지 않은 학습이라 (설정 kg false) {side.word} 노드가 없습니다")
    rows = ee.read_list(inputs.prep_dir / side.list_file, side.idx, n)
    examples = parse_examples(examples_arg, rows, side)
    texts = profile_texts(inputs, rows, side)
    settings = encoder_settings(inputs)
    vectors, weights = projected_vectors(run, meta, data, device, side)
    encoded = text_vectors(data, side, data.counts).cpu().numpy()
    log(f"벡터: {side.word} {vectors.shape}")

    ids = side.files[1]
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        write_files(tmp, vectors, encoded, rows, weights, settings, profile_prompt(inputs, meta, rows, examples, side),
                    side)
        if (run / "export" / ids).is_file() and (run / "export" / ids).read_bytes() != (tmp / ids).read_bytes():
            raise mp.TrackingError(f"{ids}가 export/{ids}와 다릅니다")
        checks = check(tmp, n, encoded, texts, device, log, side)
        hashes = {name: mp.file_hash(tmp / name) for name in side.files}
        doc = manifest(run, meta, n, weights, settings, examples, checks, hashes, side)
        mp.write_atomic(tmp / "manifest.json", json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
        tmp.rename(out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="export a training run's projected text vectors, projection and profile prompt")
    p.add_argument("run", type=Path, help="training run folder, e.g. data/<domain>/train/<YYYYMMDD-HHMMSS>_spike")
    p.add_argument("--examples", required=True,
                   help=f"ids of the side for profile_prompt.md, comma-separated (1-{MAX_EXAMPLES})")
    p.add_argument("--entity", choices=sorted(SIDES), default="item",
                   help="item (export_text/, default), user (export_text_user/) or aux (export_text_aux/)")
    p.add_argument("--device", default="cuda", help="cuda or cpu (default cuda)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    try:
        import torch
        if a.device.startswith("cuda") and not torch.cuda.is_available():
            raise ee.UsageError("CUDA를 쓸 수 없습니다 (--device cpu로 실행하거나 GPU를 확인하세요)")
        out = export(a.run, a.examples, a.device, side=SIDES[a.entity])
    except (ee.UsageError, ValueError) as e:
        print(f"오류: {e}")
        return 2
    except mp.TrackingError as e:
        print(f"추적 오류: {e}")
        return 3
    print(f"완료: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
