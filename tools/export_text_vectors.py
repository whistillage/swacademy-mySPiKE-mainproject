"""Export a trained run's projected item text vectors, the code that makes one from a new profile text, and the
item profile prompt with examples, for a service (Step 7).

    python tools/export_text_vectors.py data/<domain>/train/<run> --examples <item_id>,<item_id>,... [--device cuda]

An item's projected text vector = the run's item text projection (best.pth, gcn.text_entity_proj: Linear
1024 -> 1024, ReLU, Dropout, Linear 1024 -> 64; dropout off) on the item's profile text vector, L2-normalized.
It is what the results reports' "recommend with projected text only" used. Writes <run>/export_text/:

    item_text_emb.f32    float32, little-endian, row-major [items, 64], no header; rows in item_idx order
    item_ids.txt         line n = the original id of row n (the same file as export/item_ids.txt)
    text_proj_item.npz   the projection weights w1, b1, w2, b2 and the encoder settings (encoder, a JSON string)
    project_text.py      a copy of tools/project_text.py: a profile text -> its vector, without this repository
    profile_prompt.md    the item profile prompt, the request settings, how the user message is built, examples
    manifest.json        the format, the run it came from, the checks below, file hashes

After writing, two checks; only when both pass does export_text/ appear:
    1. project_text.py with the written weights gives the written vectors from the run's text vectors.
    2. project_text.py, encoder included, gives them again from the profile texts (llm/item_llm_profiles.jsonl,
       which must be the file the embeddings were made from).
A text-free run (text_rho and align_coef both 0) is refused: its projection was never trained.

Exit codes: 0 done, 2 usage error (not a finished run, export_text/ already there, bad --examples, text-free run,
encoder not available, no GPU), 3 tracking error (the inputs changed since training, a check failed).

Needs requirements-gpu.txt (as train.py) and transformers (as make_embeddings.py).
"""

import argparse
import json
import shutil
import sys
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
PROFILE_TEXTS = Path("llm") / "item_llm_profiles.jsonl"
RAW_TEXTS = Path("raw") / "item_raw_profiles.jsonl"
FILES = ("item_text_emb.f32", "item_ids.txt", "text_proj_item.npz", "project_text.py", "profile_prompt.md")
ENCODER_KEYS = ("model", "revision", "weights_file", "weights_sha256", "pooling", "normalize", "max_length", "dtype")
POOLING_WORDS = {"cls": "CLS(첫 토큰 자리의 마지막 층 출력)", "mean": "마지막 층 평균", "pooler": "pooler 출력"}


def parse_examples(text: str, item_list: list) -> list:
    """--examples: item ids, comma-separated, each in the item list once."""
    ids = [s.strip() for s in text.split(",") if s.strip()]
    known = {r["item_id"] for r in item_list}
    if not 1 <= len(ids) <= MAX_EXAMPLES or len(set(ids)) != len(ids):
        raise ee.UsageError(f"--examples에는 서로 다른 item_id를 1~{MAX_EXAMPLES}개 주세요: {text}")
    unknown = [i for i in ids if i not in known]
    if unknown:
        raise ee.UsageError(f"--examples에 prep item_list에 없는 item_id가 있습니다: {unknown}")
    return ids


def read_texts(file: Path, item_list: list) -> list:
    """A profile JSONL file's texts in item_idx order; its rows must match the item list."""
    with open(file, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if [(r.get("item_idx"), r.get("item_id")) for r in rows] != [(i, r["item_id"]) for i, r in enumerate(item_list)]:
        raise mp.TrackingError(f"{file}의 item_idx, item_id가 prep item_list와 맞지 않습니다")
    return [r["text"] for r in rows]


def profile_texts(inputs, item_list: list) -> list:
    """The final item profiles, which must be the file the run's embeddings were made from."""
    file = inputs.profile_dir / PROFILE_TEXTS
    recorded = tr.read_json(inputs.emb_dir / "meta.json").get("inputs", {}).get(PROFILE_TEXTS.as_posix())
    if not file.is_file() or mp.file_hash(file) != recorded:
        raise mp.TrackingError(f"{file}이 없거나 임베딩을 만든 파일이 아닙니다 (임베딩 meta.json의 해시와 다름)")
    return read_texts(file, item_list)


def encoder_settings(inputs) -> dict:
    config = tr.read_json(inputs.emb_dir / "meta.json")["config"]
    return {k: config[k] for k in ENCODER_KEYS}


def projected_vectors(run: Path, meta: dict, data, device: str) -> tuple:
    """The run's item text projection on the items' text vectors, L2-normalized, and its weights (numpy)."""
    import torch
    import torch.nn.functional as F
    from spike_model import SPiKE

    model = SPiKE({**meta["config"], **data.counts, "device": device}, data).to(device)
    model.load_state_dict(torch.load(run / "best.pth", map_location=device))
    model.eval()
    proj = model.gcn.text_entity_proj
    with torch.no_grad():
        vectors = F.normalize(proj(model.text_entity_emb[:data.counts["item_num"]]), dim=1)
    weights = {"w1": proj[0].weight, "b1": proj[0].bias, "w2": proj[3].weight, "b2": proj[3].bias}
    return vectors.cpu().numpy(), {k: v.detach().cpu().numpy() for k, v in weights.items()}


def fence(text: str) -> str:
    """A fenced block that the text cannot close."""
    ticks = "```"
    while ticks in text:
        ticks += "`"
    return f"{ticks}text\n{text}\n{ticks}"


def profile_prompt(inputs, meta: dict, item_list: list, examples: list) -> str:
    """profile_prompt.md: the item_llm prompt and settings of the run's profile, the raw profile rules, examples."""
    stages = tr.read_json(inputs.profile_dir / "meta.json")["stages"]
    raw, llm = stages["item_raw"], stages["item_llm"]
    raw_texts, llm_texts = read_texts(inputs.profile_dir / RAW_TEXTS, item_list), read_texts(inputs.profile_dir / PROFILE_TEXTS, item_list)
    row = {r["item_id"]: i for i, r in enumerate(item_list)}
    cap, seed = raw["config"]["item_review_cap"], raw["config"]["seed"]
    lines = [
        f"# 상품 프로필 프롬프트 ({meta['domain']}, {meta['profile_version']})", "",
        "상품마다 LLM에 요청을 하나 보냈다. 시스템 프롬프트는 아래 「프롬프트」이고, 사용자 메시지는 그 상품의 원재료 글"
        " (아래 「원재료 글」)이다. LLM의 답 전체가 그 상품의 프로필이다.", "",
        "## 요청 설정", "", fence(json.dumps(llm["config"], ensure_ascii=False, indent=2)), "",
        "## 프롬프트 (시스템 프롬프트, 그대로)", "", fence(llm["prompt"]), "",
        "## 원재료 글 (사용자 메시지) 만드는 규칙", "",
        "1. KG 문장: 그 상품이 머리(head)인 트리플을 관계마다 한 문장으로 쓴다. 문장 틀은 relations 파일의 `sentence`다."
        " `{head}`에는 상품 이름, `{tails}`에는 꼬리 이름들이 들어간다. 이름은 작은따옴표로 감싸고, 꼬리가 여럿이면"
        " 이름순으로 `'A', 'B', and 'C'`처럼 잇는다 (둘이어도 `'A', and 'B'`). 문장은 관계 번호 순서이고 마침표 하나로 끝난다.",
        "2. 상품 → 상품 관계에서 그 상품이 꼬리(tail)이면, 트리플마다 `reverse_sentence`로 한 문장씩 더 쓴다.",
        f"3. 리뷰: 학습(train) 구간에서 그 상품에 달린 리뷰 중 최대 {cap}개. 더 많으면 (작성자 user_id, 리뷰 순서)로 정렬한 뒤"
        f" 무작위로 {cap}개 고른다 (Python `random.Random(\"{seed}:item:<item_id>\").sample`). 리뷰는 자르거나 고치지 않는다.",
        "4. 1~2의 문장들을 공백 하나로 잇는다. 리뷰가 있으면 그 뒤에 공백, `Some users say: `, 그리고 리뷰들을"
        " `'리뷰1', '리뷰2'`처럼 작은따옴표로 감싸 쉼표로 이어 붙인다.", "",
        f"- 이 프로필에서 train 리뷰가 없어 KG 문장만으로 만든 상품: {raw['stats']['items_without_reviews']:,}개.",
        "- 같은 원재료 글을 다시 보내도 LLM의 답은 조금씩 다를 수 있다. 그래서 다시 만든 프로필의 벡터도 지금 벡터와 조금 다르다.",
        "- 새 프로필 글의 64차원 벡터는 `project_text.py`로 만든다 (`manifest.json` 참고).", "",
        f"## 예시 {len(examples)}개", ""]
    for k, item_id in enumerate(examples, 1):
        i = row[item_id]
        lines += [f"### 예시 {k}. {item_list[i].get('name', '')} (item_id {item_id})", "",
                  "입력 (원재료 글):", "", fence(raw_texts[i]), "", "결과 (프로필):", "", fence(llm_texts[i]), ""]
    return "\n".join(lines)


def write_files(folder: Path, vectors, item_list: list, weights: dict, settings: dict, prompt_md: str):
    import numpy as np
    folder.mkdir()
    np.ascontiguousarray(vectors, dtype="<f4").tofile(folder / "item_text_emb.f32")
    (folder / "item_ids.txt").write_text("".join(r["item_id"] + "\n" for r in item_list), encoding="utf-8", newline="\n")
    np.savez(folder / "text_proj_item.npz", **weights, encoder=np.array(json.dumps(settings, ensure_ascii=False)))
    shutil.copyfile(TOOLS / "project_text.py", folder / "project_text.py")
    (folder / "profile_prompt.md").write_text(prompt_md, encoding="utf-8", newline="\n")


def check(folder: Path, n_items: int, text_vectors, texts: list, device: str, log) -> dict:
    """The two checks of the module docstring, on the files as written. Raises TrackingError when one fails."""
    import numpy as np
    vectors = ee.read_vectors(folder / "item_text_emb.f32", n_items)
    projector = pt.TextProjector(folder / "text_proj_item.npz", device=device)
    from_weights = float(np.abs(projector.project(text_vectors) - vectors).max())
    log(f"확인 1: 가중치 파일로 다시 계산한 벡터와의 차이 최대 {from_weights:.2e}")
    if from_weights > WEIGHTS_TOLERANCE:
        raise mp.TrackingError(f"가중치 파일로 계산한 벡터가 모델의 투영 벡터와 다릅니다 (최대 차이 {from_weights:.2e})")
    log(f"확인 2: 프로필 글 {n_items:,}개를 인코더부터 다시 계산합니다")
    encoded = projector.encode(texts)
    from_texts = float(np.abs(projector.project(encoded) - vectors).max())
    encoder = float(np.abs(encoded - text_vectors).max())
    log(f"확인 2: 프로필 글로 다시 계산한 벡터와의 차이 최대 {from_texts:.2e} (인코더 벡터 차이 최대 {encoder:.2e})")
    if from_texts > TEXTS_TOLERANCE:
        raise mp.TrackingError(f"프로필 글로 다시 계산한 벡터가 내보낸 벡터와 다릅니다 (최대 차이 {from_texts:.2e})")
    return {"fromWeights": {"maxAbsDiff": from_weights, "tolerance": WEIGHTS_TOLERANCE},
            "fromTexts": {"maxAbsDiff": from_texts, "encoderMaxAbsDiff": encoder, "tolerance": TEXTS_TOLERANCE}}


def method_line(meta: dict, weights: dict, settings: dict) -> str:
    hidden, dim_in = weights["w1"].shape
    return (f"학습 {meta['run']}의 best.pth(epoch {meta['best_epoch']})에서 상품 텍스트 투영망({dim_in}→{hidden}, ReLU,"
            f" →{weights['w2'].shape[0]})의 마지막 층 출력을 dropout을 끄고 계산한 뒤 L2 정규화함. 입력은 프로필 글의"
            f" {settings['model']} {POOLING_WORDS.get(settings['pooling'], settings['pooling'])} 벡터({dim_in}차원,"
            f" 정규화 {'함' if settings['normalize'] else '안 함'}, 최대 {settings['max_length']}토큰)")


def manifest(run: Path, meta: dict, n_items: int, weights: dict, settings: dict, examples: list, checks: dict,
             hashes: dict) -> dict:
    git = mp.git_info()
    return {
        "modelVersion": run.name,
        "dataset": meta["domain"],
        "createdAt": mp.now(),
        "vector": "상품 프로필 텍스트의 투영 벡터 (export/item_emb.f32와 다른 벡터)",
        "method": method_line({**meta, "run": run.name}, weights, settings),
        "normalized": True,
        "score": "cosine",
        "scoreNote": "길이 1인 벡터라 내적 = 코사인. 투영 벡터끼리만 비교한다. item_emb.f32, user_emb.f32와 같은 공간이 되도록"
                     " 학습한 적이 없으므로 서로 섞어 내적하지 않는다",
        "dtype": "float32", "byteOrder": "little", "layout": "row-major", "dim": int(weights["w2"].shape[0]),
        "items": {"vectors": "item_text_emb.f32", "ids": "item_ids.txt", "rows": n_items},
        "idsNote": "ids 파일의 n번째 줄이 벡터 파일 n번째 행의 원래 ID다 (원본 데이터의 item_id). export/item_ids.txt와 같은 순서",
        "projection": {"weights": "text_proj_item.npz", "script": "project_text.py",
                       "formula": "v = W2 · relu(W1 · x + b1) + b2, 그 뒤 v / |v|  (x = 인코더 벡터)",
                       "shapes": {k: list(v.shape) for k, v in weights.items()}, "encoder": settings},
        "profilePrompt": {"file": "profile_prompt.md", "examples": examples},
        "source": {"run": f"data/{meta['domain']}/train/{run.name}", "prepVersion": meta["prep_version"],
                   "profileVersion": meta["profile_version"], "embedding": meta["embedding"],
                   "profileTexts": PROFILE_TEXTS.as_posix(), "config": meta["config_file"],
                   "bestEpoch": meta["best_epoch"], "trainGitCommit": meta["env"]["git_commit"]},
        "export": {"tool": "tools/export_text_vectors.py", "gitCommit": git["git_commit"], "gitDirty": git["git_dirty"]},
        "check": checks,
        "sha256": hashes,
    }


def export(run: Path, examples_arg: str, device: str, log=print) -> Path:
    """Write <run>/export_text/ (see the module docstring). Returns the folder."""
    meta = ee.read_run(run)
    out, tmp = run / "export_text", run / ".export_text.tmp"
    if out.exists():
        raise ee.UsageError(f"이미 내보냈습니다: {out} (다시 만들려면 폴더를 직접 지우세요)")
    if meta["config"]["text_rho"] == 0 and meta["config"]["align_coef"] == 0:
        raise ee.UsageError("텍스트를 쓰지 않은 학습입니다 (text_rho, align_coef 0): 투영망이 학습되지 않았습니다")
    inputs = ee.load_inputs(run, meta)
    data = tr.load_data(inputs, device)
    n_items = data.counts["item_num"]
    item_list = ee.read_list(inputs.prep_dir / "item_list.csv", "item_idx", n_items)
    examples = parse_examples(examples_arg, item_list)
    texts = profile_texts(inputs, item_list)
    settings = encoder_settings(inputs)
    vectors, weights = projected_vectors(run, meta, data, device)
    text_vectors = data.text_entity_emb[:n_items].cpu().numpy()
    log(f"벡터: 상품 {vectors.shape}")

    shutil.rmtree(tmp, ignore_errors=True)
    try:
        write_files(tmp, vectors, item_list, weights, settings, profile_prompt(inputs, meta, item_list, examples))
        if (run / "export" / "item_ids.txt").is_file() and \
                (run / "export" / "item_ids.txt").read_bytes() != (tmp / "item_ids.txt").read_bytes():
            raise mp.TrackingError("item_ids.txt가 export/item_ids.txt와 다릅니다")
        checks = check(tmp, n_items, text_vectors, texts, device, log)
        hashes = {name: mp.file_hash(tmp / name) for name in FILES}
        doc = manifest(run, meta, n_items, weights, settings, examples, checks, hashes)
        mp.write_atomic(tmp / "manifest.json", json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
        tmp.rename(out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="export a training run's projected item text vectors, projection and profile prompt")
    p.add_argument("run", type=Path, help="training run folder, e.g. data/<domain>/train/<YYYYMMDD-HHMMSS>_spike")
    p.add_argument("--examples", required=True, help=f"item ids for profile_prompt.md, comma-separated (1-{MAX_EXAMPLES})")
    p.add_argument("--device", default="cuda", help="cuda or cpu (default cuda)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    try:
        import torch
        if a.device.startswith("cuda") and not torch.cuda.is_available():
            raise ee.UsageError("CUDA를 쓸 수 없습니다 (--device cpu로 실행하거나 GPU를 확인하세요)")
        out = export(a.run, a.examples, a.device)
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
