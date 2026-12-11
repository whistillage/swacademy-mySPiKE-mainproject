"""Fit a photo-text projector to a trained run's item vectors and project the evaluation items' photo texts
(Step 7, data-team request: a projector for product photo texts).

    python tools/fit_photo_projector.py data/<domain>/train/<run> --photo <photo folder> [--device cuda]

The photo folder (made by the data team):

    train_ids.txt, eval_ids.txt          item ids, one per line
    excluded_from_training_ids.txt       optional: items that must not be among the train items
    train/photo_run<k>.jsonl             one {"item_id": ..., "text": ...} per line, in train_ids.txt order, k = 1, 2, ...
    eval/photo_run<k>.jsonl              the same for eval_ids.txt, with the same k as train/

A text's vector x is what the encoder of the run's embeddings gives it (the settings in the embedding meta.json),
as make_embeddings.py gives a profile text. The projector is linear, v = W x + b, fitted by ridge regression
(squared error plus alpha |W|^2, b not penalized) to the run's item vectors, export/item_emb.f32: the vectors whose
dot product with a user vector is the model's score. Each train text is one pair: (that text, its item's vector).

Only train/ fits anything. alpha is the one of ALPHAS (times the mean eigenvalue of the centered train X'X, so the
grid follows the scale of the encoder vectors) with the smallest squared error on held-out pairs, in FOLDS-fold
cross-validation over the train items (an item's texts are all in one fold). The projector is then fitted on every
train pair. The eval/ texts are encoded and projected only after that; nothing else is computed from them.

Writes <run>/export_photo/:

    eval_photo_run<k>.f32   float32, little-endian, row-major [eval items, dim], no header; row n = line n of eval_ids.txt
    eval_ids.txt            the eval items, the photo folder's eval_ids.txt
    eval_photo_avg<n>.f32   only with n >= 2 runs: the mean of the n eval_photo_run<k>.f32, row by row (the same as
                            projecting the mean of the n encoder vectors, as the projector is linear)
    eval_photo_avg<n>_ids.txt  its item ids: the same lines as eval_ids.txt
    photo_proj.npz          w [dim, encoder dim], b [dim], alpha, and the encoder settings (encoder, a JSON string)
    manifest.json           the format, the run, the photo files' hashes, the cross-validation, the check, file hashes

The check: the written vectors (the average too) computed again from photo_proj.npz and the encoder vectors. Only
when it passes does the folder appear. The run's export/ (tools/export_embeddings.py) must be there and unchanged.

Exit codes: 0 done, 2 usage error (not a finished run, no export/, export_photo/ already there, a bad photo folder,
encoder not available, no GPU), 3 tracking error (the inputs changed since training, export/ changed, the best
alpha at the edge of the grid, the check failed).

Needs requirements-gpu.txt (as train.py) and transformers (as make_embeddings.py).
"""

import argparse
import functools
import json
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS.parent))
import make_embeddings as me  # noqa: E402
import make_profiles as mp  # noqa: E402
import train as tr  # noqa: E402

sys.path.insert(0, str(TOOLS))
import export_embeddings as ee  # noqa: E402

FOLDS = 5
SEED = 2020                                         # the fold assignment of the train items
ALPHAS = [10.0 ** (k / 2) for k in range(-16, 7)]   # 1e-8 .. 1e3, half decades, times the mean eigenvalue
TOLERANCE = 1e-5                                    # the check: float32 files against float64 arithmetic
RUN_FILE = re.compile(r"photo_run(\d+)\.jsonl")
OUT = "export_photo"
WEIGHTS = "photo_proj.npz"
IDS = "eval_ids.txt"
PHOTO_LISTS = ("train_ids.txt", "eval_ids.txt")
EXCLUDED = "excluded_from_training_ids.txt"          # optional in the photo folder


def average_name(runs: list):
    """The name of the runs' average ("photo_avg<n>", written as eval_photo_avg<n>.f32), None with a single run."""
    return f"photo_avg{len(runs)}" if len(runs) >= 2 else None


@dataclass(frozen=True)
class Photo:
    """The photo folder, read and checked. Texts per run name, in the order of the ids."""
    folder: Path
    runs: list              # ["photo_run1", ...], by number
    train_ids: list
    eval_ids: list
    excluded: list          # [] when the folder has no excluded_from_training_ids.txt
    train_texts: dict       # run name -> [text, ...] (train_ids order)
    eval_texts: dict        # run name -> [text, ...] (eval_ids order)
    hashes: dict            # every file read, relative path -> sha256


def read_ids(file: Path) -> list:
    if not file.is_file():
        raise ee.UsageError(f"사진 글 폴더에 {file.name}이 없습니다: {file.parent}")
    ids = [line.strip() for line in file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(set(ids)) != len(ids):
        raise ee.UsageError(f"{file}에 같은 item_id가 두 번 이상 있습니다")
    return ids


def run_files(folder: Path) -> dict:
    """photo_run<k>.jsonl files of a folder: run name -> path, by k."""
    files = {} if not folder.is_dir() else {p.stem: p for p in folder.iterdir() if RUN_FILE.fullmatch(p.name)}
    return dict(sorted(files.items(), key=lambda kv: int(RUN_FILE.fullmatch(kv[1].name).group(1))))


def read_texts(file: Path, ids: list) -> list:
    """The texts of a photo_run file, whose item_ids must be the ids, in that order."""
    rows = []
    with open(file, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                rows.append((row["item_id"], row["text"]))
            except (ValueError, KeyError, TypeError):
                raise ee.UsageError(f"{file} {n}번째 줄: {{\"item_id\": ..., \"text\": ...}} 형식의 JSON이 아닙니다") from None
            if not isinstance(rows[-1][1], str) or not rows[-1][1].strip():
                raise ee.UsageError(f"{file} {n}번째 줄: text가 비었거나 문자열이 아닙니다")
    if [i for i, _ in rows] != ids:
        raise ee.UsageError(f"{file}의 item_id가 {file.parent.name}_ids.txt와 (순서까지) 같지 않습니다")
    return [t for _, t in rows]


def read_photo(folder: Path, known_items: set) -> Photo:
    """Read the photo folder and check it: the same runs in train/ and eval/, no train item in eval or excluded (if
    the folder has that list), and every train item among the run's items (it needs a vector to fit to)."""
    if not folder.is_dir():
        raise ee.UsageError(f"사진 글 폴더가 없습니다: {folder}")
    train_ids, eval_ids = (read_ids(folder / name) for name in PHOTO_LISTS)
    lists = [folder / name for name in PHOTO_LISTS]
    excluded = []
    if (folder / EXCLUDED).exists():
        excluded = read_ids(folder / EXCLUDED)
        lists.append(folder / EXCLUDED)
    train_files, eval_files = run_files(folder / "train"), run_files(folder / "eval")
    if not train_files or list(train_files) != list(eval_files):
        raise ee.UsageError(f"train/과 eval/의 photo_run 파일이 같지 않거나 없습니다: {list(train_files)} / {list(eval_files)}")
    for name, other in (("eval_ids.txt", eval_ids), (EXCLUDED, excluded)):
        both = sorted(set(train_ids) & set(other))
        if both:
            raise ee.UsageError(f"train_ids.txt와 {name}에 함께 있는 상품이 {len(both)}개 있습니다: {both[:5]}")
    unknown = [i for i in train_ids if i not in known_items]
    if unknown:
        raise ee.UsageError(f"학습 모델에 없는 train 상품이 {len(unknown)}개 있습니다 (맞출 벡터가 없음): {unknown[:5]}")
    if len(train_ids) < FOLDS:
        raise ee.UsageError(f"train 상품이 {FOLDS}개보다 적습니다 ({len(train_ids)}개): 교차 검증을 할 수 없습니다")
    files = lists + list(train_files.values()) + list(eval_files.values())
    return Photo(folder, list(train_files), train_ids, eval_ids, excluded,
                 {r: read_texts(p, train_ids) for r, p in train_files.items()},
                 {r: read_texts(p, eval_ids) for r, p in eval_files.items()},
                 {p.relative_to(folder).as_posix(): mp.file_hash(p) for p in files})


def read_export(run: Path) -> tuple:
    """The run's export/ item vectors and ids, checked against export/manifest.json's hashes."""
    folder = run / "export"
    if not (folder / "manifest.json").is_file():
        raise ee.UsageError(f"{folder}가 없습니다: 먼저 tools/export_embeddings.py로 내보내세요")
    doc = tr.read_json(folder / "manifest.json")
    for name in ("item_emb.f32", "item_ids.txt"):
        if mp.file_hash(folder / name) != doc["sha256"].get(name):
            raise mp.TrackingError(f"export/{name}이 내보낸 뒤 바뀌었습니다 (manifest.json의 해시와 다름)")
    ids = (folder / "item_ids.txt").read_text(encoding="utf-8").splitlines()
    vectors = ee.read_vectors(folder / "item_emb.f32", doc["items"]["rows"])
    if len(ids) != len(vectors):
        raise mp.TrackingError(f"export/item_ids.txt {len(ids):,}줄과 item_emb.f32 {len(vectors):,}행이 다릅니다")
    return ids, vectors, doc["sha256"]["item_emb.f32"]


def encoder_settings(run: Path, meta: dict) -> me.Settings:
    inputs = ee.load_inputs(run, meta)
    config = tr.read_json(inputs.emb_dir / "meta.json")["config"]
    return me.Settings(**{k: config[k] for k in me.CONFIG_KEYS})


@functools.lru_cache(maxsize=1)
def loaded_encoder(settings: me.Settings, device: str) -> me.Encoder:
    return me.load_encoder(settings, device)


def encode_texts(settings: me.Settings, texts: list, device: str, log):
    """The encoder's vectors of the texts [len(texts), encoder dim] (float32), as make_embeddings.py makes them."""
    encoder = loaded_encoder(settings, device)
    done = {"n": 0}

    def progress(n):
        if n - done["n"] >= 2000 or n == len(texts):
            log(f"  인코딩 {n:,} / {len(texts):,}")
            done["n"] = n
    return me.encode(encoder, texts, settings, progress)[0]


# ---------------------------------------------------------------- ridge regression

def folds_of(n_items: int) -> list:
    """Fold number of each train item: a seeded shuffle dealt round the FOLDS folds."""
    import numpy as np
    order = np.random.default_rng(SEED).permutation(n_items)
    fold = [0] * n_items
    for k, i in enumerate(order):
        fold[int(i)] = k % FOLDS
    return fold


class Ridge:
    """Ridge regression of Y on X with an intercept, for any alpha after one eigendecomposition (float64)."""

    def __init__(self, x, y):
        import numpy as np
        x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        self.x_mean, self.y_mean = x.mean(axis=0), y.mean(axis=0)
        xc = x - self.x_mean
        self.eig, self.vecs = np.linalg.eigh(xc.T @ xc)
        self.eig = np.clip(self.eig, 0, None)            # rounding can leave tiny negative eigenvalues
        self.z = self.vecs.T @ (xc.T @ (y - self.y_mean))

    def weights(self, alpha: float) -> tuple:
        """(w [y dim, x dim], b [y dim]) with v = w x + b."""
        wt = self.vecs @ (self.z / (self.eig + alpha)[:, None])
        return wt.T, self.y_mean - self.x_mean @ wt


def alpha_scale(x) -> float:
    """The mean eigenvalue of the centered X'X (its trace over the dimension): ALPHAS are multiples of it."""
    import numpy as np
    xc = np.asarray(x, dtype=np.float64) - np.asarray(x, dtype=np.float64).mean(axis=0)
    return float((xc ** 2).sum() / xc.shape[1])


def project(x, w, b):
    import numpy as np
    return np.asarray(x, dtype=np.float64) @ np.asarray(w, dtype=np.float64).T + np.asarray(b, dtype=np.float64)


def cosine(a, b):
    import numpy as np
    return (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


def retrieval(pred, rows, items, chunk: int = 256) -> dict:
    """The rank of each item's own vector among all the run's items, by cosine to the prediction (1 = first)."""
    import numpy as np
    unit = items / np.linalg.norm(items, axis=1, keepdims=True)
    pred = pred / np.linalg.norm(pred, axis=1, keepdims=True)
    ranks = np.empty(len(rows), dtype=int)
    for s in range(0, len(rows), chunk):
        sims = pred[s:s + chunk] @ unit.T
        own = sims[np.arange(len(sims)), rows[s:s + chunk]]
        ranks[s:s + chunk] = 1 + (sims > own[:, None]).sum(axis=1)
    return {"medianRank": float(np.median(ranks)), "top10": float((ranks <= 10).mean()),
            "top100": float((ranks <= 100).mean()), "items": len(items)}


def pick(mse) -> int:
    """The index of the smallest held-out error, which must not be at either end of the grid (the best alpha could
    then lie outside it)."""
    best = min(range(len(mse)), key=lambda j: mse[j])
    if best in (0, len(mse) - 1):
        raise mp.TrackingError(f"가장 좋은 alpha가 격자의 끝입니다 ({ALPHAS[best]:g} × 평균 고윳값): 격자를 넓혀야 합니다")
    return best


def cross_validate(x, rows, item_of_pair, items, log) -> dict:
    """FOLDS-fold cross-validation over the train items (pairs grouped by item). Returns the alpha table, the
    chosen alpha and the held-out scores at it, and those of predicting the training mean (no projector)."""
    import numpy as np
    n_items = int(item_of_pair.max()) + 1
    fold = np.array(folds_of(n_items))[item_of_pair]
    y = items[rows].astype(np.float64)
    scale = alpha_scale(x)
    sq = np.zeros(len(ALPHAS))
    held = {}
    for k in range(FOLDS):
        fit, out = fold != k, fold == k
        ridge = Ridge(x[fit], y[fit])
        for j, a in enumerate(ALPHAS):
            pred = project(x[out], *ridge.weights(a * scale))
            sq[j] += ((pred - y[out]) ** 2).sum()
            held[(k, j)] = pred
        held[(k, "mean")] = np.tile(ridge.y_mean, (int(out.sum()), 1))
    mse = sq / y.size
    best = pick(mse)
    table = [{"relative": a, "alpha": a * scale, "mse": float(m)} for a, m in zip(ALPHAS, mse)]
    log(f"교차 검증: alpha {ALPHAS[best]:g} × {scale:.4g} (held-out MSE {mse[best]:.6g})")

    def scores(key) -> dict:
        pred = np.empty_like(y)
        for k in range(FOLDS):
            pred[fold == k] = held[(k, key)]
        per_item = np.zeros((n_items, y.shape[1]))
        np.add.at(per_item, item_of_pair, pred)
        per_item /= np.bincount(item_of_pair, minlength=n_items)[:, None]
        item_rows = np.zeros(n_items, dtype=int)
        item_rows[item_of_pair] = rows
        return {"mse": float(((pred - y) ** 2).mean()), "cosinePair": float(cosine(pred, y).mean()),
                "cosineItemMean": float(cosine(per_item, items[item_rows]).mean()),
                "normRatio": float(np.linalg.norm(pred, axis=1).mean() / np.linalg.norm(y, axis=1).mean()),
                "retrievalItemMean": retrieval(per_item, item_rows, items)}
    return {"folds": FOLDS, "seed": SEED, "scale": scale, "grid": table, "best": table[best],
            "heldOut": scores(best), "meanOnly": scores("mean")}


# ---------------------------------------------------------------- export

def write_files(folder: Path, photo: Photo, projected: dict, w, b, alpha: float, settings: me.Settings):
    import numpy as np
    folder.mkdir()
    for name, vectors in projected.items():
        np.ascontiguousarray(vectors, dtype="<f4").tofile(folder / f"eval_{name}.f32")
    ids = "".join(i + "\n" for i in photo.eval_ids)
    (folder / IDS).write_text(ids, encoding="utf-8", newline="\n")
    avg = average_name(photo.runs)
    if avg:
        (folder / f"eval_{avg}_ids.txt").write_text(ids, encoding="utf-8", newline="\n")
    encoder ={k: getattr(settings, k) for k in me.CONFIG_KEYS if k not in ("batch_size", "source")}
    np.savez(folder / WEIGHTS, w=w.astype(np.float32), b=b.astype(np.float32), alpha=np.array(alpha),
             encoder=np.array(json.dumps(encoder, ensure_ascii=False)))


def check(folder: Path, photo: Photo, eval_x: dict, log) -> dict:
    """The written vectors (the runs' average too) against the weights file on the encoder vectors."""
    import numpy as np
    with np.load(folder / WEIGHTS) as z:
        w, b = z["w"], z["b"]
    expected = {name: project(x, w, b) for name, x in eval_x.items()}
    avg = average_name(photo.runs)
    if avg:
        expected[avg] = np.mean([expected[r] for r in photo.runs], axis=0)
    diff = 0.0
    for name, vectors in expected.items():
        written = ee.read_vectors(folder / f"eval_{name}.f32", len(photo.eval_ids))
        diff = max(diff, float(np.abs(written - vectors).max()))
    log(f"확인: 가중치 파일로 다시 계산한 벡터와의 차이 최대 {diff:.2e}")
    if diff > TOLERANCE:
        raise mp.TrackingError(f"가중치 파일로 계산한 벡터가 내보낸 벡터와 다릅니다 (최대 차이 {diff:.2e})")
    return {"fromWeights": {"maxAbsDiff": diff, "tolerance": TOLERANCE}}


def manifest(run: Path, meta: dict, photo: Photo, w, cv: dict, settings: me.Settings, vectors_hash: str,
             known_items: set, checks: dict, hashes: dict) -> dict:
    git = mp.git_info()
    dim, dim_in = w.shape
    files = {name: f"eval_{name}.f32" for name in photo.runs}
    avg = average_name(photo.runs)
    average = None if avg is None else {
        "file": f"eval_{avg}.f32", "ids": f"eval_{avg}_ids.txt", "of": photo.runs,
        "note": ("runs 벡터 파일들의 행별 평균. 투영이 선형이라 회분별 글 벡터를 평균 내어 투영한 것과 같다."
                 " ids 파일은 eval_ids.txt와 줄이 같다")}
    return {
        "modelVersion": run.name,
        "dataset": meta["domain"],
        "createdAt": mp.now(),
        "vector": "평가 상품 사진 글을 투영한 벡터. export/item_emb.f32(학습된 상품 벡터)와 같은 공간",
        "method": (f"x = 사진 글의 {settings.model} {settings.pooling} 벡터({dim_in}차원, 정규화 "
                   f"{'함' if settings.normalize else '안 함'}, 최대 {settings.max_length}토큰; 학습 임베딩과 같은 설정). "
                   f"v = W·x + b ({dim}차원). W, b는 train 사진 글 하나와 그 상품의 학습 벡터를 한 쌍으로 한 ridge 회귀"
                   f" (alpha {cv['best']['alpha']:.6g}). alpha는 train 상품을 {FOLDS}묶음으로 나눈 교차 검증에서 골랐고"
                   " (한 상품의 글은 한 묶음), 그 뒤 train 전체로 다시 맞춤. eval 글은 그 다음에 투영만 함"),
        "normalized": False,
        "score": "dot",
        "scoreNote": ("학습 벡터와 같은 공간이라 export/user_emb.f32와 내적하면 모델 점수처럼, export/item_emb.f32와 코사인을"
                      " 재면 상품끼리 비교처럼 쓸 수 있다. ridge 회귀는 예측을 평균 쪽으로 줄여 벡터 길이가 실제 상품보다"
                      " 짧다 (crossValidation.heldOut.normRatio). 그래서 실제 상품 벡터와 한 줄로 섞어 내적으로 순위를"
                      " 매기면 투영한 상품이 불리하다"),
        "dtype": "float32", "byteOrder": "little", "layout": "row-major", "dim": dim,
        "eval": {"ids": IDS, "rows": len(photo.eval_ids), "runs": files, "average": average,
                 "idsNote": "ids 파일의 n번째 줄이 각 벡터 파일 n번째 행의 item_id다 (사진 글 폴더의 eval_ids.txt와 같음)",
                 "inModel": sum(i in known_items for i in photo.eval_ids)},
        "projection": {"weights": WEIGHTS, "formula": "v = w · x + b  (x = 인코더 벡터, 정규화하지 않음)",
                       "shapes": {"w": [dim, dim_in], "b": [dim]}, "alpha": cv["best"]["alpha"],
                       "encoder": {k: getattr(settings, k) for k in me.CONFIG_KEYS if k not in ("batch_size", "source")}},
        "fit": {"trainItems": len(photo.train_ids), "runs": photo.runs, "trainPairs": len(photo.train_ids) * len(photo.runs),
                "target": "export/item_emb.f32", "targetSha256": vectors_hash,
                "excludedItems": len(photo.excluded), "evalUse": "투영만 (학습, alpha 고르기, 교차 검증에 쓰지 않음)"},
        "crossValidation": {**cv, "note": ("held-out = 교차 검증에서 빠진 묶음의 쌍. cosineItemMean과 retrievalItemMean은 한 상품의"
                                           " 글 투영들을 평균한 벡터 기준. retrieval은 그 벡터와 코사인이 가장 가까운 순서로 학습"
                                           " 모델의 모든 상품을 줄 세웠을 때 자기 상품의 순위. meanOnly = 투영기 없이 학습 묶음의"
                                           " 평균 벡터만 내놓았을 때")},
        "photo": {"folder": photo.folder.as_posix(), "sha256": photo.hashes},
        "source": {"run": f"data/{meta['domain']}/train/{run.name}", "prepVersion": meta["prep_version"],
                   "profileVersion": meta["profile_version"], "embedding": meta["embedding"],
                   "config": meta["config_file"], "bestEpoch": meta["best_epoch"],
                   "trainGitCommit": meta["env"]["git_commit"]},
        "export": {"tool": "tools/fit_photo_projector.py", "gitCommit": git["git_commit"], "gitDirty": git["git_dirty"]},
        "check": checks,
        "sha256": hashes,
    }


def export(run: Path, photo_dir: Path, device: str, log=print) -> Path:
    """Write <run>/export_photo/ (see the module docstring). Returns the folder."""
    import numpy as np
    meta = ee.read_run(run)
    out, tmp = run / OUT, run / f".{OUT}.tmp"
    if out.exists():
        raise ee.UsageError(f"이미 내보냈습니다: {out} (다시 만들려면 폴더를 직접 지우세요)")
    settings = encoder_settings(run, meta)
    item_ids, items, vectors_hash = read_export(run)
    row_of = {i: r for r, i in enumerate(item_ids)}
    photo = read_photo(photo_dir, set(row_of))
    log(f"사진 글: train {len(photo.train_ids):,}개, eval {len(photo.eval_ids):,}개, 회분 {photo.runs}")

    # train only: pairs (run, item) in run-major order
    texts = [t for r in photo.runs for t in photo.train_texts[r]]
    item_of_pair = np.tile(np.arange(len(photo.train_ids)), len(photo.runs))
    rows = np.array([row_of[i] for i in photo.train_ids])[item_of_pair]
    x = encode_texts(settings, texts, device, log)
    cv = cross_validate(x, rows, item_of_pair, items, log)
    w, b = (a.astype(np.float32) for a in Ridge(x, items[rows]).weights(cv["best"]["alpha"]))   # as written

    # eval: encoded and projected with the fitted w, b only
    eval_x = {r: encode_texts(settings, photo.eval_texts[r], device, log) for r in photo.runs}
    projected = {r: project(x_r, w, b) for r, x_r in eval_x.items()}
    avg = average_name(photo.runs)
    if avg:
        projected[avg] = np.mean([projected[r] for r in photo.runs], axis=0)

    names = [f"eval_{name}.f32" for name in projected] + [IDS, WEIGHTS] + ([f"eval_{avg}_ids.txt"] if avg else [])
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        write_files(tmp, photo, projected, w, b, cv["best"]["alpha"], settings)
        checks = check(tmp, photo, eval_x, log)
        hashes = {name: mp.file_hash(tmp / name) for name in names}
        doc = manifest(run, meta, photo, w, cv, settings, vectors_hash, set(row_of), checks, hashes)
        mp.write_atomic(tmp / "manifest.json", json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
        tmp.rename(out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="fit a photo-text projector to a run's item vectors, project the eval texts")
    p.add_argument("run", type=Path, help="training run folder, e.g. data/<domain>/train/<YYYYMMDD-HHMMSS>_spike")
    p.add_argument("--photo", required=True, type=Path, help="the photo text folder (train/, eval/, id lists)")
    p.add_argument("--device", default="cuda", help="cuda or cpu (default cuda)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    try:
        import torch
        if a.device.startswith("cuda") and not torch.cuda.is_available():
            raise ee.UsageError("CUDA를 쓸 수 없습니다 (--device cpu로 실행하거나 GPU를 확인하세요)")
        out = export(a.run, a.photo, a.device)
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
