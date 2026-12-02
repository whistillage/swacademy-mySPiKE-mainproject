"""Export a trained run's final user and item vectors for a service (Step 7).

    python tools/export_embeddings.py data/<domain>/train/<run> [--device cuda] [--top 5]

A user's score for an item is the dot product of their two vectors (SPiKE.rating), the vectors train.py
evaluates: SPiKE.generate() with the run's best.pth. Writes <run>/export/:

    user_emb.f32, item_emb.f32   float32, little-endian, row-major [rows, dim], no header
    user_ids.txt, item_ids.txt   line n = the original id (raw data) of row n
    sample_scores.csv            3 users (few, middle, many train items) x their top items, with scores
    manifest.json                the format, the run it came from, the check below, file hashes

Before exporting, the run's inputs must still have the hashes in its meta.json. After writing, the files are
read back and the test Recall / NDCG are computed again from them (train.evaluate); they must match the
run's meta.json. Only then does export/ appear, so an export/ folder is always a checked one. Reads the rest.

Exit codes: 0 done, 2 usage error (not a finished run, export/ already there, no GPU), 3 tracking error
(the inputs changed since training, the files do not give the run's scores).

Needs requirements-gpu.txt (as train.py).
"""

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import make_profiles as mp  # noqa: E402
import train as tr  # noqa: E402

TOLERANCE = 1e-4                        # largest |test metric from the files - test metric in meta.json|
SAMPLE_QUANTILES = (0.1, 0.5, 0.9)      # sample users: few, middle, many train items
FILES = ("user_emb.f32", "item_emb.f32", "user_ids.txt", "item_ids.txt", "sample_scores.csv")


class UsageError(Exception):
    pass


def read_run(run: Path) -> dict:
    """The run's meta.json; the run must be finished and have its best.pth."""
    if not (run / "meta.json").is_file():
        raise UsageError(f"학습 실행 폴더가 아니거나 meta.json이 없습니다: {run}")
    meta = tr.read_json(run / "meta.json")
    if meta.get("status") != "done" or not (run / "best.pth").is_file():
        raise UsageError(f"끝난 학습이 아닙니다 (status {meta.get('status')}, best.pth 있음 "
                         f"{(run / 'best.pth').is_file()}): {run}")
    return meta


def load_inputs(run: Path, meta: dict):
    """The run's input folders, checked as train.py checks them and against the hashes the run recorded."""
    inputs = tr.find_inputs(run.parent.parent, meta["profile_version"], meta["embedding"])
    hashes = tr.check_records(inputs)
    changed = sorted(k for k in set(hashes) | set(meta["inputs"]) if hashes.get(k) != meta["inputs"].get(k))
    if inputs.prep_version != meta["prep_version"] or changed:
        raise mp.TrackingError(f"학습 이후 입력이 바뀌었습니다: prep {meta['prep_version']} -> {inputs.prep_version}, "
                               f"해시가 다른 것 {changed}")
    return inputs


def read_list(file: Path, idx_column: str, n: int) -> list:
    """prep user_list.csv / item_list.csv rows in index order; the indexes must be 0 .. n-1."""
    with open(file, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    by_idx = {int(r[idx_column]): r for r in rows}
    if len(rows) != n or sorted(by_idx) != list(range(n)):
        raise mp.TrackingError(f"{file}의 {idx_column}가 0부터 {n:,}개가 아닙니다")
    return [by_idx[i] for i in range(n)]


def final_vectors(run: Path, meta: dict, data, device: str):
    """SPiKE.generate() with best.pth: (users [n_users, dim], items [n_items, dim]) as float32 numpy."""
    import torch
    from spike_model import SPiKE

    model = SPiKE({**meta["config"], **data.counts, "device": device}, data).to(device)
    model.load_state_dict(torch.load(run / "best.pth", map_location=device))
    model.eval()
    with torch.no_grad():
        users, items = model.generate()
    return users.cpu().numpy(), items.cpu().numpy()


def read_vectors(file: Path, rows: int):
    import numpy as np
    flat = np.fromfile(file, dtype="<f4")
    if flat.size % rows:
        raise mp.TrackingError(f"{file.name}의 크기가 {rows:,}행으로 나누어지지 않습니다")
    return flat.reshape(rows, -1)


class FileScores:
    """train.evaluate's model interface over vectors read back from the export files."""

    def __init__(self, users, items, device: str):
        import torch
        self.users, self.items = torch.from_numpy(users).to(device), torch.from_numpy(items).to(device)

    def eval(self):
        pass

    def generate(self):
        return self.users, self.items

    def rating(self, u, i):
        return u @ i.t()


def metrics_from_files(users, items, data, meta: dict, device: str) -> dict:
    """Test Recall / NDCG of the run (its topk), as train.py computes them, from the given vectors."""
    import torch.utils.data as tud
    topk = meta["config"]["topk"]
    loader = tud.DataLoader(tr.EvalDataset(*data.test_set), batch_size=meta["config"]["eval_batch_size"], shuffle=False)
    return tr.metric_values(tr.evaluate(FileScores(users, items, device), loader, topk, device), topk)


def sample_users(data) -> list:
    """Users at the 10%, 50% and 90% points of the train item counts (ties broken by user index)."""
    n = data.counts["user_num"]
    order = sorted(range(n), key=lambda u: (len(set(data.train_user_dict.get(u, []))), u))
    return list(dict.fromkeys(order[round(q * (n - 1))] for q in SAMPLE_QUANTILES))


def bought(data, u: int) -> set:
    """Every item the user bought in the data: train, valid and test."""
    return {*data.train_user_dict.get(u, []), *data.valid_set[0].get(u, []), *data.test_set[0].get(u, [])}


def sample_rows(users, items, data, user_list: list, item_list: list, top: int) -> list:
    """Each sample user's top items by score, from the exported float32 vectors (scores in float64),
    leaving out the items the user bought."""
    import numpy as np
    rows = []
    for u in sample_users(data):
        scores = items.astype(np.float64) @ users[u].astype(np.float64)
        scores[sorted(bought(data, u))] = -np.inf
        best = [i for i in np.argsort(-scores, kind="stable")[:top] if np.isfinite(scores[i])]
        for rank, i in enumerate(best, 1):
            rows.append({"user_id": user_list[u]["user_id"], "user_row": u,
                         "user_train_items": len(set(data.train_user_dict.get(u, []))), "rank": rank,
                         "item_id": item_list[i]["item_id"], "item_row": int(i), "score": f"{scores[i]:.6f}",
                         "item_name": item_list[i].get("name", "")})
    return rows


def write_files(folder: Path, users, items, user_list: list, item_list: list, samples: list):
    import numpy as np
    folder.mkdir()
    for name, vectors in (("user_emb.f32", users), ("item_emb.f32", items)):
        np.ascontiguousarray(vectors, dtype="<f4").tofile(folder / name)
    for name, rows, column in (("user_ids.txt", user_list, "user_id"), ("item_ids.txt", item_list, "item_id")):
        (folder / name).write_text("".join(r[column] + "\n" for r in rows), encoding="utf-8", newline="\n")
    with open(folder / "sample_scores.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(samples[0]) if samples else ["user_id"], lineterminator="\n")
        w.writeheader()
        w.writerows(samples)


def manifest(run: Path, meta: dict, dim: int, n_users: int, n_items: int, top: int, check: dict, hashes: dict) -> dict:
    git = mp.git_info()
    return {
        "modelVersion": run.name,
        "dataset": meta["domain"],
        "createdAt": mp.now(),
        "score": "dot",
        "scoreNote": "점수 = 사용자 벡터 · 상품 벡터 (내적). 클수록 추천한다. 벡터는 정규화하지 않았다 (코사인이 아니다)",
        "normalized": False,
        "dtype": "float32", "byteOrder": "little", "layout": "row-major", "dim": dim,
        "users": {"vectors": "user_emb.f32", "ids": "user_ids.txt", "rows": n_users},
        "items": {"vectors": "item_emb.f32", "ids": "item_ids.txt", "rows": n_items},
        "idsNote": "ids 파일의 n번째 줄이 벡터 파일 n번째 행의 원래 ID다 (원본 데이터의 user_id, item_id)",
        "sample": {"file": "sample_scores.csv", "users": "train 상품 수가 적은·중간·많은 사용자 3명 (10%, 50%, 90% 지점)",
                   "top": top, "excluded": "그 사용자가 데이터(train, valid, test)에서 산 상품",
                   "scoreNote": "float32 벡터를 float64로 내적한 값"},
        "source": {"run": f"data/{meta['domain']}/train/{run.name}", "prepVersion": meta["prep_version"],
                   "profileVersion": meta["profile_version"], "embedding": meta["embedding"],
                   "config": meta["config_file"], "bestEpoch": meta["best_epoch"],
                   "trainGitCommit": meta["env"]["git_commit"], "test": meta["test"]},
        "export": {"tool": "tools/export_embeddings.py", "gitCommit": git["git_commit"], "gitDirty": git["git_dirty"]},
        "check": {"testFromFiles": check["files"], "maxAbsDiff": check["diff"], "tolerance": TOLERANCE},
        "sha256": hashes,
    }


def export(run: Path, device: str, top: int, log=print) -> Path:
    """Write <run>/export/ (see the module docstring). Returns the folder."""
    meta = read_run(run)
    out, tmp = run / "export", run / ".export.tmp"
    if out.exists():
        raise UsageError(f"이미 내보냈습니다: {out} (다시 만들려면 폴더를 직접 지우세요)")
    inputs = load_inputs(run, meta)
    data = tr.load_data(inputs, device)
    n_users, n_items = data.counts["user_num"], data.counts["item_num"]
    user_list = read_list(inputs.prep_dir / "user_list.csv", "user_idx", n_users)
    item_list = read_list(inputs.prep_dir / "item_list.csv", "item_idx", n_items)
    users, items = final_vectors(run, meta, data, device)
    log(f"벡터: 사용자 {users.shape}, 상품 {items.shape}")

    shutil.rmtree(tmp, ignore_errors=True)
    try:
        samples = sample_rows(users, items, data, user_list, item_list, top)
        write_files(tmp, users, items, user_list, item_list, samples)
        back_users, back_items = read_vectors(tmp / "user_emb.f32", n_users), read_vectors(tmp / "item_emb.f32", n_items)
        files = metrics_from_files(back_users, back_items, data, meta, device)
        diff = max(abs(files[k] - meta["test"][k]) for k in meta["test"])
        log(f"확인: 파일로 다시 계산한 test와 meta.json의 차이 최대 {diff:.2e}")
        if diff > TOLERANCE:
            raise mp.TrackingError(f"내보낸 벡터로 계산한 test 점수가 meta.json과 다릅니다 (최대 차이 {diff:.2e}): "
                                   f"{files} / {meta['test']}")
        hashes = {name: mp.file_hash(tmp / name) for name in FILES}
        doc = manifest(run, meta, users.shape[1], n_users, n_items, top, {"files": files, "diff": diff}, hashes)
        mp.write_atomic(tmp / "manifest.json", json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
        tmp.rename(out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="export a training run's final user and item vectors")
    p.add_argument("run", type=Path, help="training run folder, e.g. data/<domain>/train/<YYYYMMDD-HHMMSS>_spike")
    p.add_argument("--device", default="cuda", help="cuda or cpu (default cuda)")
    p.add_argument("--top", type=int, default=5, help="items per sample user (default 5)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    try:
        import torch
        if a.top < 1:
            raise UsageError(f"--top은 1 이상이어야 합니다: {a.top}")
        if a.device.startswith("cuda") and not torch.cuda.is_available():
            raise UsageError("CUDA를 쓸 수 없습니다 (--device cpu로 실행하거나 GPU를 확인하세요)")
        out = export(a.run, a.device, a.top)
    except (UsageError, ValueError) as e:
        print(f"오류: {e}")
        return 2
    except mp.TrackingError as e:
        print(f"추적 오류: {e}")
        return 3
    print(f"완료: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
