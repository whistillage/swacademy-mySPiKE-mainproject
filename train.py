"""Train and evaluate SPiKE with the SPiKE authors' training procedure (training design v1.0; NOTICE.md).

    python train.py data/<domain> --profile <profile version> --embedding <encoder> --config configs/train/<name>.json

    e.g. python train.py data/book --profile v1_qwen3-4b --embedding simcse-roberta-large --config configs/train/spike.json

Reads prep/<prep version>/ (train, valid, test, kg.csv; the version comes from the profile meta.json),
profile/<profile version>/meta.json and profile/<profile version>/emb/<encoder>/ (design chapter 4). Before
training it checks that the embeddings were made from this profile and the profile from this prep
(design 4.4). The best epoch is picked on valid; test is evaluated once with the best parameters, leaving
out the user's train and valid items (design chapter 5). Output: data/<domain>/train/<YYYYMMDD-HHMMSS>_<config
name>/ (design 6.1).

Source: the authors' spike/main.py, config/configurator.py, data_utils/data_handler_kg.py,
data_utils/datasets_kg.py, trainer/trainer.py (Trainer), trainer/metrics.py and trainer/logger.py (Apache
License 2.0, LICENSE-SPiKE.txt); the model is in spike_model.py. NOTICE.md lists what changed. Reading the
data, sampling negatives and evaluating keep the authors' order of operations, so random numbers are drawn
in the same order and the losses come out the same.

Output folder: meta.json (inputs and their hashes, config, environment, status, best epoch, valid and test
results), train.log (loss per epoch, evaluations), best.pth (best model parameters),
tensorboard/.

Options of the vehicle_market rolling evaluation (its design 5.2 - 5.6), config keys left at their defaults
otherwise: valid candidates (the best epoch picked on a candidates file, --candidates), valid none (a fixed
number of epochs, the last model kept as best.pth), kg false (no knowledge graph), history_days (only recent
train pairs). With --candidates the kept model's score of each candidate goes to scores.csv
(target_id,user_id,item_id,score).

Exit codes: 0 success, 2 config error (command line, config file, missing folder, no GPU), 3 tracking error
(the input records do not match each other or the files).

Needs requirements-gpu.txt (torch, torch_geometric, torch_scatter, scipy, tensorboard) and Python 3.10+.
"""

import argparse
import csv
import io
import json
import platform
import random
import sys
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.utils.data as tud

from make_embeddings import device_name, package_version
from make_profiles import METHOD_NAME, TrackingError, file_hash, git_info, now, type_ok, write_atomic


# ---------------------------------------------------------------- config file (design 3.3)

# The authors' spike.yml values, flattened. Every key is required; unknown keys are an error. Settings of
# the authors' file that nothing reads (model.node_dropout, model.mae_coef, the tune section) or that only
# chose fixed behaviour (optimizer adam, pairwise loss, recall/ndcg, early stop, ...) are not keys.
CONFIG_KEYS = {
    "seed": int,                 # train.seed
    "lr": float,                 # optimizer.lr (Adam)
    "weight_decay": float,       # optimizer.weight_decay
    "epochs": int,               # train.epoch: most epochs
    "batch_size": int,           # train.batch_size
    "eval_step": int,            # train.test_step: evaluate every eval_step epochs (epoch 0 included)
    "patience": int,             # train.patience: stop after this many evaluations without a better score
    "topk": list,                # test.k: K of Recall@K / NDCG@K; Recall at the first K picks the best epoch
    "eval_batch_size": int,      # test.batch_size: users per evaluation batch
    "layer_num": int,            # model: GNN layers
    "embedding_size": int,
    "decay_weight": float,       # L2 weight of the BPR loss
    "node_dropout_rate": float,  # share of KG and user-item edges dropped at each step
    "mess_dropout": bool,
    "mess_dropout_rate": float,
    "text_rho": float,           # weight of the text vectors added to the graph embeddings
    "align_coef": float,         # weight of the profile-graph alignment loss
    "anchor_ratio": float,       # share of nodes sampled as anchors for the alignment loss
    "num_repeat": int,           # anchor samplings per step
    "mae_msize": int,            # KG edges masked by attention at each step (needs at least that many edges)
    # vehicle_market rolling design 5.2 - 5.5. Each has a value that keeps the authors' procedure
    # (OPTION_DEFAULTS); a run records them only when they differ from it, so older records stay comparable
    "valid": str,                # split: valid.txt picks the best epoch and test.txt is scored once (the authors');
                                 # candidates: the targets of the --candidates file, ranked among their candidates
                                 # (design 5.2); none: exactly `epochs` epochs, the last model kept (5.3)
    "kg": bool,                  # false: no knowledge graph, and its aux nodes left out of the model (5.4)
    "history_days": int,         # train pairs with a review within this many days of the latest review; 0 all (5.5)
}
AT_LEAST_0 = ("weight_decay", "decay_weight", "text_rho", "align_coef", "history_days")
AT_LEAST_1 = ("epochs", "batch_size", "eval_step", "patience", "eval_batch_size", "layer_num", "num_repeat",
              "mae_msize")
RATES = ("node_dropout_rate", "mess_dropout_rate")     # 0 <= rate < 1
VALID_MODES = ("split", "candidates", "none")
OPTION_DEFAULTS = {"valid": "split", "kg": True, "history_days": 0}
DAY = 86400              # seconds; history_days counts in days of the review timestamps (Unix seconds)


def option(cfg, key: str):
    """A rolling-design option of a config, or of a run record that left it out at its default."""
    return (cfg or {}).get(key, OPTION_DEFAULTS[key])


def recorded_config(cfg: dict) -> dict:
    """The config as a run records it: the options at their defaults left out (as before they existed)."""
    return {k: v for k, v in cfg.items() if not (k in OPTION_DEFAULTS and v == OPTION_DEFAULTS[k])}


def load_config(path: Path) -> dict:
    """Read and check a training config file. Raises ValueError with a message for the user."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        raise ValueError(f"설정 파일이 없습니다: {path}") from None
    except json.JSONDecodeError as e:
        raise ValueError(f"설정 파일이 올바른 JSON이 아닙니다: {path} ({e})") from None
    if not isinstance(data, dict):
        raise ValueError(f"설정 파일은 JSON 객체여야 합니다: {path}")
    unknown = sorted(set(data) - set(CONFIG_KEYS))
    missing = [k for k in CONFIG_KEYS if k not in data]
    if unknown:
        raise ValueError(f"설정 파일에 알 수 없는 키가 있습니다: {', '.join(unknown)}")
    if missing:
        raise ValueError(f"설정 파일에 빠진 키가 있습니다: {', '.join(missing)}")
    for key, typ in CONFIG_KEYS.items():
        if not type_ok(data[key], typ):
            raise ValueError(f"설정 키 {key}의 값은 {typ.__name__}이어야 합니다: {data[key]!r}")
    data = {k: float(v) if CONFIG_KEYS[k] is float else v for k, v in data.items()}

    if data["lr"] <= 0:
        raise ValueError(f"설정 키 lr의 값은 0보다 커야 합니다: {data['lr']}")
    for low, keys in ((0, AT_LEAST_0), (1, AT_LEAST_1)):
        for key in keys:
            if data[key] < low:
                raise ValueError(f"설정 키 {key}의 값은 {low} 이상이어야 합니다: {data[key]}")
    for key in RATES:
        if not 0 <= data[key] < 1:
            raise ValueError(f"설정 키 {key}의 값은 0 이상 1 미만이어야 합니다: {data[key]}")
    if data["valid"] not in VALID_MODES:
        raise ValueError(f"설정 키 valid는 {', '.join(VALID_MODES)} 중 하나여야 합니다: {data['valid']!r}")
    if not 0 < data["anchor_ratio"] <= 1:
        raise ValueError(f"설정 키 anchor_ratio의 값은 0보다 크고 1 이하여야 합니다: {data['anchor_ratio']}")
    if data["embedding_size"] < 2 or data["embedding_size"] % 2:
        raise ValueError(f"설정 키 embedding_size는 2 이상의 짝수여야 합니다 (attention head 2개): "
                         f"{data['embedding_size']}")
    topk = data["topk"]
    if not topk or not all(type_ok(k, int) and k >= 1 for k in topk):
        raise ValueError(f"설정 키 topk는 1 이상의 정수 목록이어야 합니다: {topk!r}")
    return data


def init_seed(seed: int):
    """The authors' init_seed. (Their trainer module imports `from numpy import random`, so their
    random.seed(seed) seeds numpy; Python's random module is seeded here as well, though the training
    never uses it.)"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# ---------------------------------------------------------------- datasets (authors' datasets_kg.py)

class TrainDataset(tud.Dataset):
    """(user, positive item, negative item) for every train pair; negatives are drawn again each epoch."""

    def __init__(self, train_cf_pairs, train_user_dict, item_num):
        self.train_cf_pairs = train_cf_pairs
        self.train_user_dict = train_user_dict
        self.item_num = item_num

    def sample_negs(self):
        self.negs = np.zeros(len(self.train_cf_pairs), dtype=np.int32)
        for i in range(len(self.train_cf_pairs)):
            u = self.train_cf_pairs[i][0]
            while True:
                neg_i = np.random.randint(self.item_num)
                if neg_i not in self.train_user_dict[u]:
                    break
            self.negs[i] = neg_i

    def __len__(self):
        return len(self.train_cf_pairs)

    def __getitem__(self, idx):
        return self.train_cf_pairs[idx][0], self.train_cf_pairs[idx][1], self.negs[idx]


class EvalDataset(tud.Dataset):
    """Users to evaluate: user_pos_lists are the answers, user_history_lists the items left out of the
    ranking."""

    def __init__(self, user_pos_lists, user_history_lists):
        self.user_pos_lists = user_pos_lists
        self.test_users = np.array(list(user_pos_lists.keys()))
        self.user_history_lists = user_history_lists

    def __len__(self):
        return len(self.test_users)

    def __getitem__(self, idx):
        return self.test_users[idx]


# ---------------------------------------------------------------- data (authors' data_handler_kg.py)

@dataclass
class Data:
    """What the model and the training loop need."""
    counts: dict              # user_num, item_num, entity_num, node_num, relation_num
    text_user_emb: torch.Tensor
    text_entity_emb: torch.Tensor   # items, then the other KG entities
    ui_mat: sp.coo_matrix           # train pairs, users x items
    kg_edges: np.ndarray            # [head, tail, relation] rows, both directions
    train_cf: np.ndarray            # [user, item] train pairs
    train_user_dict: dict
    valid_set: tuple                # (answers, items left out of the ranking); picks the best epoch
    test_set: tuple
    notes: dict = field(default_factory=dict)   # what the rolling-design options did, for the run record


def read_cf(file_name) -> np.ndarray:
    """<user> <item> <item> ... per line -> [user, item] rows (an item listed twice counts once)."""
    inter_mat = list()
    lines = open(file_name, "r").readlines()
    for l in lines:
        tmps = l.strip()
        inters = [int(i) for i in tmps.split(" ")]
        u_id, pos_ids = inters[0], inters[1:]
        pos_ids = list(set(pos_ids))
        for i_id in pos_ids:
            inter_mat.append([u_id, i_id])
    return np.array(inter_mat)


def user_dict(cf: np.ndarray) -> dict:
    d = defaultdict(list)
    for u_id, i_id in cf:
        d[int(u_id)].append(int(i_id))
    return d


def full_kg(can_triplets_np: np.ndarray) -> np.ndarray:
    """The authors' _read_triplets on [head, relation, tail] rows: duplicates dropped, an inverse relation
    added for every relation, relation 0 left for 'interact'."""
    can_triplets_np = np.unique(can_triplets_np, axis=0)
    # get triplets with inverse direction like <entity, is-aspect-of, item>
    inv_triplets_np = can_triplets_np.copy()
    inv_triplets_np[:, 0] = can_triplets_np[:, 2]
    inv_triplets_np[:, 2] = can_triplets_np[:, 0]
    inv_triplets_np[:, 1] = can_triplets_np[:, 1] + max(can_triplets_np[:, 1]) + 1
    # consider two additional relations --- 'interact' and 'be interacted'
    can_triplets_np[:, 1] = can_triplets_np[:, 1] + 1
    inv_triplets_np[:, 1] = inv_triplets_np[:, 1] + 1
    return np.concatenate((can_triplets_np, inv_triplets_np), axis=0)


def sorted_vectors(npz_path) -> np.ndarray:
    """An embeddings .npz: rows put in the order of their ids as integers."""
    npz = np.load(npz_path)
    ids = sorted(range(len(npz["ids"])), key=lambda i: int(npz["ids"][i]))
    return npz["embeddings"][ids]


def ui_matrix(train_cf: np.ndarray, n_users: int, n_items: int) -> sp.coo_matrix:
    cf_edges = np.array([[u_id, i_id] for u_id, i_id in train_cf])
    vals = [1.] * len(cf_edges)
    return sp.coo_matrix((vals, (cf_edges[:, 0], cf_edges[:, 1])), shape=(n_users, n_items))


# ---------------------------------------------------------------- our data layout (design chapter 4)

NPZ_FILES = ("item_embeddings.npz", "aux_embeddings.npz", "user_embeddings.npz")


@dataclass(frozen=True)
class Inputs:
    """The three folders a run reads. prep_version comes from the profile meta.json (design 3.3)."""
    domain_dir: Path
    profile_version: str
    embedding: str
    prep_version: str

    @property
    def prep_dir(self) -> Path:
        return self.domain_dir / "prep" / self.prep_version

    @property
    def profile_dir(self) -> Path:
        return self.domain_dir / "profile" / self.profile_version

    @property
    def emb_dir(self) -> Path:
        return self.profile_dir / "emb" / self.embedding


def read_json(file: Path) -> dict:
    with open(file, encoding="utf-8") as f:
        return json.load(f)


def find_inputs(domain_dir: Path, profile_version: str, embedding: str) -> Inputs:
    """The folders, each with its meta.json. Raises ValueError (a config error) when one is missing."""
    profile_dir = domain_dir / "profile" / profile_version
    emb_dir = profile_dir / "emb" / embedding
    for name, folder in (("프로필", profile_dir), ("임베딩", emb_dir)):
        if not (folder / "meta.json").is_file():
            raise ValueError(f"{name} 폴더가 없거나 meta.json이 없습니다: {folder}")
    prep_version = read_json(profile_dir / "meta.json").get("prep_version")
    if not isinstance(prep_version, str):
        raise TrackingError(f"{profile_dir / 'meta.json'}에 prep_version이 없습니다")
    inputs = Inputs(domain_dir, profile_version, embedding, prep_version)
    if not (inputs.prep_dir / "meta.json").is_file():
        raise ValueError(f"prep 폴더가 없거나 meta.json이 없습니다: {inputs.prep_dir} (프로필의 prep_version)")
    return inputs


def check_records(inputs: Inputs) -> dict:
    """Design 4.4: the embeddings are finished and unchanged, made from this profile, which was made from
    this prep. Raises TrackingError listing every mismatch. Returns the hashes of what the run reads."""
    emb_meta = read_json(inputs.emb_dir / "meta.json")
    profile_meta = read_json(inputs.profile_dir / "meta.json")
    hashes = {"prep/meta.json": file_hash(inputs.prep_dir / "meta.json"),
              "profile/meta.json": file_hash(inputs.profile_dir / "meta.json"),
              "emb/meta.json": file_hash(inputs.emb_dir / "meta.json")}
    problems = []
    if emb_meta.get("status") != "done":
        problems.append(f"임베딩이 완료되지 않았습니다 ({inputs.emb_dir / 'meta.json'})")
    for name in NPZ_FILES:
        file = inputs.emb_dir / name
        if not file.is_file():
            problems.append(f"임베딩 파일이 없습니다: {file}")
            continue
        hashes[f"emb/{name}"] = file_hash(file)
        if emb_meta.get("outputs", {}).get(name) != hashes[f"emb/{name}"]:
            problems.append(f"{name}이 임베딩 기록 이후 바뀌었습니다")
    if emb_meta.get("inputs", {}).get("meta.json") != hashes["profile/meta.json"]:
        problems.append("임베딩이 지금의 프로필 meta.json으로 만든 것이 아닙니다 (프로필이 바뀌었으면 임베딩을 다시 만드세요)")
    if profile_meta.get("prep_meta_sha256") != hashes["prep/meta.json"]:
        problems.append("프로필이 지금의 prep meta.json으로 만든 것이 아닙니다")
    if problems:
        raise TrackingError("입력 기록이 서로 맞지 않습니다:\n  - " + "\n  - ".join(problems))
    return hashes


def checked_vectors(npz_path: Path, first: int, count: int) -> np.ndarray:
    """An embeddings .npz whose ids must be first, first + 1, ..., first + count - 1 (design 4.4)."""
    npz = np.load(npz_path)
    ids = [int(i) for i in npz["ids"]]
    if sorted(ids) != list(range(first, first + count)):
        raise TrackingError(f"{npz_path.name}의 번호가 prep과 맞지 않습니다: {first}부터 {count:,}개여야 합니다 "
                            f"(지금 {len(ids):,}개, {min(ids, default=None)} ~ {max(ids, default=None)})")
    return sorted_vectors(npz_path)


def read_kg_csv(file: Path) -> np.ndarray:
    """prep kg.csv (head,relation,tail with a header) -> int32 [head, relation, tail] rows, the authors'
    kg_final.txt numbering (design 4.2)."""
    with open(file, encoding="utf-8", newline="") as f:
        rows = [(int(r["head"]), int(r["relation"]), int(r["tail"])) for r in csv.DictReader(f)]
    return np.array(rows, dtype=np.int32).reshape(-1, 3)


def check_range(cf: np.ndarray, name: str, n_users: int, n_items: int):
    if len(cf) and (cf[:, 0].min() < 0 or cf[:, 0].max() >= n_users or cf[:, 1].min() < 0 or cf[:, 1].max() >= n_items):
        raise TrackingError(f"{name}에 prep 개수(사용자 {n_users:,}, 아이템 {n_items:,})를 벗어난 번호가 있습니다")


def utc(ts) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def recent_pairs(prep_dir: Path, train_cf: np.ndarray, days: int) -> tuple:
    """vehicle_market rolling design 5.5: the train pairs with a review within `days` days of the latest
    review of any train pair (later than that moment minus days), from the review timestamps of the prep's
    interactions.jsonl. Returns (the kept pairs, what was done)."""
    times = {}
    with open(prep_dir / "interactions.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                times[(row["user_idx"], row["item_idx"])] = [r.get("timestamp") for r in row["reviews"]]
    newest = []
    for u, i in train_cf:
        ts = times.get((int(u), int(i)))
        if not ts or not all(isinstance(t, (int, float)) and not isinstance(t, bool) for t in ts):
            raise TrackingError(f"prep interactions.jsonl에 학습 쌍 (사용자 {u}, 아이템 {i})의 리뷰 시각(timestamp)이 "
                                f"없어 history_days를 쓸 수 없습니다")
        newest.append(max(ts))
    newest = np.array(newest, dtype=np.float64)
    latest = newest.max()
    start = latest - days * DAY
    keep = newest > start
    if not keep.any():
        raise TrackingError(f"history_days {days}로 남는 학습 쌍이 없습니다")
    return train_cf[keep], {"days": days, "latest_review": utc(latest), "after": utc(start),
                            "pairs_kept": int(keep.sum()), "pairs_dropped": int((~keep).sum()),
                            "oldest_kept_review": utc(newest[keep].min())}


def load_data(inputs: Inputs, device: str, cfg: dict | None = None) -> Data:
    """Our layout (design chapter 4): counts from the prep meta.json (4.3), valid picks the best epoch and
    test leaves out the user's train and valid items (5.2). cfg: the run's config (or its record), for the
    rolling-design options. kg false: no KG edges, items only as entities (the aux nodes and their vectors
    left out), one relation (interact). history_days: only the recent train pairs make the graph, the
    positives and the negatives' exclusions; valid and test still leave out every train item."""
    prep = read_json(inputs.prep_dir / "meta.json")
    try:
        n_users, n_items, n_aux, n_relations = (int(prep[k]) for k in ("n_users", "n_items", "n_aux", "n_relations"))
    except (KeyError, TypeError, ValueError):
        raise TrackingError(f"{inputs.prep_dir / 'meta.json'}에 n_users, n_items, n_aux, n_relations가 없습니다") from None
    kg_on = option(cfg, "kg")
    if not kg_on:
        n_aux, n_relations = 0, 0
    counts = {"user_num": n_users, "item_num": n_items, "entity_num": n_items + n_aux,
              "node_num": n_items + n_aux + n_users, "relation_num": 2 * n_relations + 1}

    user_vec = checked_vectors(inputs.emb_dir / "user_embeddings.npz", 0, n_users)
    item_vec = checked_vectors(inputs.emb_dir / "item_embeddings.npz", 0, n_items)
    aux_vec = checked_vectors(inputs.emb_dir / "aux_embeddings.npz", n_items, n_aux) if kg_on else item_vec[:0]
    if not user_vec.shape[1] == item_vec.shape[1] == aux_vec.shape[1]:
        raise TrackingError(f"임베딩 차원이 서로 다릅니다: 사용자 {user_vec.shape[1]}, 아이템 {item_vec.shape[1]}, "
                            f"aux {aux_vec.shape[1]}")

    split = {name: read_cf(inputs.prep_dir / f"{name}.txt") for name in ("train", "valid", "test")}
    for name, cf in split.items():
        check_range(cf, f"{name}.txt", n_users, n_items)
    if option(cfg, "valid") == "split" and not len(split["valid"]):
        raise ValueError(f"{inputs.prep_dir / 'valid.txt'}가 비어 있습니다: 나누지 않은 prep은 설정 valid를 "
                         f"candidates나 none으로 학습합니다")
    if kg_on:
        kg = read_kg_csv(inputs.prep_dir / "kg.csv")
        if len(kg) == 0:
            raise TrackingError(f"{inputs.prep_dir / 'kg.csv'}에 삼중항이 없습니다")
        if kg[:, [0, 2]].min() < 0 or kg[:, [0, 2]].max() >= counts["entity_num"] or kg[:, 1].min() < 0 \
                or kg[:, 1].max() >= n_relations:
            raise TrackingError(f"kg.csv에 prep 개수(노드 {counts['entity_num']:,}, 관계 {n_relations})를 벗어난 번호가 있습니다")
        triplets = full_kg(kg)
        if int(triplets[:, 1].max()) + 1 != counts["relation_num"]:
            raise TrackingError(f"kg.csv의 관계 번호가 prep의 관계 {n_relations}개와 맞지 않습니다 (쓰지 않는 관계가 있음)")
        kg_edges = triplets[:, [0, 2, 1]]
    else:
        kg_edges = np.zeros((0, 3), dtype=np.int32)

    notes = {}
    train_cf = split["train"]
    if option(cfg, "history_days"):
        train_cf, notes["history"] = recent_pairs(inputs.prep_dir, train_cf, option(cfg, "history_days"))
    train_user_dict, valid_user_dict, test_user_dict = (user_dict(split[n]) for n in ("train", "valid", "test"))
    seen = defaultdict(list)                      # test leaves out train and valid items (design 5.2)
    for u in test_user_dict:
        seen[u] = train_user_dict[u] + valid_user_dict[u]
    used_user_dict = user_dict(train_cf) if "history" in notes else train_user_dict
    return Data(counts,
                torch.from_numpy(user_vec).to(device),
                torch.from_numpy(np.concatenate([item_vec, aux_vec], axis=0)).to(device),
                ui_matrix(train_cf, n_users, n_items), kg_edges,
                train_cf, used_user_dict,
                valid_set=(valid_user_dict, train_user_dict), test_set=(test_user_dict, seen), notes=notes)


# ---------------------------------------------------------------- evaluation (authors' metrics.py)

def label(test_data, pred_data) -> np.ndarray:
    r = []
    for i in range(len(test_data)):
        ground_true = test_data[i]
        predict_topk = pred_data[i]
        pred = list(map(lambda x: x in ground_true, predict_topk))
        r.append(np.array(pred).astype("float"))
    return np.array(r).astype("float")


def recall_sum(test_data, r, k) -> float:
    right_pred = r[:, :k].sum(1)
    recall_n = np.array([len(test_data[i]) for i in range(len(test_data))])
    return np.sum(right_pred / recall_n)


def ndcg_sum(test_data, r, k) -> float:
    pred_data = r[:, :k]
    test_matrix = np.zeros((len(pred_data), k))
    for i, items in enumerate(test_data):
        length = k if k <= len(items) else len(items)
        test_matrix[i, :length] = 1
    idcg = np.sum(test_matrix * 1. / np.log2(np.arange(2, k + 2)), axis=1)
    dcg = np.sum(pred_data * (1. / np.log2(np.arange(2, k + 2))), axis=1)
    idcg[idcg == 0.] = 1.
    ndcg = dcg / idcg
    ndcg[np.isnan(ndcg)] = 0.
    return np.sum(ndcg)


def evaluate(model, loader, topk: list, device: str) -> dict:
    """All-item ranking for every user of the loader, with the user's history items left out:
    {"recall": [@k for k in topk], "ndcg": [...]}, averaged over the users."""
    model.eval()
    result = {"recall": np.zeros(len(topk)), "ndcg": np.zeros(len(topk))}
    n_users = len(loader.dataset.test_users)
    with torch.no_grad():
        user_emb, item_emb = model.generate()
    for tem in loader:
        test_user = tem.numpy().tolist()
        batch_u = tem.long().to(device)
        with torch.no_grad():
            batch_pred = model.rating(user_emb[batch_u], item_emb)
        for i, user_idx in enumerate(test_user):                    # leave out history items
            batch_pred[i, loader.dataset.user_history_lists[user_idx]] = -1e8
        _, batch_rate = torch.topk(batch_pred, k=max(topk))
        ground_truth = [list(loader.dataset.user_pos_lists[u]) for u in test_user]
        r = label(ground_truth, batch_rate.cpu().numpy())
        for j, k in enumerate(topk):
            result["recall"][j] += recall_sum(ground_truth, r, k) / n_users
            result["ndcg"][j] += ndcg_sum(ground_truth, r, k) / n_users
    return result


def format_eval(result: dict, topk: list) -> str:
    return " ".join(f"{name} [" + " ".join(f"{name}@{k}: {result[name][j]:.4f}" for j, k in enumerate(topk)) + " ]"
                    for name in ("recall", "ndcg"))


# ---------------------------------------------------------------- candidates (vehicle_market rolling design 5.2, 5.6)

CANDIDATE_COLUMNS = ["user_id", "target_id", "item_id", "answer"]
SCORES_FILE = "scores.csv"


@dataclass
class Target:
    """One target of a candidates file: the model user that scores it, its candidates in file order."""
    target_id: str
    user_id: str
    user: int                 # user_idx
    item_ids: list
    items: np.ndarray         # item_idx of each candidate, -1 for an item the prep does not have
    answers: list             # 1 / 0 per candidate, or None when the answers are not known yet


@dataclass
class Candidates:
    """A candidates file (tools/vm_rolling_data.py's eval/c<quarter>.csv) on this prep's numbering."""
    path: Path
    targets: list             # the targets with a model user
    stats: dict


def read_ids(path: Path, id_key: str, idx_key: str) -> dict:
    with open(path, encoding="utf-8", newline="") as f:
        return {r[id_key]: int(r[idx_key]) for r in csv.DictReader(f)}


def read_candidates(path: Path, prep_dir: Path) -> Candidates:
    """Targets with an empty user_id have no model user here (the cold-start route scores them) and are left
    out; a user_id the prep does not have stops the run (design 3.2: none is left out silently). A candidate
    item the prep does not have (no interaction before the cut) cannot be scored: it is ranked last, as the
    data team's scorer ranks an item without a score."""
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != CANDIDATE_COLUMNS:
            raise TrackingError(f"후보 파일의 열이 {','.join(CANDIDATE_COLUMNS)}가 아닙니다: {path} ({reader.fieldnames})")
        rows = list(reader)
    users, items = read_ids(prep_dir / "user_list.csv", "user_id", "user_idx"), read_ids(prep_dir / "item_list.csv",
                                                                                        "item_id", "item_idx")
    by_target = {}
    for n, r in enumerate(rows, 2):
        if r["answer"] not in ("1", "0", ""):
            raise TrackingError(f"후보 파일 {path.name}:{n}의 answer는 1, 0 또는 빈칸이어야 합니다: {r['answer']!r}")
        t = by_target.setdefault(r["target_id"], {"user_id": r["user_id"], "rows": []})
        if t["user_id"] != r["user_id"]:
            raise TrackingError(f"후보 파일 {path.name}:{n}: 대상 {r['target_id']}의 user_id가 줄마다 다릅니다")
        t["rows"].append(r)
    missing = sorted({t["user_id"] for t in by_target.values() if t["user_id"] and t["user_id"] not in users})
    if missing:
        raise TrackingError(f"후보 파일의 사용자가 prep에 없습니다: {', '.join(missing[:5])}"
                            + (f" 외 {len(missing) - 5}명" if len(missing) > 5 else ""))
    targets = [Target(target, t["user_id"], users[t["user_id"]], [r["item_id"] for r in t["rows"]],
                      np.array([items.get(r["item_id"], -1) for r in t["rows"]], dtype=np.int64),
                      [None if r["answer"] == "" else int(r["answer"]) for r in t["rows"]])
               for target, t in by_target.items() if t["user_id"]]
    known = {a is not None for t in targets for a in t.answers}
    if len(known) > 1:
        raise TrackingError(f"후보 파일 {path.name}에 정답이 있는 줄과 없는 줄이 섞여 있습니다")
    return Candidates(path, targets, {
        "rows": len(rows), "targets": len(targets), "targets_without_model_user": len(by_target) - len(targets),
        "candidates": sum(len(t.items) for t in targets),
        "unknown_items": sum(int((t.items < 0).sum()) for t in targets),
        "answers_known": known != {False}})


def candidate_scores(model, cands: Candidates) -> list:
    """Each target's candidate scores, user vector . item vector as the model ranks (rating), -inf for an
    item the prep does not have."""
    model.eval()
    with torch.no_grad():
        user_emb, item_emb = model.generate()
        users = torch.tensor([t.user for t in cands.targets], dtype=torch.long, device=user_emb.device)
        scores = model.rating(user_emb[users], item_emb).cpu().numpy().astype(np.float64)
    return [np.where(t.items >= 0, row[np.maximum(t.items, 0)], -np.inf) for t, row in zip(cands.targets, scores)]


def evaluate_candidates(model, cands: Candidates, topk: list) -> dict:
    """Design 5.2: each target's candidates ranked by score (ties in file order), seen items not left out;
    Recall@K = answers in the top K / answers, NDCG@K as evaluate(), both the data team's definitions. Targets
    without an answer are left out of the average, as in their scorer."""
    result = {"recall": np.zeros(len(topk)), "ndcg": np.zeros(len(topk))}
    scored = [(t, s) for t, s in zip(cands.targets, candidate_scores(model, cands)) if any(t.answers)]
    width = max(max(topk), max((len(t.items) for t, _ in scored), default=0))
    for t, s in scored:
        order = np.argsort(-s, kind="stable")
        r = np.zeros((1, width))
        r[0, :len(order)] = np.array(t.answers, dtype=float)[order]
        answers = [[k for k, a in enumerate(t.answers) if a]]
        for j, k in enumerate(topk):
            result["recall"][j] += recall_sum(answers, r, k) / len(scored)
            result["ndcg"][j] += ndcg_sum(answers, r, k) / len(scored)
    return result


def write_scores(model, cands: Candidates, path: Path):
    """Design 5.6: the model's score of every candidate of the targets with a model user (empty for an item the
    prep does not have)."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["target_id", "user_id", "item_id", "score"])
    for t, s in zip(cands.targets, candidate_scores(model, cands)):
        w.writerows([t.target_id, t.user_id, item, "" if v == -np.inf else repr(float(v))]
                    for item, v in zip(t.item_ids, s))
    write_atomic(path, buf.getvalue())


# ---------------------------------------------------------------- training (authors' Trainer)

class Log:
    """Lines on the screen and in train.log, as '<time> - <message>' (the authors' format)."""

    def __init__(self, file: Path):
        self.file = file

    def __call__(self, message: str):
        print(message)
        with open(self.file, "a", encoding="utf-8") as f:
            f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} - {message}\n")


def train_epoch(model, optimizer, loader, epoch: int, epochs: int, batch_size: int, device: str, log, writer):
    loader.dataset.sample_negs()
    loss_log, ep_loss = {}, 0.0
    # The authors' divisor of the mean loss in tensorboard (pairs // batch), at least 1: with fewer train pairs
    # than one batch (supply, Step 7-5) it was 0. Nothing else reads it.
    steps = max(1, len(loader.dataset) // batch_size)
    model.train()
    for tem in loader:
        optimizer.zero_grad()
        batch_data = [x.long().to(device) for x in tem]
        loss, loss_dict = model.cal_loss(batch_data)
        ep_loss += loss.item()
        loss.backward()
        optimizer.step()
        for name, value in loss_dict.items():
            loss_log[name] = loss_log.get(name, 0.0) + float(value) / len(loader)
    writer.add_scalar("Loss/train", ep_loss / steps, epoch)
    log(f"[Epoch {epoch:3d} / {epochs:3d}] " + "".join(f"{name}: {v:.4f} " for name, v in loss_log.items()))


def fit(cfg: dict, data: Data, out: Path, device: str, log, candidates: Candidates | None = None) -> dict:
    """The authors' Trainer.train with early stopping, then the test with the best parameters. valid
    candidates: the same, on the candidates (design 5.2), and no test. valid none: exactly `epochs` epochs and
    the last parameters (5.3). With candidates, the kept model's scores of them go to scores.csv (5.6). The
    kept parameters are saved as best.pth in every mode, where the export tools read them."""
    from torch.utils.tensorboard import SummaryWriter
    from spike_model import SPiKE

    mode = option(cfg, "valid")
    model = SPiKE({**cfg, **data.counts, "device": device}, data).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    train_loader = tud.DataLoader(TrainDataset(data.train_cf, data.train_user_dict, data.counts["item_num"]),
                                  batch_size=cfg["batch_size"], shuffle=True, num_workers=0)
    valid_loader = tud.DataLoader(EvalDataset(*data.valid_set), batch_size=cfg["eval_batch_size"], shuffle=False)
    test_loader = tud.DataLoader(EvalDataset(*data.test_set), batch_size=cfg["eval_batch_size"], shuffle=False)
    writer = SummaryWriter(log_dir=str(out / "tensorboard"))
    validate = ((lambda: evaluate(model, valid_loader, cfg["topk"], device)) if mode == "split"
                else (lambda: evaluate_candidates(model, candidates, cfg["topk"])))

    best_metric, best_epoch, best_state, patience_used = -1e9, 0, None, 0
    for epoch in range(cfg["epochs"]):
        train_epoch(model, optimizer, train_loader, epoch, cfg["epochs"], cfg["batch_size"], device, log, writer)
        if mode != "none" and epoch % cfg["eval_step"] == 0:
            result = validate()
            for j, k in enumerate(cfg["topk"]):
                writer.add_scalar(f"recall@{k}/valid", result["recall"][j], epoch)
                writer.add_scalar(f"ndcg@{k}/valid", result["ndcg"][j], epoch)
            log(f"Epoch {epoch:3d} valid {format_eval(result, cfg['topk'])}")
            if result["recall"][0] > best_metric:
                best_metric, best_epoch, best_state, patience_used = result["recall"][0], epoch, deepcopy(model.state_dict()), 0
                log("Score increased. Copying the best model ...")
            else:
                patience_used += 1
                log(f"Early stop counter: {patience_used} out of {cfg['patience']}")
            if patience_used == cfg["patience"]:
                break

    valid = test = None
    if mode == "none":
        best_epoch, best_state = epoch, deepcopy(model.state_dict())
        log(f"Last Epoch {best_epoch}: the model of the last epoch is kept (valid none)")
    else:
        log(f"Best Epoch {best_epoch}")
        model.load_state_dict(best_state)
        valid = validate()
        log(f"best valid {format_eval(valid, cfg['topk'])}")
        if mode == "split":
            test = evaluate(model, test_loader, cfg["topk"], device)
            log(f"best test {format_eval(test, cfg['topk'])}")
    if candidates is not None:
        write_scores(model, candidates, out / SCORES_FILE)
        log(f"scores of {candidates.stats['candidates']:,} candidates of {candidates.stats['targets']} targets "
            f"({candidates.path.name}) -> {SCORES_FILE}")
    torch.save(best_state, out / "best.pth")
    writer.close()
    return {"best_epoch": best_epoch, "epochs_run": epoch + 1, "valid": valid, "test": test}


# ---------------------------------------------------------------- run record (design 6.2)

def run_record(a: argparse.Namespace, cfg: dict, inputs: Inputs, hashes: dict, data: Data,
               candidates: Candidates | None = None) -> dict:
    """meta.json of a run as it starts: what it reads, with which settings, on what. The config without the
    rolling-design options at their defaults; the candidates file and what history_days did, when used."""
    record = {
        "domain": inputs.domain_dir.name, "prep_version": inputs.prep_version,
        "profile_version": inputs.profile_version, "embedding": inputs.embedding,
        "config_file": a.config.name, "config": recorded_config(cfg), "counts": data.counts, "inputs": hashes,
    }
    if candidates is not None:
        record["candidates"] = {"file": str(candidates.path), "sha256": file_hash(candidates.path), **candidates.stats}
    record.update(data.notes)
    record.update({
        "env": {**git_info(), "python": platform.python_version(), "torch": package_version("torch"),
                "torch_geometric": package_version("torch_geometric"),
                "torch_scatter": package_version("torch_scatter"), "device": device_name(a.device)},
        "status": "incomplete", "started": now(), "finished": None,
    })
    return record


def save_record(out: Path, record: dict):
    write_atomic(out / "meta.json", json.dumps(record, ensure_ascii=False, indent=2) + "\n")


def metric_values(result: dict, topk: list) -> dict:
    """{"recall@10": ..., ..., "ndcg@40": ...} from evaluate()'s arrays."""
    return {f"{name}@{k}": float(result[name][j]) for name in ("recall", "ndcg") for j, k in enumerate(topk)}


# ---------------------------------------------------------------- driver

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SPiKE training (the authors' procedure) on data/<domain>")
    p.add_argument("domain_dir", type=Path, help="domain folder, e.g. data/book")
    p.add_argument("--profile", required=True, help="profile version, e.g. v1_qwen3-4b")
    p.add_argument("--embedding", required=True, help="embedding name (its config file name), e.g. simcse-roberta-large")
    p.add_argument("--config", required=True, type=Path, help="configs/train/<name>.json")
    p.add_argument("--device", default="cuda", help="cuda or cpu (default cuda)")
    p.add_argument("--candidates", type=Path, help="a candidates file, e.g. data/<domain>/eval/c2025Q3.csv: "
                                                   "validated on with valid candidates; its scores go to scores.csv")
    return p.parse_args(argv)


def main(argv=None) -> int:
    """Exit codes: 0 success, 2 config error (command line, config file, missing folder, no GPU),
    3 tracking error (input records that do not match each other or the files)."""
    a = parse_args(argv)
    try:
        cfg = load_config(a.config)
        if a.config.suffix != ".json" or not METHOD_NAME.fullmatch(a.config.stem):
            raise ValueError(f"설정 파일 이름은 영어 소문자, 숫자, '-'만 쓴 .json이어야 합니다: {a.config.name}")
        if a.device.startswith("cuda") and not torch.cuda.is_available():
            raise ValueError("CUDA를 쓸 수 없습니다 (--device cpu로 실행하거나 GPU를 확인하세요)")
        if option(cfg, "valid") == "candidates" and a.candidates is None:
            raise ValueError("설정 valid가 candidates이면 --candidates로 후보 파일을 주어야 합니다")
        if a.candidates is not None and not a.candidates.is_file():
            raise ValueError(f"후보 파일이 없습니다: {a.candidates}")
        inputs = find_inputs(a.domain_dir, a.profile, a.embedding)
    except ValueError as e:
        print(f"설정 오류: {e}")
        return 2
    except TrackingError as e:
        print(f"추적 오류: {e}")
        return 3

    init_seed(cfg["seed"])
    try:
        hashes = check_records(inputs)
        data = load_data(inputs, a.device, cfg)
        candidates = read_candidates(a.candidates, inputs.prep_dir) if a.candidates is not None else None
        if option(cfg, "valid") == "candidates" and not candidates.stats["answers_known"]:
            raise ValueError(f"정답이 없는 후보 파일로는 검증할 수 없습니다: {a.candidates}")
    except ValueError as e:
        print(f"설정 오류: {e}")
        return 2
    except TrackingError as e:
        print(f"추적 오류: {e}")
        return 3
    out = a.domain_dir / "train" / f"{datetime.now():%Y%m%d-%H%M%S}_{a.config.stem}"
    if out.exists():
        print(f"설정 오류: 실행 폴더가 이미 있습니다: {out}")
        return 2
    record = run_record(a, cfg, inputs, hashes, data, candidates)
    out.mkdir(parents=True)
    save_record(out, record)                      # incomplete until training ends (design 6.2)
    log = Log(out / "train.log")
    log(f"config {a.config}: {json.dumps(cfg)}")
    picked = {"split": "best epoch picked on valid",
              "candidates": f"best epoch picked on the candidates of {a.candidates}",
              "none": f"no validation, the last of {cfg['epochs']} epochs kept"}[option(cfg, "valid")]
    log(f"data {inputs.prep_dir} + {inputs.emb_dir}: {data.counts}, train pairs {len(data.train_cf):,}, {picked}")
    if "history" in data.notes:
        h = data.notes["history"]
        log(f"history_days {h['days']}: train pairs with a review after {h['after']} "
            f"({h['pairs_kept']:,} kept, {h['pairs_dropped']:,} left out)")
    result = fit(cfg, data, out, a.device, log, candidates)
    record.update(status="done", finished=now(), best_epoch=result["best_epoch"], epochs_run=result["epochs_run"],
                  **{name: None if result[name] is None else metric_values(result[name], cfg["topk"])
                     for name in ("valid", "test")})
    if candidates is not None:
        record["scores"] = {"file": SCORES_FILE, "sha256": file_hash(out / SCORES_FILE)}
    save_record(out, record)
    # Elapsed time from the recorded start and finish, so the log and meta.json agree. (time.monotonic() ran
    # about 3% slow in WSL2 on the book run: 232.3 min against 239.6 min of wall time.)
    minutes = (datetime.fromisoformat(record["finished"]) - datetime.fromisoformat(record["started"])).total_seconds() / 60
    log(f"done: best epoch {result['best_epoch']}, {result['epochs_run']} epochs, {minutes:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
