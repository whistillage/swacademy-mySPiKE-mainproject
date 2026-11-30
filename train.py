"""Train and evaluate SPiKE with the SPiKE authors' training procedure (training design v1.0; NOTICE.md).

    python train.py --author-data <authors' data folder> --config configs/train/spike.json --out <folder>

    e.g. python train.py --author-data ../SPiKE/spike/datasets/kg/amazon-book_kg \
             --config configs/train/spike.json --out runs/author-book

Step 5-1: reads the authors' data format (train.txt, test.txt, kg_final.txt, user/item/entity_embeddings.npz)
and, like the authors, picks the best epoch with test.txt. This reproduces the authors' run, which checks
that merging their code into this file changed nothing. Our data layout (prep / profile / embeddings) comes
in step 5-2, validation-based selection and run records in step 5-3.

Source: the authors' spike/main.py, config/configurator.py, data_utils/data_handler_kg.py,
data_utils/datasets_kg.py, trainer/trainer.py (Trainer), trainer/metrics.py and trainer/logger.py (Apache
License 2.0, LICENSE-SPiKE.txt); the model is in spike_model.py. NOTICE.md lists what changed. Reading the
data, sampling negatives and evaluating keep the authors' order of operations, so random numbers are drawn
in the same order and the losses come out the same.

Output (--out): train.log (loss per epoch, evaluations), best.pth (best model parameters), tensorboard/.

Needs requirements-gpu.txt (torch, torch_geometric, torch_scatter, scipy, tensorboard) and Python 3.10+.
"""

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from os import path
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.utils.data as tud

from make_profiles import type_ok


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
}
AT_LEAST_0 = ("weight_decay", "decay_weight", "text_rho", "align_coef")
AT_LEAST_1 = ("epochs", "batch_size", "eval_step", "patience", "eval_batch_size", "layer_num", "num_repeat",
              "mae_msize")
RATES = ("node_dropout_rate", "mess_dropout_rate")     # 0 <= rate < 1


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
    select_set: tuple               # (answers, items left out) that picks the best epoch
    test_set: tuple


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


def load_author_data(folder: Path, device: str) -> Data:
    """The authors' data folder, read as their DataHandlerKG does: counts from the largest ids in
    train.txt, test.txt and kg_final.txt, and test.txt both picks the best epoch and is the test."""
    text_user_emb = torch.from_numpy(sorted_vectors(path.join(folder, "user_embeddings.npz"))).to(device)
    text_entity_emb = torch.from_numpy(np.concatenate([sorted_vectors(path.join(folder, "item_embeddings.npz")),
                                                       sorted_vectors(path.join(folder, "entity_embeddings.npz"))],
                                                      axis=0)).to(device)
    train_cf = read_cf(path.join(folder, "train.txt"))
    test_cf = read_cf(path.join(folder, "test.txt"))
    n_users = max(max(train_cf[:, 0]), max(test_cf[:, 0])) + 1
    n_items = max(max(train_cf[:, 1]), max(test_cf[:, 1])) + 1
    train_user_dict, test_user_dict = user_dict(train_cf), user_dict(test_cf)

    triplets = full_kg(np.loadtxt(path.join(folder, "kg_final.txt"), dtype=np.int32))
    n_entities = max(max(triplets[:, 0]), max(triplets[:, 2])) + 1  # including items
    counts = {"user_num": int(n_users), "item_num": int(n_items), "entity_num": int(n_entities),
              "node_num": int(n_entities + n_users), "relation_num": int(max(triplets[:, 1]) + 1)}
    kg_edges = triplets[:, [0, 2, 1]]                                 # head, tail, relation
    test_set = (test_user_dict, train_user_dict)
    return Data(counts, text_user_emb, text_entity_emb, ui_matrix(train_cf, n_users, n_items), kg_edges,
                train_cf, train_user_dict, select_set=test_set, test_set=test_set)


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
    steps = len(loader.dataset) // batch_size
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


def fit(cfg: dict, data: Data, out: Path, device: str, log) -> dict:
    """The authors' Trainer.train with early stopping, then the test with the best parameters."""
    from torch.utils.tensorboard import SummaryWriter
    from spike_model import SPiKE

    model = SPiKE({**cfg, **data.counts, "device": device}, data).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    train_loader = tud.DataLoader(TrainDataset(data.train_cf, data.train_user_dict, data.counts["item_num"]),
                                  batch_size=cfg["batch_size"], shuffle=True, num_workers=0)
    select_loader = tud.DataLoader(EvalDataset(*data.select_set), batch_size=cfg["eval_batch_size"], shuffle=False)
    test_loader = tud.DataLoader(EvalDataset(*data.test_set), batch_size=cfg["eval_batch_size"], shuffle=False)
    writer = SummaryWriter(log_dir=str(out / "tensorboard"))

    best_metric, best_epoch, best_state, patience_used = -1e9, 0, None, 0
    for epoch in range(cfg["epochs"]):
        train_epoch(model, optimizer, train_loader, epoch, cfg["epochs"], cfg["batch_size"], device, log, writer)
        if epoch % cfg["eval_step"] == 0:
            result = evaluate(model, select_loader, cfg["topk"], device)
            for j, k in enumerate(cfg["topk"]):
                writer.add_scalar(f"recall@{k}/select", result["recall"][j], epoch)
                writer.add_scalar(f"ndcg@{k}/select", result["ndcg"][j], epoch)
            log(f"Epoch {epoch:3d} select {format_eval(result, cfg['topk'])}")
            if result["recall"][0] > best_metric:
                best_metric, best_epoch, best_state, patience_used = result["recall"][0], epoch, deepcopy(model.state_dict()), 0
                log("Score increased. Copying the best model ...")
            else:
                patience_used += 1
                log(f"Early stop counter: {patience_used} out of {cfg['patience']}")
            if patience_used == cfg["patience"]:
                break

    log(f"Best Epoch {best_epoch}")
    model.load_state_dict(best_state)
    selected = evaluate(model, select_loader, cfg["topk"], device)
    log(f"select {format_eval(selected, cfg['topk'])}")
    test = evaluate(model, test_loader, cfg["topk"], device)
    log(f"test {format_eval(test, cfg['topk'])}")
    torch.save(best_state, out / "best.pth")
    writer.close()
    return {"best_epoch": best_epoch, "epochs_run": epoch + 1, "select": selected, "test": test}


# ---------------------------------------------------------------- driver

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SPiKE training (the authors' procedure)")
    p.add_argument("--author-data", required=True, type=Path, help="the authors' data folder, e.g. amazon-book_kg")
    p.add_argument("--config", required=True, type=Path, help="configs/train/<name>.json")
    p.add_argument("--out", required=True, type=Path, help="output folder")
    p.add_argument("--device", default="cuda", help="cuda or cpu (default cuda)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    """Exit codes: 0 success, 2 config error (command line, config file, missing folder or device)."""
    a = parse_args(argv)
    try:
        cfg = load_config(a.config)
        if not a.author_data.is_dir():
            raise ValueError(f"데이터 폴더가 없습니다: {a.author_data}")
        if a.device.startswith("cuda") and not torch.cuda.is_available():
            raise ValueError("CUDA를 쓸 수 없습니다 (--device cpu로 실행하거나 GPU를 확인하세요)")
    except ValueError as e:
        print(f"설정 오류: {e}")
        return 2
    a.out.mkdir(parents=True, exist_ok=True)
    log = Log(a.out / "train.log")
    log(f"config {a.config}: {json.dumps(cfg)}")
    start = time.monotonic()
    init_seed(cfg["seed"])
    data = load_author_data(a.author_data, a.device)
    log(f"data {a.author_data}: {data.counts}, train pairs {len(data.train_cf):,}")
    result = fit(cfg, data, a.out, a.device, log)
    log(f"done: best epoch {result['best_epoch']}, {result['epochs_run']} epochs, "
        f"{(time.monotonic() - start) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
