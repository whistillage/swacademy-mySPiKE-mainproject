"""Export the parts of a run's final vectors, so a service can split a score exactly into reasons (stage B,
「SPiKE 추천 이유 설명 설계서」 2.1, 4.1).

    python tools/export_explain.py data/<domain>/train/<run> [--device cuda]

The run must already have its checked export/ (tools/export_embeddings.py). The final vectors there are the
model's propagation (TextAttnHGCN.forward as SPiKE.generate_all runs it, 2 hops, H attention heads). With the
attention weights and the length factors of F.normalize fixed (constants of the trained model per node), they
are linear in these parts:

    E0 = own + text                                text = text_entity_proj(text vector) * text_rho
    E_k[h] = sum over edges e = (h, t, r):         k = 1, 2; channels split into H blocks of dim / H,
             coef[e, k] (per head) * (E_{k-1}[t] * relation_emb[r - 1])
    entity = own + E1 + E2                         (the text is added before the hops and taken out after)
    user u = user_own[u] + sum_j w_uj E0[j] / m1[u] + sum_j w_uj E1[j] / m2[u]
             w_uj = (times j is listed on line u of train_items.txt) / (items listed on line u)

A score user . item is then a sum of (user part x item part) products. The user's profile text is added and
taken out again without reaching anything else, so it has no part. Writes <run>/explain/:

    entity_own.f32     own vectors of the KG nodes (items, then aux) [entities, dim]
    entity_text.f32    their text parts (text above) [entities, dim]
    entity_hop1.f32    E1 [entities, dim]
    edges.i32          the model's KG edges [edges, 3]: head, tail, edge type (both directions, see the manifest)
    edge_coef.f32      coef [edges, 2 hops, H heads] = attention weight / length factor of the head node
    relation_emb.f32   [edge types, dim]; edge type r uses row r - 1
    user_own.f32       users' own vectors [users, dim]
    user_norm.f32      m1, m2 [users, 2]
    train_items.txt    line n = the item rows user row n trained on, ascending; an item listed twice was a pair
                       given twice (the weight above). purchases.txt in export/ also has the valid and test items
    manifest.json      the format, the formula, the run, the export/ files it was checked against, the check, hashes

float32, little-endian, row-major, no header, as export/. Before writing, the run's inputs must still have the
hashes in its meta.json and export/ must still have the hashes in its manifest. After writing, the files are read
back and the user, item and aux vectors are rebuilt from them alone (float64): they must equal export/'s within
TOLERANCE, and the rebuilt E1 the stored one. Only then does explain/ appear.

Exit codes: 0 done, 2 usage error (not a finished run, no export/, explain/ already there, no GPU), 3 tracking
error (inputs or export/ changed, the parts do not rebuild export/'s vectors).

Needs requirements-gpu.txt (as train.py).
"""

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_embeddings as ee  # noqa: E402
import make_profiles as mp  # noqa: E402
import train as tr  # noqa: E402

FORMAT_VERSION = 1
TOLERANCE = 1e-5                        # largest |rebuilt vector - export/ vector| (measured about 1e-6 on the GPU)
VECTOR_FILES = ("entity_own.f32", "entity_text.f32", "entity_hop1.f32", "edge_coef.f32", "relation_emb.f32",
                "user_own.f32", "user_norm.f32")
FILES = (*VECTOR_FILES, "edges.i32", "train_items.txt")
EXPORT_FILES = ("user_emb.f32", "item_emb.f32", "aux_emb.f32")   # what the check compares with (aux: KG runs)
FORMULA = ("E0 = entity_own + entity_text. E_k[h] = Σ_{간선 e=(h,t,r)} edge_coef[e,k-1,머리] ⊙ (E_{k-1}[t] ⊙ "
           "relation_emb[r-1]) (채널을 머리 수만큼 나눈 묶음마다), k = 1, 2. 상품·aux 벡터 = entity_own + E1 + E2. "
           "사용자 벡터 = user_own + Σ_j w_uj E0[j] / m1 + Σ_j w_uj E1[j] / m2, w_uj = train_items.txt u번째 줄에서 j가 "
           "나온 횟수 / 그 줄의 개수. 점수 = 사용자 벡터 · 상품 벡터 = (사용자 쪽 부분 × 상품 쪽 부분)의 합")
EDGE_NOTE = ("edges.i32 = (head, tail, type), 0부터의 KG 노드 행 (상품 n행 = n, aux n행 = 상품 수 + n). type 1..R은 "
             "relations.csv의 type번째 관계로 kg.csv와 같은 방향(head -> tail), R+1..2R은 type-R번째 관계의 반대 방향. "
             "E_k[h]는 h가 head인 간선에서 모인다. 두 방향이 다 있으므로 상품은 속성을 거쳐 같은 속성의 다른 상품에서도 받는다 (2단계)")
USER_TEXT_NOTE = "사용자 프로필 글은 전파 전에 더했다가 그대로 빼므로 점수에 몫이 없다 (부분에 없음)"


class Prop:
    """The model's propagation (TextAttnHGCN.forward with mess_dropout False, as SPiKE.generate_all runs it)
    with its constants exposed: attention weights a_k, length factors n_k (entities) and m_k (users)."""

    def __init__(self, model, data):
        g = model.gcn
        self.g, self.model = g, model
        self.nU, self.nI, self.nE = data.counts["user_num"], data.counts["item_num"], data.counts["entity_num"]
        self.head, self.tail = model.edge_index
        self.et = model.edge_type
        self.iu, self.ii = model.inter_edge
        self.w = model.inter_edge_w
        self.own_u = model.all_embed[:self.nU]
        self.own_e = model.all_embed[self.nU:]
        self.text_u, self.text_e = model.text_user_emb, model.text_entity_emb

    def attn(self, E):
        import torch
        from torch_geometric.utils import softmax as scatter_softmax   # as spike_model.py imports it
        g = self.g
        if not self.head.numel():                 # no KG (config kg false)
            return torch.zeros((0, g.n_heads), device=E.device)
        q = (E[self.head] @ g.W_Q).view(-1, g.n_heads, g.d_k)
        k = (E[self.tail] @ g.W_Q).view(-1, g.n_heads, g.d_k)
        k = k * g.relation_emb[self.et - 1].view(-1, g.n_heads, g.d_k)
        s = (q * k).sum(dim=-1) / math.sqrt(g.d_k)
        return scatter_softmax(s, self.head)       # exactly as shared_layer_agg calls it

    def L(self, X, a, n):
        """One KG hop: sum over the edges into each head node, divided by its length factor n."""
        from torch_scatter import scatter_sum
        g = self.g
        v = (X[self.tail] * g.relation_emb[self.et - 1]).view(-1, g.n_heads, g.d_k)
        v = (v * a.view(-1, g.n_heads, 1)).view(-1, g.n_heads * g.d_k)
        return scatter_sum(src=v, index=self.head, dim_size=self.nE, dim=0) / n.unsqueeze(1)

    def M(self, X, n):
        """One user hop: the weighted sum of the user's train items, divided by the length factor n."""
        from torch_scatter import scatter_sum
        v = self.w.unsqueeze(-1) * X[self.ii]
        return scatter_sum(src=v, index=self.iu, dim_size=self.nU, dim=0) / n.unsqueeze(1)

    def run(self, text_e=None, parts=True) -> dict:
        import torch
        with torch.no_grad():
            g = self.g
            T = g.text_entity_proj(self.text_e if text_e is None else text_e) * g.text_rho
            E0 = self.own_e + T
            one_e = torch.ones(self.nE, device=E0.device)
            one_u = torch.ones(self.nU, device=E0.device)
            a1 = self.attn(E0)
            n1 = norm_factor(self.L(E0, a1, one_e))
            m1 = norm_factor(self.M(E0, one_u))
            E1 = self.L(E0, a1, n1)
            a2 = self.attn(E1)
            n2 = norm_factor(self.L(E1, a2, one_e))
            m2 = norm_factor(self.M(E1, one_u))
            E2 = self.L(E1, a2, n2)
            U1, U2 = self.M(E0, m1), self.M(E1, m2)
            out = {"T": T, "E0": E0, "E1": E1, "m1": m1, "m2": m2,
                   "c1": a1 / n1[self.head].unsqueeze(1), "c2": a2 / n2[self.head].unsqueeze(1),
                   "E": self.own_e + E1 + E2, "U": self.own_u + U1 + U2}
            if parts:
                E1o, E1t = self.L(self.own_e, a1, n1), self.L(T, a1, n1)
                E2o, E2t = self.L(E1o, a2, n2), self.L(E1t, a2, n2)
                out["Ip"] = torch.stack([self.own_e, E1o, E1t, E2o, E2t])            # [5, nE, C]
                out["Up"] = torch.stack([self.own_u, self.M(self.own_e, m1), self.M(T, m1),
                                         self.M(E1o, m2), self.M(E1t, m2)])          # [5, nU, C]
        return out


def norm_factor(x):
    """F.normalize divides by max(||x||, 1e-12)."""
    return x.norm(dim=1).clamp_min(1e-12)


def load_model(run: Path, meta: dict, data, device: str):
    """The run's model with best.pth, in eval mode. Prop follows 2 hops: other runs are refused."""
    import torch
    from spike_model import SPiKE
    if meta["config"].get("layer_num") != 2:
        raise ee.UsageError(f"2단계 전파(layer_num 2)로 학습한 실행만 나눌 수 있습니다: layer_num {meta['config'].get('layer_num')}")
    model = SPiKE({**meta["config"], **data.counts, "device": device}, data).to(device)
    model.load_state_dict(torch.load(run / "best.pth", map_location=device))
    model.eval()
    return model


def train_item_lines(data, n_users: int) -> str:
    """train_items.txt: line n = the item rows of user row n in the model's user-item matrix (the pairs it
    trained on: train.txt, or its recent part with history_days), ascending, an item once per time given."""
    csr = data.ui_mat.tocsr()                     # duplicate pairs add up, as in the model's D^-1 A
    lines = []
    for u in range(n_users):
        start, end = csr.indptr[u], csr.indptr[u + 1]
        pairs = sorted(zip(csr.indices[start:end].tolist(), csr.data[start:end].tolist()))
        lines.append(" ".join(str(j) for j, times in pairs for _ in range(int(round(times)))) + "\n")
    return "".join(lines)


def parts_of(model, data) -> dict:
    """The parts as float32 numpy arrays (file name -> array), with edges.i32."""
    import numpy as np
    P = Prop(model, data)
    out = P.run(parts=False)
    cpu = lambda t: t.detach().cpu().numpy().astype("<f4")        # noqa: E731
    return {
        "entity_own.f32": cpu(P.own_e), "entity_text.f32": cpu(out["T"]), "entity_hop1.f32": cpu(out["E1"]),
        "edge_coef.f32": np.stack([cpu(out["c1"]), cpu(out["c2"])], axis=1),       # [edges, 2, H]
        "relation_emb.f32": cpu(P.g.relation_emb), "user_own.f32": cpu(P.own_u),
        "user_norm.f32": np.stack([cpu(out["m1"]), cpu(out["m2"])], axis=1),
        "edges.i32": np.stack([t.cpu().numpy() for t in (P.head, P.tail, P.et)], axis=1).astype("<i4"),
    }


def read_parts(folder: Path, counts: dict, dim: int, heads: int) -> dict:
    """The files of explain/ (or its temporary folder) as numpy arrays in their shapes."""
    import numpy as np
    n_edges = (folder / "edges.i32").stat().st_size // 12
    shapes = {"entity_own.f32": (counts["entity_num"], dim), "entity_text.f32": (counts["entity_num"], dim),
              "entity_hop1.f32": (counts["entity_num"], dim), "edge_coef.f32": (n_edges, 2, heads),
              "relation_emb.f32": (counts["relation_num"] - 1, dim), "user_own.f32": (counts["user_num"], dim),
              "user_norm.f32": (counts["user_num"], 2)}
    parts = {}
    for name, shape in shapes.items():
        flat = np.fromfile(folder / name, dtype="<f4")
        if flat.size != math.prod(shape):
            raise mp.TrackingError(f"{name}의 크기가 {shape}와 맞지 않습니다 ({flat.size:,}개)")
        parts[name] = flat.reshape(shape)
    parts["edges.i32"] = np.fromfile(folder / "edges.i32", dtype="<i4").reshape(n_edges, 3)
    parts["train_items"] = [[int(j) for j in line.split()]
                            for line in (folder / "train_items.txt").read_text(encoding="utf-8").splitlines()]
    if len(parts["train_items"]) != counts["user_num"]:
        raise mp.TrackingError(f"train_items.txt가 {len(parts['train_items']):,}줄입니다 (사용자 {counts['user_num']:,}명)")
    return parts


def rebuild(parts: dict, n_items: int) -> dict:
    """The user and entity vectors from the parts alone (the formula in the module docstring), in float64:
    {"users", "items", "aux", "hop1"} as numpy arrays."""
    import torch
    t = {k: torch.from_numpy(v).double() for k, v in parts.items() if k.endswith(".f32")}
    edges = torch.from_numpy(parts["edges.i32"]).long()
    head, tail, typ = edges[:, 0], edges[:, 1], edges[:, 2]
    own, coef, rel = t["entity_own.f32"], t["edge_coef.f32"], t["relation_emb.f32"]
    n_entities, dim = own.shape
    heads = coef.shape[2]

    def hop(X, k):
        out = torch.zeros((n_entities, dim), dtype=torch.float64)
        if len(head):
            v = (X[tail] * rel[typ - 1]).view(-1, heads, dim // heads) * coef[:, k, :, None]
            out.index_add_(0, head, v.reshape(-1, dim))
        return out

    E0 = own + t["entity_text.f32"]
    E1 = hop(E0, 0)
    E2 = hop(E1, 1)
    entities = own + E1 + E2
    rows = [(u, j, 1.0 / len(js)) for u, js in enumerate(parts["train_items"]) for j in js]
    users = t["user_own.f32"].clone()
    if rows:
        u_idx = torch.tensor([r[0] for r in rows])
        j_idx = torch.tensor([r[1] for r in rows])
        w = torch.tensor([r[2] for r in rows], dtype=torch.float64).unsqueeze(1)
        norm = t["user_norm.f32"]
        for k, X in enumerate((E0, E1)):
            agg = torch.zeros_like(users).index_add_(0, u_idx, w * X[j_idx])
            users += agg / norm[:, k:k + 1]
    return {"users": users.numpy(), "items": entities[:n_items].numpy(), "aux": entities[n_items:].numpy(),
            "hop1": E1.numpy()}


def check_export(run: Path) -> tuple:
    """export/'s manifest, and the hashes of the export/ vector files, which must still be the manifest's."""
    folder = run / "export"
    if not (folder / "manifest.json").is_file():
        raise ee.UsageError(f"export/가 없습니다: {folder} (먼저 tools/export_embeddings.py로 내보내세요)")
    doc = tr.read_json(folder / "manifest.json")
    if doc.get("modelVersion") != run.name:
        raise mp.TrackingError(f"export/manifest.json의 modelVersion {doc.get('modelVersion')}이 이 실행 {run.name}이 아닙니다")
    hashes = {name: mp.file_hash(folder / name) for name in EXPORT_FILES if (folder / name).is_file()}
    changed = sorted(name for name in hashes if hashes[name] != doc["sha256"].get(name))
    if changed:
        raise mp.TrackingError(f"export/의 파일이 manifest의 해시와 다릅니다: {changed}")
    return doc, hashes


def check(parts: dict, export_doc: dict, run: Path, n_items: int) -> dict:
    """Max |rebuilt - export/| per side, and |rebuilt E1 - stored E1|."""
    import numpy as np
    back = rebuild(parts, n_items)
    diffs = {}
    for side, name, rows in (("users", "user_emb.f32", export_doc["users"]["rows"]),
                             ("items", "item_emb.f32", export_doc["items"]["rows"]),
                             ("aux", "aux_emb.f32", export_doc.get("auxs", {}).get("rows", 0))):
        if not rows:
            continue
        ref = ee.read_vectors(run / "export" / name, rows).astype(np.float64)
        diffs[side] = float(np.abs(back[side] - ref).max()) if back[side].shape == ref.shape else float("inf")
    diffs["hop1"] = float(np.abs(back["hop1"] - parts["entity_hop1.f32"]).max()) if len(back["hop1"]) else 0.0
    return diffs


def manifest(run: Path, meta: dict, data, dim: int, heads: int, n_edges: int, rho: float, export_hashes: dict,
             diffs: dict, hashes: dict) -> dict:
    git = mp.git_info()
    c = data.counts
    n_aux = c["entity_num"] - c["item_num"]
    return {
        "formatVersion": FORMAT_VERSION,
        "modelVersion": run.name,
        "dataset": meta["domain"],
        "createdAt": mp.now(),
        "dtype": "float32", "byteOrder": "little", "layout": "row-major", "dim": dim, "heads": heads, "hops": 2,
        "rows": {"users": c["user_num"], "items": c["item_num"], "aux": n_aux, "entities": c["entity_num"],
                 "edges": n_edges, "edgeTypes": c["relation_num"] - 1},
        "files": {
            "entity_own.f32": "상품·aux 노드의 고유 벡터 [entities, dim]. 0..items-1 = 상품 행, 그 뒤 = aux 행 (export/와 같은 순서)",
            "entity_text.f32": f"설명 글 몫 = text_entity_proj(글 벡터) × text_rho ({rho}) [entities, dim]",
            "entity_hop1.f32": "1단계를 마친 노드 벡터 E1 [entities, dim]",
            "edges.i32": "KG 간선 (head, tail, type) int32 [edges, 3]",
            "edge_coef.f32": "간선 계수 = 주의 가중치 ÷ head 노드의 길이 맞춤 값 [edges, 2단계, heads]",
            "relation_emb.f32": "간선 종류 벡터 [edgeTypes, dim]. type r은 r-1행",
            "user_own.f32": "사용자 고유 벡터 [users, dim]",
            "user_norm.f32": "사용자의 단계별 길이 맞춤 값 m1, m2 [users, 2]",
            "train_items.txt": "n번째 줄 = 사용자 n행이 학습에 쓴 상품 행 (오름차순, 두 번 준 쌍은 두 번). "
                               "export/purchases.txt는 valid·test 상품까지 들어 있어 다르다",
        },
        "formula": FORMULA,
        "edgeNote": EDGE_NOTE,
        "userTextNote": USER_TEXT_NOTE,
        "textRho": rho,
        "source": {"run": f"data/{meta['domain']}/train/{run.name}", "prepVersion": meta["prep_version"],
                   "profileVersion": meta["profile_version"], "embedding": meta["embedding"],
                   "config": meta["config_file"], "bestEpoch": meta["best_epoch"],
                   "trainGitCommit": meta["env"]["git_commit"]},
        "bundle": {"folder": "export", "sha256": export_hashes,
                   "note": "부분으로 다시 만든 벡터를 비교한 export/ 파일. 서비스는 이 해시가 export/manifest.json과 같은지 본다"},
        "export": {"tool": "tools/export_explain.py", "gitCommit": git["git_commit"], "gitDirty": git["git_dirty"]},
        "check": {"rebuiltMaxAbsDiff": diffs, "tolerance": TOLERANCE,
                  "note": "explain/ 파일만으로 float64로 다시 만든 사용자·상품·aux 벡터와 export/ 벡터의 차이, "
                          "다시 만든 E1과 entity_hop1.f32의 차이"},
        "sha256": hashes,
    }


def export(run: Path, device: str, log=print) -> Path:
    """Write <run>/explain/ (see the module docstring). Returns the folder."""
    import numpy as np
    meta = ee.read_run(run)
    out, tmp = run / "explain", run / ".explain.tmp"
    if out.exists():
        raise ee.UsageError(f"이미 내보냈습니다: {out} (다시 만들려면 폴더를 직접 지우세요)")
    export_doc, export_hashes = check_export(run)
    inputs = ee.load_inputs(run, meta)
    data = tr.load_data(inputs, device, meta["config"])
    model = load_model(run, meta, data, device)
    parts = parts_of(model, data)
    dim, heads = model.gcn.n_heads * model.gcn.d_k, model.gcn.n_heads
    n_edges = len(parts["edges.i32"])
    log(f"부분: 노드 {parts['entity_own.f32'].shape}, 간선 {n_edges:,}, 사용자 {parts['user_own.f32'].shape}")

    shutil.rmtree(tmp, ignore_errors=True)
    try:
        tmp.mkdir()
        for name, array in parts.items():
            np.ascontiguousarray(array).tofile(tmp / name)
        (tmp / "train_items.txt").write_text(train_item_lines(data, data.counts["user_num"]), encoding="utf-8",
                                             newline="\n")
        back = read_parts(tmp, data.counts, dim, heads)
        diffs = check(back, export_doc, run, data.counts["item_num"])
        log("확인: 부분으로 다시 만든 벡터와 export/의 차이 최대 " + ", ".join(f"{k} {v:.2e}" for k, v in diffs.items()))
        if max(diffs.values()) > TOLERANCE:
            raise mp.TrackingError(f"부분으로 다시 만든 벡터가 export/와 다릅니다 (허용 {TOLERANCE:g}): {diffs}")
        hashes = {name: mp.file_hash(tmp / name) for name in FILES}
        doc = manifest(run, meta, data, dim, heads, n_edges, float(model.gcn.text_rho), export_hashes, diffs, hashes)
        mp.write_atomic(tmp / "manifest.json", json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
        tmp.rename(out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="export the parts of a training run's final vectors (score reasons)")
    p.add_argument("run", type=Path, help="training run folder with export/, e.g. data/<domain>/train/<run>")
    p.add_argument("--device", default="cuda", help="cuda or cpu (default cuda)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    try:
        import torch
        if a.device.startswith("cuda") and not torch.cuda.is_available():
            raise ee.UsageError("CUDA를 쓸 수 없습니다 (--device cpu로 실행하거나 GPU를 확인하세요)")
        out = export(a.run, a.device)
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
