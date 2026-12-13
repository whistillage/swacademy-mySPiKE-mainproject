"""Measure how a run's scores split into reasons (stage B, 「SPiKE 추천 이유 설명 설계서」 2.3, 2.4, 9.1).

    python tools/explain_measure.py data/<domain>/train/<run> [--users 200] [--cases 40] [--out out.json]
    python tools/explain_measure.py --table wine.json comics.json ...      (the design doc's tables)

From best.pth (tools/export_explain.py's Prop), for sampled users (2 train items or more) x their top 10 items:

1. decomposition: the parts (user: own, liked items' own / text, their attributes' own / text; item: own,
   hop-1 own / text, hop-2 own / text) must add up to the model's score.
2. shares of each part in the score; how much of the liked items' part the largest one (two) holds.
3. counterfactual on each user's top item: take the liked item with the largest share out of the record,
   recompute the user vector (the item vectors take nothing from users) -> rank of that item; vs a random
   liked item.
4. sentence occlusion (--cases > 0): drop each sentence of the liked item whose text adds most, re-encode the
   profile, run the whole propagation again; predicted (text part) vs actual score change, rank after dropping
   the top-predicted vs a random sentence. Needs the run's text encoder; 5. then counts sentences and words of
   the item and aux profiles.

The sample is seeded (7): the same run gives the same numbers. Exit codes: 0 done, 2 usage error.
"""

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_embeddings as ee  # noqa: E402
import export_explain as xe  # noqa: E402
import make_profiles as mp  # noqa: E402
import train as tr  # noqa: E402

SPLIT = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"\'(])')
PARTS = ["own", "rec_id", "rec_text", "attr_id", "attr_text"]          # user side
IPARTS = ["own", "hop1_id", "hop1_text", "hop2_id", "hop2_text"]       # item side
TOP = 10
SEED = 7


def sentences(text):
    return [s for s in SPLIT.split(text.strip()) if s]


def rank_of(scores, item, banned):
    s = scores.clone()
    s[banned] = -float("inf")
    return int((s > s[item]).sum().item()) + 1


def measure(run: Path, device: str, n_users: int, n_cases: int, log=print) -> dict:
    import numpy as np
    import torch
    import torch.nn.functional as F
    t_start = time.time()
    rng = random.Random(SEED)

    meta = ee.read_run(run)
    inputs = ee.load_inputs(run, meta)
    data = tr.load_data(inputs, device, meta["config"])
    model = xe.load_model(run, meta, data, device)
    P = xe.Prop(model, data)
    nI = P.nI
    res = {"run": str(run), "domain": meta["domain"], "n_users": P.nU, "n_items": nI, "n_entities": P.nE,
           "n_edges": int(P.head.numel()), "text_rho": P.g.text_rho}

    # ---- 1. decomposition check
    with torch.no_grad():
        ref_u, ref_e = model.generate_all()
    t0 = time.time()
    out = P.run()
    res["forward_seconds"] = round(time.time() - t0, 3)
    E, U, Ip, Up = out["E"], out["U"], out["Ip"], out["Up"]
    res["check_vs_model"] = {"user_max_abs": float((U - ref_u).abs().max()),
                             "entity_max_abs": float((E - ref_e).abs().max())}
    res["check_parts_sum"] = {"user": float((Up.sum(0) - U).abs().max()),
                              "entity": float((Ip.sum(0) - E).abs().max())}
    log(f"check {res['check_vs_model']} {res['check_parts_sum']}")

    # ---- users
    deg = {u: len(set(js)) for u, js in data.train_user_dict.items()}
    pool = sorted(u for u, d in deg.items() if d >= 2)
    users = rng.sample(pool, min(n_users, len(pool)))
    iu_cpu, ii_cpu, w_cpu = P.iu.cpu().numpy(), P.ii.cpu().numpy(), P.w.cpu().numpy()
    order = np.argsort(iu_cpu, kind="stable")
    starts = np.searchsorted(iu_cpu[order], np.arange(P.nU + 1))

    def liked(u):
        idx = order[starts[u]:starts[u + 1]]
        return ii_cpu[idx], w_cpu[idx]

    user_shares, item_shares, cross, top1, top2, score_rel_err = [], [], [], [], [], []
    cf = {"top": [], "random": []}
    cases = []
    for u in users:
        bought = sorted(ee.bought(data, u))
        s = E[:nI] @ U[u]
        s_b = s.clone()
        s_b[bought] = -float("inf")
        top = [b for b in torch.topk(s_b, min(TOP, nI)).indices.tolist() if torch.isfinite(s_b[b])]
        js, ws = liked(u)
        js_t = torch.as_tensor(js, device=device)
        ws_t = torch.as_tensor(ws, device=device)
        for r, b in enumerate(top):
            sc = float(s[b])
            mat = (Up[:, u] @ Ip[:, b].T)               # [5 user parts, 5 item parts]
            score_rel_err.append(abs(float(mat.sum()) - sc) / max(abs(sc), 1e-9))
            user_shares.append((mat.sum(1) / sc).cpu().numpy())
            item_shares.append((mat.sum(0) / sc).cpu().numpy())
            cross.append((mat / sc).cpu().numpy())
            # per liked item: record + attribute contributions
            eb = E[b]
            c = ws_t * ((out["E0"][js_t] @ eb) / out["m1"][u] + (out["E1"][js_t] @ eb) / out["m2"][u])
            pos = torch.clamp(c, min=0)
            tot = float(pos.sum())
            if tot > 0:
                srt = torch.sort(pos, descending=True).values
                top1.append(float(srt[0]) / tot)
                top2.append(float(srt[:2].sum()) / tot)
            if r == 0:
                # ---- 3. counterfactual on the top recommendation
                jstar = int(js[int(torch.argmax(c))])
                jrand = int(rng.choice([j for j in js if j != jstar]))
                for key, drop in (("top", jstar), ("random", jrand)):
                    keep = torch.as_tensor([j for j in js if j != drop], device=device)
                    kw = torch.full((len(keep),), 1.0, device=device)
                    v1 = (kw.unsqueeze(1) * out["E0"][keep]).sum(0)
                    v2 = (kw.unsqueeze(1) * out["E1"][keep]).sum(0)
                    u_new = P.own_u[u] + F.normalize(v1, dim=0) + F.normalize(v2, dim=0)
                    rk = rank_of(E[:nI] @ u_new, b, bought)
                    cf[key].append(rk)
                rec_text = ws_t * (out["T"][js_t] @ eb) / out["m1"][u]
                cases.append({"u": u, "b": b, "j": int(js[int(torch.argmax(rec_text))]),
                              "rec_text_share": float(rec_text.max()) / sc, "bought": bought})

    def summ(rows, names):
        arr = np.array(rows)
        return {n: {"mean": round(float(arr[:, i].mean()), 4), "median": round(float(np.median(arr[:, i])), 4)}
                for i, n in enumerate(names)}

    res["pairs"] = len(user_shares)
    res["score_rel_err_max"] = float(max(score_rel_err))
    res["user_side_shares"] = summ(user_shares, PARTS)
    res["item_side_shares"] = summ(item_shares, IPARTS)
    cm = np.array(cross).mean(0)
    res["cross_mean"] = {up: {ip: round(float(cm[i, k]), 4) for k, ip in enumerate(IPARTS)} for i, up in enumerate(PARTS)}
    us = np.array(user_shares)
    res["text_share_user_side"] = {"mean": round(float((us[:, 2] + us[:, 4]).mean()), 4)}
    res["explainable_user_side"] = {"mean": round(float(us[:, 1:].sum(1).mean()), 4)}
    res["concentration"] = {"top1_mean": round(float(np.mean(top1)), 4), "top2_mean": round(float(np.mean(top2)), 4),
                            "top1_median": round(float(np.median(top1)), 4)}
    for key in cf:
        arr = np.array(cf[key])
        res[f"cf_{key}"] = {"n": len(arr), "median_rank": float(np.median(arr)), "mean_rank": round(float(arr.mean()), 1),
                            "still_rank1": round(float((arr == 1).mean()), 3),
                            "out_of_top10": round(float((arr > TOP).mean()), 3)}
    log("shares " + json.dumps({k: res[k] for k in ("user_side_shares", "item_side_shares", "concentration",
                                                    "cf_top", "cf_random")}, ensure_ascii=False))
    if n_cases > 0:
        occlusion(res, P, out, data, inputs, cases, n_cases, liked, rng, device, log)
    res["total_seconds"] = round(time.time() - t_start, 1)
    return res


def occlusion(res, P, out, data, inputs, cases, n_cases, liked, rng, device, log):
    """4. sentence occlusion on the first n_cases cases and 5. sizes (module docstring); adds res["occlusion"],
    res["sizes"]. The text share of the score is the mean over all cases."""
    import numpy as np
    import torch
    import make_embeddings as me
    nI, E, U = P.nI, out["E"], out["U"]
    prof = {}
    with open(inputs.profile_dir / "llm" / "item_llm_profiles.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                prof[int(r["item_idx"])] = r["text"]
    emb_meta = tr.read_json(inputs.emb_dir / "meta.json")
    settings = me.Settings(**emb_meta["config"])
    enc = me.load_encoder(settings, device)
    rho = P.g.text_rho
    occl = {"pred_vs_actual_corr": [], "top_rank": [], "rand_rank": [], "top_dscore": [],
            "rand_dscore": [], "full_text_diff": [], "n_sent": []}
    enc_time, enc_texts = 0.0, 0
    for c in cases[:n_cases]:
        u, b, j = c["u"], c["b"], c["j"]
        sents = sentences(prof[j])
        if len(sents) < 2:
            continue
        texts = [prof[j]] + [" ".join(sents[:i] + sents[i + 1:]) for i in range(len(sents))]
        t0 = time.time()
        vec, _ = me.encode(enc, texts, settings)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        enc_time += time.time() - t0
        enc_texts += len(texts)
        vec = torch.from_numpy(vec).to(device)
        occl["full_text_diff"].append(float((vec[0] - P.text_e[j]).abs().max()))
        js, ws = liked(u)
        wj = float(ws[list(js).index(j)])
        with torch.no_grad():
            proj = P.g.text_entity_proj(vec) * rho
        eb = E[b]
        pred = [float(wj * ((proj[0] - proj[i]) @ eb) / out["m1"][u]) for i in range(1, len(texts))]
        base = float(E[b] @ U[u])
        actual, ranks = [], []
        for i in range(1, len(texts)):
            te = P.text_e.clone()
            te[j] = vec[i]
            o2 = P.run(te, parts=False)
            sc2 = o2["E"][:nI] @ o2["U"][u]
            actual.append(base - float(sc2[b]))
            ranks.append(rank_of(sc2, b, c["bought"]))
        if len(pred) >= 3 and np.std(pred) > 0 and np.std(actual) > 0:
            occl["pred_vs_actual_corr"].append(float(np.corrcoef(pred, actual)[0, 1]))
        ti = int(np.argmax(pred))
        ri = rng.choice([i for i in range(len(pred)) if i != ti])
        occl["top_rank"].append(ranks[ti])
        occl["rand_rank"].append(ranks[ri])
        occl["top_dscore"].append(actual[ti] / base)
        occl["rand_dscore"].append(actual[ri] / base)
        occl["n_sent"].append(len(sents))

    def med(key, nd=None):
        if not occl[key]:
            return None
        v = float(np.median(occl[key]))
        return round(v, nd) if nd else v

    def mean(values, nd=4):
        return round(float(np.mean(values)), nd) if values else None

    res["occlusion"] = {
        "cases": len(occl["top_rank"]),
        "full_text_reproduce_max_abs": max(occl["full_text_diff"]) if occl["full_text_diff"] else None,
        "pred_vs_actual_corr_median": med("pred_vs_actual_corr", 3),
        "top_sentence_rank_median": med("top_rank"),
        "random_sentence_rank_median": med("rand_rank"),
        "top_sentence_score_drop_mean": mean(occl["top_dscore"]),
        "random_sentence_score_drop_mean": mean(occl["rand_dscore"]),
        "rec_text_share_of_score_mean": mean([c["rec_text_share"] for c in cases]),
        "simcse_texts_per_second": round(enc_texts / enc_time, 1) if enc_time else None,
    }
    log("occlusion " + json.dumps(res["occlusion"]))

    # ---- 5. sizes
    aux_texts = []
    with open(inputs.profile_dir / "llm" / "aux_llm_profiles.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                aux_texts.append(json.loads(line)["text"])
    n_sent_items = sum(len(sentences(t)) for t in prof.values())
    n_sent_aux = sum(len(sentences(t)) for t in aux_texts)
    tps = res["occlusion"]["simcse_texts_per_second"] or 1
    res["sizes"] = {"items": len(prof), "item_sentences": n_sent_items,
                    "item_words": sum(len(t.split()) for t in prof.values()),
                    "aux": len(aux_texts), "aux_sentences": n_sent_aux,
                    "aux_words": sum(len(t.split()) for t in aux_texts),
                    "precompute_texts": n_sent_items + n_sent_aux,
                    "precompute_minutes_est": round((n_sent_items + n_sent_aux) / tps / 60, 1)}
    log("sizes " + json.dumps(res["sizes"]))


def pct(x) -> str:
    return "-" if x is None else f"{x * 100:.1f}%"


def table(results: list) -> str:
    """The design doc's 2.3 / 2.4 tables (markdown) from measure() results, one column per run."""
    us = lambda r, *ks: sum(r["user_side_shares"][k]["mean"] for k in ks)          # noqa: E731
    occ = lambda r, k: r.get("occlusion", {}).get(k)                               # noqa: E731
    rows = [
        ("분해: 몫 합과 점수의 상대 차이 최대", lambda r: f"{r['score_rel_err_max']:.1e}"),
        ("손님 고유", lambda r: pct(us(r, "own"))),
        ("기록 (상품 고유 + 상품 글)", lambda r: pct(us(r, "rec_id", "rec_text"))),
        ("속성 (속성 고유 + 속성 글)", lambda r: pct(us(r, "attr_id", "attr_text"))),
        ("말로 풀 수 있는 몫 (기록 + 속성)", lambda r: pct(r["explainable_user_side"]["mean"])),
        ("그중 설명 글에서 온 몫", lambda r: pct(r["text_share_user_side"]["mean"])),
        ("집중도: 가장 큰 하나", lambda r: pct(r["concentration"]["top1_mean"])),
        ("집중도: 가장 큰 둘", lambda r: pct(r["concentration"]["top2_mean"])),
        ("10위 밖으로 (근거 상품을 뺐을 때)", lambda r: pct(r["cf_top"]["out_of_top10"])),
        ("10위 밖으로 (무작위 상품을 뺐을 때)", lambda r: pct(r["cf_random"]["out_of_top10"])),
        ("1위 유지 (근거 상품을 뺐을 때)", lambda r: pct(r["cf_top"]["still_rank1"])),
        ("1위 유지 (무작위 상품을 뺐을 때)", lambda r: pct(r["cf_random"]["still_rank1"])),
        ("문장 빼기: 예측과 실제 변화의 상관 (중앙값)", lambda r: "-" if occ(r, "pred_vs_actual_corr_median") is None
         else f"{occ(r, 'pred_vs_actual_corr_median'):.2f}"),
        ("문장 빼기: 점수 감소 (가장 큰 문장)", lambda r: pct(occ(r, "top_sentence_score_drop_mean"))),
        ("문장 빼기: 점수 감소 (무작위 문장)", lambda r: pct(occ(r, "random_sentence_score_drop_mean"))),
        ("문장 빼기: 순위 중앙값 (가장 큰 / 무작위)", lambda r: "-" if occ(r, "top_sentence_rank_median") is None
         else f"{occ(r, 'top_sentence_rank_median'):g} / {occ(r, 'random_sentence_rank_median'):g}"),
    ]
    head = "| | " + " | ".join(r["domain"] for r in results) + " |"
    lines = [head, "|---" * (len(results) + 1) + "|"]
    lines += ["| " + name + " | " + " | ".join(f(r) for r in results) + " |" for name, f in rows]
    pairs = ", ".join(f"{r['domain']} {r['pairs']:,}" for r in results)
    return "\n".join(lines) + f"\n\n쌍 수 (손님 × 상위 {TOP}): {pairs}\n"


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="measure how a run's scores split into reasons")
    p.add_argument("run", type=Path, nargs="?", help="training run folder, e.g. data/<domain>/train/<run>")
    p.add_argument("--device", default="cuda", help="cuda or cpu (default cuda)")
    p.add_argument("--users", type=int, default=200, help="sampled users (default 200)")
    p.add_argument("--cases", type=int, default=40, help="sentence occlusion cases (default 40, 0 = skip)")
    p.add_argument("--out", type=Path, help="write the results as JSON here")
    p.add_argument("--table", type=Path, nargs="+", metavar="JSON", help="print the tables of measured JSON files")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    try:
        if a.table:
            print(table([json.loads(f.read_text(encoding="utf-8")) for f in a.table]), end="")
            return 0
        if a.run is None:
            raise ee.UsageError("학습 실행 폴더나 --table을 주세요")
        if a.users < 1 or a.cases < 0:
            raise ee.UsageError(f"--users는 1 이상, --cases는 0 이상이어야 합니다: {a.users}, {a.cases}")
        import torch
        if a.device.startswith("cuda") and not torch.cuda.is_available():
            raise ee.UsageError("CUDA를 쓸 수 없습니다 (--device cpu로 실행하거나 GPU를 확인하세요)")
        res = measure(a.run, a.device, a.users, a.cases)
    except (ee.UsageError, ValueError, FileNotFoundError) as e:
        print(f"오류: {e}")
        return 2
    except mp.TrackingError as e:
        print(f"추적 오류: {e}")
        return 3
    if a.out:
        a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"완료: {res['domain']} {res['pairs']:,}쌍, {res['total_seconds']}초")
    return 0


if __name__ == "__main__":
    sys.exit(main())
