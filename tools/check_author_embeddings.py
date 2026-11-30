"""Embedding design chapter 6: does our encoder give the authors' vectors for the authors' texts?

    python tools/check_author_embeddings.py ../SPiKE/spike/datasets/kg/amazon-book_kg \
        --config configs/embedding/simcse-roberta-large.json [--n 200] [--seed 2020]

Our profile texts differ from the authors', so our vectors cannot equal theirs. Instead, for each kind
(item, entity, user) a random sample of the authors' LLM profile texts (<kind>_llm_profiles.json,
{id: text}) is encoded with each pooling (pooler, cls, mean) and compared with the authors' vector of the
same id (<kind>_embeddings.npz): cosine similarity and norm. The pooling whose median cosine reaches
0.999 is the authors' method (design 6). The config's own pooling is ignored. Read-only.
"""

import argparse
import dataclasses
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import make_embeddings as me  # noqa: E402

KINDS = ("item", "entity", "user")       # the authors' file names; entity = our aux
MATCH = 0.999                            # design 6: median cosine needed to call it the same method


def author_sample(author_dir: Path, kind: str, n: int, seed: int) -> tuple:
    """(ids, texts, author vectors) of n random ids of a kind, ids in sorted order."""
    import numpy as np

    with open(author_dir / f"{kind}_llm_profiles.json", encoding="utf-8") as f:
        texts = json.load(f)
    npz = np.load(author_dir / f"{kind}_embeddings.npz")
    row = {i: r for r, i in enumerate(npz["ids"].tolist())}
    ids = sorted(random.Random(f"{seed}:{kind}").sample(sorted(set(texts) & set(row), key=int), n), key=int)
    return ids, [texts[i] for i in ids], npz["embeddings"][[row[i] for i in ids]]


def compare(ours, theirs) -> dict:
    """Row-wise cosine similarity and norms of two [n, d] arrays, summarized."""
    import numpy as np

    a, b = ours.astype(np.float64), theirs.astype(np.float64)
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    cos = (a * b).sum(axis=1) / (na * nb)
    return {"cos_median": float(np.median(cos)), "cos_min": float(cos.min()),
            "norm_ours": float(np.median(na)), "norm_theirs": float(np.median(nb)),
            "max_abs_diff": float(np.abs(a - b).max())}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Compare our encoder with the authors' book vectors (design 6).")
    p.add_argument("author_dir", type=Path, help="the authors' amazon-book_kg folder")
    p.add_argument("--config", required=True, type=Path, help="configs/embedding/<encoder>.json")
    p.add_argument("--n", type=int, default=200, help="texts per kind (default 200)")
    p.add_argument("--seed", type=int, default=2020)
    a = p.parse_args(argv)

    settings = me.load_settings(a.config)
    encoder = me.load_encoder(settings)
    print(f"{settings.model} @ {settings.revision[:7]}, {settings.dtype}, device {encoder.device}, "
          f"{a.n} texts per kind, seed {a.seed}")
    print(f"{'kind':7s} {'pooling':7s} {'cos median':>10s} {'cos min':>9s} {'norm ours':>9s} "
          f"{'norm authors':>12s} {'max |diff|':>10s}")
    best = {}
    for kind in KINDS:
        ids, texts, theirs = author_sample(a.author_dir, kind, a.n, a.seed)
        for pooling in me.POOLINGS:
            ours, counts = me.encode(encoder, texts, dataclasses.replace(settings, pooling=pooling))
            r = compare(ours, theirs)
            best.setdefault(pooling, []).append(r["cos_median"])
            print(f"{kind:7s} {pooling:7s} {r['cos_median']:10.6f} {r['cos_min']:9.6f} {r['norm_ours']:9.2f} "
                  f"{r['norm_theirs']:12.2f} {r['max_abs_diff']:10.4f}")
        cut = sum(c > settings.max_length for c in counts)
        print(f"{'':7s} tokens: max {max(counts)}, over max_length {settings.max_length}: {cut}")
    matched = [pooling for pooling, cos in best.items() if min(cos) >= MATCH]
    print("matches (median cosine >= 0.999 for every kind):", ", ".join(matched) or "none")
    return 0


if __name__ == "__main__":
    sys.exit(main())
