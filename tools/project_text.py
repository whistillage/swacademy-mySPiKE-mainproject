"""Profile text -> SPiKE projected text vector: the 64-d vector a trained model's item (or user, or aux) text
projection gives a profile, L2-normalized (length 1, so a dot product of two vectors is their cosine). Runs alone: it
needs only this file and the weights file, not the mySPiKE repository. text_proj_item.npz turns item profiles into
vectors, text_proj_user.npz user profiles, text_proj_aux.npz aux profiles (the same weights as the item file); vectors
of the same training run can be compared, also an item with a user or an aux node.

    python project_text.py text_proj_item.npz profiles.jsonl out [--device cpu] [--batch-size 64] [--encoder-only]

    profiles.jsonl   one JSON object per line, {"id": "...", "text": "..."}; the text is a finished profile
    out.f32          float32, little-endian, row-major [lines, 64], no header; row n = line n of the input
    out_ids.txt      line n = the id of row n

--encoder-only writes step 1's encoder vectors instead ([lines, 1024]): any text (a search question, say) made
comparable, by cosine, with the profiles' encoder vectors exported beside the weights file (<side>_text_encoder.f32).

From Python:

    from project_text import TextProjector
    vectors = TextProjector("text_proj_item.npz").vectors(["profile 1", "profile 2"])    # numpy [2, 64]

How one vector is made:
    1. The encoder the weights file names (a Hugging Face model at a fixed revision; its weights file must
       have the sha256 given there) reads the text, cut to max_length tokens. x = one vector per text by the
       pooling given there ("cls": the last layer's hidden state at the first token), L2-normalized only if
       the settings say so.
    2. v = W2 . relu(W1 . x + b1) + b2      (the trained projection; its dropout is off outside training)
    3. v / |v|

Needs torch, transformers, numpy (huggingface_hub comes with transformers). Uses the GPU if there is one.
Exit codes: 0 done, 2 error (bad input, encoder not available or not the one named).
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

MODEL_FILE_PATTERNS = ("*.json", "*.txt", "*.model")    # config and tokenizer files beside the weights file
WEIGHT_KEYS = ("w1", "b1", "w2", "b2")


class EncoderError(ValueError):
    """The encoder cannot be had, or is not the one the weights file names."""


def read_weights(path) -> tuple:
    """The projection weights (numpy float32) and the encoder settings stored with them."""
    with np.load(path) as z:
        missing = [k for k in (*WEIGHT_KEYS, "encoder") if k not in z.files]
        if missing:
            raise ValueError(f"가중치 파일에 {missing}이 없습니다: {path}")
        return {k: z[k].astype(np.float32) for k in WEIGHT_KEYS}, json.loads(str(z["encoder"]))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_encoder(settings: dict, device: str) -> tuple:
    """(tokenizer, model) at the settings' revision, from the Hugging Face cache, downloaded first if missing.
    The weights file must have the settings' sha256 before anything loads it."""
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    get = dict(repo_id=settings["model"], revision=settings["revision"],
               allow_patterns=[*MODEL_FILE_PATTERNS, settings["weights_file"]])
    try:
        folder = Path(snapshot_download(**get, local_files_only=True))
        if not (folder / settings["weights_file"]).is_file():
            raise FileNotFoundError(settings["weights_file"])
    except Exception:
        try:
            folder = Path(snapshot_download(**get))
        except Exception as e:
            raise EncoderError(f"인코더를 받을 수 없습니다: {settings['model']} @ {settings['revision']} ({e})") from None
    weights = folder / settings["weights_file"]
    if not weights.is_file() or sha256(weights) != settings["weights_sha256"]:
        raise EncoderError(f"인코더 가중치 파일이 없거나 sha256이 다릅니다: {weights}")
    tokenizer = AutoTokenizer.from_pretrained(folder)
    model, info = AutoModel.from_pretrained(folder, output_loading_info=True,
                                            use_safetensors=settings["weights_file"].endswith(".safetensors"))
    # transformers fills layers missing from the weights file with random values and only warns
    missing = [k for k in [*info.get("missing_keys", []), *info.get("mismatched_keys", [])]
               if settings["pooling"] == "pooler" or not str(k).startswith("pooler.")]
    if missing:
        raise EncoderError(f"인코더 가중치 파일에 없는 층이 있습니다: {', '.join(map(str, missing[:5]))}")
    return tokenizer, model.to(device=device, dtype=getattr(torch, settings["dtype"])).eval()


def pool(output, attention_mask, pooling: str):
    """One vector per text: "pooler" the model's pooler_output, "cls" the last layer's first token, "mean"
    the average of the last layer over the real tokens (padding left out)."""
    if pooling == "pooler":
        return output.pooler_output
    hidden = output.last_hidden_state
    if pooling == "cls":
        return hidden[:, 0]
    if pooling == "mean":
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
    raise ValueError(f"알 수 없는 pooling: {pooling}")


class TextProjector:
    """Profile texts -> projected text vectors. The encoder is loaded at the first encode(); project() alone
    (text vectors already made) does not need it. encoder=(tokenizer, model) uses that one instead."""

    def __init__(self, weights_path, device: str = None, batch_size: int = 64, encoder: tuple = None):
        import torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        weights, self.settings = read_weights(weights_path)
        self.weights = {k: torch.from_numpy(v).to(self.device) for k, v in weights.items()}
        self._encoder = encoder

    @property
    def encoder(self) -> tuple:
        if self._encoder is None:
            self._encoder = load_encoder(self.settings, self.device)
        return self._encoder

    def encode(self, texts: list) -> np.ndarray:
        """Step 1: the encoder's vectors [len(texts), 1024] (float32), in batches padded to their longest text."""
        import torch
        tokenizer, model = self.encoder
        out = np.empty((len(texts), self.weights["w1"].shape[1]), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start:start + self.batch_size]
                inputs = tokenizer(batch, padding=True, truncation=True, max_length=self.settings["max_length"],
                                   return_tensors="pt").to(self.device)
                vec = pool(model(**inputs), inputs["attention_mask"], self.settings["pooling"])
                if self.settings.get("normalize"):
                    vec = torch.nn.functional.normalize(vec, dim=-1)
                out[start:start + len(batch)] = vec.float().cpu().numpy()
        return out

    def project(self, text_vectors) -> np.ndarray:
        """Steps 2-3: encoder vectors [n, 1024] -> projected vectors [n, 64], length 1 (float32)."""
        import torch
        import torch.nn.functional as F
        w = self.weights
        with torch.inference_mode():
            x = torch.as_tensor(np.asarray(text_vectors, dtype=np.float32), device=self.device)
            v = F.linear(torch.relu(F.linear(x, w["w1"], w["b1"])), w["w2"], w["b2"])
            return F.normalize(v, dim=1).cpu().numpy()

    def vectors(self, texts: list) -> np.ndarray:
        return self.project(self.encode(list(texts)))


def read_profiles(path: Path) -> tuple:
    """(ids, texts) of a profiles.jsonl file."""
    ids, texts = [], []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                ids.append(str(row["id"]))
                texts.append(row["text"])
            except (ValueError, KeyError, TypeError):
                raise ValueError(f"{path} {n}번째 줄: {{\"id\": ..., \"text\": ...}} 형식의 JSON이 아닙니다") from None
            if not isinstance(texts[-1], str) or not texts[-1].strip():
                raise ValueError(f"{path} {n}번째 줄: text가 비었거나 문자열이 아닙니다")
    if not texts:
        raise ValueError(f"프로필이 없습니다: {path}")
    return ids, texts


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="profile texts -> SPiKE projected text vectors")
    p.add_argument("weights", type=Path, help="text_proj_item.npz, text_proj_user.npz or text_proj_aux.npz")
    p.add_argument("profiles", type=Path, help='JSONL, one {"id": ..., "text": ...} per line')
    p.add_argument("out", type=Path, help="writes <out>.f32 and <out>_ids.txt")
    p.add_argument("--device", default=None, help="cuda or cpu (default: cuda if there is one)")
    p.add_argument("--batch-size", type=int, default=64, help="texts per encoder batch (default 64)")
    p.add_argument("--encoder-only", action="store_true",
                   help="write the encoder vectors (step 1, [lines, 1024]) instead of the projected vectors")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    try:
        if a.batch_size < 1:
            raise ValueError(f"--batch-size는 1 이상이어야 합니다: {a.batch_size}")
        ids, texts = read_profiles(a.profiles)
        projector = TextProjector(a.weights, a.device, a.batch_size)
        vectors = projector.encode(texts) if a.encoder_only else projector.vectors(texts)
    except (ValueError, OSError) as e:
        print(f"오류: {e}")
        return 2
    np.ascontiguousarray(vectors, dtype="<f4").tofile(f"{a.out}.f32")
    Path(f"{a.out}_ids.txt").write_text("".join(i + "\n" for i in ids), encoding="utf-8", newline="\n")
    print(f"완료: {len(ids):,}개, {a.out}.f32, {a.out}_ids.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
