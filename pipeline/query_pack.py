"""Search a .chpack from the command line, using the same hybrid search as the browser.

  python query_pack.py ../dist/knowledge.chpack "How do I change the session timeout?"

Keyword (BM25) and meaning (vector) rankings are merged with reciprocal rank
fusion. The browser app (assistant-ui/src/app/assistant/retrieval.ts) uses the
same tokenizer, constants and fusion, so results should match.
"""
from __future__ import annotations

import json
import math
import re
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

STOPWORDS = set(
    ("a an and are as at be by can do does for from how i if in into is it its me my of on or "
     "the this that to was what when where which who why will with you your").split()
)
RRF_K = 60
CANDIDATES = 20


def tokenize(text: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", text.lower()) if len(t) > 1 and t not in STOPWORDS]


def read_pack(path: Path):
    data = path.read_bytes()
    assert data[:8] == b"CHPACK01", "not a .chpack file"
    (hlen,) = struct.unpack("<I", data[8:12])
    header = json.loads(data[12:12 + hlen])
    base = 12 + hlen
    files = {f["name"]: data[base + f["offset"]: base + f["offset"] + f["length"]] for f in header["files"]}
    return header["manifest"], files


class Bm25:
    def __init__(self, docs: list[str], k1=1.2, b=0.75):
        self.k1, self.b = k1, b
        self.tf = []
        self.df: dict[str, int] = {}
        for d in docs:
            counts: dict[str, int] = {}
            for t in tokenize(d):
                counts[t] = counts.get(t, 0) + 1
            self.tf.append(counts)
            for t in counts:
                self.df[t] = self.df.get(t, 0) + 1
        self.len = [sum(c.values()) for c in self.tf]
        self.avg = sum(self.len) / max(1, len(docs))

    def scores(self, query: str) -> list[float]:
        n = len(self.tf)
        terms = set(tokenize(query))
        out = []
        for counts, dl in zip(self.tf, self.len):
            s = 0.0
            for t in terms:
                tf = counts.get(t)
                if not tf:
                    continue
                df = self.df[t]
                idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                s += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * dl / self.avg))
            out.append(s)
        return out


def rank(scores, limit):
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    return [i for i in order if scores[i] > 0][:limit]


def main():
    pack, question = Path(sys.argv[1]), " ".join(sys.argv[2:])
    manifest, files = read_pack(pack)
    chunks = json.loads(files["chunks.json"])
    dim = manifest["embedding"]["dim"]
    vectors = np.frombuffer(files["vectors.f32"], dtype="<f4").reshape(-1, dim)

    from llama_cpp import Llama, LLAMA_POOLING_TYPE_CLS

    with tempfile.NamedTemporaryFile(suffix=".gguf") as tmp:
        tmp.write(files["embedder.gguf"])
        tmp.flush()
        emb = Llama(model_path=tmp.name, embedding=True, n_ctx=512, n_batch=512, n_ubatch=512,
                    pooling_type=LLAMA_POOLING_TYPE_CLS, verbose=False)
        q = np.asarray(emb.embed(manifest["embedding"]["queryPrefix"] + question), dtype=np.float32)
    q /= np.linalg.norm(q)

    bm25 = Bm25([f"{c['section']}\n{c['text']}" for c in chunks])
    kw = rank(bm25.scores(question), CANDIDATES)
    vec = rank(list(vectors @ q + 1.0), CANDIDATES)  # +1 keeps every cosine positive
    fused: dict[int, float] = {}
    for lst in (kw, vec):
        for r, i in enumerate(lst):
            fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + r + 1)
    top = sorted(fused, key=lambda i: -fused[i])[:5]
    print(f"Q: {question}")
    for i in top:
        c = chunks[i]
        tags = ("K" if i in kw[:5] else "-") + ("V" if i in vec[:5] else "-")
        print(f"  [{tags}] p.{c['page']:>3}  {c['section']}  (cos {float(vectors[i] @ q):.3f})")


if __name__ == "__main__":
    main()
