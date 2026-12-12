"""Build a knowledge pack (.chpack) from PDF manuals for the in-browser assistant.

Steps:
  1. Read each PDF's bookmark outline and split the text at those bookmarks,
     so every piece belongs to exactly one manual section.
  2. Convert tables to "cell | cell | cell" rows and drop page headers/footers.
  3. Cut long sections into pieces that fit the embedding model (512 tokens).
  4. Compute one vector per piece with the same GGUF embedding model the
     browser uses (bge-small-en-v1.5, CLS pooling, L2-normalized).
  5. Write one .chpack file: manifest + pieces + vectors + embedding model.

Usage:
  python build_pack.py --pdf ../sources/*.pdf \
      --embedder ../models/bge-small-en-v1.5-q8_0.gguf \
      --out ../dist/knowledge.chpack

  Add --no-embed to only extract and chunk (writes chunks_preview.md, no pack).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

PACK_MAGIC = b"CHPACK01"
PACK_FORMAT = 1

# bge-small-en-v1.5 model card: queries for short-query-to-passage retrieval
# use this prefix; passages use none. CLS pooling, 384 dims, max 512 tokens.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
EMBED_MAX_TOKENS = 512

SKIP_TITLES = {"content", "contents", "table of contents"}
# Page margins (fraction of page height) treated as running header/footer.
HEADER_FRACTION = 0.085
FOOTER_FRACTION = 0.91
MIN_BODY_WORDS = 8


@dataclass
class Section:
    doc_title: str
    source: str
    path: list[str]
    page: int  # 1-based page where the section starts
    start: tuple[int, float]  # (0-based page index, y from top)
    paragraphs: list[str] = field(default_factory=list)


@dataclass
class Chunk:
    id: str
    doc: str
    source: str
    path: list[str]
    page: int
    text: str
    tokens: int = 0

    @property
    def section(self) -> str:
        return " > ".join(self.path)

    def embed_text(self) -> str:
        return f"{self.section}\n{self.text}"


# ---------------------------------------------------------------- extraction

def clean_block(text: str) -> str:
    text = text.replace("­", "")  # soft hyphen
    # "1.\nDo this" / "•\nDo this" -> "1. Do this" / "• Do this"
    text = re.sub(r"^(\d+\.|[a-z]\.|•|–|-)\n", r"\1 ", text, flags=re.M)
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.split("\n")]
    return " ".join(ln for ln in lines if ln)


def table_to_text(table) -> str:
    rows = []
    for row in table.extract():
        cells = [re.sub(r"\s+", " ", c or "").strip() for c in row]
        if any(cells):
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def inside(b, box, tol=2.0) -> bool:
    x0, y0, x1, y1 = b
    bx0, by0, bx1, by1 = box
    return x0 >= bx0 - tol and y0 >= by0 - tol and x1 <= bx1 + tol and y1 <= by1 + tol


def page_items(page) -> list[tuple[float, str]]:
    """Returns (y_mid, text) items in reading order, tables as row text.

    Items are placed by their vertical midpoint: a bookmark usually points a few
    points below the top of its heading, so the heading's top edge alone would
    put it in the previous section."""
    h = page.rect.height
    top, bottom = h * HEADER_FRACTION, h * FOOTER_FRACTION
    items: list[tuple[float, str]] = []
    try:
        tables = list(page.find_tables().tables)
    except Exception:
        tables = []
    boxes = [tuple(t.bbox) for t in tables]
    for t in tables:
        txt = table_to_text(t)
        if txt:
            items.append(((t.bbox[1] + t.bbox[3]) / 2, txt))
    for x0, y0, x1, y1, txt, _no, btype in page.get_text("blocks"):
        if btype != 0 or y0 < top or y0 > bottom:
            continue
        if any(inside((x0, y0, x1, y1), bx) for bx in boxes):
            continue
        txt = clean_block(txt)
        if txt:
            items.append(((y0 + y1) / 2, txt))
    items.sort(key=lambda it: it[0])
    return items


def outline_sections(doc, source: str, doc_title: str) -> list[Section]:
    toc = doc.get_toc(simple=False)
    if not toc:
        raise SystemExit(f"{source}: the PDF has no bookmark outline; this builder needs one.")
    sections: list[Section] = []
    stack: list[str] = []
    for level, title, page1, dest in toc:
        title = re.sub(r"\s+", " ", title).strip()
        stack = stack[: level - 1] + [title]
        pidx = dest.get("page", page1 - 1) if isinstance(dest, dict) else page1 - 1
        y = 0.0
        to = dest.get("to") if isinstance(dest, dict) else None
        if to is not None and 0 <= pidx < doc.page_count:
            y = max(0.0, doc[pidx].rect.height - to.y)  # PDF y is from the bottom
        sections.append(Section(doc_title, source, list(stack), pidx + 1, (pidx, y)))
    sections.sort(key=lambda s: s.start)
    return sections


def extract_pdf(path: Path) -> list[Section]:
    doc = pymupdf.open(path)
    doc_title = (doc.metadata or {}).get("title") or path.stem
    sections = outline_sections(doc, path.name, doc_title)
    first = sections[0].start
    si = 0
    for pidx in range(doc.page_count):
        for y, txt in page_items(doc[pidx]):
            pos = (pidx, y)
            if pos < first:
                continue  # cover and notices before the first bookmark
            while si + 1 < len(sections) and sections[si + 1].start <= pos:
                si += 1
            sec = sections[si]
            if not sec.paragraphs and txt == sec.path[-1]:
                continue  # the heading line itself; the path already carries it
            sec.paragraphs.append(txt)
    keep = [s for s in sections if s.path[0].strip().lower() not in SKIP_TITLES]
    return keep


# ---------------------------------------------------------------- chunking

def split_long(paragraph: str, count, limit: int) -> list[str]:
    """Splits one over-long paragraph at sentence (then word) boundaries."""
    parts, cur = [], ""
    for sent in re.split(r"(?<=[.!?])\s+", paragraph):
        cand = f"{cur} {sent}".strip()
        if count(cand) <= limit:
            cur = cand
            continue
        if cur:
            parts.append(cur)
        if count(sent) <= limit:
            cur = sent
        else:  # a single huge sentence: cut by words
            words, cur = sent.split(), ""
            for w in words:
                cand = f"{cur} {w}".strip()
                if count(cand) > limit and cur:
                    parts.append(cur)
                    cur = w
                else:
                    cur = cand
    if cur:
        parts.append(cur)
    return parts


def chunk_sections(sections: list[Section], count, max_tokens: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for s in sections:
        body_words = sum(len(p.split()) for p in s.paragraphs)
        if body_words < MIN_BODY_WORDS:
            continue
        header_tokens = count(" > ".join(s.path)) + 2
        limit = max(64, max_tokens - header_tokens)
        paras: list[str] = []
        for p in s.paragraphs:
            paras.extend([p] if count(p) <= limit else split_long(p, count, limit))
        groups: list[list[str]] = []
        cur: list[str] = []
        for p in paras:
            if cur and count("\n".join(cur + [p])) > limit:
                groups.append(cur)
                # carry the previous paragraph over when it is short, for context
                cur = [cur[-1]] if count(cur[-1]) <= limit // 4 and count(cur[-1] + "\n" + p) <= limit else []
            cur.append(p)
        if cur:
            groups.append(cur)
        for i, g in enumerate(groups):
            text = "\n".join(g)
            if len(text.split()) < MIN_BODY_WORDS:
                continue
            slug = re.sub(r"[^a-z0-9]+", "-", s.path[-1].lower()).strip("-")[:40]
            cid = f"{Path(s.source).stem[:24]}-p{s.page}-{slug}" + (f"-{i + 1}" if len(groups) > 1 else "")
            chunks.append(Chunk(cid, s.doc_title, s.source, s.path, s.page, text))
    seen: dict[str, int] = {}
    for c in chunks:  # make ids unique
        n = seen.get(c.id, 0)
        seen[c.id] = n + 1
        if n:
            c.id = f"{c.id}-{n + 1}"
    return chunks


# ---------------------------------------------------------------- embedding

class Embedder:
    def __init__(self, gguf: Path):
        from llama_cpp import Llama, LLAMA_POOLING_TYPE_CLS

        self.llm = Llama(
            model_path=str(gguf),
            embedding=True,
            n_ctx=EMBED_MAX_TOKENS,
            n_batch=EMBED_MAX_TOKENS,
            n_ubatch=EMBED_MAX_TOKENS,
            pooling_type=LLAMA_POOLING_TYPE_CLS,
            verbose=False,
        )

    def count(self, text: str) -> int:
        return len(self.llm.tokenize(text.encode("utf-8"), add_bos=True))

    def embed(self, text: str) -> list[float]:
        import numpy as np

        v = np.asarray(self.llm.embed(text), dtype=np.float32).reshape(-1)
        n = float(np.linalg.norm(v))
        return (v / n if n else v).tolist()


def approx_count(text: str) -> int:
    return int(len(text.split()) * 1.35) + 2


# ---------------------------------------------------------------- pack

def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_pack(out: Path, manifest: dict, files: list[tuple[str, bytes]]) -> None:
    table, offset = [], 0
    for name, data in files:
        table.append({"name": name, "offset": offset, "length": len(data), "sha256": sha256(data)})
        offset += len(data)
    header = json.dumps({"format": PACK_FORMAT, "manifest": manifest, "files": table}, ensure_ascii=False).encode()
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        f.write(PACK_MAGIC)
        f.write(struct.pack("<I", len(header)))
        f.write(header)
        for _name, data in files:
            f.write(data)


def write_preview(path: Path, chunks: list[Chunk]) -> None:
    lines = [f"# {len(chunks)} pieces\n"]
    for c in chunks:
        lines.append(f"## {c.id}\n`{c.source}` · p.{c.page} · {c.tokens} tokens\n\n**{c.section}**\n\n{c.text}\n")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdf", nargs="+", required=True, type=Path)
    ap.add_argument("--embedder", type=Path, help="GGUF embedding model (bge-small-en-v1.5)")
    ap.add_argument("--out", type=Path, default=Path("../dist/knowledge.chpack"))
    ap.add_argument("--name", default="Projector documentation")
    ap.add_argument("--max-tokens", type=int, default=350, help="max tokens per piece (<= 512)")
    ap.add_argument("--no-embed", action="store_true", help="only extract and chunk")
    args = ap.parse_args()
    if args.max_tokens > EMBED_MAX_TOKENS:
        ap.error(f"--max-tokens must be <= {EMBED_MAX_TOKENS}")

    embedder = None
    if not args.no_embed:
        if not args.embedder or not args.embedder.exists():
            ap.error("--embedder is required (path to bge-small-en-v1.5 GGUF), or use --no-embed")
        embedder = Embedder(args.embedder)
    count = embedder.count if embedder else approx_count

    sections, sources = [], []
    for pdf in args.pdf:
        secs = extract_pdf(pdf)
        sections.extend(secs)
        data = pdf.read_bytes()
        sources.append({"file": pdf.name, "title": secs[0].doc_title if secs else pdf.stem,
                        "sha256": sha256(data), "sections": len(secs)})
        print(f"{pdf.name}: {len(secs)} sections", file=sys.stderr)

    chunks = chunk_sections(sections, count, args.max_tokens)
    for c in chunks:
        c.tokens = count(c.embed_text())
    preview = args.out.with_name(args.out.stem + "_preview.md")
    preview.parent.mkdir(parents=True, exist_ok=True)
    write_preview(preview, chunks)
    print(f"{len(chunks)} pieces · max {max(c.tokens for c in chunks)} tokens · preview: {preview}", file=sys.stderr)
    if embedder is None:
        return

    import numpy as np

    vectors = np.zeros((len(chunks), 0), dtype=np.float32)
    rows = []
    for i, c in enumerate(chunks, 1):
        rows.append(embedder.embed(c.embed_text()))
        if i % 25 == 0 or i == len(chunks):
            print(f"  embedded {i}/{len(chunks)}", file=sys.stderr)
    vectors = np.asarray(rows, dtype="<f4")
    dim = int(vectors.shape[1])

    probe_text = QUERY_PREFIX + "How do I turn on the projector?"
    probe = embedder.embed(probe_text)
    emb_bytes = args.embedder.read_bytes()
    manifest = {
        "name": args.name,
        "createdAt": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "sources": sources,
        "chunkCount": len(chunks),
        "embedding": {
            "file": args.embedder.name,
            "sha256": sha256(emb_bytes),
            "dim": dim,
            "pooling": "cls",
            "normalized": True,
            "maxTokens": EMBED_MAX_TOKENS,
            "queryPrefix": QUERY_PREFIX,
            "probe": {"text": probe_text, "vector": [round(x, 6) for x in probe]},
        },
        "builder": {"script": "build_pack.py", "maxTokens": args.max_tokens},
    }
    chunk_json = json.dumps(
        [{"id": c.id, "doc": c.doc, "source": c.source, "section": c.section, "path": c.path,
          "page": c.page, "text": c.text} for c in chunks],
        ensure_ascii=False,
    ).encode()
    write_pack(args.out, manifest, [
        ("chunks.json", chunk_json),
        ("vectors.f32", vectors.tobytes()),
        ("embedder.gguf", emb_bytes),
    ])
    mb = args.out.stat().st_size / 1e6
    print(f"wrote {args.out} ({mb:.1f} MB, {len(chunks)} pieces, {dim}-dim vectors)", file=sys.stderr)


if __name__ == "__main__":
    main()
