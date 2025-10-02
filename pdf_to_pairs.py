import os, json, re
from typing import List, Dict
import PyPDF2

def read_pdf(path: str) -> str:
    reader = PyPDF2.PdfReader(open(path, "rb"))
    texts = []
    for i in range(len(reader.pages)):
        t = reader.pages[i].extract_text() or ""
        texts.append(t)
    return "\n".join(texts)

def chunk(text: str, max_tokens: int = 256) -> List[str]:
    # naive chunk by sentences/lines length
    # since we don't have a tokenizer here, we split on periods and newlines
    sents = re.split(r"(?<=[.!?])\s+|\n+", text)
    chunks, cur = [], ""
    for s in sents:
        if len(cur) + len(s) > max_tokens and cur:
            chunks.append(cur.strip())
            cur = s
        else:
            cur = (cur + " " + s).strip()
    if cur:
        chunks.append(cur.strip())
    # filter small chunks
    return [c for c in chunks if len(c) > 40]

def make_pairs_from_pdfs(pdf_paths: List[str], out_path: str = "pairs.jsonl") -> None:
    rows = []
    for p in pdf_paths:
        raw = read_pdf(p)
        if not raw.strip():
            continue
        ch = chunk(raw, max_tokens=700)  # longer chunks for retrieval
        # create naive synthetic queries: first sentence fragment or a header-like line
        for i, c in enumerate(ch):
            # query heuristic: take first ~15 words of the chunk
            q = " ".join(c.split()[:15])
            rows.append({"query": q, "pos_doc": c})
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} pairs to {out_path}")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdfs", nargs="+", required=True, help="Paths to PDF files")
    ap.add_argument("--out", default="pairs.jsonl", help="Output JSONL")
    args = ap.parse_args()
    make_pairs_from_pdfs(args.pdfs, args.out)
