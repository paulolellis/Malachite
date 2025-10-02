
import os, json, re, sys
from typing import List, Dict
import PyPDF2

def read_pdf(path: str) -> str:
    try:
        reader = PyPDF2.PdfReader(open(path, "rb"))
    except Exception as e:
        print(f"[pdf] ERROR opening {path}: {e}", file=sys.stderr)
        return ""
    texts = []
    for i in range(len(reader.pages)):
        try:
            t = reader.pages[i].extract_text() or ""
        except Exception as e:
            print(f"[pdf] WARN extracting page {i} of {path}: {e}", file=sys.stderr)
            t = ""
        texts.append(t)
    return "\n".join(texts)

def chunk(text: str, max_chars: int = 2000):
    parts = re.split(r"(?<=[.!?])\s+|\n{2,}", text)
    chunks = []
    cur = ""
    for p in parts:
        if len(cur) + len(p) > max_chars and cur:
            chunks.append(cur.strip())
            cur = p
        else:
            cur = (cur + " " + p).strip()
    if cur:
        chunks.append(cur.strip())
    return [c for c in chunks if len(c) >= 200]

def make_pairs_from_pdfs(pdf_paths, out_path: str = "pairs.jsonl") -> None:
    rows = []
    total_chunks = 0
    for p in pdf_paths:
        raw = read_pdf(p)
        if not raw.strip():
            print(f"[pdf] WARN no text extracted from {p}. If this is a scanned PDF, run OCR first (e.g., ocrmypdf).")
            continue
        ch = chunk(raw, max_chars=3000)
        total_chunks += len(ch)
        print(f"[pdf] {p}: extracted {len(ch)} chunks")
        for c in ch:
            q = " ".join(c.split()[:15])
            rows.append({"query": q, "pos_doc": c})
    if not rows:
        print("[pdf] No pairs created. Ensure PDFs contain selectable text or run OCR.")
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[pdf] Wrote {len(rows)} pairs to {out_path} (from {len(pdf_paths)} PDFs, {total_chunks} chunks).")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdfs", nargs="+", required=True, help="Paths to PDF files")
    ap.add_argument("--out", default="pairs.jsonl", help="Output JSONL")
    args = ap.parse_args()
    make_pairs_from_pdfs(args.pdfs, args.out)
