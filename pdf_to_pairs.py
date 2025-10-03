
import os, json, argparse
from pdf_utils import extract_pages, split_chunks

def make_pairs_from_pdfs(pdf_paths, out_path="pairs.jsonl",
                         backend="auto",
                         page_mode=False,
                         max_chars=3000, min_chars=200, overlap=0,
                         split_regex=r"(?<=[.!?])\s+|\n{2,}",
                         preview=2):
    rows = []
    total_chunks = 0
    for p in pdf_paths:
        pages = extract_pages(p, backend=backend)
        if not any(pages):
            print(f"[pdf] WARN: no text from {p}. If scanned, run OCR.")
            continue
        print(f"[pdf] {p}: {len(pages)} pages extracted")

        if page_mode:
            # one chunk per page
            chs = [pg for pg in pages if len(pg) >= min_chars]
        else:
            # join and split by regex boundaries
            text = "\n\n".join(pages)
            chs = split_chunks(text, max_chars=max_chars, min_chars=min_chars, overlap=overlap, split_regex=split_regex)

        total_chunks += len(chs)
        print(f"[pdf] {p}: created {len(chs)} chunks")
        for c in chs:
            q = " ".join(c.split()[:15])
            rows.append({"query": q, "pos_doc": c})

        # preview
        for i, c in enumerate(chs[:preview]):
            print(f"[pdf] sample[{i}] {c[:120].replace('\n',' ')}...")

    if not rows:
        print("[pdf] No pairs created.")
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[pdf] Wrote {len(rows)} pairs to {out_path} (from {len(pdf_paths)} PDFs, total_chunks={total_chunks}).")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdfs", nargs="+", required=True)
    ap.add_argument("--out", default="pairs.jsonl")
    ap.add_argument("--backend", default="auto", choices=["auto","pypdf","pdfminer","pymupdf"])
    ap.add_argument("--page_mode", action="store_true", help="one chunk per page")
    ap.add_argument("--max_chars", type=int, default=3000)
    ap.add_argument("--min_chars", type=int, default=200)
    ap.add_argument("--overlap", type=int, default=0)
    ap.add_argument("--split_regex", default=r"(?<=[.!?])\s+|\n{2,}")
    ap.add_argument("--preview", type=int, default=2)
    args = ap.parse_args()
    make_pairs_from_pdfs(args.pdfs, args.out, args.backend, args.page_mode,
                         args.max_chars, args.min_chars, args.overlap, args.split_regex, args.preview)
