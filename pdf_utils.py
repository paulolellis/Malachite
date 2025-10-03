
import re, sys

def clean_text(t: str) -> str:
    if not t:
        return ""
    # de-hyphenate line-break hyphens: 'Gran-\nTurismo' -> 'GranTurismo'
    t = re.sub(r"(\w)-\n(\w)", r"\1\2", t)
    # normalize newlines and whitespace
    t = t.replace("\r", "\n")
    t = re.sub(r"[\t\f]+", " ", t)
    t = re.sub(r"\u00A0", " ", t)  # NBSP
    t = re.sub(r" +", " ", t)
    t = re.sub(r"\n\s*\n\s*", "\n\n", t)
    return t.strip()

def extract_pypdf(path: str) -> list:
    try:
        import PyPDF2
    except Exception as e:
        print("[pdf] PyPDF2 not installed.", file=sys.stderr); return []
    try:
        reader = PyPDF2.PdfReader(open(path, "rb"))
    except Exception as e:
        print(f"[pdf] ERROR opening {path}: {e}", file=sys.stderr); return []
    pages = []
    for i in range(len(reader.pages)):
        try:
            t = reader.pages[i].extract_text() or ""
        except Exception as e:
            print(f"[pdf] WARN extracting page {i} via PyPDF2: {e}", file=sys.stderr)
            t = ""
        pages.append(clean_text(t))
    return pages

def extract_pdfminer(path: str) -> list:
    try:
        from pdfminer.high_level import extract_text
    except Exception as e:
        print("[pdf] pdfminer.six not installed.", file=sys.stderr); return []
    try:
        t = extract_text(path) or ""
    except Exception as e:
        print(f"[pdf] ERROR pdfminer parsing {path}: {e}", file=sys.stderr); return []
    # pdfminer returns whole doc; split by double newlines to pseudo-pages
    pseudo_pages = re.split(r"\n\s*\n", t)
    return [clean_text(p) for p in pseudo_pages]

def extract_pymupdf(path: str) -> list:
    try:
        import fitz
    except Exception as e:
        print("[pdf] PyMuPDF not installed.", file=sys.stderr); return []
    try:
        doc = fitz.open(path)
    except Exception as e:
        print(f"[pdf] ERROR opening {path} with PyMuPDF: {e}", file=sys.stderr); return []
    pages = []
    for i, page in enumerate(doc):
        try:
            t = page.get_text("text") or ""
        except Exception as e:
            print(f"[pdf] WARN PyMuPDF page {i}: {e}", file=sys.stderr)
            t = ""
        pages.append(clean_text(t))
    return pages

def extract_pages(path: str, backend: str = "auto") -> list:
    if backend == "pypdf":
        return extract_pypdf(path)
    if backend == "pdfminer":
        return extract_pdfminer(path)
    if backend == "pymupdf":
        return extract_pymupdf(path)
    # auto: try pymupdf -> pdfminer -> pypdf
    for b in ("pymupdf", "pdfminer", "pypdf"):
        pages = globals()[f"extract_{b}"](path)
        if any(pages):
            print(f"[pdf] using backend={b}")
            return pages
    return []

def split_chunks(text: str, max_chars: int, min_chars: int, overlap: int, split_regex: str):
    # split by regex boundaries, then merge with windowing and overlap
    import math
    parts = re.split(split_regex, text)
    # reinsert delimiters (lost by split). Simple join with space.
    sents = [p.strip() for p in parts if p and p.strip()]
    chunks = []
    cur = ""
    for s in sents:
        if len(cur) + 1 + len(s) > max_chars and cur:
            if len(cur) >= min_chars:
                chunks.append(cur.strip())
            cur = s
        else:
            cur = (cur + " " + s).strip()
    if cur and len(cur) >= min_chars:
        chunks.append(cur.strip())

    if overlap > 0 and len(chunks) > 1:
        overlapped = []
        for i, ch in enumerate(chunks):
            if i == 0:
                overlapped.append(ch)
            else:
                prev = chunks[i-1]
                tail = prev[-overlap:]
                merged = (tail + " " + ch).strip()
                overlapped.append(merged)
        chunks = overlapped
    return chunks
