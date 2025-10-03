
import json, argparse
from mafin import MAFin
from whitebox_train import train_whitebox
from blackbox_ollama import embed_ollama

def answerish(text, q):
    # extrai linha mais relevante por sobreposição de tokens
    qw = set(q.lower().split())
    best = ""
    best_score = -1
    for line in text.split("\n"):
        s = sum(1 for w in line.lower().split() if w in qw)
        if s > best_score:
            best_score = s; best = line
    return best.strip()

def rank_blackbox(docs, q, bb_model):
    import numpy as np
    D = embed_ollama(docs, bb_model)
    qv = embed_ollama([q], bb_model)
    scores = (qv @ D.T)[0]
    order = np.argsort(-scores)
    return [(float(scores[i]), i) for i in order]
from index_faiss import FaissIP

def load_docs(pairs_path):
    rows = [json.loads(l) for l in open(pairs_path, "r", encoding="utf-8")]
    docs, seen = [], set()
    for r in rows:
        d = r["pos_doc"]
        if d not in seen:
            seen.add(d); docs.append(d)
    return docs

def main(pairs_path, lambda_bb=0.5, bb_model="nomic-embed-text", epochs=1, device="cpu", k=5):
    wb = train_whitebox(pairs_path, epochs=epochs, device=device, show_progress=False, verbose=True)
    ma = MAFin(wb, lambda_bb=lambda_bb, bb_model=bb_model, device=device)
    docs = load_docs(pairs_path)
    E = ma.encode(docs)
    idx = FaissIP(E.shape[1]); idx.add(E)

    # patch lellis, 20251003 1703
    # print("[chat] ready. Ctrl+C to exit.")
    # while True:
    #     try:
    #         q = input("Q> ").strip()
    #     except (EOFError, KeyboardInterrupt):
    #         print(); break
    #     if not q:
    #         continue
    #     Q = ma.encode([q])
    #     D, I = idx.search(Q, k)
    #     for rank, (score, doc_id) in enumerate(zip(D[0], I[0]), start=1):
    #         snippet = docs[doc_id][:240].replace("\n"," ")
    #         print(f"{rank:2d}. {score:.3f}  {snippet}...")

    print("[chat] ready. Ctrl+C to exit.")
    while True:
        try: q = input("Q> ").strip()
        except (EOFError, KeyboardInterrupt): print(); break
        if not q: continue

        # MAFin
        Q = ma.encode([q]); Dm, Im = idx.search(Q, k)
        print("--- MAFin top ---")
        for rank, (score, doc_id) in enumerate(zip(Dm[0], Im[0]), 1):
            snippet = docs[doc_id][:220].replace("\n"," ")
            print(f"{rank:2d}. {score:.3f}  id={doc_id}  {snippet}...")
        print("→ answer:", answerish(docs[Im[0][0]], q))

        # Black-box puro
        bb = rank_blackbox(docs, q, bb_model)[:k]
        print("--- Black-box top ---")
        for rank, (score, doc_id) in enumerate(bb, 1):
            snippet = docs[doc_id][:220].replace("\n"," ")
            print(f"{rank:2d}. {score:.3f}  id={doc_id}  {snippet}...")
        print("→ answer:", answerish(docs[bb[0][1]], q))
    
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--lambda_bb", type=float, default=0.5)
    ap.add_argument("--bb_model", default="nomic-embed-text")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()
    main(args.pairs, args.lambda_bb, args.bb_model, args.epochs, args.device, args.k)
