
import json, argparse
from mafin import MAFin
from whitebox_train import train_whitebox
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

    print("[chat] ready. Ctrl+C to exit.")
    while True:
        try:
            q = input("Q> ").strip()
        except (EOFError, KeyboardInterrupt):
            print(); break
        if not q:
            continue
        Q = ma.encode([q])
        D, I = idx.search(Q, k)
        for rank, (score, doc_id) in enumerate(zip(D[0], I[0]), start=1):
            snippet = docs[doc_id][:240].replace("\n"," ")
            print(f"{rank:2d}. {score:.3f}  {snippet}...")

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
