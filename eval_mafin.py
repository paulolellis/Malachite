import json, argparse
from mafin import MAFin
from index_faiss import FaissIP
from blackbox_ollama import embed_ollama
from whitebox_train import train_whitebox

def recall_at_k(true_ids, I, k=5):
    return sum(t in row[:k] for t, row in zip(true_ids, I)) / len(true_ids)

def main(pairs_path="pairs.jsonl", lambda_bb=0.5, k=5, bb_model="nomic-embed-text",
         epochs=2, bsz=64, lr=2e-5, device="cpu", show_progress=False):
    rows = [json.loads(l) for l in open(pairs_path, "r", encoding="utf-8")]
    if not rows:
        raise ValueError("pairs file is empty")
    docs = sorted({r["pos_doc"] for r in rows})
    id_of = {d: i for i, d in enumerate(docs)}
    true = [id_of[r["pos_doc"]] for r in rows]
    queries = [r["query"] for r in rows]

    wb = train_whitebox(pairs_path, epochs=epochs, bsz=bsz, lr=lr, device=device, show_progress=show_progress)
    ma = MAFin(wb, lambda_bb=lambda_bb, bb_model=bb_model, device=device)

    E_docs_bb = embed_ollama(docs, bb_model)
    E_docs_ma = ma.encode(docs)

    idx_bb = FaissIP(E_docs_bb.shape[1]); idx_bb.add(E_docs_bb)
    idx_ma = FaissIP(E_docs_ma.shape[1]); idx_ma.add(E_docs_ma)

    Q_bb = embed_ollama(queries, bb_model)
    Q_ma = ma.encode(queries)

    _, I_bb = idx_bb.search(Q_bb, k)
    _, I_ma = idx_ma.search(Q_ma, k)

    r_bb = recall_at_k(true, I_bb, k)
    r_ma = recall_at_k(true, I_ma, k)
    print(f"Recall@{k} black-box: {r_bb:.3f}")
    print(f"Recall@{k} MAFin(λ={lambda_bb}): {r_ma:.3f}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="pairs.jsonl")
    ap.add_argument("--lambda_bb", type=float, default=0.5)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--bb_model", default="nomic-embed-text")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bsz", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--device", default="cpu")  # "cpu" or "mps" on Apple Silicon
    ap.add_argument("--show_progress", action="store_true")
    args = ap.parse_args()
    main(args.pairs, args.lambda_bb, args.k, args.bb_model,
         args.epochs, args.bsz, args.lr, args.device, args.show_progress)
