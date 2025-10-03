
import json, argparse
from whitebox_train import train_whitebox
from mafin import MAFin
from index_faiss import FaissIP
from blackbox_ollama import embed_ollama

def build_doc_catalog(train_rows, test_rows):
    docs, seen = [], set()
    for r in train_rows + test_rows:
        d = r["positive_text"]
        if d not in seen:
            seen.add(d); docs.append(d)
    id_of = {d:i for i,d in enumerate(docs)}
    return docs, id_of

def recall_at_k(true_ids, I, k=5):
    return sum(t in row[:k] for t,row in zip(true_ids, I)) / len(true_ids)

def main(train_path, test_path, lambda_bb=0.5, k=5, bb_model="nomic-embed-text",
         epochs=1, bsz=64, lr=2e-5, device="cpu", show_progress=False):
    train_rows = [json.loads(l) for l in open(train_path, "r", encoding="utf-8")]
    test_rows  = [json.loads(l) for l in open(test_path,  "r", encoding="utf-8")]
    assert len(train_rows) > 0 and len(test_rows) > 0, "train/test empty"

    tmp_pairs = "tmp_pairs.train.jsonl"
    with open(tmp_pairs, "w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps({"query": r["query"], "pos_doc": r["positive_text"]}, ensure_ascii=False) + "\n")
    wb = train_whitebox(tmp_pairs, epochs=epochs, bsz=bsz, lr=lr, device=device, show_progress=show_progress)
    ma = MAFin(wb, lambda_bb=lambda_bb, bb_model=bb_model, device=device)

    docs, id_of = build_doc_catalog(train_rows, test_rows)

    E_docs_bb = embed_ollama(docs, bb_model)
    E_docs_ma = ma.encode(docs)

    idx_bb = FaissIP(E_docs_bb.shape[1]); idx_bb.add(E_docs_bb)
    idx_ma = FaissIP(E_docs_ma.shape[1]); idx_ma.add(E_docs_ma)

    queries = [r["query"] for r in test_rows]
    true = [id_of[r["positive_text"]] for r in test_rows]

    Q_bb = embed_ollama(queries, bb_model)
    Q_ma = ma.encode(queries)

    _, I_bb = idx_bb.search(Q_bb, k)
    _, I_ma = idx_ma.search(Q_ma, k)

    print(f"Recall@{k} black-box: {recall_at_k(true, I_bb, k):.3f}")
    print(f"Recall@{k} MAFin(λ={lambda_bb}): {recall_at_k(true, I_ma, k):.3f}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="train.jsonl")
    ap.add_argument("--test", default="test.jsonl")
    ap.add_argument("--lambda_bb", type=float, default=0.5)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--bb_model", default="nomic-embed-text")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--bsz", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--show_progress", action="store_true")
    args = ap.parse_args()
    main(args.train, args.test, args.lambda_bb, args.k, args.bb_model,
         args.epochs, args.bsz, args.lr, args.device, args.show_progress)
