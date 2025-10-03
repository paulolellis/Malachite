
import json, argparse

def convert(in_path, out_path):
    rows = [json.loads(l) for l in open(in_path, "r", encoding="utf-8")]
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            q = r.get("query","").strip()
            pos = r.get("positive_text","").strip()
            if q and pos:
                f.write(json.dumps({"query": q, "pos_doc": pos}, ensure_ascii=False) + "\n")
    print(f"[convert] wrote pairs to {out_path}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out_train", default="pairs.train.jsonl")
    ap.add_argument("--out_test", default="pairs.test.jsonl")
    args = ap.parse_args()
    convert(args.train, args.out_train)
    convert(args.test, args.out_test)
