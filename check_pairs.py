
import json, sys, itertools

def main(path="pairs.jsonl", show=3):
    try:
        rows = [json.loads(l) for l in open(path, "r", encoding="utf-8")]
    except Exception as e:
        print(f"[check] ERROR reading {path}: {e}")
        sys.exit(1)
    print(f"[check] pairs loaded: {len(rows)}")
    if not rows:
        print("[check] EMPTY. Re-run pdf_to_pairs or supply labeled pairs.")
        sys.exit(0)
    q_lens = [len(r.get("query","")) for r in rows]
    d_lens = [len(r.get("pos_doc","")) for r in rows]
    print(f"[check] avg |query|: {sum(q_lens)/len(q_lens):.1f} chars, avg |doc|: {sum(d_lens)/len(d_lens):.1f} chars")
    print("[check] sample rows:")
    for r in itertools.islice(rows, show):
        print("  - query:", r.get("query","")[:120].replace("\n"," "))
        print("    doc  :", r.get("pos_doc","")[:160].replace("\n"," "))
    if any(l < 5 for l in q_lens):
        print("[check] WARN: very short queries detected. Consider better synthetic queries.")
    if any(l < 100 for l in d_lens):
        print("[check] WARN: tiny docs detected. Consider larger chunks.")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="pairs.jsonl")
    ap.add_argument("--show", type=int, default=3)
    args = ap.parse_args()
    main(args.pairs, args.show)
