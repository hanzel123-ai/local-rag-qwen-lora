import json, random, argparse, os
ROLES = {"system","user","assistant"}

def read_jsonl(p):
    with open(p, "r", encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def normalize(obj):
    msgs=[]
    for m in obj.get("messages", []):
        role, content = m.get("role"), (m.get("content") or "").strip()
        if role in ROLES and content: msgs.append({"role":role,"content":content})
    if any(x["role"]=="user" for x in msgs) and any(x["role"]=="assistant" for x in msgs):
        return {"messages": msgs}

def write_jsonl(p, arr):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for x in arr: f.write(json.dumps(x, ensure_ascii=False)+"\n")

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--train_out", default="data/train.jsonl")
    ap.add_argument("--val_out", default="data/val.jsonl")
    ap.add_argument("--val_ratio", type=float, default=0.2)
    a=ap.parse_args()
    data=[normalize(o) for o in read_jsonl(a.input)]
    data=[x for x in data if x]
    random.seed(42); random.shuffle(data)
    n_val=max(1,int(len(data)*a.val_ratio))
    write_jsonl(a.train_out, data[n_val:])
    write_jsonl(a.val_out, data[:n_val])
    print(f"Total {len(data)} -> train {len(data[n_val:])}, val {len(data[:n_val])}")
