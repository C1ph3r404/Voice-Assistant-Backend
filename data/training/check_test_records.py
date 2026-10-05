import os
import json
import random

with open("backend/data/training/kion_coactive_dataset.jsonl", "r", encoding="utf-8") as f:
    all_records = [json.loads(line) for line in f if line.strip()]

meta_recs = [r for r in all_records if r.get("metadata", {}).get("adapter_target") == "metacognition"]
split_rng = random.Random(42)
split_rng.shuffle(meta_recs)
test_split_ratio = 0.05
n_test_meta = max(1, int(len(meta_recs) * test_split_ratio))
test_meta = meta_recs[:n_test_meta]

print(f"Total meta records: {len(meta_recs)}, Test meta records: {len(test_meta)}")
labels = []
for idx, r in enumerate(test_meta):
    l = [t.get("meta_label") for t in r.get("conversation", []) if "meta_label" in t and t.get("meta_label", -1.0) >= 0]
    meta_label = l[-1] if l else None
    labels.append(meta_label)
    users = [t["content"] for t in r.get("conversation", []) if t.get("role") == "user"]
    kions = [t["content"] for t in r.get("conversation", []) if t.get("role") in ("kion", "assistant")]
    last_user = users[-1] if users else ""
    last_kion = kions[-1] if kions else ""
    cat = r.get("category", "")
    sub = r.get("sub_category", "")
    rec_id = r.get("id", "")
    print(f"[{idx+1:02d}] ID: {rec_id} | Label: {meta_label} | Cat: {cat} / {sub}")
    print(f"     User: {last_user[:90]}")
    print(f"     Kion: {last_kion[:90]}")

print("\nLabel distribution in test split:")
print({0.0: labels.count(0.0), 1.0: labels.count(1.0), None: labels.count(None)})
