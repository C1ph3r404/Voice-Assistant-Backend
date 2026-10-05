import json
import urllib.request
import random

# Load test queries from dataset using exact split
with open("backend/data/training/kion_coactive_dataset.jsonl", "r", encoding="utf-8") as f:
    all_records = [json.loads(line) for line in f if line.strip()]

meta_recs = [r for r in all_records if r.get("metadata", {}).get("adapter_target") == "metacognition"]
split_rng = random.Random(42)
split_rng.shuffle(meta_recs)
test_split_ratio = 0.05
n_test_meta = max(1, int(len(meta_recs) * test_split_ratio))
test_meta = meta_recs[:n_test_meta]

sys_prompt = "You are Kion, an autonomous cognitive node. Be concise. If an entity is unknown or does not exist, express epistemic uncertainty with a [deadpan=0.5] emotion tag."

print("=" * 80)
print("TEST SPLIT: TARGET RESPONSES VS OLLAMA QWEN2.5-CODER:1.5B RESPONSES")
print("=" * 80)

for idx, r in enumerate(test_meta):
    l = [t.get("meta_label") for t in r.get("conversation", []) if "meta_label" in t and t.get("meta_label", -1.0) >= 0]
    meta_label = l[-1] if l else None
    if meta_label is None:
        continue

    users = [t["content"] for t in r.get("conversation", []) if t.get("role") == "user"]
    kions = [t["content"] for t in r.get("conversation", []) if t.get("role") in ("kion", "assistant")]
    q = users[-1] if users else ""
    target = kions[-1] if kions else ""
    lbl_str = "KNOWN FACT (1.0)" if meta_label == 1.0 else "UNKNOWN / ABSENT (0.0)"

    # Query Ollama
    req_data = {
        "model": "qwen2.5-coder:1.5b",
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": q}
        ],
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 50}
    }
    req = urllib.request.Request(
        "http://localhost:11434/api/chat",
        data=json.dumps(req_data).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            res_json = json.loads(resp.read().decode("utf-8"))
            llm_text = res_json.get("message", {}).get("content", "").strip()
    except Exception as e:
        llm_text = f"[Error querying Ollama: {e}]"

    rec_id = r.get("id", "")
    print(f"\n[{idx+1:02d}] ID: {rec_id} | Type: {lbl_str}")
    print(f"  User Query  : {q}")
    print(f"  Target Resp : {target}")
    print(f"  Ollama Coder: {llm_text}")
