import os
import sys
import json
import random
import tarfile
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel, LoraConfig, load_peft_weights, set_peft_model_state_dict

# Extract checkpoint if present
if os.path.exists("/content/coactive_adapters_checkpoint.tar.gz") and not os.path.exists("/content/coactive_adapters"):
    print("[*] Extracting /content/coactive_adapters_checkpoint.tar.gz...")
    with tarfile.open("/content/coactive_adapters_checkpoint.tar.gz", "r:gz") as tar:
        tar.extractall("/content")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.llm.latent_memory import LatentRecurrentMemory
from backend.data.training.remote_train_coactive import (
    MetacognitiveHead,
    format_chatml_sample,
    build_metacognitive_token_mask,
    DynamicTieredPromptBuilder,
    DEFAULT_PROBE_LAYERS
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_id = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

print(f"[*] Loading tokenizer & backbone ({model_id}) on {device}...")
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=dtype,
    device_map="auto" if device.type == "cuda" else None,
    trust_remote_code=True
)

hidden_dim = model.config.hidden_size

# Dual LoRA
lora_latent = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], bias="none", task_type="CAUSAL_LM")
lora_meta = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], bias="none", task_type="CAUSAL_LM")
model = PeftModel(model, lora_latent, adapter_name="latent_memory")
model.add_adapter("metacognition", lora_meta)

memory = LatentRecurrentMemory(hidden_dim=hidden_dim, num_slots=64).to(device=device, dtype=dtype)
meta_head = MetacognitiveHead(hidden_dim=hidden_dim, probe_layers=DEFAULT_PROBE_LAYERS).to(device=device, dtype=dtype)

# Locate adapters dir
chk_dirs = ["/content/coactive_adapters", "backend/data/adapters/coactive_adapters"]
adapters_dir = next((d for d in chk_dirs if os.path.exists(d)), None)
if not adapters_dir:
    raise FileNotFoundError(f"Adapters directory not found in {chk_dirs}")

print(f"[*] Loading trained weights from: {adapters_dir}")
lat_w = os.path.join(adapters_dir, "latent_memory_adapter", "latent_memory_weights.pt")
if os.path.exists(lat_w):
    memory.load_state_dict(torch.load(lat_w, map_location=device), strict=False)
    print("  Loaded LatentRecurrentMemory weights.")

meta_w = os.path.join(adapters_dir, "metacognition_adapter")
if os.path.exists(os.path.join(meta_w, "adapter_model.safetensors")):
    w = load_peft_weights(meta_w, device=str(device))
    set_peft_model_state_dict(model, w, adapter_name="metacognition")
    print("  Loaded metacognition LoRA weights.")

head_w = os.path.join(adapters_dir, "metacognition_adapter", "meta_head.pt")
if os.path.exists(head_w):
    meta_head.load_state_dict(torch.load(head_w, map_location=device))
    print("  Loaded MetacognitiveHead weights.")

model.eval()
memory.eval()
meta_head.eval()
model.set_adapter("metacognition")

# Load Dataset & split exactly as in training
ds_paths = ["/content/kion_coactive_dataset.jsonl", "backend/data/training/kion_coactive_dataset.jsonl"]
ds_path = next((p for p in ds_paths if os.path.exists(p)), None)
with open(ds_path, "r", encoding="utf-8") as f:
    all_records = [json.loads(line) for line in f if line.strip()]

meta_recs = [r for r in all_records if r.get("metadata", {}).get("adapter_target") == "metacognition"]
split_rng = random.Random(42)
split_rng.shuffle(meta_recs)
test_split_ratio = 0.05
n_test_meta = max(1, int(len(meta_recs) * test_split_ratio))
test_meta = meta_recs[:n_test_meta]

prompt_builder = DynamicTieredPromptBuilder(seed=42)
eval_rng = random.Random(999)

print("\n" + "=" * 90)
print("METAPROBE DIAGNOSTIC & LLM GENERATION EVALUATION ON HELD-OUT TEST SAMPLES")
print("=" * 90)

passed = 0
failed = 0

for idx, rec in enumerate(test_meta):
    meta_label = -1.0
    for turn in rec.get("conversation", []):
        if "meta_label" in turn:
            meta_label = turn["meta_label"]
    if meta_label < 0.0:
        continue

    # Extract user query
    user_queries = [t["content"] for t in rec.get("conversation", []) if t.get("role") == "user"]
    query = user_queries[-1] if user_queries else ""

    # Build prompt up to user turn (WITHOUT assistant target turn)
    conv_prefix = []
    for turn in rec.get("conversation", []):
        conv_prefix.append(turn)
        if turn.get("role") == "user":
            break

    sys_prompt = prompt_builder.build_system_prompt(conv_prefix, eval_rng)
    prompt_text = f"<|im_start|>system\n{sys_prompt}<|im_end|>\n<|im_start|>user\n{query}<|im_end|>\n<|im_start|>assistant\n"
    prompt_ids = tokenizer.encode(prompt_text, return_tensors="pt").to(device)

    # Full dialogue with target for score computation
    full_text = format_chatml_sample(rec, prompt_builder=prompt_builder, rng=eval_rng, include_system=True)
    full_ids = tokenizer.encode(full_text, return_tensors="pt", truncation=True, max_length=1280).to(device)

    with torch.no_grad():
        # 1. Compute Meta Head Score on full dialogue with mask
        full_embeds = model.get_input_embeddings()(full_ids)
        M_0 = memory.get_initial_state(batch_size=1).to(device=device, dtype=full_embeds.dtype)
        combined = torch.cat([M_0, full_embeds], dim=1)
        out = model(inputs_embeds=combined, output_hidden_states=True)

        token_mask = build_metacognitive_token_mask(full_ids, tokenizer, num_slots=64, device=device)
        score = meta_head(out.hidden_states, token_mask=token_mask).item()
        pred = 1.0 if score >= 0.50 else 0.0
        is_correct = (pred == meta_label)

        if is_correct:
            passed += 1
            status_str = "[PASS]"
        else:
            failed += 1
            status_str = "[FAIL]"

        # 2. Run LLM generation conditioned on [M_0 ; Prompt]
        prompt_embeds = model.get_input_embeddings()(prompt_ids)
        prompt_combined = torch.cat([M_0, prompt_embeds], dim=1)
        gen_out = model.generate(
            inputs_embeds=prompt_combined,
            max_new_tokens=45,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.encode("<|im_end|>")[0]
        )
        gen_text = tokenizer.decode(gen_out[0], skip_special_tokens=True).strip()

    target_turns = [t["content"] for t in rec.get("conversation", []) if t.get("role") in ("kion", "assistant")]
    target_resp = target_turns[-1] if target_turns else ""

    print(f"\n[{idx+1:02d}] ID: {rec.get('id')} | True: {meta_label} | Head Score: {score:.4f} | Pred: {pred} | {status_str}")
    print(f"  Query    : {query}")
    print(f"  Target   : {target_resp[:110]}")
    print(f"  LLM Gen  : {gen_text[:110]}")

print("\n" + "=" * 90)
print(f"SUMMARY: Passed: {passed} / {passed + failed} ({passed/(passed+failed)*100:.1f}%) | Failed: {failed}")
print("=" * 90)
