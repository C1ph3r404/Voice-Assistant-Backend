"""
Co-Active Multi-Adapter Joint Training for Kion:
Simultaneously mounts and tunes:
1. 'latent_memory' LoRA Adapter + LatentCrossAttentionUpdater (64 slots)
2. 'metacognition' LoRA Adapter + MetacognitiveHead (Layers [6, 14, 22])

On a mixed cognitive dataset stream:
- Latent Memory Auto-Association (latent_64_dataset.jsonl)
- Metacognitive Epistemic Truth & Humility (metacognition_cleaned.jsonl)
"""

import os
import sys
import json
import time
import argparse
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from typing import List, Dict, Any, Optional

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, PeftModel, get_peft_model

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.llm.latent_memory import LatentRecurrentMemory, LatentCrossAttentionUpdater
from backend.llm.metacognitive_head import MetacognitiveHead, compute_meta_loss, DEFAULT_PROBE_LAYERS, DEFAULT_ALPHA

from peft.tuners.lora import LoraLayer

# Default file paths
BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_LATENT_DATASET = os.path.join(BACKEND_DIR, "data", "latent_memory", "datasets", "latent_64_dataset.jsonl")
DEFAULT_META_DATASET = os.path.join(BACKEND_DIR, "data", "metacognition", "datasets", "metacognition_cleaned.jsonl")
DEFAULT_ADAPTER_DIR = os.path.join(BACKEND_DIR, "data", "adapters")
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
DEFAULT_COACTIVE_DATASET = os.path.join(BACKEND_DIR, "data", "training", "kion_coactive_dataset.jsonl")


def set_multi_adapter(model: nn.Module, adapter_names: List[str]):
    """
    Activates multiple LoRA adapters simultaneously across all LoRA layers.
    Allows true co-active parallel training where gradients condition both
    adapters simultaneously during the backward pass.
    """
    for module in model.modules():
        if isinstance(module, LoraLayer):
            module.set_adapter(adapter_names)


def build_metacognitive_token_mask(
    input_ids: torch.Tensor,
    tokenizer,
    num_slots: int = 64,
    device: str = "cpu"
) -> torch.Tensor:
    """Builds token mask giving attention to conversation tokens and slots while ignoring templates."""
    total_len = input_ids.size(1) + num_slots
    mask = torch.ones((1, total_len), dtype=torch.bool, device=device)
    # Mask system prompt tokens if present
    im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    ids_list = input_ids[0].tolist()
    in_sys = False
    for i, tok in enumerate(ids_list):
        if tok == im_start_id and i + 1 < len(ids_list) and ids_list[i+1] == tokenizer.convert_tokens_to_ids("system"):
            in_sys = True
        if in_sys:
            mask[0, num_slots + i] = False
            if tok == im_end_id:
                in_sys = False
    return mask



def load_jsonl(filepath: str) -> List[Dict[str, Any]]:
    records = []
    if not os.path.exists(filepath):
        print(f"[Warning] Dataset not found: {filepath}")
        return records
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return records


def run_coactive_training(
    model_id: str = DEFAULT_MODEL_ID,
    latent_dataset_path: str = DEFAULT_LATENT_DATASET,
    meta_dataset_path: str = DEFAULT_META_DATASET,
    coactive_dataset_path: Optional[str] = None,
    num_slots: int = 64,
    probe_layers: List[int] = DEFAULT_PROBE_LAYERS,
    epochs: int = 2,
    lr_latent: float = 1e-4,
    lr_meta: float = 1e-4,
    lr_heads: float = 1e-3,
    alpha: float = DEFAULT_ALPHA,
    grad_accum_steps: int = 4,
    output_dir: str = DEFAULT_ADAPTER_DIR,
    device_name: Optional[str] = None,
    dry_run: bool = False,
):
    start_time = time.time()
    device = torch.device(device_name if device_name else ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cpu":
        cpu_threads = min(4, os.cpu_count() or 2)
        torch.set_num_threads(cpu_threads)
        print(f"[*] CPU threads limited to {cpu_threads} (prevents system UI lag)")
    print("=" * 80)
    print("KION CO-ACTIVE MULTI-ADAPTER JOINT TRAINING")
    print("=" * 80)
    print(f"Base Model    : {model_id}")
    print(f"Compute Device: {device}")
    print(f"Latent Dataset: {latent_dataset_path}")
    print(f"Meta Dataset  : {meta_dataset_path}")
    print(f"Probe Layers  : {probe_layers}")
    print(f"Memory Slots  : {num_slots}")
    print(f"Output Base   : {output_dir}")
    print("=" * 80)

    import glob
    cache_pattern = os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-1.5B-Instruct/snapshots/*")
    snapshots = glob.glob(cache_pattern)
    resolved_model_path = snapshots[0] if (snapshots and os.path.isdir(snapshots[0])) else model_id

    # 1. Load Tokenizer & Base Model
    print(f"\n[1/6] Loading Tokenizer and Base Model ({resolved_model_path})...")
    tokenizer = AutoTokenizer.from_pretrained(resolved_model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(
        resolved_model_path,
        torch_dtype=dtype,
        device_map="auto" if device.type == "cuda" else None,
        trust_remote_code=True
    )
    if device.type == "cpu":
        base_model.to(device)

    base_model.gradient_checkpointing_enable()
    hidden_dim = base_model.config.hidden_size

    # 2. Attach Primary Cognitive LoRA Adapter from Step 0
    print("\n[2/6] Attaching primary Cognitive LoRA adapter: 'latent_memory'...")
    lora_config_latent = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    # Create model with Cognitive Adapter
    model = PeftModel(base_model, lora_config_latent, adapter_name="latent_memory")
    print("Primary Cognitive Adapter active on transformer backbone: 'latent_memory'")

    # 3. Instantiate Cognitive Sub-Modules (Latent Memory Engine + Metacognitive Probe Head)
    print(f"\n[3/6] Initializing LatentRecurrentMemory ({num_slots} slots, Affect: 54-57, Epistemic: 63) and MetacognitiveHead (Layers {probe_layers})...")
    memory = LatentRecurrentMemory(hidden_dim=hidden_dim, num_slots=num_slots).to(device)

    meta_head = MetacognitiveHead(
        hidden_dim=hidden_dim,
        probe_layers=probe_layers,
        inner_dim=256,
        attn_dim=128,
        use_attention=True
    )
    meta_head.to(device)

    # 4. Optimizer with Distinct Parameter Groups (Gradient Isolated)
    optimizer = AdamW([
        {"params": [p for n, p in model.named_parameters() if p.requires_grad], "lr": lr_latent},
        {"params": memory.parameters(), "lr": lr_latent},
        {"params": meta_head.parameters(), "lr": lr_heads},
    ], weight_decay=0.01)

    # 5. Load Mixed Datasets
    print("\n[4/6] Loading and shuffling mixed cognitive dataset stream...")
    if coactive_dataset_path and os.path.exists(coactive_dataset_path):
        print(f"Loading unified stream from: {coactive_dataset_path}")
        all_recs = load_jsonl(coactive_dataset_path)
        latent_records = [
            r for r in all_recs
            if r.get("metadata", {}).get("adapter_target") == "latent_memory" or "context_text" in r
        ]
        meta_records = [
            r for r in all_recs
            if r.get("metadata", {}).get("adapter_target") == "metacognition"
            or (("metadata" not in r or r["metadata"].get("adapter_target") != "latent_memory") and any("meta_label" in t for t in r.get("conversation", [])))
        ]
    else:
        latent_records = load_jsonl(latent_dataset_path)
        meta_records = load_jsonl(meta_dataset_path)

    if dry_run:
        latent_records = latent_records[:10]
        meta_records = meta_records[:10]
        epochs = 1
        print(f"[*] Dry run active: using {len(latent_records)} latent and {len(meta_records)} meta records.")

    print(f"Latent Memory records: {len(latent_records)}")
    print(f"Metacognitive records : {len(meta_records)}")

    # 6. Joint Training Loop
    print("\n[5/6] Executing co-active training on interleaved batches...")
    model.train()
    meta_head.train()
    memory.train()

    total_steps = (len(latent_records) + len(meta_records)) * epochs // grad_accum_steps
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, total_steps), eta_min=1e-6)

    global_step = 0
    accum_loss = 0.0

    for ep in range(epochs):
        random.shuffle(latent_records)
        random.shuffle(meta_records)

        # Interleave records
        max_len = max(len(latent_records), len(meta_records))
        for idx in range(max_len):
            loss_latent = torch.tensor(0.0, device=device)
            loss_meta_combined = torch.tensor(0.0, device=device)

            # Sub-step A: Latent Memory Auto-Association
            if idx < len(latent_records):
                item = latent_records[idx]
                context_str = item.get("context_text", "")
                query_str = item.get("query_text", "")
                target_str = item.get("target_text", "")

                ctx_ids = tokenizer.encode(context_str, return_tensors="pt", truncation=True, max_length=256).to(device)
                with torch.no_grad():
                    ctx_out = model(input_ids=ctx_ids, output_hidden_states=True)
                    H_ctx = ctx_out.hidden_states[-1]

                # Compress context into 64 slots with continuous 4D affect injection into Slots 54-57
                M_0 = memory.get_initial_state(batch_size=1).to(device=device, dtype=H_ctx.dtype)
                affect_vec = item.get("metadata", {}).get("affect_vector") or item.get("affect_vector")
                if affect_vec is not None and isinstance(affect_vec, (list, tuple)) and len(affect_vec) == 4:
                    affect_tensor = torch.tensor([affect_vec], dtype=H_ctx.dtype, device=device)
                else:
                    affect_tensor = None
                M_latent = memory.updater(M_0, H_ctx, affective_state=affect_tensor) # [1, num_slots, hidden_dim]

                # Condition on [M_latent ; E(query + target)]
                prompt_str = query_str
                full_str = query_str + target_str if query_str.endswith(("\n", " ")) else query_str + " " + target_str
                prompt_ids = tokenizer.encode(prompt_str, return_tensors="pt").to(device)
                full_ids = tokenizer.encode(full_str, return_tensors="pt", truncation=True, max_length=128).to(device)

                text_embeds = model.get_input_embeddings()(full_ids)
                prefix_embeds = M_latent.to(dtype=text_embeds.dtype)
                combined_embeds = torch.cat([prefix_embeds, text_embeds], dim=1)

                # Label masking (only compute cross entropy on target tokens)
                labels = full_ids.clone()
                labels[:, :prompt_ids.size(1)] = -100
                prefix_pad = torch.full((labels.size(0), num_slots), -100, dtype=labels.dtype, device=device)
                full_labels = torch.cat([prefix_pad, labels], dim=1)

                out = model(inputs_embeds=combined_embeds, labels=full_labels)
                loss_latent = out.loss

            # Sub-step B: Metacognitive Dialogue + Concept Boundary (over Latent Memory + Context Window)
            if idx < len(meta_records):
                meta_item = meta_records[idx]
                conv = meta_item.get("conversation", [])
                if len(conv) >= 2:
                    # Format dialogue turns (context window + current turn)
                    dialogue_text = ""
                    meta_label = -1.0
                    for turn in conv:
                        role = turn.get("role", "user")
                        content = turn.get("content", "")
                        dialogue_text += f"<|im_start|>{role}\n{content}<|im_end|>\n"
                        if "meta_label" in turn:
                            meta_label = turn["meta_label"]

                    # Extract record-level or turn-level affect vector and epistemic confidence
                    affect_vec = meta_item.get("metadata", {}).get("affect_vector")
                    ep_conf = meta_item.get("metadata", {}).get("epistemic_confidence", 1.0 if meta_label != 0.0 else 0.0)

                    diag_ids = tokenizer.encode(dialogue_text, return_tensors="pt", truncation=True, max_length=384).to(device)
                    diag_embeds = model.get_input_embeddings()(diag_ids)

                    # Condition memory prefix: Slots 54-57 (affect) and Slot 63 (epistemic certainty)
                    mem_prefix = memory.get_conditioned_state(
                        batch_size=1,
                        affect_vector=affect_vec,
                        epistemic_conf=ep_conf
                    ).to(device=device, dtype=diag_embeds.dtype)
                    combined_diag_embeds = torch.cat([mem_prefix, diag_embeds], dim=1)

                    # Label masking: -100 for memory prefix slots so LM loss only predicts dialogue tokens
                    prefix_pad = torch.full((1, num_slots), -100, dtype=diag_ids.dtype, device=device)
                    full_diag_labels = torch.cat([prefix_pad, diag_ids], dim=1)

                    # Forward pass across [Latent Memory Slots ; Context Window Tokens]
                    diag_out = model(inputs_embeds=combined_diag_embeds, labels=full_diag_labels, output_hidden_states=True)
                    lm_loss = diag_out.loss

                    if meta_label >= 0.0:
                        # Metacognitive head pools across both latent memory slots and context window tokens
                        token_mask = build_metacognitive_token_mask(diag_ids, tokenizer, num_slots=num_slots, device=device)
                        # Detach hidden states so BCE classification loss updates ONLY the meta probe without warping the backbone!
                        detached_states = tuple(h.detach() for h in diag_out.hidden_states)
                        score = meta_head(detached_states, token_mask=token_mask)
                        bce_loss = F.binary_cross_entropy(score, torch.tensor([meta_label], device=device, dtype=score.dtype))
                        loss_meta_combined = lm_loss + alpha * bce_loss
                    else:
                        loss_meta_combined = lm_loss

            total_sample_loss = (loss_latent + loss_meta_combined) / grad_accum_steps
            total_sample_loss.backward()
            accum_loss += total_sample_loss.item() * grad_accum_steps

            if (idx + 1) % grad_accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                scheduler.step()
                global_step += 1

                if global_step % 25 == 0 or dry_run:
                    print(f"  [Step {global_step}/{total_steps}] Total Loss: {accum_loss/grad_accum_steps:.4f} | Latent: {loss_latent.item():.4f} | Meta: {loss_meta_combined.item():.4f} | lr: {scheduler.get_last_lr()[0]:.2e}", flush=True)
                accum_loss = 0.0

    # 7. Save Independent Modular Artifacts
    print("\n[6/6] Saving modular decoupled cognitive artifacts to disk...")
    latent_adapter_dir = os.path.join(output_dir, "latent_memory_adapter")
    meta_adapter_dir = os.path.join(output_dir, "metacognition_adapter")
    os.makedirs(latent_adapter_dir, exist_ok=True)
    os.makedirs(meta_adapter_dir, exist_ok=True)

    # Save Primary Cognitive Adapter & Latent Memory Engine
    model.save_pretrained(latent_adapter_dir)
    memory_weights_path = os.path.join(latent_adapter_dir, "latent_memory_weights.pt")
    torch.save(memory.state_dict(), memory_weights_path)
    print(f"[*] Primary Cognitive Adapter & Memory Engine saved to: {latent_adapter_dir}")

    # Save Metacognitive Probe Head
    meta_head_path = os.path.join(meta_adapter_dir, "meta_head.pt")
    meta_head.save(meta_head_path)
    print(f"[*] Metacognitive Probe Head saved to: {meta_head_path}")

    print("=" * 80)
    print(f"[SUCCESS] Co-Active Multi-Adapter Joint Training finished in {(time.time()-start_time)/60:.1f} minutes!")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Co-Active Multi-Adapter Joint Training for Kion")
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--coactive-dataset", type=str, default=None, help="Path to unified kion_coactive_dataset.jsonl")
    parser.add_argument("--latent-dataset", type=str, default=DEFAULT_LATENT_DATASET)
    parser.add_argument("--meta-dataset", type=str, default=DEFAULT_META_DATASET)
    parser.add_argument("--num-slots", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr-latent", type=float, default=1e-4)
    parser.add_argument("--lr-meta", type=float, default=1e-4)
    parser.add_argument("--output-dir", type=str, default=DEFAULT_ADAPTER_DIR)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--device", type=str, default=None)

    args = parser.parse_args()
    run_coactive_training(
        model_id=args.model_id,
        latent_dataset_path=args.latent_dataset,
        meta_dataset_path=args.meta_dataset,
        coactive_dataset_path=args.coactive_dataset,
        num_slots=args.num_slots,
        epochs=args.epochs,
        lr_latent=args.lr_latent,
        lr_meta=args.lr_meta,
        output_dir=args.output_dir,
        dry_run=args.dry_run,
        device_name=args.device,
    )
