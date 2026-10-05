#!/usr/bin/env python3
"""
Build unified Co-Active Multi-Adapter Dataset for Kion.
Combines:
1. Latent Memory Auto-Association dataset (latent_64_dataset.jsonl) - 3,002 records
2. Metacognitive Epistemic Truth dataset (metacognition_cleaned.jsonl) - 600 records

Produces:
backend/data/training/kion_coactive_dataset.jsonl (3,602 records)
in 100% compliant kion_sft_1000.jsonl format.
"""

import os
import sys
import json
import random

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LATENT_DATASET_PATH = os.path.join(BACKEND_DIR, "data", "latent_memory", "datasets", "latent_64_dataset.jsonl")
META_DATASET_PATH = os.path.join(BACKEND_DIR, "data", "metacognition", "datasets", "metacognition_cleaned.jsonl")
COACTIVE_DATASET_PATH = os.path.join(BACKEND_DIR, "data", "training", "kion_coactive_dataset.jsonl")


def load_jsonl(filepath: str):
    records = []
    if not os.path.exists(filepath):
        print(f"Warning: {filepath} not found.")
        return records
    with open(filepath, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except Exception as e:
                    print(f"Error parsing {filepath} line {line_num}: {e}")
    return records


def build_unified_coactive_dataset(
    latent_path: str = LATENT_DATASET_PATH,
    meta_path: str = META_DATASET_PATH,
    output_path: str = COACTIVE_DATASET_PATH,
    seed: int = 42
):
    print("=" * 80)
    print("BUILDING UNIFIED KION CO-ACTIVE MULTI-ADAPTER DATASET")
    print("=" * 80)
    print(f"Latent Dataset : {latent_path}")
    print(f"Meta Dataset   : {meta_path}")
    print(f"Output Path    : {output_path}")

    latent_records = load_jsonl(latent_path)
    meta_records = load_jsonl(meta_path)

    print(f"Loaded {len(latent_records):,} latent records.")
    print(f"Loaded {len(meta_records):,} metacognition records.")

    # Mark source adapter objective in metadata for each record
    for r in latent_records:
        if "metadata" not in r:
            r["metadata"] = {}
        r["metadata"]["adapter_target"] = "latent_memory"

    for r in meta_records:
        if "metadata" not in r:
            r["metadata"] = {}
        r["metadata"]["adapter_target"] = "metacognition"

    # Interleave cleanly to avoid clumped distributions during single-stream epoch training
    combined = []
    rng = random.Random(seed)
    rng.shuffle(latent_records)
    rng.shuffle(meta_records)

    # Interleave 5 latent to 1 meta (ratio ~ 3000 : 600 = 5 : 1)
    l_idx = 0
    m_idx = 0
    while l_idx < len(latent_records) or m_idx < len(meta_records):
        for _ in range(5):
            if l_idx < len(latent_records):
                combined.append(latent_records[l_idx])
                l_idx += 1
        if m_idx < len(meta_records):
            combined.append(meta_records[m_idx])
            m_idx += 1

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for rec in combined:
            f.write(json.dumps(rec) + "\n")

    print(f"Unified dataset written to {output_path} ({len(combined):,} total examples).")
    print("=" * 80)
    return len(combined)


if __name__ == "__main__":
    build_unified_coactive_dataset()
