"""
Ki0n 80/20 Continual Learning Replay Builder
============================================
Builds fine-tuning batches implementing the 80/20 Experience Replay Rule:
- 20% (200 examples): Recent human-corrected conversations from continual_conversations.json
- 80% (800 examples): Stratified replay sampled from FineTuning/Dataset/data/kion_sft_train.jsonl
  proportional to canonical category distributions verified in verify_categories.py.
Total batch size: 1,000 examples.
"""

import os
import sys
import json
import time
import random
from pathlib import Path
from collections import defaultdict
from typing import Dict, Any, List, Optional

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_SFT_TRAIN_PATH = WORKSPACE_ROOT / "FineTuning" / "Dataset" / "data" / "kion_sft_train.jsonl"
DEFAULT_CONTINUAL_PATH = WORKSPACE_ROOT / "backend" / "data" / "learning" / "continual_conversations.json"
OUTPUT_DIR = WORKSPACE_ROOT / "FineTuning" / "Dataset" / "data" / "continual_batches"

# Canonical target distribution from FineTuning/Dataset/scratch/verify_categories.py
CANONICAL_TARGETS = {
    "casual_everyday_conversation": 3500,
    "contextual_multi_turn": 3500,
    "short_reactions": 2500,
    "emotional_empathetic": 2200,
    "humor_banter_teasing": 2000,
    "general_knowledge": 1500,
    "kion_personality": 1500,
    "simple_sync_tool_calls": 1500,
    "voice_interruption": 1500,
    "coding_technical": 1200,
    "curiosity_uncertainty": 1200,
    "initiative_proactive": 1200,
    "tool_clarification": 1200,
    "adaptive_reasoning": 1000,
    "disagreement_sarcasm": 1000,
    "async_delayed_calls": 1625,
    "multi_tool_chained": 1000,
    "tool_plus_conversation": 1000,
    "correctly_not_using_tool": 700,
    "tool_errors_recovery": 600,
    "cancellation_state_management": 500,
    "unusual_edge_cases": 400,
}

TOTAL_CANONICAL = sum(CANONICAL_TARGETS.values())  # 31,425


class ReplayDatasetBuilder:
    def __init__(
        self,
        sft_train_path: Path = DEFAULT_SFT_TRAIN_PATH,
        continual_path: Path = DEFAULT_CONTINUAL_PATH,
        output_dir: Path = OUTPUT_DIR,
        total_batch_size: int = 1000,
        replay_ratio: float = 0.80
    ):
        self.sft_train_path = sft_train_path
        self.continual_path = continual_path
        self.output_dir = output_dir
        self.total_batch_size = total_batch_size
        self.replay_target_count = int(total_batch_size * replay_ratio)  # 800
        self.new_target_count = total_batch_size - self.replay_target_count  # 200

    def compute_category_replay_quotas(self) -> Dict[str, int]:
        """Calculates exact stratified quotas per category for the 800 replay samples."""
        quotas = {}
        allocated = 0
        sorted_cats = sorted(CANONICAL_TARGETS.items(), key=lambda x: x[1], reverse=True)

        for cat, count in sorted_cats:
            quota = int(round((count / TOTAL_CANONICAL) * self.replay_target_count))
            quotas[cat] = quota
            allocated += quota

        # Adjust any rounding discrepancy to equal replay_target_count exactly
        diff = self.replay_target_count - allocated
        if diff != 0:
            top_cat = sorted_cats[0][0]
            quotas[top_cat] += diff

        return quotas

    def load_and_sample_replay(self) -> List[Dict[str, Any]]:
        """Samples 800 examples stratified proportionally across canonical categories."""
        quotas = self.compute_category_replay_quotas()
        by_category = defaultdict(list)

        if not self.sft_train_path.exists():
            raise FileNotFoundError(f"Canonical SFT dataset not found: {self.sft_train_path}")

        print(f"[ReplayBuilder] Indexing {self.sft_train_path}...")
        with open(self.sft_train_path, "r", encoding="utf-8") as f:
            for line in f:
                line_str = line.strip()
                if not line_str:
                    continue
                try:
                    data = json.loads(line_str)
                    cat = data.get("category", "unknown")
                    by_category[cat].append(data)
                except Exception:
                    continue

        sampled_replay = []
        for cat, quota in quotas.items():
            pool = by_category.get(cat, [])
            if len(pool) >= quota:
                sampled = random.sample(pool, quota)
            else:
                sampled = list(pool)
                # Resample with replacement if category pool is smaller than quota
                while len(sampled) < quota and pool:
                    sampled.append(random.choice(pool))
            sampled_replay.extend(sampled)

        print(f"[ReplayBuilder] Sampled {len(sampled_replay)} stratified replay examples across {len(quotas)} categories.")
        return sampled_replay

    def load_and_sample_new_experiences(self) -> List[Dict[str, Any]]:
        """Loads up to 200 new human-corrected experiences from continual_conversations.json."""
        if not self.continual_path.exists():
            print(f"[ReplayBuilder] Notice: {self.continual_path} not found. Continual dataset is currently empty.")
            return []

        experiences = []
        try:
            with open(self.continual_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    experiences = data
        except Exception as e:
            print(f"[ReplayBuilder] Error reading {self.continual_path}: {e}")
            return []

        if len(experiences) > self.new_target_count:
            return random.sample(experiences, self.new_target_count)
        return experiences

    def build_batch(self) -> Path:
        """Constructs and saves the 1,000 example combined batch."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        replay_samples = self.load_and_sample_replay()
        new_samples = self.load_and_sample_new_experiences()

        # If new experiences are fewer than 200, pad from general conversation
        total_collected = len(replay_samples) + len(new_samples)
        if total_collected < self.total_batch_size:
            diff = self.total_batch_size - total_collected
            print(f"[ReplayBuilder] Padding {diff} additional replay samples to reach {self.total_batch_size} total.")
            # Top up from replay
            replay_samples.extend(random.sample(replay_samples, min(diff, len(replay_samples))))

        combined = replay_samples + new_samples
        random.shuffle(combined)
        combined = combined[:self.total_batch_size]

        batch_id = int(time.time())
        out_path = self.output_dir / f"kion_continual_replay_batch_{batch_id}.jsonl"

        with open(out_path, "w", encoding="utf-8") as f:
            for item in combined:
                f.write(json.dumps(item) + "\n")

        print(f"[ReplayBuilder] Successfully wrote {len(combined)} examples to {out_path}")
        print(f"  ├─ Replay samples:     {len(replay_samples)}")
        print(f"  └─ Continual updates:  {len(new_samples)}")
        return out_path


def main():
    builder = ReplayDatasetBuilder()
    batch_file = builder.build_batch()
    print(f"[Done] Replay batch ready at: {batch_file}")


if __name__ == "__main__":
    main()
