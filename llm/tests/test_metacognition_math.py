"""
Unit & Mathematical Verification Tests for Artificial Metacognition & Continual Replay
======================================================================================
Tests:
1. MetacognitionEngine mathematical properties (spectral entropy, MLP associative energy, RSI).
2. Contrastive RepE Epistemic Steering context managers and tensor modifications.
3. 80/20 Replay Builder quota and stratification adherence.
"""

import os
import json
import unittest
import tempfile
from pathlib import Path
import torch
import torch.nn as nn

from backend.llm.metacognition_engine import MetacognitionEngine, MetacognitionMetrics
from backend.llm.epistemic_router import RepEEpistemicSteerer, EpistemicRouter
from backend.learning.replay_builder import ReplayDatasetBuilder, CANONICAL_TARGETS, TOTAL_CANONICAL


class DummyMLP(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.down_proj = nn.Linear(d, d)

    def forward(self, x):
        return self.down_proj(x)


class DummyLayer(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.mlp = DummyMLP(d)

    def forward(self, x):
        return x + self.mlp(x)


class DummyModelInner(nn.Module):
    def __init__(self, num_layers=28, d=64):
        super().__init__()
        self.layers = nn.ModuleList([DummyLayer(d) for _ in range(num_layers)])

    def forward(self, x):
        h = x
        for layer in self.layers:
            h = layer(h)
        return h


class DummyTransformerModel(nn.Module):
    def __init__(self, num_layers=28, d=64, vocab_size=100):
        super().__init__()
        self.d = d
        self.embed = nn.Embedding(vocab_size, d)
        self.model = DummyModelInner(num_layers, d)
        self.lm_head = nn.Linear(d, vocab_size)

    def forward(self, input_ids, output_hidden_states=False, **kwargs):
        h = self.embed(input_ids)
        all_hidden = [h]
        for layer in self.model.layers:
            h = layer(h)
            all_hidden.append(h)
        logits = self.lm_head(h)
        
        class Output:
            pass
        out = Output()
        out.logits = logits
        if output_hidden_states:
            out.hidden_states = all_hidden
        return out

    def generate(self, input_ids, max_new_tokens=5, **kwargs):
        # Deterministic dummy generate
        return torch.cat([input_ids, torch.zeros((input_ids.shape[0], max_new_tokens), dtype=input_ids.dtype)], dim=1)


class DummyTokenizer:
    def __init__(self):
        self.vocab = {"paris": 1, "france": 2, "zejgaye": 3, "what": 4, "is": 5, "the": 6, "unknown": 7}

    def __call__(self, text, return_tensors="pt", **kwargs):
        tokens = [self.vocab.get(w.lower().strip("?.!"), 0) for w in text.split()]
        if not tokens:
            tokens = [0]
        ids = torch.tensor([tokens], dtype=torch.long)
        return {"input_ids": ids}

    def decode(self, ids, **kwargs):
        inv_vocab = {v: k for k, v in self.vocab.items()}
        if torch.is_tensor(ids):
            ids = ids.tolist()
        if isinstance(ids[0], list):
            ids = ids[0]
        return " ".join(inv_vocab.get(i, f"tok_{i}") for i in ids)


class TestMetacognitionMath(unittest.TestCase):
    def setUp(self):
        self.model = DummyTransformerModel(num_layers=28, d=64)
        self.tokenizer = DummyTokenizer()
        self.engine = MetacognitionEngine(
            model=self.model,
            tokenizer=self.tokenizer,
            probe_layer=14,
            late_layer=27,
            threshold=0.45
        )

    def test_spectral_entropy_properties(self):
        """Verify that coherent, single-dimension hidden states yield lower entropy than isotropic noise."""
        # 1. Low-dimensional rank-1 signal (representing high coherence / known concept)
        rank1_signal = torch.ones((10, 64)) * 2.0
        h_low, pr_low = self.engine.compute_spectral_entropy(rank1_signal)

        # 2. Random isotropic Gaussian vectors (representing ungrounded noise / unknown concept)
        torch.manual_seed(42)
        noise = torch.randn((10, 64))
        h_high, pr_high = self.engine.compute_spectral_entropy(noise)

        self.assertLess(h_low, h_high, "Coherent activations must have strictly lower spectral entropy than noise.")
        self.assertLess(pr_low, pr_high, "Coherent activations must have smaller participation ratio than noise.")

    def test_probe_text_end_to_end(self):
        """Verify end-to-end forward probe execution and metric generation."""
        metrics = self.engine.probe_text("What is Paris?")
        self.assertIsInstance(metrics, MetacognitionMetrics)
        self.assertTrue(0.0 <= metrics.spectral_entropy <= 1.0)
        self.assertTrue(0.0 <= metrics.representation_strength <= 1.0)
        self.assertTrue(0.0 <= metrics.layer_drift <= 2.0)

    def test_repe_steerer_calibration_and_hook_cleanup(self):
        """Verify RepE difference-in-means unit normalization and clean hook removal."""
        steerer = RepEEpistemicSteerer(
            model=self.model,
            tokenizer=self.tokenizer,
            steering_layers=[14, 15, 16],
            default_alpha=2.0
        )
        for l, v in steerer.epistemic_directions.items():
            norm = torch.norm(v).item()
            self.assertAlmostEqual(norm, 1.0, places=3, msg=f"RepE vector at layer {l} must be unit-normalized.")

        # Test hook application and removal
        initial_hook_count = len(self.model.model.layers[14]._forward_hooks)
        with steerer.steer_context(alpha=2.5):
            active_hooks = len(self.model.model.layers[14]._forward_hooks)
            self.assertEqual(active_hooks, initial_hook_count + 1)

        post_hooks = len(self.model.model.layers[14]._forward_hooks)
        self.assertEqual(post_hooks, initial_hook_count, "Steering hooks must be cleanly removed after context exit.")

    def test_replay_builder_quotas(self):
        """Verify that the 80/20 replay quota distributes exactly 800 examples across categories."""
        builder = ReplayDatasetBuilder()
        quotas = builder.compute_category_replay_quotas()

        self.assertEqual(sum(quotas.values()), 800, "Stratified replay quotas must sum to exactly 800.")
        self.assertEqual(len(quotas), len(CANONICAL_TARGETS), "Every canonical category must be represented.")

        # Top category (casual_everyday_conversation) should have the largest allocation
        top_cat_quota = quotas["casual_everyday_conversation"]
        self.assertTrue(top_cat_quota > 80, f"Top category quota ({top_cat_quota}) should be proportional (~89).")


if __name__ == "__main__":
    unittest.main()
