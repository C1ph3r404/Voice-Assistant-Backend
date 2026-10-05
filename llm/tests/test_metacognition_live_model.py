"""
Live Model Integration Test for Artificial Metacognition & RepE
===============================================================
Loads FineTuning/model (Qwen2-1.5B) and tests:
1. Knowledge Representation Strength (S) for known vs unknown concepts.
2. Epistemic router routing decision.
3. RepE Activation Steerer context manager with live model.
"""

import unittest
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from backend.llm.metacognition_engine import MetacognitionEngine
from backend.llm.epistemic_router import RepEEpistemicSteerer, EpistemicRouter

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent.parent
MODEL_PATH = WORKSPACE_ROOT / "FineTuning" / "model"


@unittest.skipUnless(MODEL_PATH.exists(), "FineTuning/model not found")
class TestMetacognitionLiveModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))
        cls.model = AutoModelForCausalLM.from_pretrained(
            str(MODEL_PATH),
            dtype=torch.bfloat16,
            device_map="cpu",
            low_cpu_mem_usage=True
        )
        cls.model.eval()
        cls.engine = MetacognitionEngine(
            model=cls.model,
            tokenizer=cls.tokenizer,
            probe_layer=16,
            threshold=0.50
        )
        cls.steerer = RepEEpistemicSteerer(
            model=cls.model,
            tokenizer=cls.tokenizer,
            steering_layers=[16],
            default_alpha=0.35
        )
        cls.router = EpistemicRouter(
            engine=cls.engine,
            steerer=cls.steerer,
            threshold=0.50,
            default_alpha=0.35
        )

    def test_known_vs_unknown_representation(self):
        """Tests that well-known facts and conversational queries have high S, while unknown entities have low S."""
        metrics_python = self.engine.probe_text("What is Python?")
        metrics_paris = self.engine.probe_text("What is Paris?")
        metrics_hello = self.engine.probe_text("hello")
        metrics_zejgaye = self.engine.probe_text("What is Zejgaye?")
        metrics_flurble = self.engine.probe_text("What is Flurblegrump?")

        print(f"\n[Test Result] Python:       S={metrics_python.representation_strength:.4f} | Proj={metrics_python.epe_projection:+.3f} (Known: {metrics_python.is_known})")
        print(f"[Test Result] Paris:        S={metrics_paris.representation_strength:.4f} | Proj={metrics_paris.epe_projection:+.3f} (Known: {metrics_paris.is_known})")
        print(f"[Test Result] Hello:        S={metrics_hello.representation_strength:.4f} | Proj={metrics_hello.epe_projection:+.3f} (Known: {metrics_hello.is_known})")
        print(f"[Test Result] Zejgaye:      S={metrics_zejgaye.representation_strength:.4f} | Proj={metrics_zejgaye.epe_projection:+.3f} (Known: {metrics_zejgaye.is_known})")
        print(f"[Test Result] Flurblegrump: S={metrics_flurble.representation_strength:.4f} | Proj={metrics_flurble.epe_projection:+.3f} (Known: {metrics_flurble.is_known})")

        # Known facts and greetings must have high representation strength
        self.assertTrue(metrics_python.is_known, "Python must be known.")
        self.assertTrue(metrics_paris.is_known, "Paris must be known.")
        self.assertTrue(metrics_hello.is_known, "Casual greeting 'hello' must be known/grounded.")

        # Unknown fictitious entities must have low representation strength
        self.assertFalse(metrics_zejgaye.is_known, "Zejgaye must be unknown.")
        self.assertFalse(metrics_flurble.is_known, "Flurblegrump must be unknown.")

        self.assertGreater(metrics_python.representation_strength, metrics_zejgaye.representation_strength)
        self.assertGreater(metrics_paris.representation_strength, metrics_flurble.representation_strength)

    def test_router_steering_decision(self):
        """Tests router decision on unknown concept vs known concept with zero string blacklists."""
        m_zej, steer_zej = self.router.route_query("What is Zejgaye?")
        m_py, steer_py = self.router.route_query("What is Python?")
        m_hello, steer_hello = self.router.route_query("hello")

        self.assertTrue(steer_zej, "Unknown concept Zejgaye must trigger steering.")
        self.assertFalse(steer_py, "Known concept Python must NOT trigger steering.")
        self.assertFalse(steer_hello, "Greeting hello must NOT trigger steering.")


if __name__ == "__main__":
    unittest.main()
