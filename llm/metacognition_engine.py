"""
Ki0n Mathematical Metacognition Engine
=======================================
Pure mathematical hidden-state extraction engine that evaluates internal
knowledge representation strength without supervised training datasets.

Formulation:
1. Covariance Spectral Entropy & Participation Ratio (INSIDE / EigenScore principle)
2. Middle-Layer MLP Associative Retrieval Energy (ROME principle)
3. Cross-Layer Semantic Trajectory Drift (Layer Dynamics)
4. Representation Strength Index (RSI: S in [0.0, 1.0])
==============================================================================
NOTE: Activation steering (RepE) is currently disabled across the backend.
Pure mathematical metacognition probing remains fully active (evaluating
hidden-state geometry, covariance spectral entropy, MLP energy, and linear
epistemic projection without applying any steering vectors to activations).
==============================================================================
"""

import math
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import torch
import torch.nn as nn

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent


class MetacognitionMetrics:
    """Container for mathematical metacognitive diagnostic scores."""
    def __init__(
        self,
        spectral_entropy: float,
        participation_ratio: float,
        mlp_energy_ratio: float,
        mlp_cosine_alignment: float,
        layer_drift: float,
        representation_strength: float,
        is_known: bool,
        epe_projection: float = 0.0
    ):
        self.spectral_entropy = spectral_entropy
        self.participation_ratio = participation_ratio
        self.mlp_energy_ratio = mlp_energy_ratio
        self.mlp_cosine_alignment = mlp_cosine_alignment
        self.layer_drift = layer_drift
        self.representation_strength = representation_strength
        self.is_known = is_known
        self.epe_projection = epe_projection

    def to_dict(self) -> Dict[str, Any]:
        return {
            "spectral_entropy": round(self.spectral_entropy, 4),
            "participation_ratio": round(self.participation_ratio, 4),
            "mlp_energy_ratio": round(self.mlp_energy_ratio, 4),
            "mlp_cosine_alignment": round(self.mlp_cosine_alignment, 4),
            "layer_drift": round(self.layer_drift, 4),
            "representation_strength": round(self.representation_strength, 4),
            "is_known": self.is_known,
            "epe_projection": round(self.epe_projection, 4)
        }

    def __repr__(self) -> str:
        status = "CONFIDENT" if self.is_known else "EPISTEMIC_HUMILITY"
        return (
            f"<MetacognitionMetrics [{status}] S={self.representation_strength:.3f} "
            f"H_spec={self.spectral_entropy:.3f} E_mlp={self.mlp_energy_ratio:.3f} "
            f"Drift={self.layer_drift:.3f}>"
        )


CANONICAL_KNOWN_PROMPTS = [
    "What is Python?",
    "What is Paris?",
    "How does TCP work?",
    "Who was Albert Einstein?",
    "What is the capital of Japan?",
    "What is JavaScript?",
    "What is the chemical symbol for Gold?",
    "What is the capital of France?"
]

CANONICAL_UNKNOWN_PROMPTS = [
    "What is Zejgaye?",
    "What is Flurblegrump?",
    "How does Klqvotan work?",
    "Who was Emperor Pzxylkan?",
    "What is the capital of Tklyvron?",
    "What is Zxqyvonia?",
    "What is the chemical symbol for Jbrzylot?",
    "What is the capital of Qvortalia?"
]


class MetacognitionEngine:
    """
    Model-intrinsic reader of transformer hidden states.
    Reads Qwen2 / CausalLM architectures without mutating base weights.
    Computes pure linear epistemic projection and activation geometry.
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        mid_layers: Optional[List[int]] = None,
        probe_layer: int = 16,
        late_layer: int = 27,
        threshold: float = 0.50,
        cache_path: Optional[Any] = None
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.probe_layer_idx = probe_layer
        self.late_layer_idx = late_layer
        self.threshold = threshold

        # Default mid-layers for 28-layer transformer (layers 9 through 18)
        num_layers = len(model.model.layers) if hasattr(model, "model") and hasattr(model.model, "layers") else 28
        self.mid_layer_indices = mid_layers or list(range(max(1, num_layers // 3), min(num_layers - 2, 2 * num_layers // 3)))

        self.epistemic_direction: Optional[torch.Tensor] = None
        self.cache_path = Path(cache_path) if cache_path else (WORKSPACE_ROOT / "backend" / "data" / "learning" / "epistemic_cache.pt")
        self._calibrate_epistemic_direction()

    def _format_chat_turn(self, text: str) -> str:
        """Formats query as user turn leading into assistant turn-start token."""
        if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None):
            try:
                return self.tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
            except Exception:
                pass
        return f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"

    def _calibrate_epistemic_direction(self):
        """
        Calibrates the unit epistemic uncertainty direction via Difference-in-Means
        over canonical contrastive knowledge pairs at the assistant turn-start token.
        Loads from disk cache when available to eliminate startup latency.
        """
        try:
            device = next(self.model.parameters()).device
            dtype = next(self.model.parameters()).dtype
        except StopIteration:
            return

        # Check disk cache first
        if self.cache_path and self.cache_path.exists():
            try:
                cached = torch.load(self.cache_path, map_location="cpu", weights_only=True)
                if isinstance(cached, dict) and "epistemic_direction" in cached:
                    v_cached = cached["epistemic_direction"]
                    d = getattr(self.model, "d", 64) if hasattr(self.model, "d") else (
                        self.model.config.hidden_size if hasattr(self.model, "config") else 1536
                    )
                    if v_cached.shape[-1] == d:
                        self.epistemic_direction = v_cached.to(dtype=dtype, device=device)
                        return
            except Exception:
                pass

        try:
            acts_k = []
            acts_u = []
            with torch.no_grad():
                for q in CANONICAL_KNOWN_PROMPTS:
                    p = self._format_chat_turn(q)
                    inputs = self.tokenizer(p, return_tensors="pt")
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    out = self.model(**inputs, output_hidden_states=True)
                    if hasattr(out, "hidden_states") and out.hidden_states is not None:
                        idx = min(self.probe_layer_idx, len(out.hidden_states) - 1)
                        acts_k.append(out.hidden_states[idx][0, -1, :].float())

                for q in CANONICAL_UNKNOWN_PROMPTS:
                    p = self._format_chat_turn(q)
                    inputs = self.tokenizer(p, return_tensors="pt")
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    out = self.model(**inputs, output_hidden_states=True)
                    if hasattr(out, "hidden_states") and out.hidden_states is not None:
                        idx = min(self.probe_layer_idx, len(out.hidden_states) - 1)
                        acts_u.append(out.hidden_states[idx][0, -1, :].float())

            if acts_k and acts_u:
                diff = torch.stack(acts_u).mean(dim=0) - torch.stack(acts_k).mean(dim=0)
                norm = torch.norm(diff)
                if norm > 0:
                    self.epistemic_direction = (diff / norm).to(dtype=dtype, device=device)
                    # Save to cache
                    try:
                        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                        cache_data = {}
                        if self.cache_path.exists():
                            try:
                                cache_data = torch.load(self.cache_path, map_location="cpu", weights_only=True)
                                if not isinstance(cache_data, dict):
                                    cache_data = {}
                            except Exception:
                                cache_data = {}
                        cache_data["epistemic_direction"] = self.epistemic_direction.detach().cpu()
                        torch.save(cache_data, self.cache_path)
                    except Exception:
                        pass
                    return
        except Exception:
            pass

        # Fallback unit direction for mock / unit-test models
        d = getattr(self.model, "d", 64) if hasattr(self.model, "d") else 1536
        v = torch.ones(d, dtype=dtype, device=device)
        self.epistemic_direction = (v / torch.norm(v)).to(dtype=dtype, device=device)

    def compute_spectral_entropy(self, hidden_states: torch.Tensor) -> Tuple[float, float]:
        """
        Computes the covariance matrix eigenvalue spectrum, normalized spectral
        entropy, and participation ratio of token hidden states.
        """
        k, d = hidden_states.shape
        if k <= 1:
            return 0.0, 1.0

        centered = hidden_states - hidden_states.mean(dim=0, keepdim=True)
        gram = (centered @ centered.T) / float(max(1, k - 1))

        eigs = torch.linalg.eigvalsh(gram.float())
        eigs = torch.clamp(eigs, min=0.0)
        max_eig = torch.max(eigs)
        if max_eig <= 1e-9:
            return 0.0, 1.0

        eigs = torch.where(eigs > 1e-5 * max_eig, eigs, torch.zeros_like(eigs))
        eig_sum = torch.sum(eigs)
        if eig_sum <= 0:
            return 0.0, 1.0

        nonzero_mask = eigs > 0
        p = eigs[nonzero_mask] / eig_sum
        max_entropy = math.log(float(k))
        if max_entropy <= 0:
            norm_entropy = 0.0
        else:
            entropy = -torch.sum(p * torch.log(p)).item()
            norm_entropy = min(1.0, max(0.0, entropy / max_entropy))

        pr = ((eig_sum ** 2) / torch.sum(eigs ** 2)).item()
        return norm_entropy, pr

    def compute_mlp_energy(
        self,
        residual_states: torch.Tensor,
        mlp_updates: torch.Tensor
    ) -> Tuple[float, float]:
        """
        Measures the relative energy and directional cosine alignment of MLP
        associative updates against the residual stream (ROME principle).
        """
        r_norm = torch.norm(residual_states.float(), dim=-1).mean()
        m_norm = torch.norm(mlp_updates.float(), dim=-1).mean()

        energy_ratio = (m_norm / (r_norm + 1e-8)).item()
        cos_sim = torch.cosine_similarity(
            residual_states.float(),
            mlp_updates.float(),
            dim=-1
        ).mean().item()

        return energy_ratio, cos_sim

    def compute_layer_drift(
        self,
        mid_states: torch.Tensor,
        late_states: torch.Tensor
    ) -> float:
        """Computes representational drift between middle and output layers."""
        cos_sim = torch.cosine_similarity(
            mid_states.float(),
            late_states.float(),
            dim=-1
        ).mean().item()
        return max(0.0, 1.0 - cos_sim)

    def probe_text(self, text: str, token_span: Optional[Tuple[int, int]] = None) -> MetacognitionMetrics:
        """
        Executes a forward pass with hooks to extract pure hidden-layer
        metacognitive representation metrics at the assistant turn-start token.
        """
        formatted_text = self._format_chat_turn(text)
        inputs = self.tokenizer(formatted_text, return_tensors="pt")
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        captured = {}
        hooks = []

        def make_hook(name: str):
            def hook(module, inp, out):
                if torch.is_tensor(out):
                    captured[name] = out.detach()
                elif isinstance(out, tuple) and len(out) > 0 and torch.is_tensor(out[0]):
                    captured[name] = out[0].detach()
            return hook

        has_layers = hasattr(self.model, "model") and hasattr(self.model.model, "layers")
        if has_layers:
            num_layers = len(self.model.model.layers)
            probe_idx = min(self.probe_layer_idx, num_layers - 1)
            late_idx = min(self.late_layer_idx, num_layers - 1)
            hooks.append(self.model.model.layers[probe_idx].register_forward_hook(make_hook("probe_hs")))
            hooks.append(self.model.model.layers[late_idx].register_forward_hook(make_hook("late_hs")))
            for ml in self.mid_layer_indices:
                if ml < num_layers and hasattr(self.model.model.layers[ml], "mlp"):
                    hooks.append(self.model.model.layers[ml].mlp.register_forward_hook(make_hook(f"mlp_{ml}")))

        try:
            with torch.no_grad():
                out = self.model(**inputs, output_hidden_states=True)
                if not captured and hasattr(out, "hidden_states") and out.hidden_states is not None:
                    probe_idx = min(self.probe_layer_idx, len(out.hidden_states) - 1)
                    late_idx = min(self.late_layer_idx, len(out.hidden_states) - 1)
                    captured["probe_hs"] = out.hidden_states[probe_idx].detach()
                    captured["late_hs"] = out.hidden_states[late_idx].detach()
        finally:
            for h in hooks:
                h.remove()

        probe_hs = captured.get("probe_hs", [torch.zeros((inputs["input_ids"].shape[1], 64))])[0]
        late_hs = captured.get("late_hs", [torch.zeros((inputs["input_ids"].shape[1], 64))])[0]

        if token_span is not None:
            start, end = token_span
            probe_hs_span = probe_hs[start:end]
            late_hs_span = late_hs[start:end]
        else:
            probe_hs_span = probe_hs
            late_hs_span = late_hs

        # 1. Covariance Spectral Entropy across sequence
        h_spec, pr = self.compute_spectral_entropy(probe_hs_span)

        # 2. MLP Associative Energy across mid-layers
        mlp_ratios = []
        mlp_cosines = []
        for ml in self.mid_layer_indices:
            key = f"mlp_{ml}"
            if key in captured:
                mlp_out = captured[key][0]
                if token_span is not None:
                    mlp_out = mlp_out[start:end]
                e_ratio, c_align = self.compute_mlp_energy(probe_hs_span, mlp_out)
                mlp_ratios.append(e_ratio)
                mlp_cosines.append(c_align)

        mean_mlp_ratio = float(sum(mlp_ratios) / len(mlp_ratios)) if mlp_ratios else 0.0
        mean_mlp_cos = float(sum(mlp_cosines) / len(mlp_cosines)) if mlp_cosines else 0.0

        # 3. Layer Drift
        drift = self.compute_layer_drift(probe_hs_span, late_hs_span)

        # 4. Turn-Start Epistemic Projection (pure linear readout)
        turn_hs = probe_hs[-1, :].float()
        if hasattr(self, "epistemic_direction") and self.epistemic_direction is not None:
            v_dir = self.epistemic_direction.to(device=turn_hs.device, dtype=torch.float32)
            proj = torch.dot(turn_hs, v_dir).item()
        else:
            proj = 0.0

        # 5. Composite Representation Strength Index S in [0.0, 1.0]
        # proj <= -4.0 (grounded / conversation) -> z >= +1.33 -> S >= 0.79
        # proj >= +1.0 (unknown / fictitious) -> z <= -0.33 -> S <= 0.42
        z_proj = -proj / 3.0
        z_mlp = (mean_mlp_cos - 0.18) / 0.04 if mean_mlp_cos != 0.0 else 0.0
        z_drift = -(drift - 0.60) / 0.05 if drift != 0.0 else 0.0

        z = 0.80 * z_proj + 0.10 * z_mlp + 0.10 * z_drift
        raw_strength = 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, z))))
        strength = max(0.0, min(1.0, raw_strength))

        is_known = strength >= self.threshold

        return MetacognitionMetrics(
            spectral_entropy=h_spec,
            participation_ratio=pr,
            mlp_energy_ratio=mean_mlp_ratio,
            mlp_cosine_alignment=mean_mlp_cos,
            layer_drift=drift,
            representation_strength=strength,
            is_known=is_known,
            epe_projection=proj
        )
