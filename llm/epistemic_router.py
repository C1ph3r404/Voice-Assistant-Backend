"""
Ki0n Epistemic Router & RepE Activation Steerer
================================================
Implements Representation Engineering (RepE) activation steering to enforce
epistemic humility when the Metacognition Engine detects weak internal
knowledge representations (S < tau).

Reference:
- Zou et al., 'Representation Engineering: A Top-Down Approach to AI Transparency' (2023)
- Center for AI Safety / RepE
"""

import contextlib
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import torch
import torch.nn as nn

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent

from backend.llm.metacognition_engine import (
    MetacognitionEngine,
    MetacognitionMetrics,
    CANONICAL_KNOWN_PROMPTS,
    CANONICAL_UNKNOWN_PROMPTS
)


class RepEEpistemicSteerer:
    """
    Representation Engineering (RepE) Activation Steering Module.
    Extracts epistemic contrast directions across transformer layers
    and applies linear activation vectors to residual stream tokens.
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        steering_layers: Optional[List[int]] = None,
        default_alpha: float = 0.35,
        cache_path: Optional[Any] = None
    ):
        self.model = model
        self.tokenizer = tokenizer
        # In a 28-layer transformer, layer 16 is ~60% depth (optimal for semantic concept steering without distorting grammar)
        self.steering_layers = steering_layers or [16]
        self.default_alpha = default_alpha
        self.cache_path = Path(cache_path) if cache_path else (WORKSPACE_ROOT / "backend" / "data" / "learning" / "epistemic_cache.pt")
        self.epistemic_directions: Dict[int, torch.Tensor] = {}
        self._calibrate_directions()

    def _format_chat_turn(self, text: str) -> str:
        """Formats prompt into assistant turn-start token."""
        if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None):
            try:
                return self.tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
            except Exception:
                pass
        return f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"

    def _calibrate_directions(self):
        """
        Extracts the epistemic direction vector per layer via Difference-in-Means
        over canonical contrastive knowledge pairs with identical syntax.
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
                if isinstance(cached, dict) and "epistemic_directions" in cached:
                    c_dirs = cached["epistemic_directions"]
                    d = getattr(self.model, "d", 64) if hasattr(self.model, "d") else (
                        self.model.config.hidden_size if hasattr(self.model, "config") else 1536
                    )
                    loaded = {}
                    for l in self.steering_layers:
                        if l in c_dirs and c_dirs[l].shape[-1] == d:
                            loaded[l] = c_dirs[l].to(dtype=dtype, device=device)
                    if len(loaded) == len(self.steering_layers):
                        self.epistemic_directions = loaded
                        return
            except Exception:
                pass

        with torch.no_grad():
            for layer_idx in self.steering_layers:
                acts_c = []
                acts_u = []

                try:
                    for text in CANONICAL_KNOWN_PROMPTS:
                        prompt = self._format_chat_turn(text)
                        inputs = self.tokenizer(prompt, return_tensors="pt")
                        inputs = {k: v.to(device) for k, v in inputs.items()}
                        out = self.model(**inputs, output_hidden_states=True)
                        if hasattr(out, "hidden_states") and out.hidden_states is not None:
                            idx = min(layer_idx, len(out.hidden_states) - 1)
                            acts_c.append(out.hidden_states[idx][0, -1, :].float())

                    for text in CANONICAL_UNKNOWN_PROMPTS:
                        prompt = self._format_chat_turn(text)
                        inputs = self.tokenizer(prompt, return_tensors="pt")
                        inputs = {k: v.to(device) for k, v in inputs.items()}
                        out = self.model(**inputs, output_hidden_states=True)
                        if hasattr(out, "hidden_states") and out.hidden_states is not None:
                            idx = min(layer_idx, len(out.hidden_states) - 1)
                            acts_u.append(out.hidden_states[idx][0, -1, :].float())

                    if acts_c and acts_u:
                        diff = torch.stack(acts_u).mean(dim=0) - torch.stack(acts_c).mean(dim=0)
                        norm = torch.norm(diff)
                        if norm > 0:
                            v_dir = (diff / norm).to(dtype=dtype, device=device)
                            self.epistemic_directions[layer_idx] = v_dir
                            continue
                except Exception:
                    pass

                # Fallback unit direction for mock / unit-test models
                d = getattr(self.model, "d", 64) if hasattr(self.model, "d") else 1536
                v = torch.ones(d, dtype=dtype, device=device)
                self.epistemic_directions[layer_idx] = (v / torch.norm(v)).to(dtype=dtype, device=device)

        # Save to cache if computed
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
            cache_data["epistemic_directions"] = {l: v.detach().cpu() for l, v in self.epistemic_directions.items()}
            torch.save(cache_data, self.cache_path)
        except Exception:
            pass

    @contextlib.contextmanager
    def steer_context(self, alpha: Optional[float] = None):
        """
        Context manager that applies RepE activation steering during model.generate()
        and safely removes forward hooks upon exit.

        NOTE: Steering is disabled in the backend pipeline (EpistemicRouter, router.py,
        chat_model.py); probing only is utilized during inference.
        """
        steer_strength = alpha if alpha is not None else self.default_alpha
        hooks = []

        def make_hook(layer_idx: int):
            v_steer = self.epistemic_directions.get(layer_idx)
            def hook(module, inp, out):
                if v_steer is None:
                    return out
                if torch.is_tensor(out):
                    res = out.clone()
                    res[:, -1, :] = res[:, -1, :] + steer_strength * v_steer
                    return res
                elif isinstance(out, tuple) and len(out) > 0 and torch.is_tensor(out[0]):
                    hs = out[0].clone()
                    hs[:, -1, :] = hs[:, -1, :] + steer_strength * v_steer
                    return (hs,) + out[1:]
                return out
            return hook

        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            for l in self.steering_layers:
                if l < len(self.model.model.layers):
                    hook_handle = self.model.model.layers[l].register_forward_hook(make_hook(l))
                    hooks.append(hook_handle)

        try:
            yield
        finally:
            for h in hooks:
                h.remove()


class EpistemicRouter:
    """
    Coordinates metacognitive evaluation.
    Steering via RepE is disabled per configuration; probing only.
    Zero string blacklists or regex heuristics.
    """

    def __init__(
        self,
        engine: MetacognitionEngine,
        steerer: Optional[RepEEpistemicSteerer] = None,
        threshold: float = 0.50,
        default_alpha: float = 0.35
    ):
        self.engine = engine
        self.steerer = steerer
        self.threshold = threshold
        self.default_alpha = default_alpha

    def route_query(
        self,
        query: str,
        token_span: Optional[Tuple[int, int]] = None
    ) -> Tuple[MetacognitionMetrics, bool]:
        """
        Probes the internal knowledge state for the query using pure hidden-layer geometry.
        Returns:
            (metrics, should_steer)  [should_steer is always False when steering is disabled]
        """
        metrics = self.engine.probe_text(query, token_span=token_span)
        # Steering disabled per configuration: keep probing only without activation steering
        # should_steer = (not metrics.is_known) and (metrics.representation_strength < self.threshold)
        should_steer = False
        return metrics, should_steer

    def generate_with_metacognition(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 60,
        alpha: Optional[float] = None,
        **kwargs
    ) -> Tuple[torch.Tensor, MetacognitionMetrics, bool]:
        """
        Decodes text with metacognition probing. Steering disabled.
        """
        prompt_text = self.engine.tokenizer.decode(prompt_ids[0], skip_special_tokens=True)
        metrics, _ = self.route_query(prompt_text)
        should_steer = False  # Steering disabled: keep probing only

        # Steering disabled: generate directly without steering context
        # if should_steer and self.steerer is not None:
        #     with self.steerer.steer_context(alpha=steer_strength):
        #         out = self.engine.model.generate(prompt_ids, max_new_tokens=max_new_tokens, **kwargs)
        # else:
        out = self.engine.model.generate(prompt_ids, max_new_tokens=max_new_tokens, **kwargs)

        return out, metrics, should_steer
