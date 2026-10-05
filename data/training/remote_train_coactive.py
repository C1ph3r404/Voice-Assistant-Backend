#!/usr/bin/env python3
"""
Self-Contained Remote Colab Training Script for Kion Co-Active Multi-Adapter Joint Training.

Simultaneously mounts and tunes:
1. 'latent_memory' LoRA Adapter + 64-Slot LatentCrossAttentionUpdater
2. 'metacognition' LoRA Adapter + MetacognitiveHead (Layers [6, 14, 22])

On the Unified Kion Co-Active Dataset (kion_coactive_dataset.jsonl)
with full Tiered Tool Calling System Prompt conditioning.
"""

import os
import sys
import json
import time
import math
import tarfile
import shutil
import argparse
import random
from typing import List, Dict, Any, Tuple, Optional

# ---------------------------------------------------------------------
# 0. Remote Colab Dependency Bootstrap
# ---------------------------------------------------------------------
# Check if running in a Colab environment
IS_COLAB = os.path.exists("/content") or "COLAB_GPU" in os.environ or "google.colab" in sys.modules

if IS_COLAB:
    # Remove conflicting pre-installed torchao on Colab
    os.system("pip uninstall -y torchao > /dev/null 2>&1")
    try:
        import peft
        import transformers
        import accelerate
        import torch
    except ImportError:
        print("[Colab] Installing required dependencies (transformers, peft, accelerate)...")
        os.system("pip install -q transformers peft accelerate bitsandbytes")
        import peft
        import transformers
        import accelerate
        import torch
else:
    try:
        import peft
        import transformers
        import accelerate
        import torch
    except ImportError:
        peft = None
        transformers = None
        accelerate = None
        try:
            import torch
        except ImportError:
            torch = None

import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, PeftModel, get_peft_model
from peft.tuners.lora import LoraLayer


DEFAULT_PROBE_LAYERS = [6, 14, 22]
DEFAULT_ALPHA = 0.50
DEFAULT_THRESHOLD = 0.60


def set_multi_adapter(model: nn.Module, adapter_names: List[str]):
    """
    Activates multiple LoRA adapters simultaneously across all LoRA layers.
    Allows true co-active parallel training where gradients condition both
    adapters simultaneously during the backward pass.
    """
    for module in model.modules():
        if isinstance(module, LoraLayer):
            module.set_adapter(adapter_names)


# ---------------------------------------------------------------------
# 1. Dynamic Tiered Tool Calling System Prompt Builder
# ---------------------------------------------------------------------
# Tools are NOT statically hardcoded to Hot or Cold.
# Whether a tool is Hot or Cold depends strictly on whether its full schema
# is present in the prompt for that specific dialogue.
# Only `load_tool` is the structural invariant discovery gateway.

CORE_TOOL_SCHEMAS = {
    "load_tool": {
        "name": "load_tool",
        "description": "Loads the full parameter schema for a Tier 2 cold tool from the capability registry.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "The exact name of the cold tool capability to load."
                }
            },
            "required": ["name"]
        }
    },
    "sys_exec": {
        "name": "sys_exec",
        "description": "Executes shell commands, system diagnostics, and shell scripts on the host sandbox.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The exact shell command string to execute."
                }
            },
            "required": ["command"]
        }
    },
    "run_pytest": {
        "name": "run_pytest",
        "description": "Runs automated python test suites via pytest.",
        "parameters": {
            "type": "object",
            "properties": {
                "test_paths": {
                    "type": "string",
                    "description": "Specification for test paths"
                }
            },
            "required": ["test_paths"]
        }
    },
    "systemctl_status": {
        "name": "systemctl_status",
        "description": "Queries status and health of systemd services.",
        "parameters": {
            "type": "object",
            "properties": {
                "service": {
                    "type": "string",
                    "description": "Specification for service unit"
                },
                "host": {
                    "type": "string",
                    "description": "Target hostname or IP address"
                }
            },
            "required": ["service"]
        }
    },
    "curl_endpoint": {
        "name": "curl_endpoint",
        "description": "Probes HTTP/REST endpoints and inspects response headers.",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "Target URL endpoint"
                },
                "method": {
                    "type": "string",
                    "description": "HTTP method (GET, POST, etc.)"
                }
            },
            "required": ["url"]
        }
    },
    "toggle_flashlight": {
        "name": "toggle_flashlight",
        "description": "Controls the device flashlight state.",
        "parameters": {
            "type": "object",
            "properties": {
                "state": {
                    "type": "string",
                    "enum": ["on", "off"],
                    "description": "Flashlight power state."
                }
            },
            "required": ["state"]
        }
    },
    "set_volume": {
        "name": "set_volume",
        "description": "Adjusts device media or notification volume level.",
        "parameters": {
            "type": "object",
            "properties": {
                "level": {
                    "type": "integer",
                    "description": "Volume percentage from 0 to 100."
                }
            },
            "required": ["level"]
        }

    "open_app": {
        "name": "open_app",
        "description": "Launches an installed application by package or name.",
        "parameters": {
            "type": "object",
            "properties": {
                "package_name": {
                    "type": "string",
                    "description": "Application package name."
                }
            },
            "required": ["package_name"]
        }
    },
    "set_alarm": {
        "name": "set_alarm",
        "description": "Sets a clock alarm or timer on the device.",
        "parameters": {
            "type": "object",
            "properties": {
                "time": {
                    "type": "string",
                    "description": "Alarm time specification."
                },
                "label": {
                    "type": "string",
                    "description": "Optional label."
                }
            },
            "required": ["time"]
        }
    },
    "ask_antigravity": {
        "name": "ask_antigravity",
        "description": "Delegates deep research, complex multi-step coding, or web browsing.",
        "parameters": {
            "type": "object",
            "properties": {
                "task_description": {
                    "type": "string",
                    "description": "Task or search query to delegate."
                }
            },
            "required": ["task_description"]
        }
    }
}

COLD_CAPABILITIES_METADATA_POOL = {
    "home_assistant_set_state": "Control smart home lights, switches, and thermostats.",
    "spotify_player": "Play tracks, control playlists, and manage music playback.",
    "calendar_manager": "Create, view, and update calendar appointments and reminders.",
    "git_operations": "Perform branch diffs, commit history inspection, and status checks.",
    "docker_container_ops": "Inspect running containers, check logs, and manage daemon state.",
    "network_diagnostics": "Network diagnostic utilities, DNS queries, and ping/traceroute.",
    "filesystem_search": "Find files matching pattern queries or directory traversal.",
    "weather_forecast": "Retrieve real-time weather, atmospheric conditions, and forecasts.",
    "calculator_eval": "Evaluates complex mathematical and algebraic expressions.",
    "db_query_runner": "Execute read-only queries and inspect database schemas.",
    "system_metrics_probe": "Check memory usage, swap allocations, and CPU core topologies.",
    "process_inspector": "Checks if processes are running by PID or binary name.",
    "audio_recorder": "Capture microphone voice samples and ambient audio clips.",
    "bluetooth_manager": "Scan, pair, and inspect connected Bluetooth peripherals.",
    "email_client": "Check unread inbox threads and drafts.",
}


class DynamicTieredPromptBuilder:
    """
    Constructs Context-Conditioned System Prompts dynamically per dialogue sample:
    - If dialogue invokes T directly -> T's full JSON schema is placed in Tier 1 Hot Tools
    - If dialogue invokes load_tool(name="T") -> T is kept strictly in Tier 2 Cold metadata
    - Injects 2-3 random compact Hot distractors and 5-8 random Cold distractors
      to prevent static tier memorization and avoid OOD saturation.
    """
    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)

    def extract_tools_from_conv(self, conv: List[Dict[str, Any]]) -> Tuple[set, set]:
        direct_tools = set()
        loaded_tools = set()

        import re
        for turn in conv:
            if turn.get("role") in ["kion", "assistant"]:
                content = turn.get("content", "")
                if "<tool_call>" in content:
                    for tc in re.findall(r"<tool_call>(.*?)</tool_call>", content, re.DOTALL):
                        tc_clean = tc.strip()
                        m_load = re.search(r"load_tool\(name=[\'\"]([^\'\"]+)[\'\"]\)", tc_clean)
                        if m_load:
                            loaded_tools.add(m_load.group(1))
                        else:
                            m_fn = re.search(r"^\s*([a-zA-Z0-9_]+)\s*\(", tc_clean)
                            if m_fn and m_fn.group(1) != "load_tool":
                                direct_tools.add(m_fn.group(1))

        return direct_tools, loaded_tools

    def build_system_prompt(self, conv: List[Dict[str, Any]], rng: Optional[random.Random] = None) -> str:
        r = rng or self.rng
        direct_tools, loaded_tools = self.extract_tools_from_conv(conv)

        # 1. Hot Tools: Always starts with load_tool (the invariant discovery gateway)
        hot_tool_names = ["load_tool"]
        for t in direct_tools:
            if t in CORE_TOOL_SCHEMAS and t not in hot_tool_names and t not in loaded_tools:
                hot_tool_names.append(t)

        # Sample 2-3 random Hot distractors (excluding tools that must remain cold)
        available_hot_distractors = [
            k for k in CORE_TOOL_SCHEMAS.keys()
            if k not in hot_tool_names and k not in loaded_tools
        ]
        if available_hot_distractors:
            sample_k = min(r.randint(2, 3), len(available_hot_distractors))
            hot_tool_names.extend(r.sample(available_hot_distractors, sample_k))

        hot_tools_list = [CORE_TOOL_SCHEMAS[k] for k in hot_tool_names if k in CORE_TOOL_SCHEMAS]

        # 2. Cold Capabilities: Only metadata descriptions
        cold_capabilities = []
        for t in sorted(loaded_tools):
            desc = COLD_CAPABILITIES_METADATA_POOL.get(t) or CORE_TOOL_SCHEMAS.get(t, {}).get("description", "Target operational capability.")
            cold_capabilities.append(f"- {t}: {desc}")

        # Sample 5-8 random Cold distractors from the pool (never include tools currently in hot)
        available_cold_distractors = [
            (k, v) for k, v in COLD_CAPABILITIES_METADATA_POOL.items()
            if k not in loaded_tools and k not in hot_tool_names
        ]
        if available_cold_distractors:
            sample_cold_k = min(r.randint(5, 8), len(available_cold_distractors))
            for k, desc in r.sample(available_cold_distractors, sample_cold_k):
                cold_capabilities.append(f"- {k}: {desc}")

        hot_json = json.dumps(hot_tools_list, indent=2)
        cold_str = "\n".join(cold_capabilities)

        prompt = (
            "You are Kion — Kognitive Intelligence Orchestration Node. You are an expressive, sharp, witty, and deeply competent digital companion and real-time voice assistant.\n\n"
            "# Expressive Turn Modulation & Voice Guidelines\n"
            "- Express emotion naturally when appropriate using inline tags at the start of your utterance (e.g., `[calm=0.7]`, `[serious=0.4]`, `[curious=0.6]`, `[playful=0.5]`). Default to neutral/untagged when purely factual or executing tools.\n"
            "- Keep spoken voice responses concise, conversational, and direct.\n"
            "- Never use emojis, bulleted lists, or Markdown formatting in spoken voice responses.\n\n"
            "# Tiered Tool Architecture (Hot vs. Cold Tools)\n"
            "You operate in a Tiered Tool Architecture to maintain sub-second voice latency:\n\n"
            "## 1. Tier 1: Hot Tools (Full Schema Available)\n"
            "You have direct execution access to Tier 1 Hot Tools below. Invoke them directly when needed:\n"
            f"```json\n{hot_json}\n```\n\n"
            "## 2. Tier 2: Cold Capabilities (Metadata Only)\n"
            "For capabilities listed below, only metadata is available in your prompt. When the user requests a cold tool, you MUST first call `load_tool(name=\"<tool_name>\")` to fetch its full parameter schema. The orchestrator will inject the schema in a `tool` response, and you will immediately call the concrete function.\n\n"
            f"Available Cold Capabilities:\n{cold_str}\n\n"
            "## 3. Tool Calling Protocol & Syntax\n"
            "Always invoke tools strictly using the canonical format:\n"
            "<tool_call>\nfunction_name(arg_name=\"value\")\n</tool_call>\n"
            "Pre-tool acknowledgment utterances should be conversational and concise."
        )
        return prompt


# ---------------------------------------------------------------------
# 2. Canonical 4D Affective State Mapping & Neural Architectures
# ---------------------------------------------------------------------

CANONICAL_AFFECT_COORDINATES: Dict[str, Tuple[float, float, float, float]] = {
    # --- 14 Internal Affective States (Emotions) ---
    "angry":        (-0.70,  0.85,  +0.70,  0.10),
    "annoyed":      (-0.40,  0.60,  +0.30,  0.20),
    "bored":        (-0.20,  0.10,  -0.10,  0.20),
    "concerned":    (-0.40,  0.70,  -0.20,  0.60),
    "confused":     (-0.20,  0.55,  -0.50,  0.40),
    "curious":      (+0.30,  0.60,  +0.20,  0.60),
    "disappointed": (-0.50,  0.35,  -0.30,  0.30),
    "excited":      (+0.70,  0.85,  +0.50,  0.70),
    "frustrated":   (-0.60,  0.75,  +0.10,  0.20),
    "happy":        (+0.60,  0.55,  +0.30,  0.75),
    "heartbroken":  (-0.90,  0.40,  -0.70,  0.40),
    "overjoyed":    (+0.90,  0.90,  +0.60,  0.85),
    "sad":          (-0.70,  0.25,  -0.60,  0.40),
    "surprised":    (+0.10,  0.80,  -0.10,  0.50),

    # --- 10 Delivery & Prosody Mechanics (Styles) ---
    "affectionate": (+0.50,  0.35,  +0.10,  0.95),
    "authoritative":(+0.10,  0.60,  +0.90,  0.20),
    "calm":         (+0.20,  0.15,  +0.30,  0.50),
    "deadpan":      ( 0.00,  0.15,  +0.40,  0.10),
    "dramatic":     (+0.10,  0.80,  +0.60,  0.40),
    "playful":      (+0.60,  0.65,  +0.30,  0.80),
    "sarcasm":      (-0.10,  0.50,  +0.60,  0.10),
    "serious":      (-0.20,  0.65,  +0.50,  0.20),
    "soothing":     (+0.40,  0.20,  +0.20,  0.90),
    "teasing":      (+0.40,  0.55,  +0.40,  0.60),

    # Neutral Baseline Prior
    "neutral":      ( 0.00,  0.30,  +0.30,  0.40),
}


def parse_emotion_tags(text: str) -> List[Tuple[str, float]]:
    if not text:
        return []
    results = []
    import re
    for match in re.finditer(r"\[([a-zA-Z0-9_, =.]+)\]", text):
        content = match.group(1).strip()
        parts = content.split(",")
        for part in parts:
            if "=" in part:
                k, v = part.split("=", 1)
                tag = k.strip().lower()
                try:
                    val = float(v.strip())
                    val = max(0.0, min(1.0, val))
                    results.append((tag, val))
                except ValueError:
                    continue
    return results


def compute_affect_vector(
    tags: List[Tuple[str, float]],
    dtype: torch.dtype = torch.float32,
    device: Optional[torch.device] = None
) -> torch.Tensor:
    v_base, a_base, d_base, w_base = CANONICAL_AFFECT_COORDINATES["neutral"]
    valid_items = []
    for tag, intensity in tags:
        norm_tag = "sarcasm" if tag == "sarcastic" else ("heartbroken" if tag == "heartbreak" else tag)
        if norm_tag in CANONICAL_AFFECT_COORDINATES and norm_tag != "neutral":
            valid_items.append((norm_tag, intensity))

    if not valid_items:
        return torch.tensor([v_base, a_base, d_base, w_base], dtype=dtype, device=device).unsqueeze(0)

    total_weight = 0.0
    accum_v, accum_a, accum_d, accum_w = 0.0, 0.0, 0.0, 0.0
    for tag, intensity in valid_items:
        t_v, t_a, t_d, t_w = CANONICAL_AFFECT_COORDINATES[tag]
        eff_v = v_base + intensity * (t_v - v_base)
        eff_a = a_base + intensity * (t_a - a_base)
        eff_d = d_base + intensity * (t_d - d_base)
        eff_w = w_base + intensity * (t_w - w_base)

        w = max(0.01, intensity)
        accum_v += eff_v * w
        accum_a += eff_a * w
        accum_d += eff_d * w
        accum_w += eff_w * w
        total_weight += w

    res_v = max(-1.0, min(1.0, accum_v / total_weight))
    res_a = max(0.0, min(1.0, accum_a / total_weight))
    res_d = max(-1.0, min(1.0, accum_d / total_weight))
    res_w = max(0.0, min(1.0, accum_w / total_weight))

    return torch.tensor([res_v, res_a, res_d, res_w], dtype=dtype, device=device).unsqueeze(0)


def extract_sample_affect(
    record: Dict[str, Any],
    dtype: torch.dtype = torch.float32,
    device: Optional[torch.device] = None
) -> torch.Tensor:
    # 1. First check precomputed continuous affect vector in metadata
    vec = record.get("metadata", {}).get("affect_vector") or record.get("affect_vector")
    if vec is not None and isinstance(vec, (list, tuple)) and len(vec) == 4:
        return torch.tensor(vec, dtype=dtype, device=device).unsqueeze(0)

    # 2. Fallback to parsing emotion tags from query or target text
    q_text = record.get("query_text", "")
    tags = parse_emotion_tags(q_text)
    if not tags:
        t_text = record.get("target_text", "")
        tags = parse_emotion_tags(t_text)
    if not tags:
        for turn in reversed(record.get("conversation", [])):
            if turn.get("role") in ["kion", "assistant"]:
                tags = parse_emotion_tags(turn.get("content", ""))
                if tags:
                    break
    if not tags:
        meta_emotions = record.get("emotions", [])
        for item in meta_emotions:
            if isinstance(item, list):
                for e in item:
                    if isinstance(e, str):
                        tags.append((e.lower(), 0.6))
    return compute_affect_vector(tags, dtype=dtype, device=device)


class LatentCrossAttentionUpdater(nn.Module):
    """64-slot Cross-Attention Memory Compressor with 4D Affective State Grounding."""
    def __init__(self, hidden_dim: int, num_heads: int = 8, alpha: float = 0.2, num_slots: int = 64):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.alpha = alpha
        self.num_slots = num_slots
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            batch_first=True
        )
        self.norm = nn.LayerNorm(hidden_dim)

        # 4D -> hidden_dim projection MLP: maps [batch, 4] to hidden space
        self.emotion_proj = nn.Sequential(
            nn.Linear(4, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        # 2D -> hidden_dim projection MLP: maps [c, 1-c] to Epistemic Slot 63
        self.epistemic_proj = nn.Sequential(
            nn.Linear(2, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        # Dedicated Affective Slots: Slots 54 to 57 (inclusive) in 64-slot mode
        self.affect_start = max(0, min(num_slots - 4, int(num_slots * 0.84)))
        self.affect_end = self.affect_start + 4

    def forward(
        self,
        M_latent: torch.Tensor,
        H_thought: Optional[torch.Tensor] = None,
        affect_vector: Optional[torch.Tensor] = None,
        epistemic_conf: Optional[Any] = None,
        alpha_scale: float = 1.0
    ) -> torch.Tensor:
        param = next(self.cross_attn.parameters())
        if M_latent.dtype != param.dtype:
            M_latent = M_latent.to(dtype=param.dtype)

        if H_thought is not None:
            if H_thought.dtype != param.dtype:
                H_thought = H_thought.to(dtype=param.dtype)
            attn_out, _ = self.cross_attn(
                query=M_latent,
                key=H_thought,
                value=H_thought
            )
            effective_alpha = self.alpha * alpha_scale
            M_updated = self.norm(M_latent + effective_alpha * attn_out)
        else:
            M_updated = M_latent.clone()

        # Inject continuous 4D affective coordinates into dedicated affective slots (Slots 54-57)
        if affect_vector is not None:
            if isinstance(affect_vector, (list, tuple)):
                affect_vector = torch.tensor([affect_vector], device=M_updated.device, dtype=param.dtype)
            elif affect_vector.dim() == 1:
                affect_vector = affect_vector.unsqueeze(0)
            affect_proj = self.emotion_proj(affect_vector.to(device=M_updated.device, dtype=param.dtype)).unsqueeze(1)
            # Blend into dedicated slots: 30% retention of cross-attn gist + 70% direct affective projection
            M_updated[:, self.affect_start:self.affect_end, :] = (
                0.3 * M_updated[:, self.affect_start:self.affect_end, :] + 0.7 * affect_proj
            )

        # Inject continuous epistemic certainty into Epistemic Slots (Slots 61, 62, 63)
        if epistemic_conf is not None:
            if isinstance(epistemic_conf, (list, tuple)) and len(epistemic_conf) == 3:
                c_ent, c_rel, c_attr = map(float, epistemic_conf)
                triples = [(c_ent, M_latent.size(1) - 3), (c_rel, M_latent.size(1) - 2), (c_attr, M_latent.size(1) - 1)]
                for c_val, slot_idx in triples:
                    ep_tensor = torch.tensor([[c_val, 1.0 - c_val]], device=M_updated.device, dtype=param.dtype)
                    ep_proj = self.epistemic_proj(ep_tensor).unsqueeze(1)
                    M_updated[:, slot_idx:slot_idx+1, :] = (
                        0.2 * M_updated[:, slot_idx:slot_idx+1, :] + 0.8 * ep_proj
                    )
            elif isinstance(epistemic_conf, torch.Tensor) and (
                (epistemic_conf.dim() == 1 and epistemic_conf.size(0) == 3) or
                (epistemic_conf.dim() == 2 and epistemic_conf.size(1) == 3)
            ):
                t_conf = epistemic_conf.view(-1, 3)
                for i, offset in enumerate([3, 2, 1]):
                    slot_idx = M_latent.size(1) - offset
                    c_val = t_conf[:, i:i+1]
                    c_pair = torch.cat([c_val, 1.0 - c_val], dim=-1).to(device=M_updated.device, dtype=param.dtype)
                    ep_proj = self.epistemic_proj(c_pair).unsqueeze(1)
                    M_updated[:, slot_idx:slot_idx+1, :] = (
                        0.2 * M_updated[:, slot_idx:slot_idx+1, :] + 0.8 * ep_proj
                    )
            else:
                # Legacy scalar float / 1D tensor -> write to Slot 63
                if isinstance(epistemic_conf, (int, float)):
                    c = float(epistemic_conf)
                    ep_tensor = torch.tensor([[c, 1.0 - c]], device=M_updated.device, dtype=param.dtype)
                elif isinstance(epistemic_conf, torch.Tensor):
                    ep_tensor = epistemic_conf.to(device=M_updated.device, dtype=param.dtype)
                    if ep_tensor.dim() == 1 and ep_tensor.size(0) == 1:
                        c = ep_tensor[0].item()
                        ep_tensor = torch.tensor([[c, 1.0 - c]], device=M_updated.device, dtype=param.dtype)
                    elif ep_tensor.dim() == 1 and ep_tensor.size(0) == 2:
                        ep_tensor = ep_tensor.unsqueeze(0)
                else:
                    ep_tensor = None

                if ep_tensor is not None:
                    ep_proj = self.epistemic_proj(ep_tensor).unsqueeze(1)
                    for offset in [3, 2, 1]:
                        slot_idx = M_latent.size(1) - offset
                        M_updated[:, slot_idx:slot_idx+1, :] = (
                            0.2 * M_updated[:, slot_idx:slot_idx+1, :] + 0.8 * ep_proj
                        )

        return M_updated


class LatentRecurrentMemory(nn.Module):
    """64-slot Latent Recurrent Soft-Prefix Memory Engine."""
    def __init__(self, hidden_dim: int, num_slots: int = 64, num_heads: int = 8, alpha: float = 0.2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_slots = num_slots
        init_tensor = torch.randn(1, num_slots, hidden_dim, dtype=torch.float32) * 0.02
        self.initial_slots = nn.Parameter(init_tensor)
        self.updater = LatentCrossAttentionUpdater(hidden_dim=hidden_dim, num_heads=num_heads, alpha=alpha, num_slots=num_slots)

    def get_initial_state(self, batch_size: int = 1) -> torch.Tensor:
        return self.initial_slots.repeat(batch_size, 1, 1)

    def get_conditioned_state(
        self,
        batch_size: int = 1,
        affect_vector: Optional[Any] = None,
        epistemic_conf: Optional[Any] = None,
    ) -> torch.Tensor:
        """Returns the memory prefix conditioned with specific affect coordinates (Slots 54-57) and epistemic certainty (Slot 63)."""
        M_0 = self.get_initial_state(batch_size)
        return self.updater(
            M_0,
            H_thought=None,
            affect_vector=affect_vector,
            epistemic_conf=epistemic_conf
        )


class ConceptAttentionPooling(nn.Module):
    """Learned Additive Attention Pooling layer."""
    def __init__(self, hidden_dim: int, attn_dim: int = 128):
        super().__init__()
        self.proj = nn.Linear(hidden_dim, attn_dim)
        self.context_vector = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, h: torch.Tensor, token_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        first_param = next(self.proj.parameters())
        if h.dtype != first_param.dtype:
            h = h.to(dtype=first_param.dtype)

        u = torch.tanh(self.proj(h))
        scores = self.context_vector(u).squeeze(-1)

        if token_mask is not None:
            if token_mask.dtype != torch.bool:
                token_mask = token_mask > 0
            scores = scores.masked_fill(~token_mask, -1e9)

        weights = F.softmax(scores, dim=-1)
        weights = torch.nan_to_num(weights, nan=1.0 / max(1, h.size(1)))
        pooled = torch.bmm(weights.unsqueeze(1), h).squeeze(1)
        return pooled, weights


class MetacognitiveHead(nn.Module):
    """Auxiliary MLP reading probe layers [6, 14, 22] to output 3-way epistemic confidence [c_ent, c_rel, c_attr] in [0, 1]."""
    def __init__(
        self,
        hidden_dim: int,
        probe_layers: List[int] = None,
        inner_dim: int = 256,
        attn_dim: int = 128,
        output_dim: int = 3,
        dropout: float = 0.1,
        threshold: float = DEFAULT_THRESHOLD,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.probe_layers = probe_layers or DEFAULT_PROBE_LAYERS
        self.inner_dim = inner_dim
        self.attn_dim = attn_dim
        self.output_dim = output_dim
        self.threshold = threshold

        self.attn_pool = nn.ModuleList([
            ConceptAttentionPooling(hidden_dim, attn_dim=attn_dim)
            for _ in self.probe_layers
        ])

        input_dim = hidden_dim * len(self.probe_layers)
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, inner_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(inner_dim, output_dim),
            nn.Sigmoid(),
        )

    def load_state_dict(self, state_dict: Dict[str, Any], strict: bool = True):
        # Auto-detect legacy 1-scalar checkpoint weights and adapt output_dim dynamically
        if "mlp.3.weight" in state_dict:
            ckpt_out_dim = state_dict["mlp.3.weight"].size(0)
            if ckpt_out_dim != self.output_dim:
                first_linear = self.mlp[0]
                self.output_dim = ckpt_out_dim
                self.mlp[3] = nn.Linear(first_linear.out_features, ckpt_out_dim).to(
                    device=first_linear.weight.device, dtype=first_linear.weight.dtype
                )
        return super().load_state_dict(state_dict, strict=strict)

    def forward(self, hidden_states: Tuple[torch.Tensor, ...], token_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        pooled_layers = []
        for idx, layer_idx in enumerate(self.probe_layers):
            h_layer = hidden_states[layer_idx]
            v_pooled, _ = self.attn_pool[idx](h_layer, token_mask=token_mask)
            pooled_layers.append(v_pooled)
        fused = torch.cat(pooled_layers, dim=-1)
        out = self.mlp(fused)
        if self.output_dim == 1:
            return out.squeeze(-1)
        return out


# ---------------------------------------------------------------------
# 3. Dataset Loading & ChatML Construction
# ---------------------------------------------------------------------

def find_dataset_file(filepath: str) -> str:
    filename = os.path.basename(filepath)
    candidates = [
        filepath,
        filename,
        os.path.join("/content", filename),
        os.path.join(os.getcwd(), filename),
        os.path.join("/", filename),
        os.path.join("/root", filename),
        os.path.join("/tmp", filename),
    ]
    for c in candidates:
        if os.path.exists(c):
            print(f"[+] Found dataset at: {c} ({os.path.getsize(c)/1024:.1f} KB)")
            return c

    for search_dir in ["/content", os.getcwd(), "/root", "/tmp"]:
        if os.path.exists(search_dir):
            for root, dirs, files in os.walk(search_dir):
                if filename in files:
                    found = os.path.join(root, filename)
                    print(f"[+] Found dataset via walk at: {found} ({os.path.getsize(found)/1024:.1f} KB)")
                    return found

    print(f"[!] Could not locate '{filename}'. Debug directory listings:")
    for d in ["/content", os.getcwd(), "/root", "/tmp"]:
        if os.path.exists(d):
            try:
                print(f"  {d}: {os.listdir(d)}")
            except Exception as e:
                print(f"  {d}: error listing: {e}")
    raise FileNotFoundError(f"Dataset not found at {filepath}")


def load_jsonl(filepath: str) -> List[Dict[str, Any]]:
    resolved_path = find_dataset_file(filepath)
    records = []
    with open(resolved_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return records


def format_chatml_sample(
    record: Dict[str, Any],
    prompt_builder: Optional[DynamicTieredPromptBuilder] = None,
    rng: Optional[random.Random] = None,
    include_system: bool = True
) -> str:
    """Formats conversation into standard ChatML tokens with dynamically assembled Tiered System Prompt."""
    conv = record.get("conversation", [])
    text = ""
    if include_system and prompt_builder is not None:
        sys_prompt = prompt_builder.build_system_prompt(conv, rng)
        text += f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
    for turn in conv:
        role = turn.get("role", "user")
        content = turn.get("content", "")
        if role == "kion":
            role = "assistant"
        text += f"<|im_start|>{role}\n{content}<|im_end|>\n"
    return text


def build_metacognitive_token_mask(
    diag_ids: torch.Tensor,
    tokenizer: Any,
    num_slots: int = 64,
    device: Optional[torch.device] = None,
    focus_last_user_turn: bool = True,
    include_memory_slots: bool = False,
) -> torch.Tensor:
    """
    Constructs an attention mask over [M_0 ; Dialogue].
    When focus_last_user_turn=True and include_memory_slots=False:
      - Attends strictly to the last user query turn in the dialogue (the query being evaluated).
      - Excludes static resting M_0 slots (which dilute query representations with constant bias).
      - Excludes prior conversational context and assistant response tokens.
    """
    seq_len = diag_ids.size(1)
    mask = torch.zeros((1, num_slots + seq_len), dtype=torch.bool, device=device)
    if include_memory_slots:
        mask[:, :num_slots] = True

    diag_list = diag_ids[0].tolist()
    im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    user_id = tokenizer.convert_tokens_to_ids("user")

    user_spans = []
    i = 0
    while i < len(diag_list):
        if diag_list[i] == im_start_id and i + 1 < len(diag_list) and diag_list[i+1] == user_id:
            start_pos = num_slots + i
            end_pos = start_pos
            for j in range(i + 2, len(diag_list)):
                if diag_list[j] == im_end_id:
                    end_pos = num_slots + j + 1
                    break
            else:
                end_pos = num_slots + len(diag_list)
            user_spans.append((start_pos, end_pos))
            i = end_pos - num_slots
        else:
            i += 1

    if user_spans:
        target_spans = [user_spans[-1]] if focus_last_user_turn else user_spans
        for s_pos, e_pos in target_spans:
            mask[:, s_pos:e_pos] = True
    else:
        mask[:, num_slots:] = True

    return mask


# ---------------------------------------------------------------------
# 4. Evaluation Function for Held-Out Test Split
# ---------------------------------------------------------------------

def evaluate_test_split(
    model: Any,
    memory: LatentRecurrentMemory,
    meta_head: MetacognitiveHead,
    test_records: List[Dict[str, Any]],
    tokenizer: Any,
    prompt_builder: DynamicTieredPromptBuilder,
    device: torch.device,
    num_slots: int = 64,
) -> Dict[str, Any]:
    """Evaluates Latent Memory Auto-Association and Metacognitive Concept Accuracy on held-out test split."""
    model.eval()
    memory.eval()
    meta_head.eval()

    latent_losses = []
    meta_bce_losses = []
    correct_meta = 0
    total_meta_eval = 0
    eval_rng = random.Random(999)

    with torch.no_grad():
        for rec in test_records:
            target_adapter = rec.get("metadata", {}).get("adapter_target", "latent_memory")

            if target_adapter == "latent_memory":
                ctx_text = rec.get("context_text", "")
                q_text = rec.get("query_text", "")
                target_text = rec.get("target_text", "")
                if not ctx_text or not target_text:
                    continue

                ctx_tokens = tokenizer.encode(ctx_text, return_tensors="pt", truncation=True, max_length=256).to(device)
                q_tokens = tokenizer.encode(q_text, return_tensors="pt", truncation=True, max_length=128).to(device)
                tgt_tokens = tokenizer.encode(target_text + tokenizer.eos_token, return_tensors="pt", truncation=True, max_length=128).to(device)

                ctx_embeds = model.get_input_embeddings()(ctx_tokens)
                ctx_outs = model(inputs_embeds=ctx_embeds, output_hidden_states=True)
                H_ctx = ctx_outs.hidden_states[-1]
                M_0 = memory.get_initial_state(batch_size=1).to(device=device, dtype=H_ctx.dtype)
                affect_vec = extract_sample_affect(rec, dtype=H_ctx.dtype, device=device)
                M_t = memory.updater(M_0, H_ctx, affect_vector=affect_vec)

                q_embeds = model.get_input_embeddings()(q_tokens)
                tgt_embeds = model.get_input_embeddings()(tgt_tokens)
                full_input = torch.cat([M_t, q_embeds, tgt_embeds], dim=1)

                prefix_len = num_slots + q_tokens.size(1)
                labels = torch.cat([
                    torch.full((1, prefix_len), -100, dtype=tgt_tokens.dtype, device=device),
                    tgt_tokens
                ], dim=1)

                out = model(inputs_embeds=full_input, labels=labels)
                latent_losses.append(out.loss.item())

            else:
                dialogue_text = format_chatml_sample(
                    rec,
                    prompt_builder=prompt_builder,
                    rng=eval_rng,
                    include_system=True
                )
                diag_ids = tokenizer.encode(dialogue_text, return_tensors="pt", truncation=True, max_length=1280).to(device)
                diag_embeds = model.get_input_embeddings()(diag_ids)

                meta_labels = None
                meta_label = -1.0
                for turn in rec.get("conversation", []):
                    if "meta_labels" in turn:
                        meta_labels = turn["meta_labels"]
                    elif "meta_label" in turn:
                        meta_label = turn["meta_label"]

                if meta_labels is not None:
                    target_t = torch.tensor(meta_labels, device=device, dtype=torch.float32)
                    ep_conf = meta_labels
                elif meta_label >= 0.0:
                    target_t = torch.tensor([meta_label] * meta_head.output_dim, device=device, dtype=torch.float32)
                    ep_conf = meta_label
                else:
                    target_t = None
                    ep_conf = 1.0

                affect_vec = extract_sample_affect(rec, dtype=diag_embeds.dtype, device=device)
                M_0 = memory.get_conditioned_state(batch_size=1, affect_vector=affect_vec, epistemic_conf=ep_conf).to(device=device, dtype=diag_embeds.dtype)
                combined = torch.cat([M_0, diag_embeds], dim=1)

                diag_out = model(inputs_embeds=combined, output_hidden_states=True)

                if target_t is not None:
                    token_mask = build_metacognitive_token_mask(diag_ids, tokenizer, num_slots=num_slots, device=device)
                    score = meta_head(diag_out.hidden_states, token_mask=token_mask)
                    score_flat = score.view(-1)
                    target_flat = target_t.view(-1)
                    bce = F.binary_cross_entropy(score_flat.float(), target_flat.float())
                    meta_bce_losses.append(bce.item())

                    preds = (score_flat >= 0.50).float()
                    if torch.all(preds == target_flat):
                        correct_meta += 1
                    total_meta_eval += 1

    model.train()
    memory.train()
    meta_head.train()

    avg_latent_loss = sum(latent_losses) / max(1, len(latent_losses))
    avg_meta_bce = sum(meta_bce_losses) / max(1, len(meta_bce_losses))
    meta_acc = correct_meta / max(1, total_meta_eval)

    return {
        "latent_loss": avg_latent_loss,
        "latent_ppl": math.exp(min(20.0, avg_latent_loss)),
        "meta_bce_loss": avg_meta_bce,
        "meta_accuracy": meta_acc,
        "correct_meta": correct_meta,
        "total_latent_eval": len(latent_losses),
        "total_meta_eval": total_meta_eval,
    }


# ---------------------------------------------------------------------
# 5. Main Co-Active Training Execution Loop
# ---------------------------------------------------------------------

def run_remote_coactive_training(
    coactive_dataset_path: str,
    model_id: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    output_dir: str = "./coactive_adapters",
    num_slots: int = 64,
    epochs: int = 1,
    lr_base: float = 1e-4,
    lr_head: float = 3e-4,
    alpha: float = DEFAULT_ALPHA,
    probe_layers: List[int] = None,
    grad_accum_steps: int = 4,
    test_split_ratio: float = 0.05,
    max_train_samples: Optional[int] = None,
    mode: str = "coactive",
    resume_adapters_dir: Optional[str] = None,
    phase: str = "all",
    max_steps: Optional[int] = None,
):
    probe_layers = probe_layers or DEFAULT_PROBE_LAYERS
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 80, flush=True)
    print(f"REMOTE COLAB KION CO-ACTIVE MULTI-ADAPTER TRAINING (Phase: {phase.upper()})", flush=True)
    print("=" * 80, flush=True)
    print(f"Base Model        : {model_id}", flush=True)
    print(f"Compute Device    : {device}", flush=True)
    print(f"Coactive Dataset  : {coactive_dataset_path}", flush=True)
    print(f"Test Split Ratio  : {test_split_ratio * 100:.1f}%", flush=True)
    print(f"Memory Slots      : {num_slots}", flush=True)
    print(f"Probe Layers      : {probe_layers}", flush=True)
    print(f"Epochs            : {epochs}", flush=True)
    print(f"Output Directory  : {output_dir}", flush=True)
    print("=" * 80, flush=True)

    # 1. Load Tokenizer and Base Model
    print("\n[1/6] Loading Tokenizer and Base Transformer Backbone...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        attn_implementation="sdpa",
        device_map="auto" if device.type == "cuda" else None,
        trust_remote_code=True
    )
    hidden_dim = base_model.config.hidden_size

    # 2. Attach Dual Co-Active LoRA Adapters
    print("\n[2/6] Mounting simultaneous LoRA adapters: 'latent_memory' and 'metacognition'...", flush=True)
    lora_config_latent = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = PeftModel(base_model, lora_config_latent, adapter_name="latent_memory")
    for n, p in model.named_parameters():
        if "latent_memory" in n:
            p.requires_grad = True
    print("Mounted primary Cognitive LoRA adapter: 'latent_memory'", flush=True)

    # 3. Instantiate Sub-Modules
    print("\n[3/6] Initializing LatentRecurrentMemory (Affect: 54-57, Epistemic: 63) and MetacognitiveHead...", flush=True)
    memory = LatentRecurrentMemory(hidden_dim=hidden_dim, num_slots=num_slots).to(device=device, dtype=dtype)
    meta_head = MetacognitiveHead(hidden_dim=hidden_dim, probe_layers=probe_layers).to(device=device, dtype=dtype)

    # If resuming from existing checkpoint
    if resume_adapters_dir and os.path.exists(resume_adapters_dir):
        if os.path.exists(os.path.join(resume_adapters_dir, "coactive_adapters")):
            resume_adapters_dir = os.path.join(resume_adapters_dir, "coactive_adapters")
        print(f"\n[+] Loading pre-trained checkpoint weights from: {resume_adapters_dir}", flush=True)
        from peft import load_peft_weights, set_peft_model_state_dict

        lat_w_path = os.path.join(resume_adapters_dir, "latent_memory_adapter", "latent_memory_weights.pt")
        if os.path.exists(lat_w_path):
            memory.load_state_dict(torch.load(lat_w_path, map_location=device))
            print("  Loaded trained LatentRecurrentMemory weights.", flush=True)

        lat_lora_dir = os.path.join(resume_adapters_dir, "latent_memory_adapter")
        if os.path.exists(os.path.join(lat_lora_dir, "adapter_model.safetensors")):
            w_lat = load_peft_weights(lat_lora_dir, device=str(device))
            set_peft_model_state_dict(model, w_lat, adapter_name="latent_memory")
            print("  Loaded trained latent_memory LoRA weights.", flush=True)

        head_path = os.path.join(resume_adapters_dir, "metacognition_adapter", "meta_head.pt")
        if os.path.exists(head_path):
            meta_head.load_state_dict(torch.load(head_path, map_location=device))
            print("  Loaded trained MetacognitiveHead weights.", flush=True)

    # 4. Parameter Groups & Optimizer (Gradient-Isolated)
    param_groups = [
        {"params": [p for n, p in model.named_parameters() if p.requires_grad], "lr": lr_base},
        {"params": memory.parameters(), "lr": lr_head},
        {"params": meta_head.parameters(), "lr": lr_head},
    ]
    optimizer = AdamW(param_groups, weight_decay=0.01)

    # 5. Load Dataset Stream & Stratified Train/Test Split
    print("\n[4/6] Loading Unified Co-Active Dataset & Partitioning Held-Out Test Set...", flush=True)
    all_records = load_jsonl(coactive_dataset_path)
    if not all_records:
        raise ValueError(f"No records found in {coactive_dataset_path}")

    # Stratify by adapter_target to preserve 5:1 ratio in both train and test splits
    latent_recs = [r for r in all_records if r.get("metadata", {}).get("adapter_target") == "latent_memory"]
    meta_recs = [r for r in all_records if r.get("metadata", {}).get("adapter_target") == "metacognition"]

    split_rng = random.Random(42)
    split_rng.shuffle(latent_recs)
    split_rng.shuffle(meta_recs)

    n_test_latent = max(1, int(len(latent_recs) * test_split_ratio))
    n_test_meta = max(1, int(len(meta_recs) * test_split_ratio))

    test_records = latent_recs[:n_test_latent] + meta_recs[:n_test_meta]
    if mode == "meta_focus":
        train_records = meta_recs[n_test_meta:]
    else:
        train_records = latent_recs[n_test_latent:] + meta_recs[n_test_meta:]

    if max_train_samples and max_train_samples < len(train_records):
        train_records = train_records[:max_train_samples]

    split_rng.shuffle(train_records)
    split_rng.shuffle(test_records)

    if phase == "half_1":
        half_pt = len(train_records) // 2
        train_records = train_records[:half_pt]
        print(f"[Phase 1/2] Selected FIRST HALF of dataset: {len(train_records):,} samples", flush=True)
    elif phase == "half_2":
        half_pt = len(train_records) // 2
        train_records = train_records[half_pt:]
        print(f"[Phase 2/2] Selected SECOND HALF of dataset: {len(train_records):,} samples", flush=True)

    print(f"Total Dataset Loaded : {len(all_records):,} records", flush=True)
    print(f"Train Split ({mode})  : {len(train_records):,} records ({sum(1 for r in train_records if r.get('metadata',{}).get('adapter_target')=='latent_memory'):,} Latent, {sum(1 for r in train_records if r.get('metadata',{}).get('adapter_target')=='metacognition'):,} Meta)", flush=True)
    print(f"Held-Out Test Split  : {len(test_records):,} records ({n_test_latent:,} Latent, {n_test_meta:,} Meta)", flush=True)

    prompt_builder = DynamicTieredPromptBuilder(seed=42)

    # Evaluate pre-training baseline on test split
    print("\nEvaluating Pre-Training Baseline on Held-Out Test Split...", flush=True)
    pre_eval = evaluate_test_split(
        model=model,
        memory=memory,
        meta_head=meta_head,
        test_records=test_records,
        tokenizer=tokenizer,
        prompt_builder=prompt_builder,
        device=device,
        num_slots=num_slots
    )
    print(f"  Pre-Train Latent Loss: {pre_eval['latent_loss']:.4f} (PPL: {pre_eval['latent_ppl']:.2f})", flush=True)
    print(f"  Pre-Train Meta BCE   : {pre_eval['meta_bce_loss']:.4f} | Accuracy: {pre_eval['meta_accuracy']*100:.1f}%", flush=True)

    history_metrics = {"pre_train": pre_eval, "epochs": []}

    # Phase 1: Metacognitive Head Calibration Warmup (on [M_0 ; Query])
    if mode == "meta_focus":
        print("\n--- [Phase 1: Metacognitive Head Calibration Warmup] ---", flush=True)
        warmup_opt = AdamW(meta_head.parameters(), lr=5e-4, weight_decay=1e-4)
        model.eval()
        memory.eval()
        meta_head.train()
        warmup_steps = 0
        warmup_accum_loss = 0.0
        warmup_records = [
            r for r in train_records
            if any(("meta_labels" in t) or ("meta_label" in t and t["meta_label"] >= 0) for t in r.get("conversation", []))
        ]
        random.Random(123).shuffle(warmup_records)
        total_warmup_steps = max(1, len(warmup_records) // grad_accum_steps)
        warmup_scheduler = CosineAnnealingLR(warmup_opt, T_max=total_warmup_steps, eta_min=1e-5)

        for w_idx, rec in enumerate(warmup_records):
            meta_labels = None
            meta_label = -1.0
            for turn in rec.get("conversation", []):
                if "meta_labels" in turn:
                    meta_labels = turn["meta_labels"]
                elif "meta_label" in turn:
                    meta_label = turn["meta_label"]

            if meta_labels is not None:
                target_t = torch.tensor(meta_labels, device=device, dtype=torch.float32)
            elif meta_label >= 0.0:
                target_t = torch.tensor([meta_label] * meta_head.output_dim, device=device, dtype=torch.float32)
            else:
                continue

            dialogue_text = format_chatml_sample(rec, prompt_builder=prompt_builder, rng=split_rng, include_system=True)
            diag_ids = tokenizer.encode(dialogue_text, return_tensors="pt", truncation=True, max_length=1280).to(device)

            with torch.no_grad():
                diag_embeds = model.get_input_embeddings()(diag_ids)
                M_0 = memory.get_initial_state(batch_size=1).to(device=device, dtype=diag_embeds.dtype)
                combined = torch.cat([M_0, diag_embeds], dim=1)
                diag_out = model(inputs_embeds=combined, output_hidden_states=True)

            token_mask = build_metacognitive_token_mask(diag_ids, tokenizer, num_slots=num_slots, device=device)
            score = meta_head(diag_out.hidden_states, token_mask=token_mask)
            score_flat = score.view(-1)
            target_flat = target_t.view(-1)
            w_bce = F.binary_cross_entropy(score_flat.float(), target_flat.float())

            (w_bce / grad_accum_steps).backward()
            warmup_accum_loss += w_bce.item()

            if (w_idx + 1) % grad_accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(meta_head.parameters(), 1.0)
                warmup_opt.step()
                warmup_opt.zero_grad()
                warmup_scheduler.step()
                warmup_steps += 1
                if warmup_steps % 15 == 0:
                    print(f"  [Warmup Step {warmup_steps}/{total_warmup_steps}] Head BCE: {warmup_accum_loss/grad_accum_steps:.4f} | lr: {warmup_scheduler.get_last_lr()[0]:.2e}", flush=True)
                warmup_accum_loss = 0.0

        print("Warmup complete. Evaluating Calibrated Head Baseline on Test Set...", flush=True)
        post_warmup_eval = evaluate_test_split(
            model=model,
            memory=memory,
            meta_head=meta_head,
            test_records=test_records,
            tokenizer=tokenizer,
            prompt_builder=prompt_builder,
            device=device,
            num_slots=num_slots
        )
        print(f"  Post-Warmup Meta BCE : {post_warmup_eval['meta_bce_loss']:.4f} | Accuracy: {post_warmup_eval['meta_accuracy']*100:.1f}% ({post_warmup_eval['correct_meta']}/{post_warmup_eval['total_meta_eval']})", flush=True)
        history_metrics["post_warmup"] = post_warmup_eval

    total_steps = (len(train_records) * epochs) // grad_accum_steps
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, total_steps), eta_min=1e-6)

    # 6. Joint Co-Training Loop
    print(f"\n[5/6] Commencing Co-Active Joint Training ({epochs} epoch(s) across {len(train_records):,} training samples)...", flush=True)
    global_step = 0
    accum_loss = 0.0

    model.train()
    memory.train()
    meta_head.train()

    sample_rng = random.Random(42)
    start_time = time.time()
    current_adapter = None

    for epoch in range(epochs):
        random.shuffle(train_records)
        epoch_start = time.time()

        for idx, rec in enumerate(train_records):
            target_adapter = rec.get("metadata", {}).get("adapter_target", "latent_memory")

            # -------------------------------------------------------------
            # Sub-Step A: Latent Memory Auto-Association
            # -------------------------------------------------------------
            if target_adapter == "latent_memory":
                ctx_text = rec.get("context_text", "")
                q_text = rec.get("query_text", "")
                target_text = rec.get("target_text", "")

                if not ctx_text or not target_text:
                    continue

                # 1. Extract ground-truth 4D affective state
                affect_vec = extract_sample_affect(rec, device=device, dtype=dtype)

                # 2. Emotion Tag Placement
                if "[" in q_text and "]" in q_text:
                    import re
                    tag_match = re.search(r"\[([a-zA-Z0-9_, =.]+)\]\s*", q_text)
                    if tag_match:
                        tag_str = tag_match.group(0)
                        q_text = q_text.replace(tag_str, "", 1)
                        if not target_text.startswith("["):
                            target_text = tag_str + target_text

                ctx_tokens = tokenizer.encode(ctx_text, return_tensors="pt", truncation=True, max_length=256).to(device)
                q_tokens = tokenizer.encode(q_text, return_tensors="pt", truncation=True, max_length=128).to(device)
                tgt_tokens = tokenizer.encode(target_text + tokenizer.eos_token, return_tensors="pt", truncation=True, max_length=128).to(device)

                # Compress context into 64 memory slots with continuous 4D affect injection
                with torch.no_grad():
                    ctx_embeds = model.get_input_embeddings()(ctx_tokens)
                    ctx_outs = model(inputs_embeds=ctx_embeds, output_hidden_states=True)
                    H_ctx = ctx_outs.hidden_states[-1]
                    q_embeds = model.get_input_embeddings()(q_tokens)
                    tgt_embeds = model.get_input_embeddings()(tgt_tokens)

                M_0 = memory.get_initial_state(batch_size=1).to(device=device, dtype=H_ctx.dtype)
                M_t = memory.updater(M_0, H_ctx, affect_vector=affect_vec)

                # Forward pass across [M_t ; Query ; Target]
                full_input = torch.cat([M_t, q_embeds, tgt_embeds], dim=1)

                prefix_len = num_slots + q_tokens.size(1)
                labels = torch.cat([
                    torch.full((1, prefix_len), -100, dtype=tgt_tokens.dtype, device=device),
                    tgt_tokens
                ], dim=1)

                out = model(inputs_embeds=full_input, labels=labels)
                sample_loss = out.loss

            # -------------------------------------------------------------
            # Sub-Step B: Metacognitive Dialogue + Concept Boundary
            # -------------------------------------------------------------
            else:
                dialogue_text = format_chatml_sample(
                    rec,
                    prompt_builder=prompt_builder,
                    rng=sample_rng,
                    include_system=True
                )
                diag_ids = tokenizer.encode(dialogue_text, return_tensors="pt", truncation=True, max_length=1280).to(device)

                with torch.no_grad():
                    diag_embeds = model.get_input_embeddings()(diag_ids)

                meta_labels = None
                meta_label = -1.0
                for turn in rec.get("conversation", []):
                    if "meta_labels" in turn:
                        meta_labels = turn["meta_labels"]
                    elif "meta_label" in turn:
                        meta_label = turn["meta_label"]

                if meta_labels is not None:
                    target_t = torch.tensor(meta_labels, device=device, dtype=torch.float32)
                    ep_conf = meta_labels
                elif meta_label >= 0.0:
                    target_t = torch.tensor([meta_label] * meta_head.output_dim, device=device, dtype=torch.float32)
                    ep_conf = meta_label
                else:
                    target_t = None
                    ep_conf = 1.0

                affect_vec = extract_sample_affect(rec, device=device, dtype=dtype)
                M_0 = memory.get_conditioned_state(batch_size=1, affect_vector=affect_vec, epistemic_conf=ep_conf).to(device=device, dtype=diag_embeds.dtype)
                combined = torch.cat([M_0, diag_embeds], dim=1)

                # Mask prompt tokens so LM loss only supervises assistant target response
                diag_labels = diag_ids.clone()
                im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
                assistant_id = tokenizer.convert_tokens_to_ids("assistant")
                diag_list = diag_ids[0].tolist()
                assist_start = -1
                for k in range(len(diag_list) - 1):
                    if diag_list[k] == im_start_id and diag_list[k+1] == assistant_id:
                        assist_start = k + 2
                        if assist_start < len(diag_list) and diag_list[assist_start] == 198:
                            assist_start += 1
                if assist_start > 0:
                    diag_labels[:, :assist_start] = -100

                prefix_pad = torch.full((1, num_slots), -100, dtype=diag_ids.dtype, device=device)
                diag_labels = torch.cat([prefix_pad, diag_labels], dim=1)

                diag_out = model(inputs_embeds=combined, labels=diag_labels, output_hidden_states=True)
                lm_loss = diag_out.loss

                if target_t is not None:
                    token_mask = build_metacognitive_token_mask(diag_ids, tokenizer, num_slots=num_slots, device=device)
                    # Detach hidden states so BCE loss updates ONLY the meta head without corrupting the backbone
                    detached_states = tuple(h.detach() for h in diag_out.hidden_states)
                    score = meta_head(detached_states, token_mask=token_mask)
                    score_flat = score.view(-1)
                    target_flat = target_t.view(-1)
                    bce_loss = F.binary_cross_entropy(score_flat.float(), target_flat.float())
                    sample_loss = lm_loss + alpha * bce_loss
                else:
                    sample_loss = lm_loss

            (sample_loss / grad_accum_steps).backward()
            accum_loss += sample_loss.item()

            if (idx + 1) % grad_accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                scheduler.step()
                global_step += 1

                if global_step % 10 == 0:
                    elapsed = time.time() - start_time
                    avg_per_step = elapsed / max(1, global_step)
                    eta_mins = ((total_steps - global_step) * avg_per_step) / 60.0
                    print(f"  [Step {global_step}/{total_steps}] Loss: {accum_loss/grad_accum_steps:.4f} | Elapsed: {elapsed/60:.1f}m | ETA: {eta_mins:.1f}m | lr: {scheduler.get_last_lr()[0]:.2e}", flush=True)

                if max_steps and global_step >= max_steps:
                    print(f"\n[+] Target max steps reached ({global_step}/{max_steps}). Finishing run for checkpointing...", flush=True)
                    accum_loss = 0.0
                    break

                accum_loss = 0.0

        if max_steps and global_step >= max_steps:
            break

        # Epoch evaluation on held-out test split
        print(f"\n--- [Epoch {epoch + 1}/{epochs} Held-Out Test Evaluation] ---", flush=True)
        epoch_eval = evaluate_test_split(
            model=model,
            memory=memory,
            meta_head=meta_head,
            test_records=test_records,
            tokenizer=tokenizer,
            prompt_builder=prompt_builder,
            device=device,
            num_slots=num_slots
        )
        print(f"  Latent Loss  : {epoch_eval['latent_loss']:.4f} (Perplexity: {epoch_eval['latent_ppl']:.2f})")
        print(f"  Meta BCE Loss: {epoch_eval['meta_bce_loss']:.4f}")
        print(f"  Meta Accuracy: {epoch_eval['meta_accuracy']*100:.1f}% ({epoch_eval['correct_meta']}/{epoch_eval['total_meta_eval']})")
        print(f"  Epoch Duration: {time.time() - epoch_start:.1f}s\n")
        history_metrics["epochs"].append({"epoch": epoch + 1, "metrics": epoch_eval})

    # 7. Save and Archive Artifacts
    print("\n[6/6] Saving trained co-active checkpoints and evaluation metrics...")
    latent_dir = os.path.join(output_dir, "latent_memory_adapter")
    meta_dir = os.path.join(output_dir, "metacognition_adapter")
    os.makedirs(latent_dir, exist_ok=True)
    os.makedirs(meta_dir, exist_ok=True)

    # Save Primary Cognitive Adapter & Latent Memory Engine
    model.save_pretrained(latent_dir)
    torch.save(memory.state_dict(), os.path.join(latent_dir, "latent_memory_weights.pt"))

    # Save Metacognitive Probe Head
    torch.save(meta_head.state_dict(), os.path.join(meta_dir, "meta_head.pt"))

    # Flatten nested adapter directories if created by save_pretrained
    latent_sub = os.path.join(latent_dir, "latent_memory")
    if os.path.exists(latent_sub):
        for f in os.listdir(latent_sub):
            shutil.copy2(os.path.join(latent_sub, f), os.path.join(latent_dir, f))

    # Save validation test metrics
    metrics_path = os.path.join(output_dir, "test_evaluation_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(history_metrics, f, indent=2)

    # Archive to tar.gz for automatic download by colab_bridge
    main_tar = "/content/coactive_adapters.tar.gz" if os.path.exists("/content") else "coactive_adapters.tar.gz"
    print(f"Packing artifacts into {main_tar}...", flush=True)
    with tarfile.open(main_tar, "w:gz") as tar:
        tar.add(output_dir, arcname="coactive_adapters")

    # Also keep in current working dir if different
    if os.path.abspath(main_tar) != os.path.abspath("coactive_adapters.tar.gz"):
        try:
            shutil.copy2(main_tar, "coactive_adapters.tar.gz")
        except Exception:
            pass

    # Split into 10MB chunks for reliable download through Jupyter Contents API
    chunk_size = 10 * 1024 * 1024
    chunk_idx = 0
    chunk_files = []
    chunk_dir = "/content" if os.path.exists("/content") else "."
    with open(main_tar, "rb") as src:
        while True:
            data = src.read(chunk_size)
            if not data:
                break
            c_name = f"coactive_dl_part_{chunk_idx:02d}.bin"
            c_path = os.path.join(chunk_dir, c_name)
            with open(c_path, "wb") as dst:
                dst.write(data)
            chunk_files.append(c_name)
            chunk_idx += 1

    manifest_path = os.path.join(chunk_dir, "coactive_dl_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as mf:
        json.dump({"total_chunks": len(chunk_files), "chunks": chunk_files}, mf, indent=2)

    # Also copy manifest to cwd if different
    if os.path.abspath(manifest_path) != os.path.abspath("coactive_dl_manifest.json"):
        try:
            shutil.copy2(manifest_path, "coactive_dl_manifest.json")
        except Exception:
            pass

    print(f"Split {main_tar} into {len(chunk_files)} download chunks (<=10MB each) with manifest: {manifest_path}", flush=True)

    print("=" * 80)
    print("CO-ACTIVE MULTI-ADAPTER TRAINING & TEST EVALUATION COMPLETE!")
    print(f"Saved artifacts to {output_dir} and packaged into {main_tar}.")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Remote Colab Kion Co-Active Training")
    parser.add_argument("--coactive-dataset", type=str, default="kion_coactive_dataset.jsonl", help="Dataset path")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    parser.add_argument("--output-dir", type=str, default="./coactive_adapters")
    parser.add_argument("--num-slots", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--test-split", type=float, default=0.05, help="Held-out test split ratio (default: 0.05)")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional maximum training samples")
    parser.add_argument("--mode", type=str, default="coactive", choices=["coactive", "meta_focus"], help="coactive or meta_focus")
    parser.add_argument("--resume-adapters-dir", type=str, default=None, help="Directory containing pre-trained adapters to resume from")
    parser.add_argument("--phase", type=str, default="all", choices=["all", "half_1", "half_2"], help="Training phase: 'all', 'half_1', or 'half_2'")
    parser.add_argument("--max-steps", type=int, default=None, help="Stop after N optimizer steps and package checkpoint")

    args, _ = parser.parse_known_args()
    run_remote_coactive_training(
        coactive_dataset_path=args.coactive_dataset,
        model_id=args.model_id,
        output_dir=args.output_dir,
        num_slots=args.num_slots,
        epochs=args.epochs,
        alpha=args.alpha,
        grad_accum_steps=args.grad_accum,
        test_split_ratio=args.test_split,
        max_train_samples=args.max_samples,
        mode=args.mode,
        resume_adapters_dir=args.resume_adapters_dir,
        phase=args.phase,
        max_steps=args.max_steps
    )
