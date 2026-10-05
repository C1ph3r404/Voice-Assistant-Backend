"""
Affect Mapper for Kion.

Maps Kion's 24-tag canonical emotion/style taxonomy (14 emotions + 10 styles)
into a continuous 4D Affective Vector Space [Valence, Arousal, Dominance, Warmth].
Resolves compound emotions via weighted vector composition.
"""

import re
import torch
from typing import Dict, Any, List, Tuple, Optional


# 4D Reference Coordinate Anchors: (Valence [-1..1], Arousal [0..1], Dominance [-1..1], Warmth [0..1])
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
    """
    Parses single and compound emotion tags from text.
    Examples:
      '[calm=0.7]' -> [('calm', 0.7)]
      '[disappointed=0.7,sarcasm=0.6]' -> [('disappointed', 0.7), ('sarcasm', 0.6)]
    """
    if not text:
        return []

    results = []
    # Match any bracketed expression containing tag=value pairs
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
    """
    Computes a 4D continuous vector [V, A, D, W] from a list of (tag, intensity) pairs.
    If multiple tags are present, computes a weighted linear combination.
    Defaults to canonical neutral if no recognized tags exist.
    """
    v_base, a_base, d_base, w_base = CANONICAL_AFFECT_COORDINATES["neutral"]

    valid_items = []
    for tag, intensity in tags:
        # Normalize synonyms if needed
        norm_tag = "sarcasm" if tag == "sarcastic" else ("heartbroken" if tag == "heartbreak" else tag)
        if norm_tag in CANONICAL_AFFECT_COORDINATES and norm_tag != "neutral":
            valid_items.append((norm_tag, intensity))

    if not valid_items:
        return torch.tensor([v_base, a_base, d_base, w_base], dtype=dtype, device=device).unsqueeze(0)

    total_weight = 0.0
    accum_v, accum_a, accum_d, accum_w = 0.0, 0.0, 0.0, 0.0

    for tag, intensity in valid_items:
        t_v, t_a, t_d, t_w = CANONICAL_AFFECT_COORDINATES[tag]
        # Scale displacement relative to neutral baseline by intensity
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
    """
    Extracts the ground-truth 4D affective state from a dataset record.
    Checks query_text, target_text, context_text, and conversation turns.
    """
    # 1. Check query_text first (target prompt tone)
    q_text = record.get("query_text", "")
    tags = parse_emotion_tags(q_text)

    # 2. Check target_text if none found
    if not tags:
        t_text = record.get("target_text", "")
        tags = parse_emotion_tags(t_text)

    # 3. Check conversation turns
    if not tags:
        for turn in reversed(record.get("conversation", [])):
            if turn.get("role") in ["kion", "assistant"]:
                tags = parse_emotion_tags(turn.get("content", ""))
                if tags:
                    break

    # 4. Fallback to metadata["emotions"]
    if not tags:
        meta_emotions = record.get("emotions", [])
        for item in meta_emotions:
            if isinstance(item, list):
                for e in item:
                    if isinstance(e, str):
                        tags.append((e.lower(), 0.6))

    return compute_affect_vector(tags, dtype=dtype, device=device)
