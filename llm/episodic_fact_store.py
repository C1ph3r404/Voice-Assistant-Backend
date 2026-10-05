"""
Sparse Episodic Fact Store for Kion's Hybrid Cognitive Architecture.

Provides discrete episodic fact extraction and selective on-demand retrieval:
1. High-Information Pattern Extraction: Automatically detects passcodes, ports, URLs,
   system settings, credentials, and explicit user-declared facts.
2. Sparse On-Demand Recall: When a prompt queries an entity, retrieves only the matching
   concise factual anchor instead of keeping unbounded conversation transcripts in context.
3. Disk Persistence: Serializes verified facts to `data/experiences/episodic_facts.json`.
"""

import os
import re
import json
import time
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, asdict, field

FACTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "experiences")
DEFAULT_FACTS_PATH = os.path.join(FACTS_DIR, "episodic_facts.json")


@dataclass
class FactEntry:
    entity: str
    value: str
    raw_snippet: str
    timestamp: float = field(default_factory=time.time)
    saliency: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class EpisodicFactStore:
    """
    Episodic memory store for high-precision factual invariants.
    Works in tandem with Latent Memory to provide exact recall on demand.
    """

    # Common patterns for high-precision entities
    EXTRACTION_PATTERNS = [
        # Passcodes / secrets / access codes / tokens / keys
        (r"(?:secret|access|security)?\s*(?:passcode|password|code|token|key|pin)\s+(?:is|=|:)\s*([\"']?[\w\-\.\$\@\#]+[\"']?)", "access_code"),
        # Server ports
        (r"(?:server|service|daemon|app|application)?\s*port\s+(?:is|=|:)\s*(\d{2,5})", "port"),
        # IP addresses / hostnames
        (r"(?:host|ip|server|address)\s+(?:is|=|:)\s*([a-zA-Z0-9\.\-_]+(?:\.[a-zA-Z]{2,}|:\d+))", "host"),
        # User name / identity declaration
        (r"(?:my name is|call me|i am)\s+([A-Z][a-zA-Z0-9_-]+)", "user_name"),
        # Configuration settings
        (r"config(?:uration)?\s+([a-zA-Z0-9_\-\.]+)\s*=\s*([^\n\r]+)", "config_setting"),
    ]

    def __init__(self, storage_path: str = DEFAULT_FACTS_PATH):
        self.storage_path = storage_path
        os.makedirs(os.path.dirname(self.storage_path), exist_ok=True)
        self.facts: Dict[str, FactEntry] = {}
        self.load()

    def add_fact(self, entity: str, value: str, raw_snippet: str, saliency: float = 1.0) -> FactEntry:
        """Stores or updates a discrete factual entry."""
        entry = FactEntry(
            entity=entity.strip().lower(),
            value=value.strip().strip("'\""),
            raw_snippet=raw_snippet.strip(),
            timestamp=time.time(),
            saliency=saliency
        )
        self.facts[entry.entity] = entry
        self.save()
        return entry

    def extract_and_store(self, text: str) -> List[FactEntry]:
        """Scans input text for factual patterns and indexes discovered entities."""
        extracted = []
        for pattern, entity_type in self.EXTRACTION_PATTERNS:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for m in matches:
                val = m.group(1).strip()
                # Derive a meaningful entity key from the matched context
                matched_snippet = m.group(0).strip()
                entity_key = f"{entity_type}_{val[:10].lower()}"
                
                # Check for explicit keywords to refine the key
                lower_snippet = matched_snippet.lower()
                if "passcode" in lower_snippet or "access code" in lower_snippet or "password" in lower_snippet:
                    entity_key = "access_code"
                elif "port" in lower_snippet:
                    entity_key = "server_port"
                elif "name" in lower_snippet:
                    entity_key = "user_name"

                entry = self.add_fact(
                    entity=entity_key,
                    value=val,
                    raw_snippet=matched_snippet
                )
                extracted.append(entry)

        return extracted

    def retrieve_relevant_facts(self, query: str, max_facts: int = 2) -> List[FactEntry]:
        """
        Retrieves matching factual entries based on query keyword matching.
        """
        q_lower = query.lower()
        candidates: List[FactEntry] = []

        for entity, fact in self.facts.items():
            # Check if query asks about entity or mentions keywords
            if entity in q_lower:
                candidates.append(fact)
            elif ("code" in q_lower or "password" in q_lower or "passcode" in q_lower) and "code" in entity:
                candidates.append(fact)
            elif "port" in q_lower and "port" in entity:
                candidates.append(fact)
            elif ("name" in q_lower or "who am i" in q_lower) and "user_name" in entity:
                candidates.append(fact)
            elif fact.value.lower() in q_lower:
                candidates.append(fact)

        # Sort by recency and saliency
        candidates.sort(key=lambda f: f.timestamp, reverse=True)
        return candidates[:max_facts]

    def format_episodic_anchor(self, facts: List[FactEntry]) -> str:
        """Formats retrieved episodic facts into a compact prompt anchor."""
        if not facts:
            return ""
        snippets = [f.raw_snippet for f in facts]
        return f"[Episodic Recall Anchor: {'; '.join(snippets)}]\n"

    def save(self):
        """Serializes episodic facts to disk."""
        data = {k: v.to_dict() for k, v in self.facts.items()}
        with open(self.storage_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def load(self):
        """Loads episodic facts from disk."""
        if os.path.exists(self.storage_path):
            try:
                with open(self.storage_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    for k, v in data.items():
                        self.facts[k] = FactEntry(**v)
            except Exception:
                self.facts = {}
