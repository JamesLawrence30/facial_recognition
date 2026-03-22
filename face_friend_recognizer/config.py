from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
KNOWN_FACES_DIR = PROJECT_ROOT / "known_faces"


@dataclass(frozen=True)
class LMStudioConfig:
    base_url: str
    model_hint: str
    timeout_seconds: float = 30.0


def load_lm_studio_config() -> LMStudioConfig:
    return LMStudioConfig(
        base_url=os.environ.get("LM_STUDIO_BASE_URL", "http://127.0.0.1:1234/v1").rstrip("/"),
        model_hint=os.environ.get("LM_STUDIO_MODEL", "heretic").strip() or "heretic",
    )
