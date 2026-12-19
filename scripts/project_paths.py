"""Shared portable paths for the human-language-processing project."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

configured_root = os.environ.get("STATISTICAL_LANGUAGE_MODEL_ROOT")

LANGUAGE_MODEL_ROOT = (
    Path(configured_root).expanduser().resolve()
    if configured_root
    else (PROJECT_ROOT.parent / "statistical-language-model").resolve()
)
