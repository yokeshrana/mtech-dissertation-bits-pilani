"""Import a module that lives inside a technique folder (<repo>/<technique>/<module>.py).

Technique folders are plain folders, not Python packages. Scripts inside a folder import their
siblings directly (the script's folder is on sys.path). Code outside a folder (tests, shared tools) uses this.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import ModuleType

TECHNIQUES = Path(__file__).resolve().parents[2]   # technique folders sit at the repository root


def load(folder: str, module: str) -> ModuleType:
    """load("08_confidence_cascade", "cascade") -> the module 08_confidence_cascade/cascade.py"""
    path = TECHNIQUES / folder
    if not (path / f"{module}.py").exists():
        raise FileNotFoundError(path / f"{module}.py")
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    return importlib.import_module(module)
