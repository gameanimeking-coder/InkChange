"""
mtengine.paths  -  where the engine finds its models
====================================================
Models live in InkChange\\models\\<kind>\\. Override with MT_MODELS.
"""
from __future__ import annotations

import os

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(APP_DIR)
# the last one: what an installed app fetched later, when its own folder may not be written to
_SEARCH = [p for p in (os.environ.get("MT_MODELS"), os.path.join(ROOT, "models"),
                       os.path.join(os.environ.get("MT_DATA") or os.path.join(os.environ.get("LOCALAPPDATA", ""), "InkChange"), "models")
                       if os.path.isfile(os.path.join(ROOT, "installed.txt")) or os.environ.get("MT_DATA") else None) if p]


def model(kind, name):
    """Full path of a model file; the first location that has it (else the main one)."""
    for base in _SEARCH:
        p = os.path.join(base, kind, name)
        if os.path.exists(p):
            return p
    return os.path.join(_SEARCH[0], kind, name)
