"""Compatibility shim — the graph now lives in main.py (single source of truth)."""

from __future__ import annotations

from main import app_graph as pulsegrid_app
from main import arun_pipeline as arun_pulsegrid_workflow
from main import run_pipeline as run_pulsegrid_workflow


def build_pulsegrid_graph():
    """Return the compiled PulseGrid graph."""
    return pulsegrid_app


__all__ = ["pulsegrid_app", "arun_pulsegrid_workflow", "run_pulsegrid_workflow", "build_pulsegrid_graph"]
