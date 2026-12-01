"""Curated preset constructor arguments for :class:`WorldModelPuzzle`."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from puxle.world_model import load_world_model_manifest

_PRESETS = load_world_model_manifest().presets


class WorldModelPresets:
    """Checkpoint-backed world-model puzzle constructor kwargs.

    Each attribute unpacks directly into :class:`WorldModelPuzzle`::

        puzzle = WorldModelPuzzle(**WorldModelPresets.RUBIKSCUBE)
    """

    RUBIKSCUBE: Mapping[str, Any] = _PRESETS["RUBIKSCUBE"]
    RUBIKSCUBE_TEST: Mapping[str, Any] = _PRESETS["RUBIKSCUBE_TEST"]
    RUBIKSCUBE_REVERSED: Mapping[str, Any] = _PRESETS["RUBIKSCUBE_REVERSED"]
    RUBIKSCUBE_OPTIMIZED: Mapping[str, Any] = _PRESETS["RUBIKSCUBE_OPTIMIZED"]
    RUBIKSCUBE_OPTIMIZED_TEST: Mapping[str, Any] = _PRESETS["RUBIKSCUBE_OPTIMIZED_TEST"]
    RUBIKSCUBE_OPTIMIZED_REVERSED: Mapping[str, Any] = _PRESETS[
        "RUBIKSCUBE_OPTIMIZED_REVERSED"
    ]
    SOKOBAN: Mapping[str, Any] = _PRESETS["SOKOBAN"]
    SOKOBAN_OPTIMIZED: Mapping[str, Any] = _PRESETS["SOKOBAN_OPTIMIZED"]

    @classmethod
    def all(cls) -> dict[str, Mapping[str, Any]]:
        """Return all curated presets keyed by preset name."""
        return {name: dict_cfg for name, dict_cfg in _PRESETS.items()}


__all__ = ["WorldModelPresets"]
