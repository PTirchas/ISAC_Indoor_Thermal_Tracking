"""Code Ocean-aware configuration and workspace paths.

The source lives in the Capsule's ``code`` directory, the immutable scientific
data live in the sibling ``data`` directory, and generated files belong in the
sibling ``results`` directory. Full reruns therefore cannot overwrite the
published inputs and reference outputs.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


CODE_REPOSITORY = Path(__file__).resolve().parents[2]
CAPSULE_ROOT = CODE_REPOSITORY.parent
RELEASE_DATA_ROOT = Path(
    os.environ.get("ISAC_RELEASE_DATA_ROOT", CAPSULE_ROOT / "data")
).expanduser().resolve()
ROOT = Path(
    os.environ.get("ISAC_WORK_ROOT", CAPSULE_ROOT / "results" / "full_rerun")
).expanduser().resolve()
CONFIGS = Path(
    os.environ.get(
        "ISAC_CONFIG_ROOT", RELEASE_DATA_ROOT / "parameters" / "configs"
    )
).expanduser().resolve()


def load_config(relative: str | Path) -> dict[str, Any]:
    path = Path(relative)
    if not path.is_absolute():
        path = CONFIGS / path
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def packet_config() -> dict[str, Any]:
    return load_config("packet.yaml")


def network_profiles() -> list[dict[str, Any]]:
    return load_config("network_profiles.yaml")["profiles"]


def presence_recalibrated() -> dict[str, Any]:
    """Return the direct binary-presence v2 experimental design."""

    return load_config("presence_recalibrated.yaml")


def room_config(room_id: str) -> dict[str, Any]:
    names = {
        "A": "rooms/room_a.yaml",
        "B": "rooms/room_b.yaml",
        "C": "rooms/room_c.yaml",
        "D": "rooms/room_d_frozen.yaml",
    }
    try:
        return load_config(names[room_id])
    except KeyError as exc:
        raise ValueError(f"unknown room {room_id!r}") from exc
