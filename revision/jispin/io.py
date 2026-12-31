"""Reproducible, atomic stage output and immutable fingerprints."""

import csv
import hashlib
import json
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .scenes import ROOT


WORKSPACE = ROOT.parent


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_file(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv_file(path: Path, records: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in records for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def tree_hash(paths: list[Path]) -> dict[str, str]:
    return {str(path.relative_to(WORKSPACE)): sha256(path) for path in sorted(paths)}


def model_sources() -> dict[str, str]:
    modules = ("phy", "scenes", "radio", "data", "reports", "models", "evaluate", "stress")
    return tree_hash([ROOT / "jispin" / f"{module}.py" for module in modules]
                     + sorted((ROOT / "configs").glob("*.json"))
                     + sorted((WORKSPACE / "experiment" / "src" / "semantic_iot").glob("*.py")))


def execution_sources() -> dict[str, str]:
    return {**model_sources(), **tree_hash(list((ROOT / "jispin").glob("*.py"))
                                            + list((ROOT / "tests").glob("*.py"))
                                            + list((ROOT / "checks").glob("*.py"))
                                            + [ROOT / "Makefile"])}


def assert_hashes(mapping: dict[str, str], base: Path) -> None:
    for path, digest in mapping.items():
        file = base / path
        if not file.is_file() or sha256(file) != digest:
            raise RuntimeError(f"source/artifact fingerprint mismatch at {file}")


@contextmanager
def new_stage(destination: Path):
    """Stage outputs on the same filesystem and commit only upon success."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock = destination.with_name(destination.name + ".in-progress")
    with lock.open("x", encoding="utf-8") as handle:
        handle.write(f"{os.getpid()}\n")
    working = None
    try:
        if destination.exists():
            raise FileExistsError(destination)
        working = Path(tempfile.mkdtemp(prefix=destination.name + ".", dir=destination.parent))
        try:
            yield working
            if destination.exists():
                raise FileExistsError(destination)
            working.rename(destination)
        except Exception as error:
            (working / "FAILURE.txt").write_text(f"{type(error).__name__}: {error}\n", encoding="utf-8")
            working.rename(working.with_name(working.name + ".failed"))
            raise
    finally:
        if working is not None and working.exists():
            shutil.rmtree(working)
        lock.unlink()


def npz_file(path: Path, values: dict[str, np.ndarray]) -> None:
    if any(v.dtype.hasobject for v in values.values()):
        raise ValueError(f"{path} contains an unsafe serialized object")
    np.savez_compressed(path, **values)
