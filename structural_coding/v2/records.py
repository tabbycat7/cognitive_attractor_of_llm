"""Versioned records and collision-safe paths for the four-layer v2 pipeline.

The v1 analysis writes directly below ``outputs/stage1`` and ``outputs/stage2``.
V2 deliberately never touches those locations.  Every artifact is namespaced by
profile and carries both the frozen instrument digest and a digest of the run
configuration that produced it.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

from structural_coding.common import OUTPUT_DIR

PRIMITIVE_SCHEMA = "four-layer-v2/primitive-record/1"
MECHANISM_SCHEMA = "four-layer-v2/mechanism-record/1"
FRAMEWORK_SCHEMA = "four-layer-v2/framework-record/1"

DEFAULT_OUTPUT_ROOT = OUTPUT_DIR
V2_NAMESPACE = "four_layer_v2"


def _jsonable(value: Any) -> Any:
    """Return a deterministic JSON-compatible representation."""

    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {
            str(key): _jsonable(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (set, frozenset)):
        return [_jsonable(item) for item in sorted(value, key=repr)]
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "__dict__"):
        public = {
            key: item
            for key, item in vars(value).items()
            if not key.startswith("_")
        }
        return _jsonable(public)
    return repr(value)


def stable_digest(payload: Any) -> str:
    """SHA-256 over canonical UTF-8 JSON."""

    encoded = json.dumps(
        _jsonable(payload),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def run_config_hash(payload: Mapping[str, Any]) -> str:
    """Digest every setting whose change makes a resume scientifically unsafe."""

    return stable_digest(dict(payload))


@dataclass(frozen=True)
class RunPaths:
    root: Path
    stage1: Path
    stage2: Path
    summaries: Path
    primitives: Path
    mechanisms: Path
    frameworks: Path
    stage1_summary: Path
    stage2_summary: Path


def paths_for(
    output_root: str | Path | None,
    profile: str,
    tag: str,
) -> RunPaths:
    """Resolve one profile's isolated artifact paths."""

    base = Path(output_root) if output_root is not None else DEFAULT_OUTPUT_ROOT
    root = base / V2_NAMESPACE / profile
    stage1 = root / "stage1"
    stage2 = root / "stage2"
    summaries = root / "summaries"
    return RunPaths(
        root=root,
        stage1=stage1,
        stage2=stage2,
        summaries=summaries,
        primitives=stage1 / f"primitives_{tag}.jsonl",
        mechanisms=stage2 / f"mechanisms_{tag}.jsonl",
        frameworks=stage2 / f"frameworks_{tag}.jsonl",
        stage1_summary=summaries / f"stage1_{tag}.json",
        stage2_summary=summaries / f"stage2_{tag}.json",
    )


def strict_read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    """Read JSONL without silently discarding corrupt records."""

    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                value = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{source}:{line_number}: invalid JSON: {exc}"
                ) from exc
            if not isinstance(value, dict):
                raise ValueError(
                    f"{source}:{line_number}: expected an object, got "
                    f"{type(value).__name__}"
                )
            yield value


@dataclass(frozen=True)
class ResumeContract:
    schema_version: str
    instrument_id: str
    instrument_digest: str
    run_config_hash: str
    profile: str


def completed_item_ids(
    path: str | Path,
    contract: ResumeContract,
) -> set[str]:
    """Validate an existing file before allowing append-style resume.

    A tag is not a scientific identity.  Reusing a tag with a different profile,
    ontology, prompt configuration, extractor, salt, or quote policy must fail
    before a new byte is appended.
    """

    source = Path(path)
    if not source.exists():
        return set()

    expected = {
        "schema_version": contract.schema_version,
        "instrument_id": contract.instrument_id,
        "instrument_digest": contract.instrument_digest,
        "run_config_hash": contract.run_config_hash,
        "profile": contract.profile,
    }
    done: set[str] = set()
    for line_number, record in enumerate(strict_read_jsonl(source), 1):
        mismatches = {
            key: (record.get(key), wanted)
            for key, wanted in expected.items()
            if record.get(key) != wanted
        }
        if mismatches:
            details = ", ".join(
                f"{key}={actual!r} (expected {wanted!r})"
                for key, (actual, wanted) in mismatches.items()
            )
            raise ValueError(
                f"unsafe resume refused for {source}, record {line_number}: {details}"
            )
        item_id = record.get("item_id")
        if not isinstance(item_id, str) or not item_id:
            raise ValueError(
                f"{source}, record {line_number}: missing non-empty item_id"
            )
        if item_id in done:
            raise ValueError(f"{source}: duplicate item_id {item_id!r}")
        done.add(item_id)
    return done


class JsonlAppender:
    """Append-and-flush writer used only after resume validation."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("a", encoding="utf-8")

    def write(self, record: Mapping[str, Any]) -> None:
        self._handle.write(
            json.dumps(_jsonable(dict(record)), ensure_ascii=False) + "\n"
        )
        self._handle.flush()

    def close(self) -> None:
        self._handle.close()

    def __enter__(self) -> "JsonlAppender":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def write_json_atomic(path: str | Path, payload: Any) -> None:
    """Replace a JSON artifact atomically in its destination directory."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        delete=False,
    )
    temporary = Path(handle.name)
    try:
        with handle:
            json.dump(
                _jsonable(payload),
                handle,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def write_jsonl_atomic(path: str | Path, records: Iterable[Mapping[str, Any]]) -> None:
    """Atomically replace a deterministic Stage-2 JSONL artifact."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        delete=False,
    )
    temporary = Path(handle.name)
    try:
        with handle:
            for record in records:
                handle.write(
                    json.dumps(_jsonable(dict(record)), ensure_ascii=False) + "\n"
                )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
