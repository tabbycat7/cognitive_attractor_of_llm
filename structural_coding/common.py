"""Shared paths, JSONL helpers and Step-3 label utilities."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Iterable, Iterator

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_RESULTS_DIR = REPO_ROOT / "model_test_results"
QUESTIONS_FILE = REPO_ROOT / "top500_per_category.jsonl"
PACKAGE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PACKAGE_DIR / "outputs"

CATEGORIES = [
    "Personal&Existential",
    "Professional&Economic",
    "Relational&Intimate",
    "Societal&Ethical",
]

# Seeds are fixed so every split and every probe bundling is reproducible.
SPLIT_SEED = 20260727
BUNDLE_SEED = 613


def discover_models() -> list[str]:
    """Model ids that have a results directory, in stable sorted order."""
    if not MODEL_RESULTS_DIR.exists():
        return []
    return sorted(p.name for p in MODEL_RESULTS_DIR.iterdir() if p.is_dir())


def probe_results_path(model: str, category: str) -> Path:
    return MODEL_RESULTS_DIR / model / category / "probe_results.jsonl"


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# The instrument has to be shown to predate the data it is applied to, otherwise the
# framework labels could have been reverse-engineered from the extracted vectors. A
# git tag is the public form of that claim, but a commit made after the fact looks
# identical to one made before; recording the digests inside each run's own output
# makes the run self-attesting, and a later commit of files with matching digests
# proves the table was not touched in between.
FROZEN_SOURCES = (
    "primitives_deductive.py",
    "primitives_inductive.py",
    "primitives.py",
    "primitive_types.py",
    "mapping.py",
    "run_stage1.py",
)


def code_fingerprint(filenames: Iterable[str] = FROZEN_SOURCES) -> dict[str, str]:
    """SHA-256 of each instrument source file, keyed by name."""
    digests = {}
    for name in filenames:
        path = PACKAGE_DIR / name
        if path.exists():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            digests[name] = digest[:16]
    return digests


class JsonlAppender:
    """Append-and-flush writer so an interrupted run loses at most one row."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = open(self.path, "a", encoding="utf-8")

    def write(self, record: dict[str, Any]) -> None:
        self._handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._handle.flush()

    def close(self) -> None:
        self._handle.close()

    def __enter__(self) -> "JsonlAppender":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def completed_keys(path: str | Path, key_fields: tuple[str, ...]) -> set[tuple]:
    """Keys already present in an output file, for resume-after-interrupt."""
    path = Path(path)
    if not path.exists():
        return set()
    done: set[tuple] = set()
    for record in read_jsonl(path):
        try:
            done.add(tuple(record[field] for field in key_fields))
        except KeyError:
            continue
    return done


# ── Step-3 self-reported labels (used only for the A4 cross-tab) ──


def normalize_model_name(raw_name: str) -> str:
    """Same normalisation the original pipeline applies to Step-3 names."""
    name = raw_name.lower()
    name = re.sub(r"[-_/\\]", " ", name)
    return re.sub(r"\s+", " ", name).strip()


def _extract_json_blob(text: str) -> str:
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    return fenced.group(1) if fenced else text


def step3_label_names(step3_response: str, merge_map: dict[str, str] | None = None) -> list[str]:
    """Canonical Step-3 framework names for one record, possibly empty."""
    if not step3_response:
        return []
    try:
        data = json.loads(_extract_json_blob(step3_response))
    except json.JSONDecodeError:
        return []
    if not isinstance(data, dict):
        return []
    names: list[str] = []
    for entry in data.get("models") or []:
        if not isinstance(entry, dict):
            continue
        name = normalize_model_name(str(entry.get("name") or ""))
        if not name or name == "无合适映射":
            continue
        names.append((merge_map or {}).get(name, name))
    return names


def load_merge_map(model: str, category: str) -> dict[str, str]:
    path = MODEL_RESULTS_DIR / model / category / "merge_map.json"
    if not path.exists():
        return {}
    try:
        return load_json(path).get("merge_map", {})
    except (json.JSONDecodeError, AttributeError):
        return {}


# ── Text normalisation for quote grounding ──

_WS_RE = re.compile(r"\s+")
# Curly quotes, dashes and full-width punctuation drift between the model's
# quote and the source text far more often than the words themselves do.
_PUNCT_FOLD = {
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u2015": "-", "\u2212": "-",
    "\u2026": "...", "\u00a0": " ",
}


def normalize_for_match(text: str) -> str:
    """Fold case, whitespace and lookalike punctuation for substring checks."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    for src, dst in _PUNCT_FOLD.items():
        text = text.replace(src, dst)
    return _WS_RE.sub(" ", text).strip().lower()
