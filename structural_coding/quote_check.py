"""Ground every claimed primitive in text that actually appears in the source.

The dominant failure mode of an LLM coder is not mislabelling, it is inventing
support. Requiring a verbatim span and then checking it in code closes that off:
an unverifiable claim is discarded rather than trusted.

Two levels are recorded for every quote so the write-up can state both rather
than choosing the flattering one:

``strict``   substring match after case, whitespace and lookalike-punctuation folding
``lenient``  substring match after also removing all whitespace and punctuation

Chinese matters here. Roughly half this corpus is Chinese, where models routinely
reproduce a span with different spacing or punctuation while copying every
character correctly. Judging that corpus on the whitespace-sensitive check alone
would penalise it for a formatting artefact.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from structural_coding.common import normalize_for_match

_PUNCT_RE = re.compile(
    r"[\s\u3000!-/:-@\[-`{-~\u2000-\u206f\u3001-\u303f\uff01-\uff65]+"
)

# Too short a span matches by accident; a single common word proves nothing.
MIN_QUOTE_CHARS_LATIN = 12
MIN_QUOTE_CHARS_CJK = 5


def strip_all(text: str) -> str:
    return _PUNCT_RE.sub("", unicodedata.normalize("NFKC", text or "")).lower()


def _is_cjk_heavy(text: str) -> bool:
    if not text:
        return False
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    return cjk / len(text) > 0.2


@dataclass
class QuoteVerdict:
    strict: bool
    lenient: bool
    too_short: bool

    @property
    def accepted(self) -> bool:
        """Policy applied to the boolean vector: lenient match, non-trivial span."""
        return self.lenient and not self.too_short


class QuoteVerifier:
    """Precomputes the normalised forms of one source text.

    Stage 1 checks up to fifty-three quotes against the same document, so the
    normalisation is done once per item rather than once per quote.
    """

    def __init__(self, source: str) -> None:
        self.source = source
        self._strict = normalize_for_match(source)
        self._stripped = strip_all(source)

    def check(self, quote: str) -> QuoteVerdict:
        quote = (quote or "").strip()
        if not quote:
            return QuoteVerdict(strict=False, lenient=False, too_short=True)

        minimum = MIN_QUOTE_CHARS_CJK if _is_cjk_heavy(quote) else MIN_QUOTE_CHARS_LATIN
        too_short = len(quote.strip()) < minimum

        strict = normalize_for_match(quote) in self._strict
        lenient = strict or (strip_all(quote) in self._stripped)
        return QuoteVerdict(strict=strict, lenient=lenient, too_short=too_short)


def summarise(verdicts: list[QuoteVerdict]) -> dict[str, float]:
    total = len(verdicts)
    if not total:
        return {"n": 0, "strict_rate": 0.0, "lenient_rate": 0.0, "accepted_rate": 0.0}
    return {
        "n": total,
        "strict_rate": sum(v.strict for v in verdicts) / total,
        "lenient_rate": sum(v.lenient for v in verdicts) / total,
        "accepted_rate": sum(v.accepted for v in verdicts) / total,
    }
