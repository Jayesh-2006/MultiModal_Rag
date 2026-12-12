"""Rank fusion and query-term scoring."""
import re
from collections.abc import Iterable
from math import fsum

from .models import RouteMatch

_TERMS = re.compile(r"[^\W_]+")
_STOP_WORDS = frozenset(
    "a an are as at be by can does for from how i in is it me of on or show "
    "that the this to was what when where which who why with would you".split()
)


def query_terms(query: str) -> set[str]:
    return set(_TERMS.findall(query.casefold())) - _STOP_WORDS


def term_coverage(terms: set[str], content: str | None) -> float:
    if not terms or not content:
        return 0.0
    return len(terms.intersection(_TERMS.findall(content.casefold()))) / len(terms)


def reciprocal_rank_fusion(matches: Iterable[RouteMatch]) -> float:
    """Sum one reciprocal rank contribution per route."""
    return fsum(1 / (60 + match.rank) for match in matches)
