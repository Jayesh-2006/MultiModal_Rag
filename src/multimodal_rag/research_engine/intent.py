"""Conservative nearest-neighbour routing in the existing text encoder's space."""
from functools import cached_property
from math import sumprod

from ..core.embeddings.text import TextEncoder
from ..retrieval_engine.routes import Route
from .models import EvidenceKind, IntentPrediction, QueryComplexity

_DOCUMENT: tuple[Route, ...] = ("text", "sparse")
_CODE: tuple[Route, ...] = ("code", "code_sparse")
_VISUAL: tuple[Route, ...] = ("text", "visual")
_TABLE: tuple[Route, ...] = ("text", "sparse", "visual")
_CODE_DOC: tuple[Route, ...] = (*_DOCUMENT, *_CODE)
_CODE_VISUAL: tuple[Route, ...] = (*_CODE_DOC, "visual")

# Exemplars describe reusable evidence needs, independent of any indexed corpus.
_EXAMPLES: tuple[tuple[QueryComplexity, EvidenceKind, tuple[Route, ...], tuple[str, ...]], ...] = (
    ("direct", "document", _DOCUMENT, (
        "What does the project aim to accomplish?",
        "What problems was this tool designed to address?",
        "Which operating systems does the documentation say are supported?",
        "What are the documented prerequisites for installation?",
        "What is the stated scope of the service?",
        "What retention period does the policy specify?",
        "Summarize the stated capabilities of the product.",
    )),
    ("direct", "code", _CODE, (
        "Where is the normalize_path function defined?",
        "Locate the definition of `SessionStore` in the repository.",
        "Which module declares DEFAULT_TIMEOUT?",
        "Where in the code is the request ID assigned?",
        "How does the implementation recover when a worker crashes?",
        "What does the parser return for an empty input?",
        "How does the handler decide which branch to execute?",
        "Which function closes the socket after a failed connection?",
    )),
    ("direct", "visual", _VISUAL, (
        "What sits immediately to the right of the panel marked Output?",
        "Where does the arrow leaving the lower box point?",
        "What color is the highlighted connection?",
        "How many boxes are stacked above the central node?",
        "Which month corresponds to the tallest bar?",
        "What is the value at the highest point of the plotted curve?",
    )),
    ("direct", "table", _TABLE, (
        "What value is listed in the last column for the baseline row?",
        "Which entry in the price list has the lowest cost?",
        "What was the total shown in the 2022 column?",
        "Which product has the largest reported margin in the results table?",
    )),
    ("independent", "general", _CODE_DOC, (
        "What does the manual promise about retries, and where is the retry limit enforced in code?",
        "Compare the documented file permissions with the checks performed by the reader.",
    )),
    ("independent", "general", _CODE_VISUAL, (
        "Compare the control flow shown in the system drawing with what the program executes.",
        "Find the module for session validation and describe how the flowchart depicts it.",
    )),
    ("independent", "general", _TABLE, (
        "Give the deployment requirement from the handbook and the monthly total from the published table.",
        "Contrast the operating ranges listed for the two devices in their respective data sheets.",
    )),
    ("dependent", "general", _CODE_DOC, (
        "Find the service named in the incident summary, then inspect how that service handles retries.",
        "Determine which plugin the guide recommends and trace that plugin's initialization in the code.",
    )),
    ("dependent", "general", _CODE_VISUAL, (
        "Find the component shown at the end of the pipeline, then locate the routine that powers it.",
        "Determine the winner in the benchmark chart and explain that method's implementation.",
    )),
    ("dependent", "general", _TABLE, (
        "Identify the first server to exhaust capacity, then use its identifier to find its rated memory.",
        "Identify the region with the largest decline and look up the planned response for that region.",
    )),
    ("uncertain", "general", (), (
        "How does it work?", "What about the other one?", "Which option should I use?",
        "What happened after that?",
    )),
)

# These are abstention heuristics on cosine similarities, without probability calibration.
_MIN_NEIGHBOR = 0.60
_MIN_MARGIN = 0.035


class IntentPredictor:
    def __init__(self, encoder: TextEncoder):
        self._encoder = encoder

    @cached_property
    def _examples(self):
        labels = [(complexity, kind, routes) for complexity, kind, routes, queries in _EXAMPLES for _ in queries]
        vectors = self._encoder.documents([q for _, _, _, queries in _EXAMPLES for q in queries])
        return tuple(zip(labels, vectors, strict=True))

    def predict(self, question: str, available: tuple[Route, ...]) -> IntentPrediction:
        """Infer likely routes and an initial strategy without consulting the index or Gemini."""
        if not question.strip():
            raise ValueError("Intent prediction requires a question")
        query = self._encoder.documents([question])[0].values
        ranked = sorted(
            ((sumprod(query, vector.values), label) for label, vector in self._examples),
            key=lambda row: row[0], reverse=True,
        )
        best, label = ranked[0]
        complexity, kind, routes = label
        # Compare against the closest competing prediction on each axis.
        route_margin = best - next(score for score, other in ranked if other[1:] != label[1:])
        complexity_margin = best - next(score for score, other in ranked if other[0] != complexity)
        second, second_label = ranked[1]
        if second < _MIN_NEIGHBOR or second_label[0] != complexity or complexity_margin < _MIN_MARGIN:
            complexity = "uncertain"

        if complexity != "direct":
            reason = "uncertain_complexity" if complexity == "uncertain" else "complex_query"
        elif second_label != label or route_margin < _MIN_MARGIN:
            reason = "ambiguous_intent"
        elif not set(routes).issubset(available):
            reason = "unavailable_prediction"
        else:
            reason = "direct_agreement"
        return IntentPrediction(routes, kind, complexity, best, route_margin, complexity_margin, reason)
