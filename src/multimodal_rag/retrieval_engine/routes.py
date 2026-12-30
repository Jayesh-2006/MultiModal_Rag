"""Independent searches with each route's matching query embedding."""
from typing import Literal

Route = Literal["text", "sparse", "code", "code_sparse", "visual"]

ROUTE_SPACES: dict[Route, str] = {
    "text": "text",
    "sparse": "text",
    "code": "code",
    "code_sparse": "code",
    "visual": "visual",
}


def query_space(route: Route) -> str:
    return "sparse" if route in {"sparse", "code_sparse"} else ROUTE_SPACES[route]
