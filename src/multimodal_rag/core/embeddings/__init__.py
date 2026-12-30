"""Lazy document and query encoding primitives."""
from dataclasses import dataclass, field

from .code import CodeEncoder
from .sparse import SparseEncoder
from .text import TextEncoder
from .visual import VisualEncoder


@dataclass(frozen=True)
class Encoders:
    text: TextEncoder = field(default_factory=TextEncoder)
    code: CodeEncoder = field(default_factory=CodeEncoder)
    sparse: SparseEncoder = field(default_factory=SparseEncoder)
    visual: VisualEncoder = field(default_factory=VisualEncoder)
