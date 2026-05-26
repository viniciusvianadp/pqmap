from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict
from abc import ABC, abstractmethod

from Analyzer.Analyzer import AnalysisResult


@dataclass
class RepresentationResult:
    embeddings_path: str
    source_pseudo_path: str
    metadata: Dict[str, Any]


class RepresentationError(RuntimeError):
    """Error to be raised when representation building fails."""


class RepresentationBuilder(ABC):
    """Interface for converting analysis artifacts into embeddings/representations."""

    @abstractmethod
    def build(self, analysis: AnalysisResult) -> RepresentationResult:
        """Consume analysis output and produce a representation artifact."""
