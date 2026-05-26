from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional
from abc import ABC, abstractmethod


@dataclass
class AnalysisResult:
    pseudo_path: str
    tool: str
    metadata: Dict[str, Any]


class AnalyzerError(RuntimeError):
    """Error to be raised when analysis fails."""


class Analyzer(ABC):
    """Base class for binary analyzers."""

    @abstractmethod
    def analyze(self, binary_path: str, output_path: str, timeout: Optional[int] = None) -> AnalysisResult:
        """Run analysis for a given binary and write results to the output_path."""
