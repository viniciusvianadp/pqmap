from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

from Analyzer.Analyzer import AnalysisResult
from Representation.Representation import RepresentationBuilder, RepresentationError, RepresentationResult


class PseudoEmbeddingBuilder(RepresentationBuilder):

    def __init__(
        self,
        model_path: str,
        tokenizer_path: Optional[str] = None,
        infer_script_path: Optional[str] = None,
        timeout: Optional[int] = None,
    ) -> None:
        self.model_path = Path(model_path).expanduser().resolve()
        self.tokenizer_path = Path(tokenizer_path).expanduser().resolve() if tokenizer_path else None
        self.infer_script_path = (
            Path(infer_script_path).expanduser().resolve()
            if infer_script_path
            else Path(__file__).resolve().parent / "pseudo_embedding_infer.py"
        )
        self.timeout = timeout

    def build(self, analysis: AnalysisResult) -> RepresentationResult:
        pseudo_path = Path(analysis.pseudo_path).expanduser().resolve()
        if not pseudo_path.exists():
            raise RepresentationError(f"Pseudo Embedding Builder: Pseudo JSON not found: {pseudo_path}")
        if not self.infer_script_path.exists():
            raise RepresentationError(f"Pseudo Embedding Builder: Embedding inference script not found at {self.infer_script_path}")
        if not self.model_path.exists():
            raise RepresentationError(f"Pseudo Embedding Builder: Model path not found: {self.model_path}")

        input_dir = pseudo_path.parent
        cmd = [
            sys.executable,
            str(self.infer_script_path),
            "-m",
            str(self.model_path),
            "-i",
            str(input_dir),
        ]
        if self.tokenizer_path:
            cmd += ["-t", str(self.tokenizer_path)]

        env = os.environ.copy()
        try:
            subprocess.run(
                cmd,
                check=True,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                env=env,
            )
        except subprocess.TimeoutExpired as exc:
            raise RepresentationError(f"Pseudo Embedding Builder: Representation timed out after {self.timeout}s") from exc
        except subprocess.CalledProcessError as exc:
            stderr = (exc.stderr or "").strip()
            stdout = (exc.stdout or "").strip()
            msg = (
                "Pseudo Embedding Builder: Representation build failed "
                f"(code {exc.returncode}).\nCMD: {' '.join(cmd)}\n"
                f"STDOUT:\n{stdout}\nSTDERR:\n{stderr}"
            )
            raise RepresentationError(msg) from exc

        embeddings_path = str(pseudo_path).replace("_pseudo.json", "_jina_embedding.pkl")
        return RepresentationResult(
            embeddings_path=embeddings_path,
            source_pseudo_path=str(pseudo_path),
            metadata={"model": str(self.model_path), "tokenizer": str(self.tokenizer_path) if self.tokenizer_path else None},
        )
