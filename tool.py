from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Type

from Analyzer.Analyzer import Analyzer, AnalysisResult, AnalyzerError
from Analyzer.GhidraAnalyzer import GhidraAnalyzer
from Representation.Representation import RepresentationBuilder, RepresentationError, RepresentationResult
from Representation.PseudoEmbeddingBuilder import PseudoEmbeddingBuilder


ANALYZERS: Dict[str, Type[Analyzer]] = {
    "ghidra": GhidraAnalyzer,
}

REPRESENTATIONS: Dict[str, Type[RepresentationBuilder]] = {
    "pseudo-embedding": PseudoEmbeddingBuilder,
}


def build_analyzer(name: str, args: argparse.Namespace) -> Analyzer:
    cls = ANALYZERS.get(name.lower())
    if not cls:
        raise SystemExit(f"Unsupported analyzer '{name}'. Available: {', '.join(ANALYZERS)}")

    if cls is GhidraAnalyzer:
        return cls(
            headless_path=args.headless_path,
            script_path=args.script_path,
            tmp_dir=args.tmp_dir,
            cache_dir=args.cache_dir,
            java_opts=args.java_opts,
            library=args.library,
            graph_only=args.graph_only,
            include_direct_calls=args.include_direct_calls,
        )
    return cls()


def build_representation(name: str, args: argparse.Namespace) -> RepresentationBuilder:
    cls = REPRESENTATIONS.get(name.lower())
    if not cls:
        raise SystemExit(f"Unsupported representation '{name}'. Available: {', '.join(REPRESENTATIONS)}")

    if cls is PseudoEmbeddingBuilder:
        if not args.model_path:
            raise SystemExit("Pseudo embedding requires --model-path")
        return cls(
            model_path=args.model_path,
            tokenizer_path=args.tokenizer_path,
            infer_script_path=args.infer_script_path,
            timeout=args.repr_timeout,
        )
    return cls()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Binary analysis pipeline (sketch).")
    p.add_argument("binary", help="Path to binary or directory to import.")
    p.add_argument("output", help="Output path for pseudo JSON.")
    p.add_argument("--analyzer", default="ghidra", help="Analyzer backend (default: ghidra).")
    p.add_argument("--headless-path", default=None, help="Path to analyzeHeadless executable.")
    p.add_argument(
        "--script-path",
        default=None,
        help="Path to ExportPseudo.java (or ghidra_export_pseudo.py).",
    )
    p.add_argument("--tmp-dir", default=None, help="Temp dir base for analyzer work.")
    p.add_argument("--cache-dir", default=None, help="Cache dir for analyzer.")
    p.add_argument("--java-opts", default=None, help="JAVA_TOOL_OPTIONS override.")
    p.add_argument("--timeout", type=int, default=None, help="Optional timeout in seconds.")
    p.add_argument("--representation", default="pseudo-embedding", help="Representation backend (e.g., pseudo-embedding).")
    p.add_argument("--model-path", default="./checkpoints/full_5e", help="Model path for representation (required for pseudo-embedding).")
    p.add_argument("--tokenizer-path", default="./checkpoints/full_1e", help="Tokenizer path for representation.")
    p.add_argument("--infer-script-path", default=None, help="Path to script to run inference (pseudo JSON) (optional).")
    p.add_argument("--repr-timeout", type=int, default=None, help="Optional timeout for representation stage.")
    p.add_argument("--library", default=None, help="Optional library label to embed in pseudo JSON.")
    graph = p.add_mutually_exclusive_group()
    graph.add_argument("--include-direct-calls", action="store_true",
                       help="Add direct_callees to the normal pseudocode export.")
    graph.add_argument("--graph-only", action="store_true",
                       help="Export addresses and direct callees only, skipping decompilation and embeddings.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    analyzer = build_analyzer(args.analyzer, args)
    binary = Path(args.binary).expanduser()
    output = Path(args.output).expanduser()

    try:
        analysis: AnalysisResult = analyzer.analyze(str(binary), str(output), timeout=args.timeout)
    except AnalyzerError as exc:
        raise SystemExit(f"Analysis failed: {exc}")

    if args.graph_only:
        print(f"Analysis complete with {analysis.tool}; graph at {analysis.pseudo_path}")
        return
    if not args.representation:
        print(f"Analysis complete with {analysis.tool}; pseudo at {analysis.pseudo_path}")
        return

    builder = build_representation(args.representation, args)
    try:
        repr_result: RepresentationResult = builder.build(analysis)
    except RepresentationError as exc:
        raise SystemExit(f"Representation failed: {exc}")

    print(
        f"Analysis complete with {analysis.tool}; pseudo at {analysis.pseudo_path}\n"
        f"Representation '{args.representation}' complete; embeddings at {repr_result.embeddings_path}"
    )


if __name__ == "__main__":
    main()
