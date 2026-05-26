from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from datasets import Dataset
from tqdm import tqdm
from transformers import AutoTokenizer

RUNTIME_NAME_PATTERNS = (r"^_init$", r"^_fini$", r"^_start$", r"^__libc_csu_", r"^__do_global_dtors_aux$",
    r"^frame_dummy$", r"^register_tm_clones$", r"^deregister_tm_clones$", r"^__x86\.get_pc_thunk\.",)

C_KEYWORDS_AND_TYPES = {"auto", "bool", "break", "case", "char", "const", "continue", "default", "do", "double",
    "else", "enum", "extern", "false", "float", "for", "goto", "if", "inline", "int", "long", "register", 
    "restrict", "return", "short", "signed", "sizeof", "static", "struct", "switch", "true", "typedef", "union", 
    "unsigned", "void", "volatile", "while", "byte", "code", "dword", "qword", "undefined", "undefined1", 
    "undefined2", "undefined4", "undefined8", "uint", "uint1", "uint2", "uint4", "uint8", "ulong", "ushort",}

GENERIC_DECOMPILER_NAME = re.compile(
    r"^(param|local|iVar|uVar|lVar|bVar|cVar|pcVar|puVar|pbVar|piVar|plVar|auStack|"
    r"aiStack|uStack|local_res|in_|extraout_|unaff_|DAT_|FUN_|LAB_|PTR_|SUB_)",
    re.IGNORECASE,
)

IDENTIFIER_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")

def expand_inputs(values: list[str]) -> list[Path]:
    paths: list[Path] = []
    for value in values:
        path = Path(value).expanduser()
        if path.is_dir():
            paths.extend(sorted(path.rglob("*_pseudo.json")))
        else:
            paths.append(path)
    return paths

def library_from_path(path: Path) -> str:
    parts = path.parts
    if "output" in parts:
        idx = parts.index("output")
        if idx + 1 < len(parts):
            return parts[idx + 1]
    return path.parent.name

def is_runtime_name(name: str) -> bool:
    return any(re.search(pattern, name) for pattern in RUNTIME_NAME_PATTERNS)

def load_label_map(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    with path.open("r", encoding="utf-8") as f:
        return {str(k): str(v) for k, v in json.load(f).items()}

def label_lookup_keys(func: dict[str, Any], source_path: Path, address: str) -> list[str]:
    name = str(func.get("name") or "")
    start = str(func.get("start_effective_addr") or "")
    source = str(source_path)
    source_name = source_path.name
    return [
        f"{source}:{address}",
        f"{source}:{start}",
        f"{source}:{name}",
        f"{source_name}:{address}",
        f"{source_name}:{start}",
        f"{source_name}:{name}",
    ]

def canonical_id(func: dict[str, Any], source_path: Path, address: str, labels: dict[str, str]) -> str:
    for key in label_lookup_keys(func, source_path, address):
        value = labels.get(key)
        if value:
            return value
    library = library_from_path(source_path)
    name = str(func.get("name") or "")
    return f"{library}:{name}" if name else ""

def anonymize_identifiers(code: str, mode: str) -> str:
    if mode == "none":
        return code

    mapping: dict[str, str] = {}

    def replacement(match: re.Match[str]) -> str:
        token = match.group(0)
        lower = token.lower()
        if lower in C_KEYWORDS_AND_TYPES:
            return token
        if GENERIC_DECOMPILER_NAME.match(token):
            return token
        if mode == "function_names":
            if "(" not in code[match.end() : match.end() + 4]:
                return token
            if token not in mapping:
                mapping[token] = f"FN_{len(mapping)}"
            return mapping[token]
        if mode == "all_symbols":
            if token not in mapping:
                mapping[token] = f"SYM_{len(mapping)}"
            return mapping[token]
        raise ValueError(f"Unsupported symbol normalization mode: {mode}")

    return IDENTIFIER_RE.sub(replacement, code)

def collect_rows(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    files = expand_inputs(args.inputs)
    if args.include_pattern:
        include_re = re.compile(args.include_pattern)
        files = [path for path in files if include_re.search(str(path))]
    if args.exclude_pattern:
        exclude_re = re.compile(args.exclude_pattern)
        files = [path for path in files if not exclude_re.search(str(path))]
    labels = load_label_map(Path(args.label_map).expanduser() if args.label_map else None)
    rows = []
    metadata = []

    for source_path in tqdm(files, desc="Loading pseudo JSONs"):
        with source_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        library = library_from_path(source_path)
        for address, func in data.items():
            if not isinstance(func, dict):
                continue
            name = str(func.get("name") or "")
            code = str(func.get("decompiled_code") or "").strip()
            size = int(func.get("size") or 0)
            bb_num = int(func.get("bb_num") or 0)
            if not code:
                continue
            if size < args.min_size or bb_num < args.min_bb:
                continue
            if not args.keep_runtime and is_runtime_name(name):
                continue

            idx = f"{source_path}:{address}"
            canon = canonical_id(func, source_path, str(address), labels)
            code = anonymize_identifiers(code, args.symbol_normalization)
            rows.append({"idx": idx, "code": code})
            metadata.append(
                {
                    "idx": idx,
                    "library": library,
                    "name": name,
                    "canonical_id": canon,
                    "source_json": str(source_path),
                    "address": str(address),
                    "start_effective_addr": str(func.get("start_effective_addr") or ""),
                    "size": size,
                    "bb_num": bb_num,
                    "hashopcodes": str(func.get("hashopcodes") or ""),
                }
            )

    return rows, metadata

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build function-level HF dataset for embedding inference.")
    parser.add_argument("--inputs", nargs="+", required=True, help="Pseudo JSON files or directories")
    parser.add_argument("--output", required=True, help="Dataset output directory")
    parser.add_argument("--metadata", required=True, help="JSONL metadata sidecar path")
    parser.add_argument("--tokenizer", default="./checkpoints/full_1e")
    parser.add_argument("--label_map", default=None)
    parser.add_argument("--include-pattern", default=None, help="Only include pseudo JSON paths matching this regex")
    parser.add_argument("--exclude-pattern", default=None, help="Exclude pseudo JSON paths matching this regex")
    parser.add_argument("--max_len", type=int, default=512)
    parser.add_argument("--min_size", type=int, default=20)
    parser.add_argument("--min_bb", type=int, default=2)
    parser.add_argument("--keep_runtime", action="store_true")
    parser.add_argument(
        "--symbol-normalization",
        choices=("none", "function_names", "all_symbols"),
        default="none",
        help=(
            "Mode for removing names from model input. "
            "'function_names' anonymizes called/declared function identifiers; "
            "'all_symbols' anonymizes non-generic identifiers while preserving C keywords and Ghidra temp names."
        ),
    )
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    rows, metadata = collect_rows(args)
    if not rows:
        raise SystemExit("No functions collected for inference dataset")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    codes = [row["code"] for row in rows]
    idxs = [row["idx"] for row in rows]
    input_ids = []
    attention_mask = []
    for start in tqdm(range(0, len(codes), 512), desc="Tokenizing"):
        enc = tokenizer(codes[start : start + 512], padding="max_length", truncation=True, max_length=args.max_len)
        input_ids.extend(enc["input_ids"])
        attention_mask.extend(enc["attention_mask"])

    dataset = Dataset.from_dict({"idx": idxs, "input_ids": input_ids, "attention_mask": attention_mask})
    dataset.save_to_disk(args.output)

    metadata_path = Path(args.metadata)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with metadata_path.open("w", encoding="utf-8") as f:
        for item in metadata:
            f.write(json.dumps(item) + "\n")

    print(f"Saved {len(dataset)} functions to {args.output}")
    print(f"Saved metadata to {metadata_path}")


if __name__ == "__main__":
    main()
