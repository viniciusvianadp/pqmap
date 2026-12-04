"""Build labeled function-pair datasets from one or more *_pseudo.json files. """

from __future__ import annotations

import argparse
import itertools
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from datasets import Dataset

RUNTIME_NAME_PATTERNS = (r"^_init$", r"^_fini$", r"^_start$", r"^__libc_csu_", 
                         r"^__do_global_dtors_aux$", r"^frame_dummy$", 
                         r"^register_tm_clones$", r"^deregister_tm_clones$", 
                         r"^__x86\.get_pc_thunk\.")

UNTRUSTED_NAME_PATTERNS = (r"^$", r"^FUN_[0-9a-fA-F]+$", r"^sub_[0-9a-fA-F]+$", r"^LAB_[0-9a-fA-F]+$", 
    r"^DAT_[0-9a-fA-F]+$", r"^PTR_", r"^UNK_", r"^thunk_", r"^case[A-Za-z]*_[0-9]+$", r"^j_")

COMMON_IMPORTED_NAMES = {"__assert_fail", "__cxa_finalize", "__errno_location", "__fprintf_chk", 
                         "__memcpy_chk", "__printf_chk", "__stack_chk_fail", "__strcpy_chk", "calloc", 
                         "call_gmon_start", "exit", "fclose", "fopen", "fprintf", "free", "fwrite", 
                         "malloc", "memcpy", "memmove", "memset", "printf", "putchar", "puts", 
                         "realloc", "snprintf", "sprintf", "strcmp", "strcpy", "strlen", "strncmp", 
                         "strncpy", "syscall"}

LIBRARY_PATH_MARKERS = ("output", "third_lib")

C_KEYWORDS_AND_TYPES = {"auto", "bool", "break", "case", "char", "const", "continue", "default", "do", 
                        "double", "else", "enum", "extern", "false", "float", "for", "goto", "if", "inline", 
                        "int", "long", "register", "restrict", "return", "short", "signed", "sizeof", "static", 
                        "struct", "switch", "true", "typedef", "union", "unsigned", "void", "volatile", "while", 
                        "byte", "code", "dword", "qword", "undefined", "undefined1", "undefined2", "undefined4", 
                        "undefined8", "uint", "uint1", "uint2", "uint4", "uint8", "ulong", "ushort"}

GENERIC_DECOMPILER_NAME = re.compile(
    r"^(param|local|iVar|uVar|lVar|bVar|cVar|pcVar|puVar|pbVar|piVar|plVar|auStack|"
    r"aiStack|uStack|local_res|in_|extraout_|unaff_|DAT_|FUN_|LAB_|PTR_|SUB_)",
    re.IGNORECASE,
)

IDENTIFIER_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")

def load_json(path: Path) -> dict[str, dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object keyed by function address")
    return data

def load_label_map(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("--label_map must be a JSON object")
    return {str(k): str(v) for k, v in data.items()}

def load_category_map(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("--category_map must be a JSON object")
    return {str(k): str(v) for k, v in data.items()}

def expand_input_paths(values: list[str]) -> list[Path]:
    paths: list[Path] = []
    for value in values:
        path = Path(value).expanduser()
        if path.is_dir():
            paths.extend(sorted(path.rglob("*_pseudo.json")))
        else:
            paths.append(path)
    return paths

def clean_namespace(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"_pseudo$", "", value)
    value = re.sub(r"[^a-z0-9_.+-]+", "_", value)
    return value.strip("_") or "unknown"

def library_from_path(path: str) -> str | None:
    if not path:
        return None
    parts = Path(path).parts
    for marker in LIBRARY_PATH_MARKERS:
        if marker in parts:
            idx = parts.index(marker)
            if idx + 1 < len(parts):
                return clean_namespace(parts[idx + 1])
    return None

def infer_library(func: dict[str, Any], source_path: Path) -> str:
    from_source = library_from_path(str(source_path))
    if from_source:
        return from_source

    from_project = library_from_path(str(func.get("project") or ""))
    if from_project:
        return from_project

    library = str(func.get("library") or "").strip()
    if library and library.lower() not in {"unknown", "none"}:
        return clean_namespace(library)

    return clean_namespace(source_path.parent.name or source_path.stem)

def is_trusted_symbol_name(name: str, drop_common_imports: bool) -> bool:
    if any(re.search(pattern, name) for pattern in UNTRUSTED_NAME_PATTERNS):
        return False
    if is_runtime_name(name):
        return False
    if drop_common_imports and name in COMMON_IMPORTED_NAMES:
        return False
    return True

def map_keys(func: dict[str, Any], source_path: Path, address: str) -> list[str]:
    project = str(func.get("project") or "")
    name = str(func.get("name") or "")
    start = str(func.get("start_effective_addr") or "")
    hashopcodes = str(func.get("hashopcodes") or "")
    source = str(source_path)
    source_name = source_path.name

    keys = [
        f"{source}:{address}",
        f"{source}:{start}",
        f"{source}:{name}",
        f"{source_name}:{address}",
        f"{source_name}:{start}",
        f"{source_name}:{name}",
    ]
    if project:
        keys.extend((f"{project}:{address}", f"{project}:{start}", f"{project}:{name}"))
    if hashopcodes:
        keys.append(f"hash:{hashopcodes}")
    return keys

def infer_canonical_id(
    func: dict[str, Any],
    source_path: Path,
    strategy: str,
    drop_common_imports: bool,
) -> tuple[str | None, str]:
    existing = func.get("canonical_id")
    if existing:
        return str(existing), "embedded_canonical_id"

    name = str(func.get("name") or "")
    if not name:
        return None, "missing_name"

    library = infer_library(func, source_path)

    if strategy == "none":
        return None, "no_canonical_strategy"
    if strategy == "name":
        return name, "name"
    if strategy == "library_name":
        return f"{library}:{name}", "library_name"
    if strategy == "trusted_library_name":
        if not is_trusted_symbol_name(name, drop_common_imports=drop_common_imports):
            return None, "untrusted_name"
        return f"{library}:{name}", "trusted_library_name"
    if strategy == "source_name":
        return f"{source_path.stem}:{name}", "source_name"

    raise ValueError(f"Unsupported canonical strategy: {strategy}")

def is_runtime_name(name: str) -> bool:
    return any(re.search(pattern, name) for pattern in RUNTIME_NAME_PATTERNS)

def normalize_family(name: str) -> str:
    name = re.sub(r"^_+", "", name.lower())
    name = re.sub(r"[@.].*$", "", name)
    for sep in ("_", "-"):
        if sep in name:
            return name.split(sep)[0]
    match = re.match(r"[a-z]+", name)
    return match.group(0) if match else name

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

def collect_functions(
    inputs: list[Path],
    label_map: dict[str, str],
    canonical_strategy: str,
    symbol_normalization: str,
    min_size: int,
    min_bb: int,
    max_duplicate_hash: int,
    keep_runtime: bool,
    drop_common_imports: bool,
) -> list[dict[str, Any]]:
    raw: list[dict[str, Any]] = []
    hash_counts: Counter[str] = Counter()

    for input_path in inputs:
        data = load_json(input_path)
        for address, func in data.items():
            if not isinstance(func, dict):
                continue
            item = dict(func)
            item["_address_key"] = str(address)
            item["_source_json"] = str(input_path)
            hashopcodes = str(item.get("hashopcodes") or "")
            if hashopcodes:
                hash_counts[hashopcodes] += 1
            raw.append(item)

    funcs: list[dict[str, Any]] = []
    for item in raw:
        name = str(item.get("name") or "")
        code = str(item.get("decompiled_code") or "").strip()
        size = int(item.get("size") or 0)
        bb_num = int(item.get("bb_num") or 0)
        source_path = Path(str(item["_source_json"]))
        address = str(item["_address_key"])
        hashopcodes = str(item.get("hashopcodes") or "")

        if not code:
            continue
        if size < min_size:
            continue
        if bb_num < min_bb:
            continue
        if not keep_runtime and is_runtime_name(name):
            continue
        if hashopcodes and hash_counts[hashopcodes] > max_duplicate_hash:
            continue

        canonical_id = None
        canonical_reason = "label_map"
        for key in map_keys(item, source_path, address):
            canonical_id = label_map.get(key)
            if canonical_id:
                break
        if canonical_id is None:
            canonical_id, canonical_reason = infer_canonical_id(
                item,
                source_path,
                canonical_strategy,
                drop_common_imports=drop_common_imports,
            )
        if canonical_id is None:
            continue

        item["canonical_id"] = canonical_id
        item["decompiled_code"] = anonymize_identifiers(code, symbol_normalization)
        item["_canonical_reason"] = canonical_reason
        item["_library_namespace"] = infer_library(item, source_path)
        item["_family"] = normalize_family(name)
        funcs.append(item)

    return funcs

def function_key(func: dict[str, Any]) -> tuple[str, str, str]:
    return (
        str(func.get("_source_json") or ""),
        str(func.get("start_effective_addr") or func.get("_address_key") or ""),
        str(func.get("name") or ""),
    )

def add_pair(
    pairs: list[tuple[dict[str, Any], dict[str, Any], float, str]],
    seen: set[tuple[tuple[str, str, str], tuple[str, str, str]]],
    a: dict[str, Any],
    b: dict[str, Any],
    score: float,
    reason: str,
) -> bool:
    ka, kb = function_key(a), function_key(b)
    if ka == kb:
        return False
    pair_key = (ka, kb)
    reverse_key = (kb, ka)
    if pair_key in seen or reverse_key in seen:
        return False
    seen.add(pair_key)
    pairs.append((a, b, score, reason))
    return True

def build_positives(
    by_id: dict[str, list[dict[str, Any]]],
    max_pos_per_id: int,
    rng: random.Random,
) -> list[tuple[dict[str, Any], dict[str, Any], float, str]]:
    positives: list[tuple[dict[str, Any], dict[str, Any], float, str]] = []
    seen: set[tuple[tuple[str, str, str], tuple[str, str, str]]] = set()

    for funcs in by_id.values():
        n_funcs = len(funcs)
        if n_funcs < 2:
            continue

        max_combos = n_funcs * (n_funcs - 1) // 2
        target = min(max_pos_per_id, max_combos)
        if max_combos <= max_pos_per_id:
            index_pairs = list(itertools.combinations(range(n_funcs), 2))
            rng.shuffle(index_pairs)
        else:
            index_pairs = []
            sampled = set()
            max_attempts = target * 20
            attempts = 0
            while len(index_pairs) < target and attempts < max_attempts:
                attempts += 1
                i = rng.randrange(n_funcs)
                j = rng.randrange(n_funcs - 1)
                if j >= i:
                    j += 1
                pair = (i, j) if i < j else (j, i)
                if pair in sampled:
                    continue
                sampled.add(pair)
                index_pairs.append(pair)

        for i, j in index_pairs[:target]:
            add_pair(positives, seen, funcs[i], funcs[j], 1.0, "same_canonical_id")

    return positives

def candidate_negative_pool(
    a: dict[str, Any],
    funcs: list[dict[str, Any]],
    hard: bool,
    size_window: float,
) -> list[dict[str, Any]]:
    a_id = str(a["canonical_id"])
    if not hard:
        return [b for b in funcs if str(b["canonical_id"]) != a_id]

    a_size = max(1, int(a.get("size") or 0))
    a_bb = int(a.get("bb_num") or 0)
    a_family = str(a.get("_family") or "")
    size_low = int(a_size * (1.0 - size_window))
    size_high = int(a_size * (1.0 + size_window))

    hard_pool = []
    for b in funcs:
        if str(b["canonical_id"]) == a_id:
            continue
        b_size = int(b.get("size") or 0)
        b_bb = int(b.get("bb_num") or 0)
        b_family = str(b.get("_family") or "")
        similar_size = size_low <= b_size <= size_high
        similar_bb = abs(a_bb - b_bb) <= 2
        same_family = bool(a_family and a_family == b_family)
        if similar_size or similar_bb or same_family:
            hard_pool.append(b)
    return hard_pool

def build_negatives(
    funcs: list[dict[str, Any]],
    target_count: int,
    hard_fraction: float,
    size_window: float,
    rng: random.Random,
) -> list[tuple[dict[str, Any], dict[str, Any], float, str]]:
    negatives: list[tuple[dict[str, Any], dict[str, Any], float, str]] = []
    seen: set[tuple[tuple[str, str, str], tuple[str, str, str]]] = set()
    max_attempts = max(1000, target_count * 100)
    attempts = 0

    while len(negatives) < target_count and attempts < max_attempts:
        attempts += 1
        a = rng.choice(funcs)
        hard = rng.random() < hard_fraction
        pool = candidate_negative_pool(a, funcs, hard=hard, size_window=size_window)
        if not pool and hard:
            pool = candidate_negative_pool(a, funcs, hard=False, size_window=size_window)
            hard = False
        if not pool:
            continue
        b = rng.choice(pool)
        reason = "hard_different_canonical_id" if hard else "different_canonical_id"
        add_pair(negatives, seen, a, b, 0.0, reason)

    return negatives

def split_ids(ids: list[str], eval_ratio: float, rng: random.Random) -> tuple[set[str], set[str]]:
    shuffled = list(ids)
    rng.shuffle(shuffled)
    if len(shuffled) < 2:
        eval_count = 0
    elif len(shuffled) >= 4:
        eval_count = max(2, int(len(shuffled) * eval_ratio))
        eval_count = min(eval_count, len(shuffled) - 2)
    else:
        eval_count = 1
    eval_ids = set(shuffled[:eval_count])
    train_ids = set(shuffled[eval_count:])
    return train_ids, eval_ids

def pair_to_record(
    pair: tuple[dict[str, Any], dict[str, Any], float, str],
    enc1: dict[str, list[int]],
    enc2: dict[str, list[int]],
    idx: int,
) -> dict[str, Any]:
    a, b, score, reason = pair
    return {
        "input_ids1": enc1["input_ids"],
        "attention_mask1": enc1["attention_mask"],
        "input_ids2": enc2["input_ids"],
        "attention_mask2": enc2["attention_mask"],
        "score": score,
        "label_reason": reason,
        "canonical_id1": str(a.get("canonical_id") or ""),
        "canonical_id2": str(b.get("canonical_id") or ""),
        "canonical_reason1": str(a.get("_canonical_reason") or ""),
        "canonical_reason2": str(b.get("_canonical_reason") or ""),
        "library1": str(a.get("_library_namespace") or ""),
        "library2": str(b.get("_library_namespace") or ""),
        "name1": str(a.get("name") or ""),
        "name2": str(b.get("name") or ""),
        "source_json1": str(a.get("_source_json") or ""),
        "source_json2": str(b.get("_source_json") or ""),
        "address1": str(a.get("start_effective_addr") or a.get("_address_key") or ""),
        "address2": str(b.get("start_effective_addr") or b.get("_address_key") or ""),
        "size1": int(a.get("size") or 0),
        "size2": int(b.get("size") or 0),
        "bb_num1": int(a.get("bb_num") or 0),
        "bb_num2": int(b.get("bb_num") or 0),
        "idx": idx,
    }

def encode_pairs(
    pairs: list[tuple[dict[str, Any], dict[str, Any], float, str]],
    tokenizer: Any,
    max_len: int,
    batch_size: int = 1024,
) -> Dataset:
    from datasets import Dataset

    records: list[dict[str, Any]] = []
    for start in range(0, len(pairs), batch_size):
        end = min(start + batch_size, len(pairs))
        print(f"Tokenizing pairs {start}-{end} / {len(pairs)}", flush=True)
        batch = pairs[start:end]
        codes1 = [str(pair[0].get("decompiled_code") or "") for pair in batch]
        codes2 = [str(pair[1].get("decompiled_code") or "") for pair in batch]
        enc1 = tokenizer(codes1, padding="max_length", truncation=True, max_length=max_len)
        enc2 = tokenizer(codes2, padding="max_length", truncation=True, max_length=max_len)
        records.extend(
            pair_to_record(
                pair,
                {"input_ids": enc1["input_ids"][idx], "attention_mask": enc1["attention_mask"][idx]},
                {"input_ids": enc2["input_ids"][idx], "attention_mask": enc2["attention_mask"][idx]},
                start + idx,
            )
            for idx, pair in enumerate(batch)
        )
    return Dataset.from_list(records)

def load_tokenizer(model_name: str) -> Any:
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            fix_mistral_regex=True,
        )
    except TypeError:
        return AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

def build_pairs_for_funcs(
    funcs: list[dict[str, Any]],
    neg_ratio: float,
    hard_neg_fraction: float,
    hard_size_window: float,
    max_pos_per_id: int,
    max_pairs: int | None,
    rng: random.Random,
) -> tuple[
    list[tuple[dict[str, Any], dict[str, Any], float, str]],
    list[tuple[dict[str, Any], dict[str, Any], float, str]],
]:
    by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for func in funcs:
        by_id[str(func["canonical_id"])].append(func)

    positives = build_positives(by_id, max_pos_per_id=max_pos_per_id, rng=rng)
    negatives = build_negatives(
        funcs,
        target_count=int(len(positives) * neg_ratio),
        hard_fraction=hard_neg_fraction,
        size_window=hard_size_window,
        rng=rng,
    )
    if max_pairs is not None:
        rng.shuffle(positives)
        rng.shuffle(negatives)
        max_pos = min(len(positives), max(1, int(max_pairs / (1.0 + neg_ratio))))
        max_neg = max(0, max_pairs - max_pos)
        positives = positives[:max_pos]
        negatives = negatives[:max_neg]
    return positives, negatives

def write_label_map(funcs: list[dict[str, Any]], output_path: Path) -> None:
    labels = {}
    for func in funcs:
        source_json = str(func.get("_source_json") or "")
        source_name = Path(source_json).name
        name = str(func.get("name") or "")
        address = str(func.get("start_effective_addr") or func.get("_address_key") or "")
        canonical_id = str(func.get("canonical_id") or "")
        if not source_json or not name or not canonical_id:
            continue
        labels[f"{source_json}:{name}"] = canonical_id
        labels[f"{source_name}:{name}"] = canonical_id
        if address:
            labels[f"{source_json}:{address}"] = canonical_id
            labels[f"{source_name}:{address}"] = canonical_id

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(dict(sorted(labels.items())), f, indent=2)

def apply_category_cap(
    funcs: list[dict[str, Any]],
    category_map: dict[str, str],
    max_funcs_per_category: int | None,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not category_map or max_funcs_per_category is None:
        return funcs, {}

    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for func in funcs:
        category = category_map.get(str(func.get("canonical_id") or ""), "uncategorized")
        func["_category"] = category
        by_category[category].append(func)

    selected: list[dict[str, Any]] = []
    before = {category: len(items) for category, items in sorted(by_category.items())}
    after = {}
    for category, items in sorted(by_category.items()):
        items = list(items)
        rng.shuffle(items)
        capped = items[:max_funcs_per_category]
        selected.extend(capped)
        after[category] = len(capped)

    rng.shuffle(selected)
    return selected, {
        "max_funcs_per_category": max_funcs_per_category,
        "before": before,
        "after": after,
    }

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build labeled function-pair train/eval datasets.")
    parser.add_argument("--inputs", nargs="+", required=True, help="One or more *_pseudo.json files or directories")
    parser.add_argument("--output_dir", default="datasets_new", help="Output root for saved datasets")
    parser.add_argument("--model_name", default="jinaai/jina-embeddings-v2-base-code", help="Tokenizer source")
    parser.add_argument("--label_map", default=None, help="Optional JSON map from function key to canonical_id")
    parser.add_argument("--category_map", default=None, help="Optional JSON map from canonical_id to category")
    parser.add_argument("--write_label_map", default=None, help="Write the inferred canonical labels to this JSON path")
    parser.add_argument("--label_map_only", action="store_true", help="Only write --write_label_map; do not tokenize/build pairs")
    parser.add_argument(
        "--canonical_strategy",
        choices=("none", "name", "library_name", "trusted_library_name", "source_name"),
        default="trusted_library_name",
        help="Fallback canonical_id strategy when no field/map exists.",
    )
    parser.add_argument("--max_len", type=int, default=512, help="Max sequence length")
    parser.add_argument("--neg_ratio", type=float, default=3.0, help="Negatives per positive")
    parser.add_argument("--hard_neg_fraction", type=float, default=0.5, help="Fraction of negatives sampled from similar functions")
    parser.add_argument("--hard_size_window", type=float, default=0.25, help="Relative size window for hard negatives")
    parser.add_argument("--max_pos_per_id", type=int, default=50, help="Max positive pairs per canonical_id")
    parser.add_argument("--max_train_pairs", type=int, default=None, help="Optional cap for train pairs after sampling")
    parser.add_argument("--max_eval_pairs", type=int, default=None, help="Optional cap for eval pairs after sampling")
    parser.add_argument(
        "--max_funcs_per_category",
        type=int,
        default=None,
        help=(
            "If --category_map is provided, cap function instances per category before pair sampling. "
            "Canonical IDs missing from the category map are grouped as 'uncategorized'."
        ),
    )
    parser.add_argument("--eval_ratio", type=float, default=0.2, help="Fraction of canonical IDs reserved for eval")
    parser.add_argument("--min_size", type=int, default=20, help="Drop functions smaller than this")
    parser.add_argument("--min_bb", type=int, default=2, help="Drop functions with fewer basic blocks")
    parser.add_argument(
        "--max_duplicate_hash",
        type=int,
        default=8,
        help="Drop functions whose hashopcodes bucket is larger than this",
    )
    parser.add_argument("--keep_runtime", action="store_true", help="Keep runtime/compiler scaffolding functions")
    parser.add_argument(
        "--keep_common_imports",
        action="store_true",
        help="Allow common imported libc/runtime names to become fallback canonical IDs",
    )
    parser.add_argument(
        "--symbol-normalization",
        choices=("none", "function_names", "all_symbols"),
        default="none",
        help=(
            "Ablation mode for removing names from model input. "
            "'function_names' anonymizes called/declared function identifiers; "
            "'all_symbols' anonymizes non-generic identifiers while preserving C keywords and Ghidra temp names."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    inputs = expand_input_paths(args.inputs)
    print(f"Loading {len(inputs)} pseudo JSON files", flush=True)
    label_map = load_label_map(Path(args.label_map).expanduser() if args.label_map else None)
    category_map = load_category_map(Path(args.category_map).expanduser() if args.category_map else None)

    funcs = collect_functions(
        inputs=inputs,
        label_map=label_map,
        canonical_strategy=args.canonical_strategy,
        symbol_normalization=args.symbol_normalization,
        min_size=args.min_size,
        min_bb=args.min_bb,
        max_duplicate_hash=args.max_duplicate_hash,
        keep_runtime=args.keep_runtime,
        drop_common_imports=not args.keep_common_imports,
    )
    print(f"Collected {len(funcs)} functions after filtering", flush=True)
    category_sampling_summary: dict[str, Any] = {}
    funcs, category_sampling_summary = apply_category_cap(
        funcs,
        category_map=category_map,
        max_funcs_per_category=args.max_funcs_per_category,
        rng=rng,
    )
    if category_sampling_summary:
        print(f"After category cap: {len(funcs)} functions", flush=True)
    if args.write_label_map:
        write_label_map(funcs, Path(args.write_label_map).expanduser())
        print(f"Wrote label map to {args.write_label_map} from {len(funcs)} trusted functions")
        if args.label_map_only:
            return

    ids = sorted({str(func["canonical_id"]) for func in funcs})
    if len(ids) < 2:
        raise SystemExit(
            "Need at least two canonical IDs after filtering. Provide --label_map, "
            "embed canonical_id in pseudo JSON, or use --canonical_strategy intentionally."
        )

    train_ids, eval_ids = split_ids(ids, eval_ratio=args.eval_ratio, rng=rng)
    train_funcs = [func for func in funcs if str(func["canonical_id"]) in train_ids]
    eval_funcs = [func for func in funcs if str(func["canonical_id"]) in eval_ids]

    train_pos, train_neg = build_pairs_for_funcs(
        train_funcs,
        neg_ratio=args.neg_ratio,
        hard_neg_fraction=args.hard_neg_fraction,
        hard_size_window=args.hard_size_window,
        max_pos_per_id=args.max_pos_per_id,
        max_pairs=args.max_train_pairs,
        rng=rng,
    )
    eval_pos, eval_neg = build_pairs_for_funcs(
        eval_funcs,
        neg_ratio=args.neg_ratio,
        hard_neg_fraction=args.hard_neg_fraction,
        hard_size_window=args.hard_size_window,
        max_pos_per_id=args.max_pos_per_id,
        max_pairs=args.max_eval_pairs,
        rng=rng,
    )

    train_pairs = train_pos + train_neg
    eval_pairs = eval_pos + eval_neg
    rng.shuffle(train_pairs)
    rng.shuffle(eval_pairs)
    print(
        f"Built pairs: train={len(train_pairs)} ({len(train_pos)} pos/{len(train_neg)} neg), "
        f"eval={len(eval_pairs)} ({len(eval_pos)} pos/{len(eval_neg)} neg)",
        flush=True,
    )
    if not train_pairs or not eval_pairs:
        raise SystemExit(
            "No train/eval pairs generated. You may need more builds per canonical_id, "
            "less filtering, or a different eval split."
        )

    tokenizer = load_tokenizer(args.model_name)
    train_ds = encode_pairs(train_pairs, tokenizer=tokenizer, max_len=args.max_len)
    eval_ds = encode_pairs(eval_pairs, tokenizer=tokenizer, max_len=args.max_len)

    output_dir = Path(args.output_dir)
    out_train = output_dir / "train_ds"
    out_eval = output_dir / "eval_ds"
    out_train.parent.mkdir(parents=True, exist_ok=True)
    train_ds.save_to_disk(str(out_train))
    eval_ds.save_to_disk(str(out_eval))

    summary = {
        "inputs": [str(p) for p in inputs],
        "functions_after_filtering": len(funcs),
        "canonical_ids": len(ids),
        "libraries": dict(sorted(Counter(str(func.get("_library_namespace") or "") for func in funcs).items())),
        "canonical_sources": dict(sorted(Counter(str(func.get("_canonical_reason") or "") for func in funcs).items())),
        "categories": dict(sorted(Counter(str(func.get("_category") or "uncategorized") for func in funcs).items()))
        if category_map
        else {},
        "category_sampling": category_sampling_summary,
        "train_ids": len(train_ids),
        "eval_ids": len(eval_ids),
        "train_positives": len(train_pos),
        "train_negatives": len(train_neg),
        "eval_positives": len(eval_pos),
        "eval_negatives": len(eval_neg),
        "args": vars(args),
    }
    with (output_dir / "pair_build_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        "Saved datasets\n"
        f"  train: {out_train} ({len(train_ds)} pairs: {len(train_pos)} pos, {len(train_neg)} neg)\n"
        f"  eval:  {out_eval} ({len(eval_ds)} pairs: {len(eval_pos)} pos, {len(eval_neg)} neg)\n"
        f"  summary: {output_dir / 'pair_build_summary.json'}"
    )


if __name__ == "__main__":
    main()
