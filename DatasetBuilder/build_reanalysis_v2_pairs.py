#!/usr/bin/env python3
"""Create frozen build-group assignments and identity-disjoint v2 pair splits.

The validation and blind-test builds are held-out query builds. Their designated
gallery build belongs to a training build group, but only split-assigned
canonical identities/endpoints are emitted into each split. The gallery role is
recorded explicitly because group-level binary-disjoint retrieval is not
possible with four builds and a single held-out query build per split.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from . import build_pairs as common


SPLIT_DESIGN = {
    ("openssl", "libcrypto"): {
        "train": [("debian", "bullseye"), ("debian", "bookworm")],
        "validation": [("debian", "trixie")], "blind_test": [("debian", "sid")],
        "gallery": ("debian", "bookworm"),
    },
    ("openssl", "libssl"): {
        "train": [("debian", "bullseye"), ("debian", "bookworm")],
        "validation": [("debian", "trixie")], "blind_test": [("debian", "sid")],
        "gallery": ("debian", "bookworm"),
    },
    ("mbedtls", "libmbedcrypto"): {
        "train": [("debian", "bullseye"), ("ubuntu", "22.04")],
        "validation": [("debian", "bookworm")], "blind_test": [("debian", "trixie")],
        "gallery": ("ubuntu", "22.04"),
    },
    ("nettle", "libhogweed"): {
        "train": [("debian", "bookworm"), ("ubuntu", "22.04")],
        "validation": [("debian", "trixie")], "blind_test": [("ubuntu", "24.04-updates")],
        "gallery": ("debian", "bookworm"),
    },
    ("nettle", "libnettle"): {
        "train": [("debian", "bookworm"), ("ubuntu", "22.04")],
        "validation": [("debian", "trixie")], "blind_test": [("ubuntu", "24.04-updates")],
        "gallery": ("debian", "bookworm"),
    },
}

MINIMUM_GROUPS = 4


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def seeded(seed: int, key: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("endpoints_csv", type=Path)
    parser.add_argument("analysis_manifest_csv", type=Path)
    parser.add_argument("v1_pairs_dir", type=Path, help="Historical pair set used for blind-ID exclusion")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--negative-ratio", type=int, default=1)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise SystemExit(f"Refusing to overwrite existing output: {args.output_dir}")
    if args.negative_ratio < 1:
        raise SystemExit("negative ratio must be positive")

    endpoint_rows = read_csv(args.endpoints_csv)
    analysis_rows = read_csv(args.analysis_manifest_csv)
    outputs: dict[str, str] = {}
    for row in analysis_rows:
        if row.get("status") not in {"completed", "ghidra_complete"}:
            continue
        src = row.get("source_candidate_ids", "")
        out = row.get("output_json", "")
        if src and out:
            outputs[src] = out

    # Only the historical positive identities are used to establish novelty.
    v1_ids: set[str] = set()
    for fname in ("train_pairs.jsonl", "eval_pairs.jsonl"):
        path = args.v1_pairs_dir / fname
        if not path.is_file():
            raise FileNotFoundError(path)
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            pair = json.loads(line)
            if pair.get("label") == 1 and pair.get("canonical_id"):
                v1_ids.add(pair["canonical_id"])

    # The merged manifest includes outputs from multiple Ghidra analysis batches.
    # Use the reanalysis-v2 directory as one common evaluator export root.
    exports_root = args.analysis_manifest_csv.resolve().parents[1]
    artifacts: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    endpoints: dict[str, dict[str, Any]] = {}
    by_component: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in endpoint_rows:
        key = (row["family"], row["component"], row["distribution"], row["release"])
        # Version is part of the independent package/build group.
        group_key = key + (row["package_version_release"],)
        artifact = artifacts.get(group_key)
        if artifact is None:
            candidate = row["source_candidate_ids"]
            output_json = outputs.get(candidate)
            if not output_json:
                raise ValueError(f"No completed pseudo export for {candidate}")
            output_path = Path(output_json).resolve()
            try:
                export_rel = output_path.relative_to(exports_root.resolve()).as_posix()
            except ValueError as exc:
                raise ValueError(f"Export path is outside exports root: {output_path}") from exc
            artifact = {
                "family": row["family"], "component": row["component"],
                "distribution": row["distribution"], "release": row["release"],
                "package_version_release": row["package_version_release"],
                "target_arch": row["target_arch"], "package_name": row["package_name"],
                "source_candidate_ids": candidate, "binary_sha256": row["binary_sha256"],
                "output_json": output_json, "export": export_rel, "functions": {},
            }
            artifacts[group_key] = artifact
            by_component[(row["family"], row["component"])].append(artifact)
        elif artifact["binary_sha256"] != row["binary_sha256"]:
            raise ValueError(f"Mixed binaries inside package group {group_key}")

        name = row["symbol_name"]
        canonical_id = row["canonical_id"]
        # Stable IDs include binary and address; different versions get distinct endpoint IDs.
        endpoint_id = hashlib.sha256(
            f"{row['binary_sha256']}:{row['ghidra_address']}:{canonical_id}".encode()
        ).hexdigest()[:24]
        code = common.anonymize_identifiers(row["decompiled_code"], "function_names")
        endpoint = {
            "endpoint_id": endpoint_id, "canonical_id": canonical_id, "name": name,
            "family": row["family"], "component": row["component"],
            "distribution": row["distribution"], "release": row["release"],
            "package_version_release": row["package_version_release"],
            "target_arch": row["target_arch"], "package_name": row["package_name"],
            "source_candidate_ids": row["source_candidate_ids"],
            "binary_sha256": row["binary_sha256"], "input_build_id": row["input_build_id"],
            "address": row["ghidra_address"], "size": int(row["size"]),
            "bb_num": int(row["bb_num"]), "hashopcodes": row["hashopcodes"],
            "decompiled_code": code, "export": artifact["export"],
            "identity_source": "exact_unique_elf_dynamic_function_symbol_address_resolved",
        }
        if name in artifact["functions"]:
            raise ValueError(f"Duplicate symbol endpoint in one build: {group_key} {name}")
        artifact["functions"][name] = endpoint
        if endpoint_id in endpoints and endpoints[endpoint_id] != endpoint:
            raise ValueError(f"Endpoint ID collision: {endpoint_id}")
        endpoints[endpoint_id] = endpoint

    # Exclude exact duplicate binaries within a component from eligible group counts.
    component_plans: dict[tuple[str, str], dict[str, Any]] = {}
    group_rows: list[dict[str, Any]] = []
    exploratory: list[dict[str, Any]] = []
    for comp, group_list in sorted(by_component.items()):
        unique: list[dict[str, Any]] = []
        hashes: set[str] = set()
        for art in sorted(group_list, key=lambda a: (a["distribution"], a["release"], a["package_version_release"])):
            duplicate = art["binary_sha256"] in hashes
            hashes.add(art["binary_sha256"])
            art["duplicate_binary"] = duplicate
            if not duplicate:
                unique.append(art)
        plan = SPLIT_DESIGN.get(comp)
        for art in group_list:
            role = "exploratory_only"
            if plan:
                distrel = (art["distribution"], art["release"])
                if distrel == plan["gallery"]: role = "train_and_gallery"
                elif distrel in plan["train"]: role = "train"
                elif distrel in plan["validation"]: role = "validation_query"
                elif distrel in plan["blind_test"]: role = "blind_test_query"
                elif distrel == plan["gallery"]: role = "training_gallery"
            group_rows.append({
                "family": comp[0], "component": comp[1], "distribution": art["distribution"],
                "release": art["release"], "package_version_release": art["package_version_release"],
                "source_candidate_ids": art["source_candidate_ids"], "package_name": art["package_name"],
                "binary_sha256": art["binary_sha256"], "target_arch": art["target_arch"],
                "eligible_endpoints": len(art["functions"]), "duplicate_binary": str(art["duplicate_binary"]).lower(),
                "role": role,
            })
        if len(unique) < MINIMUM_GROUPS or not plan:
            exploratory.append({"family": comp[0], "component": comp[1],
                "usable_unique_build_groups": len(unique),
                "reason": "fewer than four unique build groups" if len(unique) < MINIMUM_GROUPS else "no split design"})
            continue
        lookup = {(a["distribution"], a["release"]): a for a in unique}
        required = [*plan["train"], *plan["validation"], *plan["blind_test"], plan["gallery"]]
        absent = [g for g in required if g not in lookup]
        if absent:
            raise ValueError(f"Missing assigned build group for {comp}: {absent}")
        component_plans[comp] = {"plan": plan, "lookup": lookup}

    if not component_plans:
        raise SystemExit("No components meet the four-group split requirement")

    # Candidate identity sets for each role. Hold blind-test identities out of
    # the historical v1 benchmark and keep all three canonical-ID sets disjoint.
    ids_by_role: dict[tuple[str, str], dict[str, set[str]]] = {}
    for comp, item in component_plans.items():
        plan, lookup = item["plan"], item["lookup"]
        train_a, train_b = [lookup[k] for k in plan["train"]]
        gallery = lookup[plan["gallery"]]
        val_query = lookup[plan["validation"][0]]
        test_query = lookup[plan["blind_test"][0]]
        train_ids = set(train_a["functions"]) & set(train_b["functions"])
        val_ids = set(val_query["functions"]) & set(gallery["functions"])
        test_ids = set(test_query["functions"]) & set(gallery["functions"])
        test_ids = {n for n in test_ids if f"{comp[1]}:{n}" not in v1_ids}
        candidates = {"train": train_ids, "validation": val_ids, "blind_test": test_ids}
        # The same API symbols often occur in every build, so reserving every
        # validation/test candidate would starve training. Partition eligible
        # identities among roles before pair creation. Each assigned identity
        # remains present in that role's required build pair.
        assigned = {role: set() for role in candidates}
        names = sorted(set.union(*candidates.values()))
        seeded(args.seed, f"identity-partition:{comp}").shuffle(names)
        for name in names:
            eligible = [role for role in candidates if name in candidates[role]]
            if not eligible:
                continue
            min_count = min(len(assigned[role]) for role in eligible)
            tied = [role for role in eligible if len(assigned[role]) == min_count]
            chosen = seeded(args.seed, f"role:{comp}:{name}").choice(tied)
            assigned[chosen].add(name)
        ids_by_role[comp] = assigned

    # Equal positive counts per component, separately for each split.
    caps = {role: min(len(ids[role]) for ids in ids_by_role.values())
            for role in ("train", "validation", "blind_test")}
    if min(caps.values()) < 1:
        raise SystemExit(f"Insufficient common identity coverage after disjointness/exclusions: {caps}")

    pair_lists: dict[str, list[dict[str, Any]]] = {k: [] for k in caps}
    selected: dict[tuple[str, str], set[str]] = {}
    for comp, item in sorted(component_plans.items()):
        plan, lookup = item["plan"], item["lookup"]
        train_a, train_b = [lookup[k] for k in plan["train"]]
        gallery = lookup[plan["gallery"]]
        val_query = lookup[plan["validation"][0]]
        test_query = lookup[plan["blind_test"][0]]
        for role in ("train", "validation", "blind_test"):
            ids = sorted(ids_by_role[comp][role])
            rng = seeded(args.seed, f"select:{comp[0]}:{comp[1]}:{role}")
            rng.shuffle(ids)
            ids = ids[:caps[role]]
            selected[("/".join(comp), role)] = set(ids)
            for name in ids:
                if role == "train":
                    # Exactly two training groups are assigned per component.
                    left_art, right_art = train_a, train_b
                    reason = "same_exact_unique_exported_symbol_across_training_builds"
                elif role == "validation":
                    left_art, right_art = val_query, gallery
                    reason = "heldout_validation_query_matches_training_gallery"
                else:
                    left_art, right_art = test_query, gallery
                    reason = "blind_test_query_matches_training_gallery"
                left_ep = left_art["functions"][name]
                right_ep = right_art["functions"][name]
                positive = {
                    "left_endpoint_id": left_ep["endpoint_id"], "right_endpoint_id": right_ep["endpoint_id"],
                    "label": 1, "canonical_id": f"{comp[1]}:{name}", "family": comp[0],
                    "component": comp[1], "reason": reason,
                }
                pair_lists[role].append(positive)
                # Negatives drawn only from canonical IDs assigned to this split.
                ref_names = ids_by_role[comp][role]
                pool = [ep for nm, ep in right_art["functions"].items()
                        if nm in ref_names and nm != name and ep["hashopcodes"] != left_ep["hashopcodes"]]
                if not pool:
                    raise ValueError(f"No identity-disjoint negative candidates for {comp}/{role}/{name}")
                hard = [ep for ep in pool if abs(ep["size"] - left_ep["size"]) / max(left_ep["size"], 1) <= .25]
                candidates = hard or pool
                for n in range(args.negative_ratio):
                    neg = seeded(args.seed, f"negative:{comp}:{role}:{name}:{n}").choice(candidates)
                    pair_lists[role].append({
                        "left_endpoint_id": left_ep["endpoint_id"], "right_endpoint_id": neg["endpoint_id"],
                        "label": 0, "canonical_id": "", "family": comp[0], "component": comp[1],
                        "reason": "different_unique_exported_symbol_same_component_and_split",
                    })

    # Validate split identity and exact endpoint disjointness, including negatives.
    endpoint_sets: dict[str, set[str]] = {}
    identity_sets: dict[str, set[str]] = {}
    for role, pairs in pair_lists.items():
        rng = seeded(args.seed, f"shuffle:{role}")
        rng.shuffle(pairs)
        endpoint_sets[role] = {pair[s] for pair in pairs for s in ("left_endpoint_id", "right_endpoint_id")}
        identity_sets[role] = {endpoints[e]["canonical_id"] for e in endpoint_sets[role]}
    for a, b in (("train", "validation"), ("train", "blind_test"), ("validation", "blind_test")):
        overlap_ids = identity_sets[a] & identity_sets[b]
        overlap_ep = endpoint_sets[a] & endpoint_sets[b]
        if overlap_ids or overlap_ep:
            raise AssertionError(f"{a}/{b} leakage: canonical={len(overlap_ids)}, endpoints={len(overlap_ep)}")
    blind_positive_ids = {p["canonical_id"] for p in pair_lists["blind_test"] if p["label"]}
    if blind_positive_ids & v1_ids:
        raise AssertionError("Historical v1 identity leaked into blind test")

    args.output_dir.mkdir(parents=True)
    endpoint_path = args.output_dir / "endpoints.jsonl"
    write_jsonl(endpoint_path, sorted(endpoints.values(), key=lambda e: e["endpoint_id"]))
    for role, pairs in pair_lists.items():
        write_jsonl(args.output_dir / f"{role}_pairs.jsonl", pairs)
        eval_rows = []
        for p in pairs:
            left, right = endpoints[p["left_endpoint_id"]], endpoints[p["right_endpoint_id"]]
            eval_rows.append({"label": p["label"],
                "left": {"id": left["canonical_id"], "export": left["export"], "address": left["address"]},
                "right": {"id": right["canonical_id"], "export": right["export"], "address": right["address"]},
                "reason": p["reason"]})
        (args.output_dir / f"{role}.json").write_text(json.dumps(eval_rows, indent=2) + "\n", encoding="utf-8")

    # Existing pair evaluator defaults to eval.json; keep this as a copy of
    # validation only. The blind test remains separate.
    (args.output_dir / "eval.json").write_bytes((args.output_dir / "validation.json").read_bytes())
    (args.output_dir / "eval_pairs.jsonl").write_bytes(
        (args.output_dir / "validation_pairs.jsonl").read_bytes())

    group_path = args.output_dir / "build-group-split-manifest.csv"
    with group_path.open("w", newline="", encoding="utf-8") as stream:
        fields = list(group_rows[0])
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader(); writer.writerows(group_rows)

    summary = {
        "dataset": "reanalysis-v2-priority-three-way",
        "seed": args.seed, "negative_ratio": args.negative_ratio,
        "positive_sampling": "one pair per selected canonical identity per component and split",
        "builder": "pqmap.DatasetBuilder.build_reanalysis_v2_pairs",
        "builder_sha256": sha256(Path(__file__).resolve()),
        "identity_policy": "exact address-resolved unique dynamic ELF FUNC/IFUNC symbol; input endpoint inventory already applies quality/trusted-symbol filters",
        "split_protocol": "two training build groups; one held-out validation query build; one held-out blind-test query build; query positives rank/match against designated training gallery",
        "gallery_reuse_note": "The gallery binary is assigned to training and reused as a candidate/reference source for validation and blind-test queries. Only canonical identities assigned to each split are emitted; exact endpoint and canonical-identity sets are disjoint. This is a version-held-out query protocol, not binary-disjoint retrieval.",
        "blind_test_historical_v1_positive_identity_exclusion": True,
        "v1_positive_identity_count": len(v1_ids),
        "components": {},
        "exploratory_only_components": exploratory,
        "splits": {},
        "input_sha256": {str(args.endpoints_csv): sha256(args.endpoints_csv),
                         str(args.analysis_manifest_csv): sha256(args.analysis_manifest_csv),
                         "v1_train_pairs": sha256(args.v1_pairs_dir / "train_pairs.jsonl"),
                         "v1_eval_pairs": sha256(args.v1_pairs_dir / "eval_pairs.jsonl")},
    }
    for comp, item in sorted(component_plans.items()):
        plan, lookup = item["plan"], item["lookup"]
        summary["components"]["/".join(comp)] = {
            "training_groups": [f"{d}/{r}" for d, r in plan["train"]],
            "validation_query_group": [f"{d}/{r}" for d, r in plan["validation"]][0],
            "blind_test_query_group": [f"{d}/{r}" for d, r in plan["blind_test"]][0],
            "training_gallery_group": f"{plan['gallery'][0]}/{plan['gallery'][1]}",
            "identities_before_balancing": {r: len(ids_by_role[comp][r]) for r in caps},
            "identities_selected": {r: len(selected[("/".join(comp), r)]) for r in caps},
            "historical_v1_ids_removed_from_test": len(set(f"{comp[1]}:{n}" for n in
                (set(lookup[plan['blind_test'][0]]["functions"]) & set(lookup[plan['gallery']]['functions']))) & v1_ids),
        }
    for role, pairs in pair_lists.items():
        pos = [p for p in pairs if p["label"] == 1]
        neg = [p for p in pairs if p["label"] == 0]
        pth = args.output_dir / f"{role}_pairs.jsonl"
        jpth = args.output_dir / f"{role}.json"
        summary["splits"][role] = {
            "pairs": len(pairs), "positive": len(pos), "negative": len(neg),
            "positives_by_component": dict(Counter(p["component"] for p in pos)),
            "pairs_by_family": dict(Counter(p["family"] for p in pairs)),
            "canonical_id_count": len(identity_sets[role]), "endpoint_count": len(endpoint_sets[role]),
            "pair_jsonl_sha256": sha256(pth), "evaluator_json_sha256": sha256(jpth),
        }
    summary["group_manifest_sha256"] = sha256(group_path)
    summary["endpoint_catalog_sha256"] = sha256(endpoint_path)
    summary["identity_intersections"] = {"train_validation": 0, "train_blind_test": 0, "validation_blind_test": 0}
    summary["endpoint_intersections"] = {"train_validation": 0, "train_blind_test": 0, "validation_blind_test": 0}
    (args.output_dir / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    report = ["# Reanalysis v2 priority pair set", "",
        "Generated by `pqmap.DatasetBuilder.build_reanalysis_v2_pairs`.", "",
        "## Split sizes", "",
        "| Split | Pairs | Positive | Negative | Positive identities/component |", "|---|---:|---:|---:|---|"]
    for role, stats in summary["splits"].items():
        report.append(f"| {role} | {stats['pairs']} | {stats['positive']} | {stats['negative']} | " +
                      ", ".join(f"{k}: {v}" for k, v in stats["positives_by_component"].items()) + " |")
    report += ["", "## Protocol and leakage checks", "",
        "Validation and blind-test binaries are held-out query builds. The designated gallery build is also one of the training build groups, as recorded in the group manifest. Query and gallery function identities are partitioned before sampling; exact endpoint IDs and canonical IDs are disjoint across all three pair splits. This supports version-held-out query evaluation, not a binary-disjoint test.",
        "", f"Blind-test positive identities overlapping historical v1 train/eval positives: **{len(blind_positive_ids & v1_ids)}**.",
        "", "The builder excludes exact opcode-hash matches for sampled negatives and prefers candidates within 25% of the query function size when available. Pair labels are symbol-derived identity labels, not source-level semantic equivalence.",
        "", "## Components with insufficient build coverage", ""]
    if exploratory:
        report += ["| Family | Component | Unique build groups | Status |", "|---|---|---:|---|"]
        for row in exploratory:
            report.append(f"| {row['family']} | {row['component']} | {row['usable_unique_build_groups']} | exploratory only: {row['reason']} |")
    else:
        report.append("None.")
    report += ["", "## Files", "", "- `build-group-split-manifest.csv`: package/build role assignments.",
        "- `endpoints.jsonl`: address-resolved function catalog with code and provenance.",
        "- `train_pairs.jsonl`, `validation_pairs.jsonl`, `blind_test_pairs.jsonl`: sampled pair records.",
        "- `eval_pairs.jsonl`: compatibility copy of validation pairs; pass `--pairs-file blind_test_pairs.jsonl` for blind retrieval.",
        "- `train.json`, `validation.json`, `blind_test.json`: evaluator-compatible pairs.",
        "- `eval.json`: compatibility copy of `validation.json` for existing evaluator defaults.",
        "- `manifest.json`: seed, input hashes, pair counts, leakage checks, and protocol caveat.", ""]
    (args.output_dir / "README.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps(summary["splits"], indent=2))
    print(f"Wrote {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
