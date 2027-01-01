# Reproducing the supplementary results

Run the three Python blocks from `corpus/reanalysis-v2/` with Python 3.11 or later.
Each uses only the standard library and files in this checkout. Use a checkout
that preserves original file bytes for hash comparisons. These checks recompute
aggregates from recorded measurements. The reconstruction notes describe how
the inputs were prepared and identify what would be needed for a fresh run.

For model files, see the [thesis release](https://github.com/viniciusvianadp/pqmap/releases/tag/thesis-v1)
and [checkpoint and tokenizer verification](../README.md). The original model
(`pq_v5_noname_balanced`) and the later cross-architecture v5 checkpoint are
different models despite the original directory name.

## Supplementary archives

The three Python blocks run without the archives. For the detailed checks,
use the corresponding files from [PQMap releases](https://github.com/viniciusvianadp/pqmap/releases).
Place the selected archives in this directory and verify them with
`sha256sum --ignore-missing -c SUPPLEMENTARY-SHA256SUMS`. Check that each
selected file reports `OK`.

| Experiment | Original evidence | Replay |
| --- | --- | --- |
| Compiler optimization | `pqmap-compiler-evidence-v1.tar.gz` | `pqmap-b-compiler-01.zip` |
| Whole-binary screening | `pqmap-screening-evidence-v1.tar.gz` | `pqmap-replay-01-full-controls.zip` |
| HNSW search | `pqmap-hnsw-evidence-v1.tar.gz` | `pqmap-hnsw-replay-v1.tar.gz` |
| Cross-architecture v5 training | [Training record](reproduction-record/cross-arch-v5/) | `pqmap-v5-training-replay-v1.zip` |
| Exact-function retrieval | [Matched benchmark](cross-arch-v5-test-candidates/) | `pqmap-v5-retrieval-replay-v1.zip` |

## Compiler optimization

The [directional results](compiler-study/common-mrr.csv) cover six builds of
Mbed TLS 3.6.6. Each row compares one query build against another gallery
build. Each direction has equal weight.
Each query targets the same function name in a different build. The original
checkpoint gave
0.7960 mean reciprocal rank (MRR) overall, 0.9663 for O2 versus O3 within
a compiler, and 0.7403 for O0 versus an optimized build within a compiler.

```python
import csv, itertools, json, statistics
from pathlib import Path

root = Path("compiler-study")
builds = json.loads((root / "builds.json").read_text())
with (root / "common-mrr.csv").open(newline="") as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 30
assert {(r["query"], r["gallery"]) for r in rows} == set(itertools.permutations(builds, 2))
groups = {"all": rows, "O2 vs O3": [], "O0 vs optimized": []}
for row in rows:
    (a, x), (b, y) = (row[k].split("-") for k in ("query", "gallery"))
    if a == b:
        groups["O0 vs optimized" if "O0" in (x, y) else "O2 vs O3"].append(row)
for name, group in groups.items():
    print(name, len(group), format(statistics.mean(float(r["original"]) for r in group), ".4f"))
```

### Rebuild the six libraries

Use an empty working directory on x86-64 Linux with the [recorded toolchain](compiler-study/environment.txt).
The archive hash comes from Debian's 3.6.6-0.1~deb13u1 source manifest.
Use a custom CMake configuration because Release defaults can override the
requested optimization level. The following Bash commands build only the
shared crypto library. The O0 binaries embed source paths through C macros.
The prefix map below reproduces those strings from any working directory
without writing to the historical path. Use a directory without spaces.

```bash
set -euo pipefail
curl -fSLO https://deb.debian.org/debian/pool/main/m/mbedtls/mbedtls_3.6.6.orig.tar.bz2
echo '8fb65fae8dcae5840f793c0a334860a411f884cc537ea290ce1c52bb64ca007a  mbedtls_3.6.6.orig.tar.bz2' | sha256sum -c -
tar xf mbedtls_3.6.6.orig.tar.bz2
historical=/home/vinicius/Documents/poli/tcc/corpus/mbedtls-controlled-v2
for cc in gcc clang; do
  for opt in 0 2 3; do
    d="$cc-O$opt"
    cmake -S mbedtls-3.6.6 -B "$d" -G Ninja -DCMAKE_C_COMPILER="$cc" \
      -DCMAKE_BUILD_TYPE=Controlled -DCMAKE_C_FLAGS_CONTROLLED="-O$opt -DNDEBUG -fmacro-prefix-map=$PWD=$historical" \
      -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DENABLE_TESTING=OFF -DENABLE_PROGRAMS=OFF \
      -DUSE_SHARED_MBEDTLS_LIBRARY=ON -DUSE_STATIC_MBEDTLS_LIBRARY=OFF -DMBEDTLS_FATAL_WARNINGS=OFF
    cmake --build "$d" --target mbedcrypto -j 8 --verbose >"$d.log" 2>&1
    strip --strip-unneeded -o "$d.so" "$d/library/libmbedcrypto.so"
    sha256sum "$d.so"
  done
done
```

1. Check the 87 commands that compile C files in each verbose build log
   for one optimization flag and `-DNDEBUG`. The CMake compilation database
   also lists targets outside the build. Compare the stripped files with
   [builds.json](compiler-study/builds.json).
   Record any changed hashes as new builds.
2. Use Ghidra 12.2 headless with the exporter identified in the environment
   record (available at Git revision `2c356ca`). Import each library separately,
   run `-postScript ExportPseudo.java OUTPUT.json mbedtls` and save the Ghidra log.
   Match defined GLOBAL or WEAK dynamic FUNC symbols from
   `readelf --dyn-syms --wide` by name and address after adding `0x100000`.
3. Require a unique name and address, nonempty pseudocode, at least 20 bytes
   and two basic blocks. Exclude decompilation warnings, runtime names and common
   imports using [build_pairs.py](../../DatasetBuilder/build_pairs.py). Apply
   `anonymize_identifiers(code, "function_names")`. Eligible counts in O0, O2,
   O3 order were 686, 672, 687 for GCC and 686, 669, 671 for Clang.
4. Intersect symbol names across all builds. Use the same 642 names as queries
   and candidates. Encode with the original model, full_1e tokenizer, 512 tokens
   and batches of four using [embed_codes](../../Evaluation/evaluate_version_retrieval.py).
   Rank normalized vectors by dot product. For a target with b strictly higher
   scores and t equal scores including itself, average 1/r over ranks b+1 to b+t.
   Average over queries, then directions. The three seed columns record separate
   fine-tunes. The replay ZIP contains per-query ranks and tie counts for
   all four checkpoints. The three fine-tuned weights are outside the archive.

For each model, filter `compiler/<model>/directions.csv` in the replay ZIP
to `pool == common`. Join on `query` and `gallery` and round each MRR to
five decimal places before comparing it with the corresponding column in
`common-mrr.csv`. The `full` rows use all eligible gallery functions and
answer a different question.

## CPU and L4 screening

This test uses a fixed gallery of **16 references**. It measures the complete
screening process. The 100,000-entry search experiment below uses a different
workload. The two speedups cannot be multiplied.

```python
import csv, json, math, statistics
from pathlib import Path

cpu, gpu = map(Path, ["screening-timing-v4", "screening-timing-l4-v1"])
def read(folder):
    config = json.loads((folder / "configuration.json").read_text())
    with (folder / "runs.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    times = {}
    for r in rows:
        key = r["binary"], int(r["repetition"])
        assert r["phase"] == "measured" and key not in times
        assert r["binary_sha256"] == config["binaries"][key[0]]["sha256"]
        times[key] = float(r["end_to_end"])
    assert len(config["binaries"]) == 12
    assert set(times) == {(b, i) for b in config["binaries"] for i in range(1, 6)}
    return {b: (v["sha256"], statistics.median(times[b, i] for i in range(1, 6)))
            for b, v in config["binaries"].items()}

a, b = read(cpu), read(gpu)
assert a.keys() == b.keys() and all(a[k][0] == b[k][0] for k in a)
seconds = [sum(v for _, v in data.values()) for data in (a, b)]
saved = json.loads((gpu / "agreement.json").read_text())
for value, key in zip(seconds, ("cpu_seconds", "l4_seconds")):
    assert math.isclose(value, saved[key])
ratio = seconds[0] / seconds[1]
assert math.isclose(ratio, saved["speedup"])
print(*seconds, f"{ratio:.2f}x")
with open("screening-fp32-control-v1/fp32-comparison.csv", newline="") as f:
    controls = list(csv.DictReader(f))
assert sorted(r["binary"] for r in controls) == sorted(saved["controls"])
assert all(r["matches_cpu"] == "True" and r["matches_mixed"] == "False" for r in controls)
```

Recalculating the aggregates from the recorded trials yields 45,815.15 s
for the CPU and 1,079.55 s for the NVIDIA L4, corresponding to a 42.44×
speedup. Independent benchmark runs may yield different absolute timings
and speedup ratios.

The [L4 records](screening-timing-l4-v1/runs.csv) and
[CPU records](screening-timing-v4/runs.csv) report individual measured trials.
The [agreement summary](screening-timing-l4-v1/agreement.json) counts 500
shared embedding results including repeats, with 500 identical first choices,
495 identical candidate sets and 490 identical orderings. Imported symbols
were excluded from that comparison. These counts describe consistency.
The separate evidence archive supplies the ranked lists. The
[FP32 control](screening-fp32-control-v1/fp32-comparison.csv) records one
additional run for each affected binary. Those runs did not enter the timings.

### Inputs and measurement protocol

Use the binary SHA-256 values in the [L4 configuration](screening-timing-l4-v1/configuration.json)
to match the [CPU configuration](screening-timing-v4/configuration.json).
Absolute paths and run directories are historical identifiers. Remap them
to your workspace. The [Bookworm audit](package-binary-audit-bookworm-v2.csv)
maps seven library hashes to packages and resolved payload paths. Retrieve the
matching Debian amd64 package versions from a Debian archive, check the package
hash, extract with `dpkg-deb -x` and verify the payload hash before analysis.
Two additional Bookworm packages came from the earlier distribution manifest.

| Package | Version | Package SHA-256 |
| --- | --- | --- |
| libgcrypt20 | 1.10.1-3+deb12u1 | `e7a56552139c693904a6f9712234c05fe918353273a7cbdb5e62f423ad71bb97` |
| libsodium23 | 1.0.18-1+deb12u1 | `bceae6943d6e11fb53ec3f81d9630ec9ed03e51f89364902b05ebe402ae946ec` |

The remaining inputs are custom fixtures. The [CLI demo instructions](../README.md#run-the-terminal-screening-demo)
cover `dh_exchange.c`. Check the resulting executable against the recorded digest.
The source hashes below identify the original files. Build the two [additional fixtures](demo-fixtures/) on x86-64 Arch Linux.
Verified with gcc 16.2.1+r23+gd564253eb6c8-1, binutils 2.47-4, openssl
4.1.1-1 and mbedtls3 3.6.8-1. Both outputs matched the configuration.

```bash
set -eu
work=$(mktemp -d)
cc -O0 demo-fixtures/rsa_verify.c -lcrypto -o "$work/rsa_verify"
ar p /usr/lib/mbedtls3/libmbedcrypto.a dhm.c.o > "$work/dhm.c.o"
cc -shared -fPIC -O0 -I/usr/include/mbedtls3 -Wl,-Bsymbolic-functions -Wl,-z,defs \
  -o "$work/dh_embedded.so" demo-fixtures/dh_embedded.c "$work/dhm.c.o" \
  -L/usr/lib/mbedtls3 -lmbedcrypto
sha256sum "$work/rsa_verify" "$work/dh_embedded.so"
```

| Fixture | Source SHA-256 |
| --- | --- |
| dh_exchange.c | `35a75984d861f2dd520ff73362c90c41a17f4423c2015b43e2de2dc29c29e7ef` |
| dh_embedded.c | `d05f69aa305bd7a5b0ba322b7eb549289d36761a7e7fbca72c527446952119c9` |
| rsa_verify.c | `23c69bc40dd88e339e12b50bfd9d3558753e0820a1a1646df31453b3fe066cc2` |

Use the [screening gallery release](https://github.com/viniciusvianadp/pqmap/releases/tag/thesis-screening-v4),
verify its manifest against the configuration and use the v5 cross-architecture
checkpoint and full_1e tokenizer. Follow the [CPU protocol](../../SCREENING-TIMING.md).
For the L4 comparison, run one pilot and five measured trials per binary in
fresh processes and Ghidra workspaces. Use four CPU threads, batches of four,
512 tokens and FP16 autocast for embedding. Keep Ghidra and retrieval on the
host. Measure from subprocess launch through exit including result writes.
Keep normal OS caching. Repeat affected cases in FP32 with autocast and TF32 disabled.
Hardware and precision both changed between environments.

### Verify individual rankings

Place the separate supplement in a clean checkout under `corpus/reanalysis-v2/`.
From that directory run the [audit](audit_screening.py) with Python 3.11 or later.

```bash
set -euo pipefail
echo 'a419ccc4834fc8c7e5cf7399fb1ec08972f79efdc55a58bd805bb9e0eb83f718  pqmap-screening-evidence-v1.tar.gz' | sha256sum -c -
tar -xzf pqmap-screening-evidence-v1.tar.gz
python3 audit_screening.py | diff -u screening-timing-l4-v1/agreement.json -
```

An empty diff confirms the recorded comparison. Each of `cpu-scores.json`
and `gpu-scores.json` maps the 60 measured run directories in its respective
CSV to binary and gallery hashes and ordered results. Each result retains
the address, evidence type and ordered endpoint IDs with cosine scores.
The audit checks the ten recorded runner source hashes and recomputes
timings and ranking agreement. The archive includes the FP32 configuration and all three original
result objects keyed by binary in `screening-fp32-control-v1/fp32-results.json`.
The audit recomputes every comparison CSV field against the first measured
CPU and mixed-precision trials. All three FP32 controls reproduced the CPU
shortlists and ordered endpoint IDs. Agreement does not imply identical scores.

For a fresh Colab run use the supplied `screening-timing-l4-v1/runner/`
as `pqmap/` inside the input bundle. Its local changes are essential.
Add Ghidra 12.2 under `ghidra/`, Temurin JDK 25 under `java/` and the model,
tokenizer, gallery and inputs at the paths used by `PQMap-L4.ipynb` and the
configuration, relative to `/content/pqmap-l4/`. From the staging root run
`tar -cf ../pqmap-l4.tar pqmap ghidra java corpus`. Verify the inputs before
updating the archive digest in working copies of both notebooks. Use a
fresh Drive workspace. Run `PQMap-L4.ipynb` with RUN_FULL enabled and keep
the mixed-precision results for `screening-fp32-control-v1/PQMap-L4-FP32.ipynb`.
Preserve the FP32 folder including each pilot's `screen/results.json`.
The compact rankings alone cannot resume a Colab run.

## HNSW insertion order and search depth

This Appendix E.2 check measures how closely approximate nearest neighbors
follow exhaustive search **before reranking**. The 448 queries differ from
the 2,078-query call-graph experiment. These timings exclude binary analysis,
embedding, index construction and ID remapping. They cannot establish the
end-to-end speedup for the 100,000-entry screening workload.

```python
import csv, hashlib, json
from pathlib import Path

plan_file = Path("vector-index-v2/plan.json")
root = Path("vector-index-hnsw-v1")
plan = json.loads(plan_file.read_text())
manifest = json.loads((root / "manifest.json").read_text())
assert hashlib.sha256(plan_file.read_bytes()).hexdigest() == manifest["plan"]
assert plan["texts_sha256"] == manifest["run"]["texts_sha256"]
replay = json.loads((root / "embedding-replay.json").read_text())
assert replay["session"]["state"] == "complete"
assert len(replay["shards"]) == 38 and replay["shards"] == manifest["shards"]
assert all(replay["run"][k] == v for k, v in manifest["run"].items())
assert plan["seed"] == manifest["seed"] == 46083035
assert plan["query_count"] == 448 and plan["total"] == 100000
with (root / "summary.csv").open(newline="") as f:
    rows = list(csv.DictReader(f))
for ef in ("128", "256"):
    group = [r for r in rows if r["n"] == "100000" and r["method"] == ef]
    assert sorted(int(r["build"]) for r in group) == list(range(5))
    overlap = [float(r["overlap5"]) for r in group]
    first = [int(r["top1_same"]) for r in group]
    misses = [int(r["misses"]) for r in group]
    print(ef, "top-five overlap", f"{min(overlap):.2%} to {max(overlap):.2%}",
          "first ID matches", min(first), max(first),
          "total score misses", sum(misses), "worst build", max(misses))
```

At efSearch 256 the [summary](vector-index-hnsw-v1/summary.csv) gives
95.22% to 95.94% mean top-five overlap and 306 to 356 identical first row
IDs out of 448 per build. The best score was missed at most once per build.
Total score misses fell from seven at 128 to two at 256 across five builds.
These are repeated measurements on the same queries. The second depth was
chosen after observing misses in the first experiment.

### Reconstruct the workload

1. The [pool plan](vector-index-v2/plan.json) records source hashes, held-out
   binaries and the seed. The record and text hashes cover the decompressed
   JSON bytes. Merge endpoints in order from cross-architecture v5,
   distribution v1, multi-build v4, expanded v3 and priority v2. Keep the first
   record for each binary SHA-256 and address. Block both endpoints of the v5
   training and validation pairs by canonical identity for query selection.
2. In sorted family order, select one query binary per family. Maximize eligible
   distinct identities up to 64, preferring smaller builds then lower binary
   hashes. Require another binary with the same identity. Remove all seven query
   binaries from the gallery. Shuffle eligible queries using one Python
   `random.Random(46083035)` stream and stably prefer text absent from the
   gallery. Take 64 each from libgcrypt, liboqs, libsodium, Mbed TLS, Nettle,
   OpenSSL and wolfSSL.
3. Continue that stream to shuffle labeled references. Move the last reference
   for each query identity to the front in query order. This ensures a counterpart
   in every pool. Beyond the 29,023 labeled references, add shuffled Ghidra
   records from other eligible binaries, excluding catalog duplicates and
   requiring nonempty pseudocode with both braces. Apply function-name
   normalization. Stop at 100,000 rows. The larger pools include unlabeled
   records, so row agreement measures search fidelity rather than identity.
4. Encode the 76,476 unique texts once, retaining distinct row IDs. Use the
   [manifest](vector-index-hnsw-v1/manifest.json) for checkpoint, tokenizer,
   vector shard hashes and software versions. Use v5 on an L4, FP32 with TF32
   disabled, batches of 16, 512 tokens, masked mean pooling and L2 normalization.
5. Use prefixes of 5,000, 10,000, 25,000, 29,023, 50,000 and 100,000 rows.
   For size n and build i from 0 to 4, insert one bulk permutation from
   `numpy.random.default_rng(46083035 + n + i).permutation(n)` into Faiss
   HNSWFlat with inner product, M = 16 and efConstruction = 100. Test both
   depths per build, starting with 128 on even builds and 256 on odd builds.
   Compare with exhaustive FP32 dot products and stable descending sort in
   build 0 order. Map results back to original row IDs.
6. Use one CPU thread, 12 warm-up queries and five shuffled passes per method.
   Generate the five query permutations sequentially from a separate NumPy
   generator seeded with 46083035 + n. Require identical top-five IDs across
   passes on each graph. Count top-one ID equality and top-five set intersection
   divided by five. Rescore selected vectors in float64 with a 1e-6 tolerance
   for best-score misses.

Exact reconstruction requires the original ordered records and exports, including
the earlier distribution inputs. The manifests identify them by hash. To check the
saved rankings, extract both HNSW archives into the same directory. Install
the dependencies in `hnsw/requirements.txt` and run
`python3 hnsw/compare.py replay`. See `hnsw/README.md` for a fresh graph
build. The evidence archive includes the vectors and ordered row metadata.
Regenerating the vectors also requires the original normalized texts.

## AI assistance and validation scope

Generative AI helped draft the reproduction instructions and verification
code, run checks and compare the results with the original records. The
instructions were manually reviewed. Fine-tuning, GPU inference and screening were
repeated in Google Colab. The library builds, Ghidra exports and HNSW
benchmarks were repeated locally.

### Compiler study replay

Rebuilding the six libraries reproduced the binary hashes, all 4,071
normalized function inputs and the 642 shared identities. Inference on a
Tesla T4 used FP16 autocast and Transformers 5.22.1. Recalculation from the
per-query ranks and ties reproduced all 120 directional MRR values at the
five decimal places recorded in the original table.

| Checkpoint | Replay mean MRR across 30 directions |
| --- | ---: |
| Original | 0.79596 |
| Seed 20261129 | 0.70397 |
| Seed 20261130 | 0.78177 |
| Seed 20261201 | 0.72013 |

The original checkpoint reproduced the within-compiler means of 0.9663
for O2 versus O3 and 0.7403 for O0 versus optimized builds. Agreement
at the recorded precision does not establish identical per-query rankings.

### NVIDIA L4 replay

Using reconstructed inputs in a fresh Colab runtime, the replay completed
12 pilots, 60 measured trials and three FP32 controls. All 60 measured
trials and all three controls reproduced the ordered rankings and recorded
cosine similarity scores of their corresponding original L4 runs.

| Metric | Original | Replay |
| --- | ---: | ---: |
| Sum of the 12 per-binary median L4 runtimes | 1,079.55 s | 1,084.10 s |
| Speedup relative to the original CPU baseline | 42.44× | 42.26× |

The replay took 0.42% longer by this measure. Both ratios use the original
CPU aggregate of 45,815.15 s. Pilots and FP32 controls are excluded. The
thesis reports the original measurement. The replay documents repeatability
on the same GPU model.

The separate replay archive is `pqmap-replay-01-full-controls.zip` (SHA-256
`f04c6153923d64732ee539d83e1c2d0402db2126a3f48107fed543f0c8206e55`).
To recalculate the replay timing, use `pqmap-replay-01/runs.csv` and its
adjacent configuration in the [screening calculation](#cpu-and-l4-screening).
Compare the sum of medians and the ratio with the replay column above.
The assertions against `agreement.json` apply only to the original records.

### HNSW replay

The local replay rebuilt 30 graphs from the saved embeddings across six
gallery sizes and five insertion orders. Both search depths reproduced
every ordered top-five list for all 448 queries. All 26,880 approximate
lists and 2,688 exhaustive lists matched, counting each query once per
configuration. At 100,000 references the five builds again yielded seven
best-score misses at efSearch 128 and two at 256.

Latency varied. At 100,000 references the median of the five per-build
median search times rose from 250.53 to 300.26 µs at 128 and from 464.49
to 557.27 µs at 256. These measurements cover vector search only.

A subsequent NVIDIA L4 run regenerated all 76,476 embeddings from the
saved texts. All 38 shards were byte-for-byte identical to the originals.
The [embedding replay record](vector-index-hnsw-v1/embedding-replay.json)
includes the execution settings and SHA-256 digests computed from the
returned files. The evidence archive stores one copy of the vectors.
Rescoring the replay rankings with the regenerated vectors reproduced the
reported search fidelity metrics.

### Cross-architecture v5 training and retrieval replay

Starting from retained exports and metadata, we rebuilt five pair sets.
All 20 JSONL files and both v5 tokenized Arrow splits matched the archived
files byte for byte. We repeated the 8,000-step v5 fine-tune on a Tesla T4
with the same parent checkpoint, training code, hyperparameters and seed
(20261129). The best validation loss was 0.367991 at step 6,000, compared
with 0.405386 at step 7,000 originally. The best weights had different
SHA-256 hashes. The cause of the divergence is undetermined.

The table compares exact-function retrieval across versions against AMD64
references. Each cell shows original v5 → replay. Each architecture uses
33 Mbed TLS queries and 227 Nettle queries.

| Library | Query | MRR | Recall@1 | Recall@5 | Recall@10 |
| --- | --- | ---: | ---: | ---: | ---: |
| Mbed TLS | AMD64 | 0.81936 → 0.82704 | 77.27% → 80.30% | 87.88% → 84.85% | 87.88% → 90.91% |
| Mbed TLS | ARM64 | 0.76447 → 0.75148 | 68.18% → 71.21% | 84.85% → 81.82% | 87.88% → 84.85% |
| Nettle | AMD64 | 0.91078 → 0.89465 | 85.79% → 83.59% | 98.24% → 97.80% | 99.56% → 99.12% |
| Nettle | ARM64 | 0.87591 → 0.85130 | 80.95% → 76.54% | 96.48% → 96.48% | 99.12% → 99.56% |

Despite lower validation loss, replay MRR fell in three conditions.
Both v5 runs exceeded the parent in MRR only for Mbed TLS on AMD64.
For Nettle, original v5 exceeded v4 on both architectures and replay v5
fell below v4 on both. One replay cannot establish how often these
comparisons reverse. The thesis retains the original measurements.

Compare `status.json` in the training ZIP with `comparison.json` in the
retrieval ZIP. For each filename under `best_sha256`, check that the
`actual` hash matches the corresponding entry under `checkpoint`.
The training archive omits a duplicate of the tracked
[tokenization manifest](reproduction-record/cross-arch-v5/tokenized-manifest.json).
Use `status.json` for the replay command and hashes. The bundled
`training-command.txt` and `best-checkpoint.sha256` describe the original run.

For each retrieval JSONL, match query and target endpoint IDs to
`<family>/results/<condition>/v5-retrieval.jsonl` in the matched benchmark.
For each query, average reciprocal rank over the inclusive interval
`rank_first` through `rank_last`. Recall@k is the fraction of those ranks
at most k. Average each metric across queries within the condition.
Compare with `parent-retrieval.json` and `v4-retrieval.json` in the same
directory. The archives contain reports only. Repeating inference with
the replay weights requires the separately saved step 6,000 checkpoint.

### Limits of validation

All 12 screening inputs were reconstructed. Only the CPU pilot for
`dh-exchange` was repeated. Both speedup estimates use the historical CPU
measurements. The v5 replay started from the saved parent checkpoint.
We did not retrain the parent or the additional compiler-study seeds.
Corpus reconstruction used retained inputs, including Ghidra exports
and the earlier distribution catalog. Independent reproduction of the
entire workflow from public materials remains open.
